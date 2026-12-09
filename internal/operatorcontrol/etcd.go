package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

const EtcdServicesPrefix = "/verdantflare/mcp/services/"

// EtcdToolDefinition matches verdantflare-studio/internal/mcp/gateway.go ToolDefinition.
type EtcdToolDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// EtcdServiceRegistration matches verdantflare-studio/internal/mcp/gateway.go & routing.go.
type EtcdServiceRegistration struct {
	Domain              string               `json:"domain"`
	AppID               string               `json:"app_id,omitempty"`
	AppIDCamel          string               `json:"appId,omitempty"`
	InstallationID      string               `json:"installation_id,omitempty"`
	InstallationIDCamel string               `json:"installationId,omitempty"`
	Endpoint            string               `json:"endpoint"`
	HealthEndpoint      string               `json:"health_endpoint"`
	Version             string               `json:"version"`
	UpdatedAt           string               `json:"updated_at"`
	Tools               []EtcdToolDefinition `json:"tools"`
}

type EtcdRegistrarConfig struct {
	Endpoints      []string
	Username       string
	Password       string
	AppID          string
	InstallationID string
	ServiceName    string
	Namespace      string
	Port           int
	EndpointURL    string
	HealthURL      string
	AppVersion     string
	Tools          []ToolSpec
	TTLSeconds     int64
	HTTPClient     *http.Client
}

// BuildEtcdServiceRegistration constructs the Studio-verified runtime registration payload.
func BuildEtcdServiceRegistration(cfg EtcdRegistrarConfig, now time.Time) EtcdServiceRegistration {
	ns := strings.TrimSpace(cfg.Namespace)
	if ns == "" {
		ns = "verdantflare-app"
	}
	svc := strings.TrimSpace(cfg.ServiceName)
	if svc == "" {
		svc = cfg.AppID + "-control"
	}
	port := cfg.Port
	if port <= 0 {
		port = 8080
	}
	endpointURL := strings.TrimSpace(cfg.EndpointURL)
	if endpointURL == "" {
		endpointURL = fmt.Sprintf("http://%s.%s.svc.cluster.local:%d/mcp", svc, ns, port)
	}
	healthURL := strings.TrimSpace(cfg.HealthURL)
	if healthURL == "" {
		healthURL = fmt.Sprintf("http://%s.%s.svc.cluster.local:%d/healthz", svc, ns, port)
	}
	ver := strings.TrimSpace(cfg.AppVersion)
	if ver == "" {
		ver = "0.2.1"
	}
	tools := make([]EtcdToolDefinition, 0, len(cfg.Tools))
	for _, t := range cfg.Tools {
		tools = append(tools, EtcdToolDefinition{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.InputSchema,
		})
	}
	inst := strings.TrimSpace(cfg.InstallationID)
	return EtcdServiceRegistration{
		Domain:              cfg.AppID,
		AppID:               cfg.AppID,
		AppIDCamel:          cfg.AppID,
		InstallationID:      inst,
		InstallationIDCamel: inst,
		Endpoint:            endpointURL,
		HealthEndpoint:      healthURL,
		Version:             ver,
		UpdatedAt:           now.UTC().Format(time.RFC3339),
		Tools:               tools,
	}
}

// EtcdRegistrar maintains a leased runtime MCP registration in etcd v3 via pure stdlib HTTP REST gateway.
type EtcdRegistrar struct {
	cfg    EtcdRegistrarConfig
	client *http.Client

	mu             sync.Mutex
	leaseID        int64
	activeEndpoint string
	authToken      string
	cancel         context.CancelFunc
	done           chan struct{}
}

func NewEtcdRegistrar(cfg EtcdRegistrarConfig) (*EtcdRegistrar, error) {
	var eps []string
	for _, raw := range cfg.Endpoints {
		for _, part := range strings.Split(raw, ",") {
			u := strings.TrimRight(strings.TrimSpace(part), "/")
			if u != "" {
				eps = append(eps, u)
			}
		}
	}
	if len(eps) == 0 {
		return nil, errors.New("no etcd endpoints configured")
	}
	if strings.TrimSpace(cfg.AppID) == "" || strings.TrimSpace(cfg.InstallationID) == "" {
		return nil, errors.New("appId and installationId are required for release-bound etcd registration")
	}
	cfg.Endpoints = eps
	if cfg.TTLSeconds <= 0 {
		cfg.TTLSeconds = 90
	}
	cli := cfg.HTTPClient
	if cli == nil {
		cli = &http.Client{Timeout: 5 * time.Second}
	}
	return &EtcdRegistrar{cfg: cfg, client: cli}, nil
}

func NewEtcdRegistrarFromEnv(spec OperatorSpec, appVersion string, getenv func(string) string) (*EtcdRegistrar, bool, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	rawEndpoints := strings.TrimSpace(getenv("ETCD_ENDPOINTS"))
	instID := strings.TrimSpace(getenv("INSTALLATION_ID"))
	if instID == "" {
		instID = strings.TrimSpace(getenv("VF_INSTALLATION_ID"))
	}
	if rawEndpoints == "" || instID == "" {
		return nil, false, nil
	}
	ns := strings.TrimSpace(getenv("POD_NAMESPACE"))
	if ns == "" {
		ns = "verdantflare-app"
	}
	reg, err := NewEtcdRegistrar(EtcdRegistrarConfig{
		Endpoints:      []string{rawEndpoints},
		Username:       strings.TrimSpace(getenv("ETCD_USERNAME")),
		Password:       getenv("ETCD_PASSWORD"),
		AppID:          spec.AppID,
		InstallationID: instID,
		ServiceName:    spec.EffectiveServiceName(),
		Namespace:      ns,
		Port:           8080,
		EndpointURL:    strings.TrimSpace(getenv("MCP_ADVERTISE_URL")),
		HealthURL:      strings.TrimSpace(getenv("HEALTH_ADVERTISE_URL")),
		AppVersion:     appVersion,
		Tools:          spec.EffectiveTools(),
		TTLSeconds:     90,
	})
	if err != nil {
		return nil, true, err
	}
	return reg, true, nil
}

func (r *EtcdRegistrar) Key() string {
	return EtcdServicesPrefix + r.cfg.AppID
}

func (r *EtcdRegistrar) Start(ctx context.Context) {
	r.mu.Lock()
	if r.done != nil {
		r.mu.Unlock()
		return
	}
	runCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	r.cancel = cancel
	r.done = done
	r.mu.Unlock()

	interval := time.Duration(r.cfg.TTLSeconds/3) * time.Second
	if interval < 5*time.Second {
		interval = 5 * time.Second
	}

	go func() {
		defer close(done)
		if err := r.RegisterOnce(runCtx); err != nil {
			log.Printf("etcd initial registration warning for %s: %v", r.cfg.AppID, err)
		}
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				if err := r.Heartbeat(runCtx); err != nil {
					log.Printf("etcd heartbeat warning for %s: %v", r.cfg.AppID, err)
				}
			}
		}
	}()
}

// RegisterOnce authenticates (if credentials configured), grants a lease, and writes the key.
func (r *EtcdRegistrar) RegisterOnce(ctx context.Context) error {
	var lastErr error
	for _, ep := range r.cfg.Endpoints {
		if err := r.registerAtEndpoint(ctx, ep); err != nil {
			lastErr = err
			continue
		}
		return nil
	}
	return lastErr
}

// Heartbeat renews the active lease via /v3/lease/keepalive and refreshes updated_at via /v3/kv/put;
// if the lease or auth token expired, it falls back to full RegisterOnce.
func (r *EtcdRegistrar) Heartbeat(ctx context.Context) error {
	r.mu.Lock()
	ep := r.activeEndpoint
	leaseID := r.leaseID
	tok := r.authToken
	r.mu.Unlock()

	if ep == "" || leaseID == 0 {
		return r.RegisterOnce(ctx)
	}
	if _, err := r.postJSON(ctx, ep+"/v3/lease/keepalive", tok, map[string]any{"ID": leaseID}); err != nil {
		return r.RegisterOnce(ctx)
	}
	payload := BuildEtcdServiceRegistration(r.cfg, time.Now().UTC())
	rawVal, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	putBody := map[string]any{
		"key":   base64.StdEncoding.EncodeToString([]byte(r.Key())),
		"value": base64.StdEncoding.EncodeToString(rawVal),
		"lease": leaseID,
	}
	if _, err := r.postJSON(ctx, ep+"/v3/kv/put", tok, putBody); err != nil {
		return r.RegisterOnce(ctx)
	}
	return nil
}

// Stop cancels the heartbeat loop and immediately deletes the key and revokes the lease in etcd.
func (r *EtcdRegistrar) Stop(ctx context.Context) error {
	r.mu.Lock()
	cancel := r.cancel
	done := r.done
	r.cancel = nil
	r.done = nil
	r.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}

	r.mu.Lock()
	ep := r.activeEndpoint
	leaseID := r.leaseID
	tok := r.authToken
	r.leaseID = 0
	r.mu.Unlock()

	if ep == "" {
		return nil
	}
	var firstErr error
	delBody := map[string]any{
		"key": base64.StdEncoding.EncodeToString([]byte(r.Key())),
	}
	if _, err := r.postJSON(ctx, ep+"/v3/kv/deleterange", tok, delBody); err != nil {
		firstErr = err
	}
	if leaseID != 0 {
		if _, err := r.postJSON(ctx, ep+"/v3/lease/revoke", tok, map[string]any{"ID": leaseID}); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (r *EtcdRegistrar) registerAtEndpoint(ctx context.Context, ep string) error {
	tok := ""
	if r.cfg.Username != "" && r.cfg.Password != "" {
		respBytes, err := r.postJSON(ctx, ep+"/v3/auth/authenticate", "", map[string]any{
			"name":     r.cfg.Username,
			"password": r.cfg.Password,
		})
		if err != nil {
			return fmt.Errorf("etcd authenticate: %w", err)
		}
		var authResp struct {
			Token string `json:"token"`
		}
		if err := json.Unmarshal(respBytes, &authResp); err != nil {
			return fmt.Errorf("decode etcd auth response: %w", err)
		}
		tok = strings.TrimSpace(authResp.Token)
	}

	leaseBytes, err := r.postJSON(ctx, ep+"/v3/lease/grant", tok, map[string]any{
		"TTL": r.cfg.TTLSeconds,
	})
	if err != nil {
		return fmt.Errorf("etcd lease grant: %w", err)
	}
	leaseID, err := parseEtcdLeaseID(leaseBytes)
	if err != nil {
		return err
	}

	payload := BuildEtcdServiceRegistration(r.cfg, time.Now().UTC())
	rawVal, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	putBody := map[string]any{
		"key":   base64.StdEncoding.EncodeToString([]byte(r.Key())),
		"value": base64.StdEncoding.EncodeToString(rawVal),
		"lease": leaseID,
	}
	if _, err := r.postJSON(ctx, ep+"/v3/kv/put", tok, putBody); err != nil {
		return fmt.Errorf("etcd kv put: %w", err)
	}

	r.mu.Lock()
	r.activeEndpoint = ep
	r.leaseID = leaseID
	r.authToken = tok
	r.mu.Unlock()
	return nil
}

func (r *EtcdRegistrar) postJSON(ctx context.Context, url, authToken string, payload any) ([]byte, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if authToken != "" {
		req.Header.Set("Authorization", authToken)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, 256<<10))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("HTTP %d from %s", resp.StatusCode, url)
	}
	return out, nil
}

func parseEtcdLeaseID(raw []byte) (int64, error) {
	var doc map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&doc); err != nil {
		return 0, fmt.Errorf("decode lease grant: %w", err)
	}
	v, ok := doc["ID"]
	if !ok {
		return 0, errors.New("etcd lease grant missing ID")
	}
	switch id := v.(type) {
	case string:
		n, err := strconv.ParseInt(strings.TrimSpace(id), 10, 64)
		if err != nil || n == 0 {
			return 0, fmt.Errorf("invalid lease ID %q", id)
		}
		return n, nil
	case json.Number:
		n, err := id.Int64()
		if err != nil || n == 0 {
			return 0, fmt.Errorf("invalid lease ID %v", id)
		}
		return n, nil
	default:
		return 0, fmt.Errorf("unexpected lease ID type %T", v)
	}
}
