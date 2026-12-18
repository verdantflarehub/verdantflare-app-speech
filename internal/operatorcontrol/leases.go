package operatorcontrol

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"
)

const (
	leaseProxyPrefix   = "/api/v1/leases"
	schedulerLeasePath = "/internal/v1/gpu-scheduler/leases"
	maxLeaseBodyBytes  = 64 << 10
)

var leaseIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

// LeaseProxy forwards :5056 lease routes on behalf of the Speech operator holder
// (speech-indextts2 or speech-cosyvoice3) so speech-mcp-server owns durable tasks
// while each operator app owns its :5056 lease and operator-engine warm/reclaim.
type LeaseProxy struct {
	SchedulerURL string
	HolderAppID  string
	TokenPath    string
	Token        string
	Client       *http.Client
}

func NewLeaseProxyFromEnv(appID string, getenv func(string) string) *LeaseProxy {
	base := strings.TrimRight(strings.TrimSpace(getenv("GPU_SCHEDULER_URL")), "/")
	if base == "" {
		base = strings.TrimRight(strings.TrimSpace(getenv("STATION_RUNTIME_URL")), "/")
	}
	if base == "" {
		return nil
	}
	tokPath := strings.TrimSpace(getenv("GPU_SCHEDULER_TOKEN_PATH"))
	tok := strings.TrimSpace(getenv("GPU_SCHEDULER_TOKEN"))
	if tokPath == "" && tok == "" {
		tokPath = strings.TrimSpace(getenv("OPERATOR_ENGINE_TOKEN_PATH"))
		if tokPath == "" {
			tokPath = "/var/run/secrets/verdantflare/operator-engine/token"
		}
	}
	return &LeaseProxy{
		SchedulerURL: base,
		HolderAppID:  appID,
		TokenPath:    tokPath,
		Token:        tok,
		Client:       &http.Client{Timeout: 45 * time.Second},
	}
}

func (p *LeaseProxy) bearer() (string, error) {
	if p.TokenPath != "" {
		raw, err := os.ReadFile(p.TokenPath)
		if err != nil {
			return "", errors.New("scheduler credential unavailable")
		}
		if tok := strings.TrimSpace(string(raw)); tok != "" {
			return tok, nil
		}
	}
	if p.Token != "" {
		return p.Token, nil
	}
	return "", errors.New("scheduler credential unavailable")
}

func (s *Server) handleLeases(w http.ResponseWriter, r *http.Request) {
	p := s.LeaseProxy
	if p == nil || p.SchedulerURL == "" {
		writeErr(w, http.StatusServiceUnavailable, "LEASE_PROXY_UNAVAILABLE", "lease proxy not configured")
		return
	}
	hasManageHeaders := strings.TrimSpace(r.Header.Get("X-User-Id")) != "" &&
		strings.TrimSpace(r.Header.Get("X-Organization-Id")) != "" &&
		strings.EqualFold(strings.TrimSpace(r.Header.Get("X-App-Manage")), "true")
	if !s.hasValidStudioBearer(r) && !hasManageHeaders {
		writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "service bearer or app:manage required")
		return
	}

	tail := strings.TrimPrefix(r.URL.Path, leaseProxyPrefix)
	trimmed := strings.TrimPrefix(tail, "/")
	var parts []string
	if trimmed != "" {
		parts = strings.Split(trimmed, "/")
	}
	upstream := ""
	switch {
	case r.Method == http.MethodGet && len(parts) == 0:
		q := url.Values{}
		q.Set("holder_app_id", p.HolderAppID)
		upstream = schedulerLeasePath + "?" + q.Encode()
	case r.Method == http.MethodPost && len(parts) == 1 && parts[0] == "acquire":
		upstream = schedulerLeasePath + "/acquire"
	case r.Method == http.MethodGet && len(parts) == 1 && leaseIDPattern.MatchString(parts[0]) && parts[0] != "acquire":
		upstream = schedulerLeasePath + "/" + parts[0]
	case r.Method == http.MethodPost && len(parts) == 2 && leaseIDPattern.MatchString(parts[0]) && (parts[1] == "bind-target" || parts[1] == "heartbeat" || parts[1] == "release"):
		upstream = schedulerLeasePath + "/" + parts[0] + "/" + parts[1]
	default:
		writeErr(w, http.StatusNotFound, "NOT_FOUND", "unsupported lease route")
		return
	}

	var body []byte
	if r.Method == http.MethodPost {
		raw, err := io.ReadAll(io.LimitReader(r.Body, maxLeaseBodyBytes+1))
		if err != nil || len(raw) > maxLeaseBodyBytes {
			writeErr(w, http.StatusBadRequest, "INVALID_REQUEST", "lease body too large or unreadable")
			return
		}
		var doc map[string]any
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		if err := dec.Decode(&doc); err != nil || doc == nil || dec.More() {
			writeErr(w, http.StatusBadRequest, "INVALID_REQUEST", "lease body must be one JSON object")
			return
		}
		if strings.HasSuffix(upstream, "/acquire") {
			doc["holder_app_id"] = p.HolderAppID
		}
		if body, err = json.Marshal(doc); err != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_REQUEST", "lease body unencodable")
			return
		}
	}

	tok, err := p.bearer()
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "LEASE_PROXY_UNAVAILABLE", err.Error())
		return
	}
	req, err := http.NewRequestWithContext(r.Context(), r.Method, p.SchedulerURL+upstream, bytes.NewReader(body))
	if err != nil {
		writeErr(w, http.StatusBadGateway, "SCHEDULER_UNAVAILABLE", "invalid scheduler request")
		return
	}
	req.Header.Set("Authorization", "Bearer "+tok)
	req.Header.Set("X-GPU-Holder-App-Id", p.HolderAppID)
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	client := p.Client
	if client == nil {
		client = &http.Client{Timeout: 45 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "SCHEDULER_UNAVAILABLE", "scheduler unreachable")
		return
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(out)
}
