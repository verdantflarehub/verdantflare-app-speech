package operatorcontrol

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const (
	StudioDeclarationPath = "/studio/dashboard-declaration.json"
	StudioAssetIndexPath  = "/studio/asset-index.json"
	StudioAssetPathPrefix = "/studio/assets/"
	StudioAssetPrefix     = "dashboard/"
)

type StudioBackendSpec struct {
	Origin          string `json:"origin"`
	TokenEnv        string `json:"tokenEnv"`
	DeclarationPath string `json:"declarationPath"`
	IndexPath       string `json:"indexPath"`
	AssetPath       string `json:"assetPath"`
	AssetPrefix     string `json:"assetPrefix"`
}

type StudioRuleSpec struct {
	Method         string `json:"method"`
	Path           string `json:"path"`
	UpstreamPath   string `json:"upstreamPath"`
	MaxBody        int    `json:"maxBody"`
	TimeoutSeconds int    `json:"timeoutSeconds,omitempty"`
	RequireManage  bool   `json:"requireManage,omitempty"`
}

type StudioMCPSpec struct {
	Service string   `json:"service"`
	Tools   []string `json:"tools"`
}

// StudioRegistrationSpec strictly matches verdantflare-service-control studioRegistrationFile (zero unknown fields).
type StudioRegistrationSpec struct {
	AppAPIPolicyRef string            `json:"appApiPolicyRef"`
	Backend         StudioBackendSpec `json:"backend"`
	Grants          []string          `json:"grants"`
	Rules           []StudioRuleSpec  `json:"rules"`
	MCP             *StudioMCPSpec    `json:"mcp,omitempty"`
}

// StudioAssetIndexSpec strictly matches verdantflare-service-control studioAssetIndexFile.
type StudioAssetIndexSpec struct {
	SchemaVersion int               `json:"schemaVersion"`
	Files         map[string]string `json:"files"`
}

type StudioDashboardPageSpec struct {
	EntryRef             string   `json:"entryRef"`
	ArtifactDigest       string   `json:"artifactDigest"`
	Adapter              string   `json:"adapter"`
	SDKMajor             int      `json:"sdkMajor"`
	MinimumSDKVersion    string   `json:"minimumSdkVersion"`
	RequiredCapabilities []string `json:"requiredCapabilities"`
	OptionalCapabilities []string `json:"optionalCapabilities"`
	AppAPIPolicyRef      string   `json:"appApiPolicyRef"`
	KeepAlive            bool     `json:"keepAlive"`
}

// StudioDashboardDeclarationSpec strictly matches verdantflare-service-control studioDashboardDeclarationFile.
type StudioDashboardDeclarationSpec struct {
	SchemaVersion int                     `json:"schemaVersion"`
	AppID         string                  `json:"appId"`
	AppVersion    string                  `json:"appVersion"`
	Dashboard     StudioDashboardPageSpec `json:"dashboard"`
}

type StudioBundle struct {
	IndexHTML         []byte
	IndexHTMLSHA256   string
	AssetIndexJSON    []byte
	ArtifactDigest    string
	DeclarationJSON   []byte
	DeclarationDigest string
	RegistrationJSON  []byte
}

// TokenEnvForApp returns the Studio credential environment variable name matching ^STUDIO_APP_[A-Z0-9_]+_TOKEN$.
func TokenEnvForApp(appID string) string {
	return "STUDIO_APP_" + strings.ToUpper(strings.ReplaceAll(strings.TrimSpace(appID), "-", "_")) + "_TOKEN"
}

// PolicyRefForApp returns the deterministic AppAPIPolicyRef for an operator app.
func PolicyRefForApp(appID string) string {
	return strings.TrimSpace(appID) + "-operator-v1"
}

func sha256HexBytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func defaultOperatorStudioRules() []StudioRuleSpec {
	return []StudioRuleSpec{
		{Method: "GET", Path: "/api/v1/tasks", UpstreamPath: "/api/v1/tasks", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "POST", Path: "/api/v1/tasks", UpstreamPath: "/api/v1/tasks", MaxBody: 65536, TimeoutSeconds: 60},
		{Method: "GET", Path: "/api/v1/tasks/:taskId", UpstreamPath: "/api/v1/tasks/:taskId", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "GET", Path: "/api/v1/engine/status", UpstreamPath: "/api/v1/engine/status", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "GET", Path: "/api/v1/engine/events", UpstreamPath: "/api/v1/engine/events", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "GET", Path: "/api/v1/engine/logs", UpstreamPath: "/api/v1/engine/logs", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "GET", Path: "/api/v1/engine/logs/:container", UpstreamPath: "/api/v1/engine/logs/:container", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "GET", Path: "/api/v1/engine/jobs", UpstreamPath: "/api/v1/engine/jobs", MaxBody: 0, TimeoutSeconds: 15},
		{Method: "POST", Path: "/api/v1/engine/warm", UpstreamPath: "/api/v1/engine/warm", MaxBody: 16384, TimeoutSeconds: 30, RequireManage: true},
		{Method: "POST", Path: "/api/v1/engine/reclaim", UpstreamPath: "/api/v1/engine/reclaim", MaxBody: 16384, TimeoutSeconds: 60, RequireManage: true},
		{Method: "POST", Path: "/api/v1/engine/jobs", UpstreamPath: "/api/v1/engine/jobs", MaxBody: 65536, TimeoutSeconds: 30, RequireManage: true},
		{Method: "DELETE", Path: "/api/v1/engine/jobs/:jobName", UpstreamPath: "/api/v1/engine/jobs/:jobName", MaxBody: 0, TimeoutSeconds: 30, RequireManage: true},
	}
}

// StudioBundle generates the deterministic byte-exact AppDashboard artifacts for this server.
func (s *Server) StudioBundle() (StudioBundle, error) {
	indexHTML := []byte(s.renderDashboardHTML())
	indexSHA := sha256HexBytes(indexHTML)

	assetIndex := StudioAssetIndexSpec{
		SchemaVersion: 1,
		Files: map[string]string{
			"index.html": indexSHA,
		},
	}
	assetIndexBytes, err := json.Marshal(assetIndex)
	if err != nil {
		return StudioBundle{}, err
	}
	artifactDigest := "sha256:" + sha256HexBytes(assetIndexBytes)

	policyRef := PolicyRefForApp(s.Spec.AppID)
	decl := StudioDashboardDeclarationSpec{
		SchemaVersion: 1,
		AppID:         s.Spec.AppID,
		AppVersion:    s.EffectiveAppVersion(),
		Dashboard: StudioDashboardPageSpec{
			EntryRef:             StudioAssetPrefix + "index.html",
			ArtifactDigest:       artifactDigest,
			Adapter:              "wujie",
			SDKMajor:             1,
			MinimumSDKVersion:    "1.1.0",
			RequiredCapabilities: []string{"app.request"},
			OptionalCapabilities: []string{"artifact.read", "artifact.write"},
			AppAPIPolicyRef:      policyRef,
			KeepAlive:            true,
		},
	}
	declBytes, err := json.Marshal(decl)
	if err != nil {
		return StudioBundle{}, err
	}
	declDigest := "sha256:" + sha256HexBytes(declBytes)

	svcName := s.Spec.EffectiveServiceName()
	tools := s.Spec.EffectiveTools()
	toolNames := make([]string, 0, len(tools))
	for _, t := range tools {
		toolNames = append(toolNames, t.Name)
	}
	reg := StudioRegistrationSpec{
		AppAPIPolicyRef: policyRef,
		Backend: StudioBackendSpec{
			Origin:          fmt.Sprintf("http://%s.verdantflare-app.svc.cluster.local:8080", svcName),
			TokenEnv:        TokenEnvForApp(s.Spec.AppID),
			DeclarationPath: StudioDeclarationPath,
			IndexPath:       StudioAssetIndexPath,
			AssetPath:       StudioAssetPathPrefix,
			AssetPrefix:     StudioAssetPrefix,
		},
		Grants: []string{
			"app.request",
			"artifact.read",
			"artifact.write",
		},
		Rules: defaultOperatorStudioRules(),
		MCP: &StudioMCPSpec{
			Service: svcName,
			Tools:   toolNames,
		},
	}
	regBytes, err := json.MarshalIndent(reg, "", "  ")
	if err != nil {
		return StudioBundle{}, err
	}
	regBytes = append(regBytes, '\n')

	return StudioBundle{
		IndexHTML:         indexHTML,
		IndexHTMLSHA256:   indexSHA,
		AssetIndexJSON:    assetIndexBytes,
		ArtifactDigest:    artifactDigest,
		DeclarationJSON:   declBytes,
		DeclarationDigest: declDigest,
		RegistrationJSON:  regBytes,
	}, nil
}

// ExportStudioDir writes registration.json, dashboard-declaration.json, and asset-index.json
// with 100% deterministic byte parity to the embedded runtime responses.
func (s *Server) ExportStudioDir(dir string) error {
	bundle, err := s.StudioBundle()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	files := map[string][]byte{
		"registration.json":          bundle.RegistrationJSON,
		"dashboard-declaration.json": bundle.DeclarationJSON,
		"asset-index.json":           bundle.AssetIndexJSON,
	}
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			return err
		}
	}
	return nil
}

func (s *Server) resolveStudioToken() string {
	if tok := strings.TrimSpace(s.StudioToken); tok != "" {
		return tok
	}
	for _, key := range []string{
		TokenEnvForApp(s.Spec.AppID),
		"STUDIO_SERVICE_TOKEN",
		"APP_TOKEN",
		"TOKEN",
		"token",
		"app-token",
		"service-token",
	} {
		if v := strings.TrimSpace(os.Getenv(key)); v != "" {
			return v
		}
	}
	return ""
}

func (s *Server) hasValidStudioBearer(r *http.Request) bool {
	expectedTok := s.resolveStudioToken()
	if len(expectedTok) < 16 || strings.ContainsAny(expectedTok, " \t\r\n") {
		return false
	}
	vals := r.Header.Values("Authorization")
	if len(vals) != 1 {
		return false
	}
	want := sha256.Sum256([]byte("Bearer " + expectedTok))
	got := sha256.Sum256([]byte(vals[0]))
	return subtle.ConstantTimeCompare(got[:], want[:]) == 1
}

func (s *Server) handleStudio(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if !s.hasValidStudioBearer(r) {
		writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "invalid or missing studio app token")
		return
	}
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
		return
	}
	bundle, err := s.StudioBundle()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", "studio bundle unavailable")
		return
	}
	if reqID := strings.TrimSpace(r.Header.Get("X-Request-Id")); reqID != "" {
		w.Header().Set("X-Request-Id", reqID)
	}
	switch r.URL.Path {
	case StudioDeclarationPath:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(bundle.DeclarationJSON)
	case StudioAssetIndexPath:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(bundle.AssetIndexJSON)
	case StudioAssetPathPrefix + "index.html":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(bundle.IndexHTML)
	default:
		writeErr(w, http.StatusNotFound, "NOT_FOUND", "studio asset not found")
	}
}

// RunMain handles CLI --export-studio-dir, PostgreSQL initialization, etcd v3 registration,
// and graceful HTTP shutdown for an operator control plane binary.
func RunMain(srv *Server) {
	var exportDir string
	fs := flag.NewFlagSet(os.Args[0], flag.ExitOnError)
	fs.StringVar(&exportDir, "export-studio-dir", "", "export deterministic studio/ declaration and asset-index files to directory and exit")
	_ = fs.Parse(os.Args[1:])

	if strings.TrimSpace(exportDir) != "" {
		if err := srv.ExportStudioDir(strings.TrimSpace(exportDir)); err != nil {
			log.Fatalf("export studio bundle failed: %v", err)
		}
		return
	}

	ctx, stop := signal.NotifyContext(contextPlaceholder(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := srv.InitStoreFromEnv(ctx); err != nil {
		log.Fatalf("initialize task ledger failed: %v", err)
	}
	defer srv.Close()

	reg, enabled, err := NewEtcdRegistrarFromEnv(srv.Spec, srv.EffectiveAppVersion(), os.Getenv)
	if err != nil {
		log.Printf("etcd registrar setup warning for %s: %v", srv.Spec.AppID, err)
	} else if enabled && reg != nil {
		reg.Start(ctx)
		defer func() {
			cleanCtx, cancel := withShortTimeout(3 * time.Second)
			defer cancel()
			_ = reg.Stop(cleanCtx)
		}()
	}

	addr := strings.TrimSpace(os.Getenv("LISTEN_ADDR"))
	if addr == "" {
		addr = ":8080"
	}
	httpSrv := &http.Server{
		Addr:              addr,
		Handler:           srv,
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutCtx, cancel := withShortTimeout(5 * time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutCtx)
	}()

	log.Printf("%s listening on %s (version=%s)", srv.Spec.EffectiveServiceName(), addr, srv.EffectiveAppVersion())
	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
