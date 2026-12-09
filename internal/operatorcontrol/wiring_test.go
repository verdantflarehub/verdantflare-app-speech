package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
)

// fakePGRow and fakePGRows simulate PostgreSQL storage in memory while validating real SQL DDL/DML statements.
type fakePGTableRow struct {
	seq          int64
	taskID       string
	orgID        string
	projectID    string
	idemKey      string
	paramsDigest string
	status       string
	recordJSON   string
}

type fakePGDB struct {
	mu      sync.Mutex
	ddls    []string
	nextSeq int64
	rows    []fakePGTableRow
	closed  bool
}

type singleRow struct {
	vals []any
	err  error
}

func (r *singleRow) Scan(dest ...any) error {
	if r.err != nil {
		return r.err
	}
	for i := range dest {
		switch d := dest[i].(type) {
		case *int64:
			*d = r.vals[i].(int64)
		case *string:
			*d = r.vals[i].(string)
		case *[]byte:
			*d = append([]byte(nil), r.vals[i].([]byte)...)
		}
	}
	return nil
}

type sliceRows struct {
	items [][]byte
	idx   int
}

func (r *sliceRows) Close()                                       {}
func (r *sliceRows) Err() error                                   { return nil }
func (r *sliceRows) CommandTag() pgconn.CommandTag                { return pgconn.CommandTag{} }
func (r *sliceRows) FieldDescriptions() []pgconn.FieldDescription { return nil }
func (r *sliceRows) Values() ([]any, error)                       { return nil, nil }
func (r *sliceRows) RawValues() [][]byte                          { return nil }
func (r *sliceRows) Conn() *pgx.Conn                              { return nil }
func (r *sliceRows) Next() bool {
	r.idx++
	return r.idx <= len(r.items)
}
func (r *sliceRows) Scan(dest ...any) error {
	*(dest[0].(*[]byte)) = append([]byte(nil), r.items[r.idx-1]...)
	return nil
}

func (db *fakePGDB) Close() {
	db.mu.Lock()
	db.closed = true
	db.mu.Unlock()
}

func (db *fakePGDB) Exec(_ context.Context, sql string, args ...any) (pgconn.CommandTag, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	trimmed := strings.TrimSpace(sql)
	switch {
	case strings.HasPrefix(trimmed, "CREATE "):
		db.ddls = append(db.ddls, trimmed)
		return pgconn.NewCommandTag("CREATE"), nil
	case strings.HasPrefix(trimmed, "INSERT INTO"):
		db.nextSeq++
		db.rows = append(db.rows, fakePGTableRow{
			seq:          db.nextSeq,
			taskID:       args[0].(string),
			orgID:        args[4].(string),
			projectID:    args[5].(string),
			idemKey:      args[6].(string),
			paramsDigest: args[7].(string),
			status:       args[8].(string),
			recordJSON:   args[9].(string),
		})
		return pgconn.NewCommandTag("INSERT 0 1"), nil
	case strings.HasPrefix(trimmed, "UPDATE "):
		status := args[0].(string)
		recJSON := args[1].(string)
		orgID := args[3].(string)
		taskID := args[4].(string)
		for i := range db.rows {
			if db.rows[i].orgID == orgID && db.rows[i].taskID == taskID {
				db.rows[i].status = status
				db.rows[i].recordJSON = recJSON
			}
		}
		return pgconn.NewCommandTag("UPDATE 1"), nil
	}
	return pgconn.CommandTag{}, nil
}

func (db *fakePGDB) QueryRow(_ context.Context, sql string, args ...any) pgx.Row {
	db.mu.Lock()
	defer db.mu.Unlock()
	switch {
	case strings.Contains(sql, "COALESCE(MAX(seq)"):
		return &singleRow{vals: []any{db.nextSeq + 1}}
	case strings.Contains(sql, "AND idempotency_key = $3"):
		orgID, projID, idem := args[0].(string), args[1].(string), args[2].(string)
		for _, row := range db.rows {
			if row.orgID == orgID && row.projectID == projID && row.idemKey == idem {
				return &singleRow{vals: []any{row.paramsDigest, []byte(row.recordJSON)}}
			}
		}
		return &singleRow{err: pgx.ErrNoRows}
	case strings.Contains(sql, "AND task_id = $2"):
		orgID, taskID := args[0].(string), args[1].(string)
		for _, row := range db.rows {
			if row.orgID == orgID && row.taskID == taskID {
				return &singleRow{vals: []any{[]byte(row.recordJSON)}}
			}
		}
		return &singleRow{err: pgx.ErrNoRows}
	}
	return &singleRow{err: pgx.ErrNoRows}
}

func (db *fakePGDB) Query(_ context.Context, sql string, args ...any) (pgx.Rows, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	orgID := args[0].(string)
	projID := ""
	if len(args) > 1 {
		projID = args[1].(string)
	}
	var out [][]byte
	for i := len(db.rows) - 1; i >= 0; i-- {
		row := db.rows[i]
		if row.orgID != orgID {
			continue
		}
		if strings.Contains(sql, "project_id = $2") && row.projectID != projID {
			continue
		}
		out = append(out, []byte(row.recordJSON))
	}
	return &sliceRows{items: out}, nil
}

func TestPostgresLedgerReinstallRecoveryEtcdAndStudioBundleParity(t *testing.T) {
	for _, spec := range []OperatorSpec{IndexTTS2Spec(), CosyVoice3Spec()} {
		t.Run(spec.AppID, func(t *testing.T) {
			schema, err := SchemaForApp(spec.AppID)
			if err != nil {
				t.Fatalf("SchemaForApp: %v", err)
			}
			db := &fakePGDB{}
			store1, err := NewPostgresTaskStore(context.Background(), db, schema)
			if err != nil {
				t.Fatalf("NewPostgresTaskStore: %v", err)
			}
			if len(db.ddls) < 3 || !strings.Contains(db.ddls[0], `"`+schema+`"."tasks"`) {
				t.Fatalf("expected schema-qualified CREATE TABLE for %s, got %v", schema, db.ddls)
			}

			srv1 := NewServer(spec)
			srv1.Store = store1
			srv1.StudioToken = "studio-secret-token-0123456789abcdef0123456789"

			// Submit task into PG ledger before default remove
			uiPayload := `{"projectId":"prj-s9","idempotencyKey":"s9-key-1","sourceArtifactId":"art-s9","params":{"source_artifact_id":"art-s9","prompt":"s9"}}`
			reqCreate := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(uiPayload))
			reqCreate.Header.Set("X-User-Id", "u1")
			reqCreate.Header.Set("X-Organization-Id", "org-s9")
			wCreate := httptest.NewRecorder()
			srv1.ServeHTTP(wCreate, reqCreate)
			if wCreate.Code != http.StatusCreated {
				t.Fatalf("create task failed: %d %s", wCreate.Code, wCreate.Body.String())
			}
			srv1.Close()

			// Simulate S9 reinstall: new Server + new PostgresTaskStore against preserved app_<appId> schema
			store2, err := NewPostgresTaskStore(context.Background(), db, schema)
			if err != nil {
				t.Fatalf("reinstall NewPostgresTaskStore: %v", err)
			}
			srv2 := NewServer(spec)
			srv2.Store = store2
			srv2.StudioToken = "studio-secret-token-0123456789abcdef0123456789"

			reqList := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
			reqList.Header.Set("X-User-Id", "u1")
			reqList.Header.Set("X-Organization-Id", "org-s9")
			wList := httptest.NewRecorder()
			srv2.ServeHTTP(wList, reqList)
			if wList.Code != http.StatusOK || !strings.Contains(wList.Body.String(), `"s9-key-1"`) {
				t.Fatalf("reinstall failed to recover persisted task from %s: %d %s", schema, wList.Code, wList.Body.String())
			}

			// Studio endpoints enforce STUDIO_APP_*_TOKEN (fail closed without/wrong token) and byte-exact SHA-256 parity
			wForbidden := httptest.NewRecorder()
			srv2.ServeHTTP(wForbidden, httptest.NewRequest(http.MethodGet, StudioDeclarationPath, nil))
			if wForbidden.Code != http.StatusForbidden {
				t.Fatalf("expected 403 without studio token, got %d", wForbidden.Code)
			}

			exportDir := t.TempDir()
			if err := srv2.ExportStudioDir(exportDir); err != nil {
				t.Fatalf("ExportStudioDir: %v", err)
			}
			diskDecl, _ := os.ReadFile(filepath.Join(exportDir, "dashboard-declaration.json"))
			diskIdx, _ := os.ReadFile(filepath.Join(exportDir, "asset-index.json"))
			diskReg, _ := os.ReadFile(filepath.Join(exportDir, "registration.json"))

			for _, tc := range []struct {
				path string
				disk []byte
			}{
				{StudioDeclarationPath, diskDecl},
				{StudioAssetIndexPath, diskIdx},
			} {
				req := httptest.NewRequest(http.MethodGet, tc.path, nil)
				req.Header.Set("Authorization", "Bearer "+srv2.StudioToken)
				w := httptest.NewRecorder()
				srv2.ServeHTTP(w, req)
				if w.Code != http.StatusOK || !bytes.Equal(w.Body.Bytes(), tc.disk) {
					t.Fatalf("byte mismatch on %s: http=%s disk=%s", tc.path, w.Body.String(), string(tc.disk))
				}
			}

			// Verify asset-index.json sha256 matches index.html bytes AND artifactDigest in declaration
			reqHTML := httptest.NewRequest(http.MethodGet, StudioAssetPathPrefix+"index.html", nil)
			reqHTML.Header.Set("Authorization", "Bearer "+srv2.StudioToken)
			wHTML := httptest.NewRecorder()
			srv2.ServeHTTP(wHTML, reqHTML)
			if wHTML.Code != http.StatusOK {
				t.Fatalf("fetch index.html failed: %d", wHTML.Code)
			}
			htmlSum := sha256.Sum256(wHTML.Body.Bytes())
			var idxDoc StudioAssetIndexSpec
			if err := json.Unmarshal(diskIdx, &idxDoc); err != nil || idxDoc.Files["index.html"] != hex.EncodeToString(htmlSum[:]) {
				t.Fatalf("index.html sha256 mismatch in asset-index.json")
			}
			idxSum := sha256.Sum256(diskIdx)
			var declDoc StudioDashboardDeclarationSpec
			if err := json.Unmarshal(diskDecl, &declDoc); err != nil || declDoc.Dashboard.ArtifactDigest != "sha256:"+hex.EncodeToString(idxSum[:]) {
				t.Fatalf("artifactDigest mismatch in dashboard-declaration.json")
			}

			// Verify registration.json strict decoding (zero unknown fields, 5-label origin, pure K8s Service mcp.service)
			var strictReg StudioRegistrationSpec
			dec := json.NewDecoder(bytes.NewReader(diskReg))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&strictReg); err != nil {
				t.Fatalf("strict registration.json decode failed: %v", err)
			}
			if !strings.HasSuffix(strictReg.Backend.Origin, ".verdantflare-app.svc.cluster.local:8080") || strictReg.MCP == nil || strings.Contains(strictReg.MCP.Service, "/") {
				t.Fatalf("invalid registration backend/mcp: %+v", strictReg)
			}
			chartStudioDir := filepath.Join("..", "..", "..", "verdantflare-market", "charts", spec.AppID, "studio")
			if st, statErr := os.Stat(chartStudioDir); statErr == nil && st.IsDir() {
				bundle, bErr := srv2.StudioBundle()
				if bErr != nil {
					t.Fatalf("StudioBundle: %v", bErr)
				}
				for name, wantBytes := range map[string][]byte{
					"registration.json":          bundle.RegistrationJSON,
					"dashboard-declaration.json": bundle.DeclarationJSON,
					"asset-index.json":           bundle.AssetIndexJSON,
				} {
					gotBytes, rErr := os.ReadFile(filepath.Join(chartStudioDir, name))
					if rErr != nil || !bytes.Equal(gotBytes, wantBytes) {
						t.Fatalf("chart studio/%s byte mismatch for %s (err=%v)", name, spec.AppID, rErr)
					}
				}
			}

			// Verify etcd v3 REST self-registration & graceful cleanup
			var mu sync.Mutex
			var authHits, grantHits, putHits, keepaliveHits, deleteHits, revokeHits int
			var putKey, putVal string
			etcdSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				defer mu.Unlock()
				switch r.URL.Path {
				case "/v3/auth/authenticate":
					authHits++
					_, _ = w.Write([]byte(`{"token":"etcd-jwt-tok"}`))
				case "/v3/lease/grant":
					grantHits++
					_, _ = w.Write([]byte(`{"ID":"778899","TTL":"90"}`))
				case "/v3/kv/put":
					if r.Header.Get("Authorization") != "etcd-jwt-tok" {
						w.WriteHeader(http.StatusUnauthorized)
						return
					}
					putHits++
					var body struct {
						Key   string `json:"key"`
						Value string `json:"value"`
					}
					_ = json.NewDecoder(r.Body).Decode(&body)
					kb, _ := base64.StdEncoding.DecodeString(body.Key)
					vb, _ := base64.StdEncoding.DecodeString(body.Value)
					putKey, putVal = string(kb), string(vb)
					_, _ = w.Write([]byte(`{}`))
				case "/v3/lease/keepalive":
					keepaliveHits++
					_, _ = w.Write([]byte(`{"result":{"ID":"778899","TTL":"90"}}`))
				case "/v3/kv/deleterange":
					deleteHits++
					_, _ = w.Write([]byte(`{}`))
				case "/v3/lease/revoke":
					revokeHits++
					_, _ = w.Write([]byte(`{}`))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer etcdSrv.Close()

			reg, err := NewEtcdRegistrar(EtcdRegistrarConfig{
				Endpoints:      []string{etcdSrv.URL},
				Username:       "etcd-client-" + spec.AppID,
				Password:       "secret-pass",
				AppID:          spec.AppID,
				InstallationID: "01990000-0000-7000-8000-000000000001",
				AppVersion:     srv2.EffectiveAppVersion(),
				Tools:          spec.EffectiveTools(),
				TTLSeconds:     90,
			})
			if err != nil {
				t.Fatalf("NewEtcdRegistrar: %v", err)
			}
			if err := reg.RegisterOnce(context.Background()); err != nil {
				t.Fatalf("RegisterOnce: %v", err)
			}
			if err := reg.Heartbeat(context.Background()); err != nil {
				t.Fatalf("Heartbeat: %v", err)
			}
			if err := reg.Stop(context.Background()); err != nil {
				t.Fatalf("Stop: %v", err)
			}
			if putKey != "/verdantflare/mcp/services/"+spec.AppID || authHits != 1 || grantHits != 1 || putHits != 2 || keepaliveHits != 1 || deleteHits != 1 || revokeHits != 1 {
				t.Fatalf("unexpected etcd lifecycle counts: key=%q auth=%d grant=%d put=%d keep=%d del=%d rev=%d",
					putKey, authHits, grantHits, putHits, keepaliveHits, deleteHits, revokeHits)
			}
			var etcdDoc EtcdServiceRegistration
			if err := json.Unmarshal([]byte(putVal), &etcdDoc); err != nil || etcdDoc.AppID != spec.AppID || etcdDoc.InstallationID != "01990000-0000-7000-8000-000000000001" || len(etcdDoc.Tools) == 0 {
				t.Fatalf("invalid etcd registration payload: %s err=%v", putVal, err)
			}
		})
	}
}
