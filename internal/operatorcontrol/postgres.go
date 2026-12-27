package operatorcontrol

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

var (
	validOperatorAppID  = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,58}$`)
	validOperatorSchema = regexp.MustCompile(`^app_[a-z0-9_]{1,59}$`)
)

// ErrIdempotencyConflict is returned when an idempotency key is replayed with different parameters.
var ErrIdempotencyConflict = errors.New("idempotency key reused with different parameters")

// TaskStore persists operator tasks across UI and MCP entrypoints.
type TaskStore interface {
	CreateOrReplay(ctx context.Context, build func(seq int64) TaskRecord, orgID, projectID, idemKey, paramsDigest string) (TaskRecord, bool, error)
	Update(ctx context.Context, rec TaskRecord) error
	List(ctx context.Context, orgID, projectID string) ([]TaskRecord, error)
	Get(ctx context.Context, orgID, taskID string) (TaskRecord, bool, error)
	Close()
}

// PGDB abstracts pgxpool.Pool so PostgreSQL SQL DDL/DML and reinstall recovery
// can be unit-tested deterministically without a local container daemon.
type PGDB interface {
	Exec(ctx context.Context, sql string, arguments ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
	Close()
}

// SchemaForApp derives the isolated PostgreSQL schema name ("app_" + app_id with '-' -> '_').
func SchemaForApp(appID string) (string, error) {
	if !validOperatorAppID.MatchString(appID) {
		return "", errors.New("invalid operator app_id for schema derivation")
	}
	schema := "app_" + strings.ReplaceAll(appID, "-", "_")
	if !validOperatorSchema.MatchString(schema) {
		return "", errors.New("derived schema exceeds identifier bounds")
	}
	return schema, nil
}

// HasDatabaseEnvFromLookup reports whether PostgreSQL credentials were injected
// via DATABASE_URL or Core's <appId>-db-secret (PGHOST+PGUSER+PGPASSWORD+PGDATABASE).
func HasDatabaseEnvFromLookup(getenv func(string) string) bool {
	if strings.TrimSpace(getenv("DATABASE_URL")) != "" {
		return true
	}
	return strings.TrimSpace(getenv("PGHOST")) != "" &&
		strings.TrimSpace(getenv("PGUSER")) != "" &&
		strings.TrimSpace(getenv("PGPASSWORD")) != "" &&
		strings.TrimSpace(getenv("PGDATABASE")) != ""
}

// OpenPostgresTaskStoreFromEnv opens and migrates the operator's PostgreSQL schema ledger
// when DB environment variables are configured. Returns (nil, false, nil) when unconfigured.
func OpenPostgresTaskStoreFromEnv(ctx context.Context, appID string, getenv func(string) string) (*PostgresTaskStore, bool, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	if !HasDatabaseEnvFromLookup(getenv) {
		return nil, false, nil
	}
	schema := strings.TrimSpace(getenv("PGSCHEMA"))
	if schema == "" {
		var err error
		schema, err = SchemaForApp(appID)
		if err != nil {
			return nil, true, err
		}
	}
	if !validOperatorSchema.MatchString(schema) {
		return nil, true, fmt.Errorf("invalid operator PGSCHEMA %q", schema)
	}

	var cfg *pgxpool.Config
	var err error
	if rawURL := strings.TrimSpace(getenv("DATABASE_URL")); rawURL != "" {
		cfg, err = pgxpool.ParseConfig(rawURL)
		if err != nil {
			return nil, true, fmt.Errorf("parse DATABASE_URL: %w", err)
		}
	} else {
		cfg, err = pgxpool.ParseConfig("")
		if err != nil {
			return nil, true, fmt.Errorf("init pgxpool config: %w", err)
		}
		cfg.ConnConfig.Host = strings.TrimSpace(getenv("PGHOST"))
		port := 5432
		if rawPort := strings.TrimSpace(getenv("PGPORT")); rawPort != "" {
			p, pErr := strconv.Atoi(rawPort)
			if pErr != nil || p < 1 || p > 65535 {
				return nil, true, fmt.Errorf("invalid PGPORT %q", rawPort)
			}
			port = p
		}
		cfg.ConnConfig.Port = uint16(port)
		cfg.ConnConfig.Database = strings.TrimSpace(getenv("PGDATABASE"))
		cfg.ConnConfig.User = strings.TrimSpace(getenv("PGUSER"))
		cfg.ConnConfig.Password = getenv("PGPASSWORD")
	}
	if cfg.ConnConfig.RuntimeParams == nil {
		cfg.ConnConfig.RuntimeParams = map[string]string{}
	}
	cfg.ConnConfig.RuntimeParams["search_path"] = schema + ",pg_catalog"
	if cfg.MaxConns == 0 || cfg.MaxConns > 4 {
		cfg.MaxConns = 4
	}

	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, true, fmt.Errorf("connect operator postgres: %w", err)
	}
	store, err := NewPostgresTaskStore(ctx, pool, schema)
	if err != nil {
		pool.Close()
		return nil, true, err
	}
	return store, true, nil
}

// PostgresTaskStore persists tasks inside the operator's isolated PostgreSQL schema.
type PostgresTaskStore struct {
	db     PGDB
	schema string
	table  string
}

func NewPostgresTaskStore(ctx context.Context, db PGDB, schema string) (*PostgresTaskStore, error) {
	if db == nil {
		return nil, errors.New("nil postgres db")
	}
	if !validOperatorSchema.MatchString(schema) {
		return nil, fmt.Errorf("invalid operator schema %q", schema)
	}
	quotedSchema := pgx.Identifier{schema}.Sanitize()
	table := quotedSchema + "." + pgx.Identifier{"tasks"}.Sanitize()
	s := &PostgresTaskStore{
		db:     db,
		schema: schema,
		table:  table,
	}
	if err := s.Migrate(ctx); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *PostgresTaskStore) Schema() string { return s.schema }

func (s *PostgresTaskStore) Migrate(ctx context.Context) error {
	ddl := fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s (
  seq BIGSERIAL PRIMARY KEY,
  task_id TEXT NOT NULL UNIQUE,
  app_id TEXT NOT NULL,
  source TEXT NOT NULL,
  user_id TEXT NOT NULL,
  organization_id TEXT NOT NULL,
  project_id TEXT NOT NULL DEFAULT '',
  idempotency_key TEXT NOT NULL DEFAULT '',
  params_digest TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL,
  record_json JSONB NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
)`, s.table)
	if _, err := s.db.Exec(ctx, ddl); err != nil {
		return fmt.Errorf("migrate %s: %w", s.table, err)
	}
	idxOrg := fmt.Sprintf(`CREATE INDEX IF NOT EXISTS idx_tasks_org_seq ON %s (organization_id, seq DESC)`, s.table)
	if _, err := s.db.Exec(ctx, idxOrg); err != nil {
		return fmt.Errorf("create org index on %s: %w", s.table, err)
	}
	idxIdem := fmt.Sprintf(`CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_org_proj_idem ON %s (organization_id, project_id, idempotency_key) WHERE idempotency_key <> ''`, s.table)
	if _, err := s.db.Exec(ctx, idxIdem); err != nil {
		return fmt.Errorf("create idempotency index on %s: %w", s.table, err)
	}
	return nil
}

func (s *PostgresTaskStore) Close() {
	if s != nil && s.db != nil {
		s.db.Close()
	}
}

func (s *PostgresTaskStore) findByIdempotency(ctx context.Context, orgID, projectID, idemKey string) (TaskRecord, string, bool, error) {
	q := fmt.Sprintf(`SELECT params_digest, record_json FROM %s WHERE organization_id = $1 AND project_id = $2 AND idempotency_key = $3 LIMIT 1`, s.table)
	var storedDigest string
	var raw []byte
	err := s.db.QueryRow(ctx, q, orgID, projectID, idemKey).Scan(&storedDigest, &raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return TaskRecord{}, "", false, nil
	}
	if err != nil {
		return TaskRecord{}, "", false, err
	}
	var rec TaskRecord
	if uErr := json.Unmarshal(raw, &rec); uErr != nil {
		return TaskRecord{}, "", false, uErr
	}
	return rec, storedDigest, true, nil
}

func (s *PostgresTaskStore) CreateOrReplay(ctx context.Context, build func(seq int64) TaskRecord, orgID, projectID, idemKey, paramsDigest string) (TaskRecord, bool, error) {
	if idemKey != "" {
		existing, storedDigest, ok, err := s.findByIdempotency(ctx, orgID, projectID, idemKey)
		if err != nil {
			return TaskRecord{}, false, err
		}
		if ok {
			if storedDigest != paramsDigest {
				return TaskRecord{}, false, ErrIdempotencyConflict
			}
			return existing, true, nil
		}
	}

	var nextSeq int64
	seqSQL := fmt.Sprintf(`SELECT COALESCE(MAX(seq), 0) + 1 FROM %s`, s.table)
	if err := s.db.QueryRow(ctx, seqSQL).Scan(&nextSeq); err != nil {
		nextSeq = 1
	}
	rec := build(nextSeq)
	raw, err := json.Marshal(rec)
	if err != nil {
		return TaskRecord{}, false, err
	}

	ins := fmt.Sprintf(`INSERT INTO %s (
  task_id, app_id, source, user_id, organization_id, project_id,
  idempotency_key, params_digest, status, record_json, created_at, updated_at
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11, $12)`, s.table)
	_, err = s.db.Exec(ctx, ins,
		rec.TaskID, rec.AppID, rec.Source, rec.UserID, rec.OrganizationID, rec.ProjectID,
		rec.IdempotencyKey, rec.ParamsDigest, rec.Status, string(raw), rec.CreatedAt, rec.UpdatedAt,
	)
	if err != nil {
		if idemKey != "" {
			if existing, storedDigest, ok, qErr := s.findByIdempotency(ctx, orgID, projectID, idemKey); qErr == nil && ok {
				if storedDigest != paramsDigest {
					return TaskRecord{}, false, ErrIdempotencyConflict
				}
				return existing, true, nil
			}
		}
		return TaskRecord{}, false, err
	}
	return rec, false, nil
}

func (s *PostgresTaskStore) Update(ctx context.Context, rec TaskRecord) error {
	raw, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	upd := fmt.Sprintf(`UPDATE %s SET status = $1, record_json = $2::jsonb, updated_at = $3 WHERE organization_id = $4 AND task_id = $5`, s.table)
	tag, err := s.db.Exec(ctx, upd, rec.Status, string(raw), rec.UpdatedAt, rec.OrganizationID, rec.TaskID)
	if err == nil && tag.RowsAffected() != 1 {
		return errors.New("task update did not match one record")
	}
	return err
}

func (s *PostgresTaskStore) List(ctx context.Context, orgID, projectID string) ([]TaskRecord, error) {
	var rows pgx.Rows
	var err error
	if projectID != "" {
		q := fmt.Sprintf(`SELECT record_json FROM %s WHERE organization_id = $1 AND project_id = $2 ORDER BY seq DESC LIMIT 200`, s.table)
		rows, err = s.db.Query(ctx, q, orgID, projectID)
	} else {
		q := fmt.Sprintf(`SELECT record_json FROM %s WHERE organization_id = $1 ORDER BY seq DESC LIMIT 200`, s.table)
		rows, err = s.db.Query(ctx, q, orgID)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]TaskRecord, 0)
	for rows.Next() {
		var raw []byte
		if sErr := rows.Scan(&raw); sErr != nil {
			return nil, sErr
		}
		var rec TaskRecord
		if uErr := json.Unmarshal(raw, &rec); uErr != nil {
			return nil, uErr
		}
		out = append(out, rec)
	}
	return out, rows.Err()
}

func (s *PostgresTaskStore) Get(ctx context.Context, orgID, taskID string) (TaskRecord, bool, error) {
	q := fmt.Sprintf(`SELECT record_json FROM %s WHERE organization_id = $1 AND task_id = $2 LIMIT 1`, s.table)
	var raw []byte
	err := s.db.QueryRow(ctx, q, orgID, taskID).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return TaskRecord{}, false, nil
	}
	if err != nil {
		return TaskRecord{}, false, err
	}
	var rec TaskRecord
	if err := json.Unmarshal(raw, &rec); err != nil {
		return TaskRecord{}, false, err
	}
	return rec, true, nil
}
