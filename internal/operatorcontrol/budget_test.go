package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOperatorBudgetWithdrawn(t *testing.T) {
	for _, spec := range []OperatorSpec{IndexTTS2Spec(), CosyVoice3Spec()} {
		t.Run(spec.AppID, func(t *testing.T) {
			s := NewServer(spec)
			s.IsStopped = func(context.Context) bool { t.Fatal("unexpected execution gate"); return true }
			name := strings.Split(spec.Tool.Name, ".")[0] + ".budget"
			call := func(method, tool, project string, args map[string]any, want int, fragment string) {
				body, _ := json.Marshal(map[string]any{"id": 1, "jsonrpc": "2.0", "method": method, "params": map[string]any{"name": tool, "arguments": args}})
				r := httptest.NewRequest("POST", "/mcp", bytes.NewReader(body))
				r.Header.Set("X-User-Id", "u")
				r.Header.Set("X-Organization-Id", "org")
				r.Header.Set("X-Project-Id", project)
				w := httptest.NewRecorder()
				s.ServeHTTP(w, r)
				if w.Code != want || !strings.Contains(w.Body.String(), fragment) || strings.Contains(w.Body.String(), "private") {
					t.Fatalf("%d %s", w.Code, w.Body.String())
				}
				if method == "tools/list" && strings.Contains(w.Body.String(), ".budget") {
					t.Fatal("operator budget still listed")
				}
			}
			call("tools/list", "", "p", nil, 200, spec.Tool.Name)
			call("tools/call", name, "p", map[string]any{"tool": spec.Tool.Name, "arguments": map[string]any{}}, 404, "unknown tool")
			if len(s.tasks) != 0 {
				t.Fatal("submitted")
			}
		})
	}
}

func TestRemovedBudgetFieldsBeforeAdmission(t *testing.T) {
	for _, spec := range []OperatorSpec{IndexTTS2Spec(), CosyVoice3Spec()} {
		s := NewServer(spec)
		s.IsStopped = func(context.Context) bool { t.Fatal("entered execution gate"); return false }
		for _, field := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points", "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"} {
			args := map[string]any{field: nil}
			for _, tc := range []struct {
				path, field string
				body        any
			}{
				{"/api/v1/tasks", field, args},
				{"/api/v1/tasks", "params." + field, map[string]any{"params": args}},
				{"/mcp", field, map[string]any{"id": 1, "jsonrpc": "2.0", "method": "tools/call", "params": map[string]any{"name": spec.Tool.Name, "arguments": args}}},
			} {
				raw, _ := json.Marshal(tc.body)
				r := httptest.NewRequest("POST", tc.path, bytes.NewReader(raw))
				r.Header.Set("X-User-Id", "user")
				r.Header.Set("X-Organization-Id", "org")
				w := httptest.NewRecorder()
				s.ServeHTTP(w, r)
				if w.Code != 400 || !strings.Contains(w.Body.String(), "unsupported_parameter") || !strings.Contains(w.Body.String(), `"field":"`+tc.field+`"`) || len(s.tasks) != 0 {
					t.Fatal(spec.AppID, tc.field, w.Code, w.Body.String())
				}
			}
		}
	}
}
