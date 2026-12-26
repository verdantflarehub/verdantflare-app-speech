package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOperatorBudget(t *testing.T) {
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
			}
			call("tools/list", "", "p", nil, 200, name)
			args := map[string]any{"project_id": "p"}
			for _, k := range spec.Tool.RequiredFields {
				switch k {
				case "project_id":
				case "input_file_ids":
					args[k] = []string{"private", "second"}
				case "audio_asset_id", "score_asset_id":
					args[k] = "vfa1_01990000-0000-7000-8000-000000000001"
				default:
					args[k] = "private"
				}
			}
			env := map[string]any{"tool": spec.Tool.Name, "arguments": args}
			call("tools/call", name, "p", env, 200, `"characters":7`)
			call("tools/call", name, "other", env, 403, "PERMISSION_DENIED")
			args["budget_limit"] = nil
			call("tools/call", name, "p", env, 400, "unsupported_parameter")
			call("tools/call", spec.Tool.Name, "p", args, 400, "unsupported_parameter")
			for _, bad := range []string{name, "external.generate"} {
				env["tool"] = bad
				call("tools/call", name, "p", env, 404, "tool_not_found")
			}
			if len(s.tasks) != 0 {
				t.Fatal("submitted")
			}
		})
	}
}
