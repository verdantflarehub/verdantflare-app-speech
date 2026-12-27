package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestOperatorBudget(t *testing.T) {
	for _, spec := range []OperatorSpec{IndexTTS2Spec(), CosyVoice3Spec()} {
		t.Run(spec.AppID, func(t *testing.T) {
			s := NewServer(spec)
			s.IsStopped = func(context.Context) bool { t.Fatal("unexpected execution gate"); return true }
			name := strings.Split(spec.Tool.Name, ".")[0] + ".budget"
			call := func(method, tool, project string, args map[string]any, want int, fragment string) map[string]any {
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
				var rpc struct{ Result map[string]any }
				if err := json.Unmarshal(w.Body.Bytes(), &rpc); err != nil {
					t.Fatal(err)
				}
				return rpc.Result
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
			data, err := os.ReadFile("../../services/speech-mcp-server/tests/operator_budget_cases.json")
			if err != nil {
				t.Fatal(err)
			}
			var cases []struct {
				Text                 string
				Characters, Segments float64
			}
			if err := json.Unmarshal(data, &cases); err != nil {
				t.Fatal(err)
			}
			engine := strings.TrimSuffix(name, ".budget")
			args["language"] = "zh-CN"
			args["voice_profile"] = "vfa1_01990000-0000-7000-8000-000000000001"
			for _, tc := range cases {
				args["text"] = tc.Text
				result := call("tools/call", name, "p", env, 200, "speech_tariff_unavailable")
				want := map[string]any{"count": 1.0, "engine": engine, "language": "zh-CN", "characters": tc.Characters, "segments": tc.Segments, "candidates": 1.0, "voice_source": "voice_profile"}
				items := []any{map[string]any{"source": engine, "unit": nil, "amount": nil}}
				if !reflect.DeepEqual(result["basis"], want) || !reflect.DeepEqual(result["items"], items) || result["status"] != "unknown" || result["points"] != nil {
					t.Fatalf("unexpected quote: %v", result)
				}
			}
			for _, text := range []string{"a\x1c\x1fb", strings.Repeat("甲", 501)} {
				args["text"] = text
				call("tools/call", name, "p", env, 400, "arguments.text")
			}
			args["text"] = strings.Repeat("🙂", 500)
			call("tools/call", name, "p", env, 200, "\"characters\":500")
			for key, v := range map[string]any{"shot_window_seconds": 181, "emotion_text": "   "} {
				args[key] = v
				call("tools/call", name, "p", env, 400, "arguments."+key)
				delete(args, key)
			}
			if engine == "indextts2" {
				args["emotion_vector"] = []float64{0.5, 0.4, 0, 0, 0, 0, 0, 0}
				call("tools/call", name, "p", env, 400, "arguments.emotion_vector")
				args["emotion_text"] = "calm"
				call("tools/call", name, "p", env, 400, "invalid_argument")
				delete(args, "emotion_text")
				delete(args, "emotion_vector")
			}
			args["text"] = "private"
			delete(args, "voice_profile")
			args["world_voice"] = map[string]any{"asset_id": "01990000-0000-7000-8000-000000000001", "version_id": "01990000-0000-7000-8000-000000000002"}
			call("tools/call", name, "p", env, 200, "\"voice_source\":\"world_voice\"")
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
