package operatorcontrol

import (
	"math"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

func writeBudgetResult(w http.ResponseWriter, status int, id any, body map[string]any, failed bool) {
	rpc := map[string]any{"jsonrpc": "2.0", "id": id}
	if failed {
		rpc["error"] = map[string]any{"code": -32602, "message": body["code"], "data": body}
	} else {
		rpc["result"] = body
	}
	writeJSON(w, status, rpc)
}

func budgetSpec(target ToolSpec) ToolSpec {
	prefix, _, _ := strings.Cut(target.Name, ".")
	return ToolSpec{Name: prefix + ".budget", Description: "Estimate native costs without starting a task.", RequiredFields: []string{"tool", "arguments"},
		InputSchema: map[string]any{"type": "object", "additionalProperties": false, "required": []string{"tool", "arguments"},
			"properties": map[string]any{"tool": map[string]any{"type": "string", "enum": []string{target.Name}}, "arguments": map[string]any{"type": "object"}}}}
}

func removedBudgetField[T any](args map[string]T) string {
	for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points", "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"} {
		if _, ok := args[key]; ok {
			return key
		}
	}
	return ""
}

func rejectControls(w http.ResponseWriter, id any, args map[string]any) bool {
	if key := removedBudgetField(args); key != "" {
		writeBudgetResult(w, 400, id, map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query the operator budget tool."}, true)
		return true
	}
	return false
}

func validValue(value any, schema map[string]any) bool {
	switch schema["type"] {
	case "string":
		v, ok := value.(string)
		if enum, has := schema["enum"].([]string); has {
			for _, opt := range enum {
				if opt == v {
					return true
				}
			}
			return false
		}
		return ok
	case "integer", "number":
		n, ok := value.(float64)
		if !ok || (schema["type"] == "integer" && math.Trunc(n) != n) {
			return false
		}
		if enum, has := schema["enum"].([]int); has {
			for _, opt := range enum {
				if float64(opt) == n {
					return true
				}
			}
			return false
		}
		return true
	case "boolean":
		_, ok := value.(bool)
		return ok
	case "object":
		_, ok := value.(map[string]any)
		return ok
	case "array":
		values, ok := value.([]any)
		for _, v := range values {
			if !validValue(v, schema["items"].(map[string]any)) {
				return false
			}
		}
		return ok
	}
	return false
}

// Match speech_mcp.domain.normalize_text after validating speech.create text.
func speechTextSize(text string) (characters, segments int) {
	text = strings.ReplaceAll(text, "\r", "\n")
	for _, line := range strings.Split(text, "\n") {
		words := strings.Fields(line)
		if len(words) == 0 {
			continue
		}
		if segments > 0 {
			characters++ // newline between nonempty lines
		}
		segments++
		characters += utf8.RuneCountInString(strings.Join(words, " "))
	}
	return
}

func (s *Server) quote(w http.ResponseWriter, r *http.Request, id any, env map[string]any) {
	spec := s.Spec.Tool
	if env["tool"] != spec.Name {
		writeBudgetResult(w, 404, id, map[string]any{"code": "tool_not_found"}, true)
		return
	}
	invalid := func(key string) {
		writeBudgetResult(w, 400, id, map[string]any{"code": "invalid_argument", "field": key}, true)
	}
	args, ok := env["arguments"].(map[string]any)
	if !ok || len(env) != 2 {
		invalid("arguments")
		return
	}
	if rejectControls(w, id, args) {
		return
	}
	props := spec.InputSchema["properties"].(map[string]any)
	for _, key := range spec.RequiredFields {
		value := args[key]
		if value == nil {
			invalid("arguments." + key)
			return
		}
		if str, ok := value.(string); ok && strings.TrimSpace(str) == "" {
			invalid("arguments." + key)
			return
		}
	}
	for key, value := range args {
		schema, _ := props[key].(map[string]any)
		if !validValue(value, schema) {
			invalid("arguments." + key)
			return
		}
	}
	project, _ := args["project_id"].(string)
	if hdr := strings.TrimSpace(r.Header.Get("X-Project-Id")); hdr != "" && hdr != project {
		writeBudgetResult(w, 403, id, map[string]any{"code": "PERMISSION_DENIED"}, true)
		return
	}
	// Use only caller-provided specifications. No ledger, media or worker access.
	basis := map[string]any{"count": 1}
	source, _, _ := strings.Cut(spec.Name, ".")
	var unit any

	if !validSpeechInputs(args, spec.Name) {
		invalid("arguments")
		return
	}
	text := args["text"].(string)
	if utf8.RuneCountInString(text) > 500 || strings.IndexFunc(text, func(r rune) bool {
		return r < 32 && r != '\n' && r != '\t' && r != '\r'
	}) >= 0 {
		invalid("arguments.text")
		return
	}
	modes := 0
	for _, key := range []string{"emotion_text", "emotion_vector", "emotion_reference"} {
		if _, ok := args[key]; ok {
			modes++
		}
	}
	if modes > 1 {
		invalid("arguments")
		return
	}
	if emotion, ok := args["emotion_text"].(string); ok && (strings.TrimSpace(emotion) == "" || utf8.RuneCountInString(emotion) > 200) {
		invalid("arguments.emotion_text")
		return
	}
	if vector, ok := args["emotion_vector"].([]any); ok {
		sum := 0.0
		for _, item := range vector {
			n := item.(float64) // validated by validSpeechInputs
			sum += n
			if n < 0 || n > 0.8 || sum > 0.800000001 {
				invalid("arguments.emotion_vector")
				return
			}
		}
	}
	characters, segments := speechTextSize(text)
	if segments == 0 {
		invalid("arguments.text")
		return
	}
	basis["characters"] = characters
	basis["segments"] = segments
	for _, key := range []string{"voice_profile", "world_voice"} {
		if _, ok := args[key]; ok {
			basis["voice_source"] = key
		}
	}
	basis["engine"] = source
	basis["candidates"] = 1
	if lang, ok := args["language"]; ok {
		basis["language"] = lang
	}
	if seconds, ok := args["shot_window_seconds"].(float64); ok {
		if seconds <= 0 || seconds > 180 {
			invalid("arguments.shot_window_seconds")
			return
		}
		basis["shot_window_seconds"] = seconds
	}

	writeBudgetResult(w, 200, id, map[string]any{"tool": spec.Name, "estimated_at": time.Now().UTC().Format(time.RFC3339Nano), "basis": basis,
		"status": "unknown", "items": []map[string]any{{"source": source, "unit": unit, "amount": nil}}, "reason": "speech_tariff_unavailable", "points": nil}, false)
}
