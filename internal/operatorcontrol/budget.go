package operatorcontrol

import "net/http"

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
		body := map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query speech.budget."}
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": id,
			"error": map[string]any{"code": -32602, "message": body["code"], "data": body}})
		return true
	}
	return false
}
