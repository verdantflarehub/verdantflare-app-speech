package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCosyVoice3ControlToolName(t *testing.T) {
	srv := newCosyVoice3Server()
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"cosyvoice3.synthesize"`) {
		t.Fatalf("expected cosyvoice3.synthesize, got %d %s", w.Code, w.Body.String())
	}
}
