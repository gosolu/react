package provider

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"
)

func TestAPIErrorUTF8Truncation(t *testing.T) {
	// 200 CJK characters * 3 bytes = 600 bytes (> 500 bytes limit)
	longBody := strings.Repeat("错误", 100) // "错误" is 6 bytes (2 chars)
	err := &APIError{
		Provider:   "test",
		StatusCode: 500,
		Body:       longBody,
	}

	msg := err.Error()
	if !utf8.ValidString(msg) {
		t.Fatalf("APIError message contains invalid UTF-8: %q", msg)
	}
	if !strings.HasSuffix(msg, "...") {
		t.Fatalf("expected suffix '...', got %q", msg)
	}
}

func TestNewClientCustomRetryAndHTTPDateRetryAfter(t *testing.T) {
	var attempts atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		if n == 1 {
			w.Header().Set("Retry-After", time.Now().Add(time.Second).UTC().Format(http.TimeFormat))
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"rate limited"}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer ts.Close()

	client := NewClient(ClientConfig{
		HTTPClient: ts.Client(),
		MaxRetries: 1,
		BaseDelay:  time.Millisecond,
		MaxDelay:   5 * time.Millisecond,
	})
	rc, err := client.Post(context.Background(), ts.URL, nil, strings.NewReader(`{}`))
	if err != nil {
		t.Fatalf("expected retry to succeed, got: %v", err)
	}
	defer func() { _ = rc.Close() }()
	body, _ := io.ReadAll(rc)
	if string(body) != `{"ok":true}` {
		t.Fatalf("body = %q", string(body))
	}
	if attempts.Load() != 2 {
		t.Fatalf("attempts = %d, want 2", attempts.Load())
	}

	// Negative MaxRetries disables retries
	attempts.Store(0)
	noRetry := NewClient(ClientConfig{
		HTTPClient: ts.Client(),
		MaxRetries: -1,
	})
	if _, err := noRetry.Post(context.Background(), ts.URL, nil, strings.NewReader(`{}`)); err == nil {
		t.Fatal("expected error with retries disabled")
	}
	if attempts.Load() != 1 {
		t.Fatalf("attempts with retries disabled = %d, want 1", attempts.Load())
	}
}

func TestResolveOpenAIEndpointQueryString(t *testing.T) {
	got := ResolveOpenAIEndpoint("https://my.openai.azure.com/openai/deployments/gpt4?api-version=2024-02-01", APITypeChatCompletions)
	want := "https://my.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-02-01"
	if got != want {
		t.Fatalf("got %q, want %q", got, want)
	}

	gotResp := ResolveOpenAIEndpoint("https://my.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2025-01-01", APITypeResponses)
	wantResp := "https://my.openai.azure.com/openai/deployments/gpt4/responses?api-version=2025-01-01"
	if gotResp != wantResp {
		t.Fatalf("got %q, want %q", gotResp, wantResp)
	}
}
