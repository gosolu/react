package provider

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/gosolu/react"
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

func TestNewOpenAICompatDefaultsToChatCompletions(t *testing.T) {
	var paths []string
	var lastHeaders http.Header

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		lastHeaders = r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/responses" {
			_, _ = fmt.Fprintln(w, `{"id":"r1","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"resp"}]}]}`)
			return
		}
		_, _ = fmt.Fprintln(w, `{"choices":[{"message":{"content":"chat"},"finish_reason":"stop"}]}`)
	}))
	defer ts.Close()

	extra := map[string]string{"X-Custom": "from-extra", "X-Override": "extra-wins"}
	p := NewOpenAICompat("custom-compat", ts.URL+"/", Config{
		APIKey:      "secret",
		ExtraHeader: extra,
	}, func(_ context.Context) map[string]string {
		return map[string]string{"X-Default": "def", "X-Override": "default-loses"}
	})
	// Mutating caller's ExtraHeader map must not affect the provider.
	extra["X-Custom"] = "mutated"

	if p.Name() != "custom-compat" {
		t.Fatalf("Name() = %q, want custom-compat", p.Name())
	}
	resp, err := p.Generate(context.Background(), &react.Request{
		Model:    "m1",
		Messages: []react.Message{react.UserText("hi")},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "chat" {
		t.Fatalf("text = %q, want chat", resp.Message.Text())
	}
	if len(paths) != 1 || paths[0] != "/chat/completions" {
		t.Fatalf("expected default /chat/completions, got %v", paths)
	}
	if lastHeaders.Get("X-Default") != "def" || lastHeaders.Get("X-Override") != "extra-wins" || lastHeaders.Get("X-Custom") != "from-extra" {
		t.Fatalf("unexpected headers: %+v", lastHeaders)
	}

	pResp := NewOpenAICompat("custom-compat", ts.URL, Config{
		APIKey:  "secret",
		APIType: APITypeResponses,
	}, nil)
	resp2, err := pResp.Generate(context.Background(), &react.Request{
		Model:    "m1",
		Messages: []react.Message{react.UserText("hi")},
	})
	if err != nil {
		t.Fatalf("Responses Generate failed: %v", err)
	}
	if resp2.Message.Text() != "resp" || paths[1] != "/responses" {
		t.Fatalf("unexpected responses call: text=%q paths=%v", resp2.Message.Text(), paths)
	}
}
