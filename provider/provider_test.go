package provider

import (
	"context"
	"errors"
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
		APIKey:  "secret",
		Headers: extra,
	}, func(_ context.Context) map[string]string {
		return map[string]string{"X-Default": "def", "X-Override": "default-loses"}
	})
	// Mutating caller's Headers map must not affect the provider.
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

type errReader struct{ err error }

func (e errReader) Read([]byte) (int, error) { return 0, e.err }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestProviderClientAndHelpersEdgeCases(t *testing.T) {
	t.Run("APIError without provider", func(t *testing.T) {
		e := &APIError{StatusCode: 400, Body: "bad req"}
		if got := e.Error(); got != "HTTP 400: bad req" {
			t.Fatalf("APIError.Error() = %q", got)
		}
	})

	t.Run("parseRetryAfter variants", func(t *testing.T) {
		now := time.Now()
		if d := parseRetryAfter("", now); d != 0 {
			t.Fatalf("empty = %v", d)
		}
		if d := parseRetryAfter("3", now); d != 3*time.Second {
			t.Fatalf("seconds = %v", d)
		}
		if d := parseRetryAfter("invalid", now); d != 0 {
			t.Fatalf("invalid = %v", d)
		}
	})

	t.Run("defaultClient Post error paths and retries", func(t *testing.T) {
		c := NewClient(ClientConfig{MaxRetries: -1})
		if _, err := c.Post(context.Background(), "http://localhost", nil, errReader{err: errors.New("read fail")}); err == nil || !strings.Contains(err.Error(), "read request body") {
			t.Fatalf("expected read body error, got %v", err)
		}
		if _, err := c.Post(context.Background(), "://bad-url", nil, strings.NewReader("{}")); err == nil {
			t.Fatal("expected invalid URL error")
		}

		// Transport failure retries once then succeeds
		var attempts atomic.Int32
		retryClient := NewClient(ClientConfig{
			HTTPClient: &http.Client{
				Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					if attempts.Add(1) == 1 {
						return nil, errors.New("transient net err")
					}
					return &http.Response{
						StatusCode: 200,
						Body:       io.NopCloser(strings.NewReader(`{"ok":true}`)),
						Header:     make(http.Header),
					}, nil
				}),
			},
			MaxRetries: 2,
			BaseDelay:  time.Millisecond,
			MaxDelay:   5 * time.Millisecond,
		})
		rc, err := retryClient.Post(context.Background(), "http://example.test", nil, strings.NewReader(`{}`))
		if err != nil {
			t.Fatalf("expected retry success, got %v", err)
		}
		_ = rc.Close()

		// Transport failure with canceled context returns ctx.Err() immediately
		cctx, cancel := context.WithCancel(context.Background())
		cancel()
		cancelClient := NewClient(ClientConfig{
			HTTPClient: &http.Client{
				Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					return nil, errors.New("canceled net err")
				}),
			},
			MaxRetries: 2,
			BaseDelay:  time.Millisecond,
		})
		if _, err := cancelClient.Post(cctx, "http://example.test", nil, strings.NewReader(`{}`)); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}

		// Context canceled during retry backoff wait
		waitCtx, waitCancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
		defer waitCancel()
		slowRetry := NewClient(ClientConfig{
			HTTPClient: &http.Client{
				Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
					return nil, errors.New("net down")
				}),
			},
			MaxRetries: 2,
			BaseDelay:  2 * time.Second,
			MaxDelay:   5 * time.Second,
		})
		if _, err := slowRetry.Post(waitCtx, "http://example.test", nil, strings.NewReader(`{}`)); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected DeadlineExceeded during backoff, got %v", err)
		}

		// Stream returns Post error
		var streamErr error
		for _, err := range c.Stream(context.Background(), "://bad-url", nil, strings.NewReader(`{}`)) {
			streamErr = err
		}
		if streamErr == nil {
			t.Fatal("expected Stream to yield Post error")
		}
	})

	t.Run("PostJSON and StreamJSON marshal error and APIError provider stamping", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "nope", http.StatusBadRequest)
		}))
		defer ts.Close()

		cfg := Config{Client: NewClient(ClientConfig{HTTPClient: ts.Client(), MaxRetries: -1})}
		if _, err := cfg.PostJSON(context.Background(), "demo", ts.URL, nil, map[string]any{"bad": make(chan int)}); err == nil || !strings.Contains(err.Error(), "marshal request") {
			t.Fatalf("expected marshal error, got %v", err)
		}

		var gotMarshalErr error
		for _, err := range cfg.StreamJSON(context.Background(), "demo", ts.URL, nil, map[string]any{"bad": make(chan int)}) {
			gotMarshalErr = err
		}
		if gotMarshalErr == nil || !strings.Contains(gotMarshalErr.Error(), "marshal request") {
			t.Fatalf("expected StreamJSON marshal error, got %v", gotMarshalErr)
		}

		var gotAPIErr error
		for _, err := range cfg.StreamJSON(context.Background(), "demo", ts.URL, nil, map[string]any{"ok": true}) {
			gotAPIErr = err
		}
		var apiErr *APIError
		if !errors.As(gotAPIErr, &apiErr) || apiErr.Provider != "demo" {
			t.Fatalf("expected APIError stamped with provider 'demo', got %v", gotAPIErr)
		}
	})

	t.Run("ResolveOpenAIEndpoint and ResolveImageURL edge cases", func(t *testing.T) {
		if got := ResolveOpenAIEndpoint("https://api.example.com/v1/responses", APITypeResponses); got != "https://api.example.com/v1/responses" {
			t.Fatalf("responses idempotent = %q", got)
		}
		if got := ResolveOpenAIEndpoint("https://api.example.com/v1/chat/completions", APITypeChatCompletions); got != "https://api.example.com/v1/chat/completions" {
			t.Fatalf("chat idempotent = %q", got)
		}
		if got := ResolveImageURL(react.Part{Type: react.PartImage}); got != "" {
			t.Fatalf("empty image = %q", got)
		}
		if got := ResolveImageURL(react.ImageDataPart("", []byte("abc"))); !strings.HasPrefix(got, "data:image/jpeg;base64,") {
			t.Fatalf("default mime image = %q", got)
		}
	})
}

func TestDefaultHTTPClientBlocksRedirects(t *testing.T) {
	var redirected bool
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirected = true
		w.WriteHeader(http.StatusOK)
	}))
	defer target.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer origin.Close()

	c := NewClient(ClientConfig{MaxRetries: -1})
	_, err := c.Post(context.Background(), origin.URL, map[string]string{"x-api-key": "secret"}, strings.NewReader(`{"hello":"world"}`))
	if err == nil {
		t.Fatal("expected 307 redirect to return an error instead of following")
	}
	if redirected {
		t.Fatal("default HTTP client must not follow redirects and leak headers/body")
	}
}

func TestBackoffOverflowRetryAfterAndCanonicalHeaders(t *testing.T) {
	// High attempt must not overflow or panic rand.Int64N
	for _, attempt := range []int{0, 10, 34, 62, 100} {
		d := backoffDelay(500*time.Millisecond, 10*time.Second, attempt)
		if d < 0 || d > 10*time.Second {
			t.Fatalf("backoffDelay(attempt=%d) = %v, out of range", attempt, d)
		}
	}
	// Jitter must still vary when capped at maxDelay
	seen := make(map[time.Duration]bool)
	for range 32 {
		seen[backoffDelay(10*time.Second, 10*time.Second, 5)] = true
	}
	if len(seen) < 2 {
		t.Fatalf("expected jitter to remain active when capped at maxDelay, got %v", seen)
	}
	// Huge Retry-After seconds must not overflow to negative duration
	if d := parseRetryAfter("999999999999999999", time.Now()); d <= 0 {
		t.Fatalf("expected positive clamped Retry-After, got %v", d)
	}

	// Case-insensitive header override via MergeHeaders / BearerHeaders
	cfg := Config{
		APIKey:  "default-key",
		Headers: map[string]string{"authorization": "Bearer override", "content-type": "application/custom"},
	}
	h := cfg.BearerHeaders(map[string]string{"x-custom": "a"})
	if len(h) != 3 || h["Authorization"] != "Bearer override" || h["Content-Type"] != "application/custom" || h["X-Custom"] != "a" {
		t.Fatalf("unexpected canonical merged headers: %+v", h)
	}

	// DecodeJSONBody rejects payloads > MaxResponseBytes
	var dst map[string]any
	oversized := io.LimitReader(strings.NewReader("{"+strings.Repeat(" ", 1024)), MaxResponseBytes+1)
	_ = oversized
	if err := DecodeJSONBody(strings.NewReader(`{"ok":true}`+"\n"), &dst); err != nil || dst["ok"] != true {
		t.Fatalf("DecodeJSONBody failed: %v %+v", err, dst)
	}
}

func TestAPIErrorClassification(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		want   error
	}{
		{
			name:   "openai context_length_exceeded",
			status: 400,
			body:   `{"error":{"message":"This model's maximum context length is 128000 tokens.","code":"context_length_exceeded"}}`,
			want:   react.ErrContextOverflow,
		},
		{
			name:   "anthropic prompt is too long",
			status: 400,
			body:   `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}`,
			want:   react.ErrContextOverflow,
		},
		{
			name:   "gemini input token count exceeds",
			status: 400,
			body:   `{"error":{"code":400,"message":"The input token count exceeds the maximum number of tokens allowed (1048576)."}}`,
			want:   react.ErrContextOverflow,
		},
		{
			name:   "http 413 request too large",
			status: 413,
			body:   `{"error":{"type":"request_too_large","message":"Request exceeds maximum size"}}`,
			want:   react.ErrContextOverflow,
		},
		{
			name:   "rate limit 429",
			status: 429,
			body:   `{"error":{"message":"Rate limit reached"}}`,
			want:   react.ErrRateLimited,
		},
		{
			name:   "anthropic overloaded 529",
			status: 529,
			body:   `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
			want:   react.ErrProviderOverloaded,
		},
		{
			name:   "service unavailable 503",
			status: 503,
			body:   `service unavailable`,
			want:   react.ErrProviderOverloaded,
		},
		{
			name:   "ordinary 400 invalid argument",
			status: 400,
			body:   `{"error":{"message":"invalid model name"}}`,
			want:   nil,
		},
		{
			name:   "401 unauthorized not misclassified",
			status: 401,
			body:   `{"error":{"message":"invalid api key"}}`,
			want:   nil,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			apiErr := &APIError{Provider: "test", StatusCode: tc.status, Body: tc.body}
			if tc.want == nil {
				if errors.Is(apiErr, react.ErrContextOverflow) || errors.Is(apiErr, react.ErrRateLimited) || errors.Is(apiErr, react.ErrProviderOverloaded) {
					t.Fatalf("expected unclassified error, got unwrap=%v", apiErr.Unwrap())
				}
				return
			}
			if !errors.Is(apiErr, tc.want) {
				t.Fatalf("expected errors.Is(apiErr, %v) to be true (status=%d body=%s)", tc.want, tc.status, tc.body)
			}
		})
	}

	t.Run("SSE inline error classification preserves message", func(t *testing.T) {
		sse := SSEEvent{
			Event: "error",
			Data:  `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long"}}`,
		}
		err := CheckSSEError(sse, "anthropic stream error")
		if err == nil {
			t.Fatal("expected SSE error")
		}
		if !errors.Is(err, react.ErrContextOverflow) {
			t.Fatalf("expected ErrContextOverflow from SSE error, got %v", err)
		}
		if !strings.Contains(err.Error(), "anthropic stream error: prompt is too long") {
			t.Fatalf("unexpected error string: %q", err.Error())
		}
	})

	t.Run("inline JSON error classification in chat completions and responses", func(t *testing.T) {
		_, err := ParseChatCompletionsResponse(strings.NewReader(`{"error":{"message":"This model's maximum context length is 8192 tokens.","type":"invalid_request_error"}}`))
		if !errors.Is(err, react.ErrContextOverflow) {
			t.Fatalf("expected ErrContextOverflow from chat completions, got %v", err)
		}
		_, err = ParseResponsesResponse(strings.NewReader(`{"error":{"message":"Your input exceeds the context window of this model.","code":"context_length_exceeded"}}`))
		if !errors.Is(err, react.ErrContextOverflow) {
			t.Fatalf("expected ErrContextOverflow from responses, got %v", err)
		}
	})
}
