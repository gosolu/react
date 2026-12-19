// Package provider provides common configuration, transport, SSE, and protocol
// utilities for model provider implementations.
package provider

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	neturl "net/url"
	"strconv"
	"strings"
	"time"

	"github.com/gosolu/react"
	"github.com/gosolu/react/pkg/utf8util"
)

// APIType specifies the model API protocol family.
type APIType string

const (
	// APITypeChatCompletions routes requests to the standard /chat/completions endpoint.
	APITypeChatCompletions APIType = "chat_completions"

	// APITypeResponses routes requests to the OpenAI-compatible Responses API (/responses).
	APITypeResponses APIType = "responses"

	// APITypeInteractions routes requests to the Google Gemini Interactions API (/interactions).
	APITypeInteractions APIType = "interactions"
)

// APIError is returned when a provider responds with a non-success HTTP status.
type APIError struct {
	Provider   string
	StatusCode int
	Body       string
}

func (e *APIError) Error() string {
	body := e.Body
	if len(body) > 500 {
		body = utf8util.TruncateString(body, 500) + "..."
	}
	if e.Provider != "" {
		return fmt.Sprintf("%s: HTTP %d: %s", e.Provider, e.StatusCode, body)
	}
	return fmt.Sprintf("HTTP %d: %s", e.StatusCode, body)
}

// Retryable reports whether the request may succeed if retried.
func (e *APIError) Retryable() bool {
	return e.StatusCode == 429 || e.StatusCode >= 500
}

// Unwrap returns a classified react sentinel error (ErrContextOverflow,
// ErrRateLimited, or ErrProviderOverloaded) when the HTTP status and body
// match a known provider error class.
func (e *APIError) Unwrap() error {
	if e == nil {
		return nil
	}
	return ClassifyError(e.StatusCode, e.Body)
}

type classifiedError struct {
	err      error
	sentinel error
}

func (e *classifiedError) Error() string   { return e.err.Error() }
func (e *classifiedError) Unwrap() []error { return []error{e.err, e.sentinel} }

// WrapClassifiedError attaches a classified react sentinel error to err when
// statusCode or body matches a known provider failure class, while preserving
// err's exact Error() string.
func WrapClassifiedError(err error, statusCode int, body string) error {
	if err == nil {
		return nil
	}
	if sentinel := ClassifyError(statusCode, body); sentinel != nil {
		return &classifiedError{err: err, sentinel: sentinel}
	}
	return err
}

// ClassifyError maps a provider HTTP status code and error body to a typed
// react sentinel error (ErrContextOverflow, ErrRateLimited, or
// ErrProviderOverloaded), or nil if no known class matches.
func ClassifyError(statusCode int, body string) error {
	lower := strings.ToLower(body)
	if statusCode == 429 {
		return react.ErrRateLimited
	}
	if statusCode == 529 || statusCode == 503 {
		return react.ErrProviderOverloaded
	}
	if statusCode == 0 || statusCode == 400 || statusCode == 413 || statusCode == 422 {
		if isContextOverflowBody(lower) {
			return react.ErrContextOverflow
		}
	}
	if statusCode == 0 || statusCode >= 500 {
		if isOverloadedBody(lower) {
			return react.ErrProviderOverloaded
		}
	}
	if statusCode == 0 && isRateLimitedBody(lower) {
		return react.ErrRateLimited
	}
	return nil
}

func isContextOverflowBody(lower string) bool {
	if lower == "" {
		return false
	}
	for _, pat := range []string{
		"context_length_exceeded",
		"context_window_exceeded",
		"maximum context length",
		"exceeds the context window",
		"exceeds context window",
		"prompt is too long",
		"input is too long",
		"input token count exceeds",
		"exceeds the maximum number of tokens",
		"exceeds maximum context",
		"too many tokens",
		"request_too_large",
		"request too large",
		"content_length_exceeded",
		"prompt exceeds",
		"token limit exceeded",
	} {
		if strings.Contains(lower, pat) {
			return true
		}
	}
	return false
}

func isRateLimitedBody(lower string) bool {
	if lower == "" {
		return false
	}
	for _, pat := range []string{
		"rate_limit_exceeded",
		"rate_limit_error",
		"rate limit exceeded",
		"too many requests",
		"resource_exhausted",
	} {
		if strings.Contains(lower, pat) {
			return true
		}
	}
	return false
}

func isOverloadedBody(lower string) bool {
	if lower == "" {
		return false
	}
	for _, pat := range []string{
		"overloaded_error",
		"server is overloaded",
		"service unavailable",
		"temporarily overloaded",
		"model is overloaded",
	} {
		if strings.Contains(lower, pat) {
			return true
		}
	}
	return false
}

// Client defines the remote request methods required by model providers.
type Client interface {
	// Post sends a JSON POST request and returns the response body stream.
	// The caller is responsible for closing the returned ReadCloser.
	Post(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error)

	// Stream sends a streaming JSON POST request ("Accept: text/event-stream")
	// and returns an iterator of SSE events, closing the response stream automatically when done.
	Stream(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[SSEEvent, error]
}

// Config is the unified configuration shared by all model providers.
type Config struct {
	APIKey  string
	BaseURL string
	APIType APIType
	Headers map[string]string
	Client  Client // defaults to DefaultClient when nil
}

// ClientConfig configures a remote Client created by NewClient.
type ClientConfig struct {
	// HTTPClient is the underlying HTTP client. If nil, a default client with
	// dial/TLS/idle timeouts (and no ResponseHeaderTimeout cap, so callers control
	// request deadlines via context / WithModelTimeout) is created.
	HTTPClient *http.Client
	// MaxRetries is the maximum number of retry attempts on transient errors
	// (429, 5xx, or transport failures). Zero uses the default (2); negative disables retries.
	MaxRetries int
	// BaseDelay is the initial exponential backoff delay (default 500ms).
	BaseDelay time.Duration
	// MaxDelay caps the backoff and Retry-After wait duration (default 10s).
	MaxDelay time.Duration
}

// NewClient constructs a remote Client with configurable HTTP transport and retry policy.
func NewClient(cfg ClientConfig) Client {
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = newDefaultHTTPClient()
	}
	maxRetries := cfg.MaxRetries
	if maxRetries == 0 {
		maxRetries = 2
	} else if maxRetries < 0 {
		maxRetries = 0
	}
	baseDelay := cfg.BaseDelay
	if baseDelay <= 0 {
		baseDelay = 500 * time.Millisecond
	}
	maxDelay := cfg.MaxDelay
	if maxDelay <= 0 {
		maxDelay = 10 * time.Second
	}
	return &defaultClient{
		httpClient: httpClient,
		maxRetries: maxRetries,
		baseDelay:  baseDelay,
		maxDelay:   maxDelay,
	}
}

func newDefaultHTTPClient() *http.Client {
	return &http.Client{
		// Disallow redirects by default so API keys in custom headers
		// (x-api-key, x-goog-api-key, cfg.Headers) and POST prompt bodies are
		// never leaked to cross-origin or HTTPS-downgraded targets.
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
		Transport: &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				Timeout:   30 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			TLSHandshakeTimeout:   10 * time.Second,
			IdleConnTimeout:       90 * time.Second,
			ExpectContinueTimeout: 1 * time.Second,
		},
	}
}

// DefaultClient is the default remote Client implementation with transport
// timeouts and exponential-backoff retries on transient HTTP failures (429/5xx).
var DefaultClient Client = NewClient(ClientConfig{})

type defaultClient struct {
	httpClient *http.Client
	maxRetries int
	baseDelay  time.Duration
	maxDelay   time.Duration
}

func (c *defaultClient) Post(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error) {
	var payload []byte
	if body != nil {
		var err error
		payload, err = io.ReadAll(body)
		if err != nil {
			return nil, fmt.Errorf("read request body: %w", err)
		}
	}

	var lastErr error
	for attempt := 0; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		for k, v := range headers {
			req.Header.Set(k, v)
		}

		resp, err := c.httpClient.Do(req)
		var wait time.Duration
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			lastErr = err
		} else if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return resp.Body, nil
		} else {
			respBody, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			_ = resp.Body.Close()
			apiErr := &APIError{StatusCode: resp.StatusCode, Body: string(respBody)}
			if !apiErr.Retryable() {
				return nil, apiErr
			}
			lastErr = apiErr
			wait = parseRetryAfter(resp.Header.Get("Retry-After"), time.Now())
		}

		if attempt >= c.maxRetries {
			return nil, lastErr
		}
		if wait == 0 {
			wait = backoffDelay(c.baseDelay, c.maxDelay, attempt)
		} else {
			wait = min(wait, c.maxDelay)
		}
		select {
		case <-ctx.Done():
			return nil, errors.Join(ctx.Err(), lastErr)
		case <-time.After(wait):
		}
	}
}

func backoffDelay(baseDelay, maxDelay time.Duration, attempt int) time.Duration {
	if maxDelay <= 0 {
		return 0
	}
	wait := baseDelay
	if wait <= 0 {
		wait = 500 * time.Millisecond
	}
	for range attempt {
		if wait >= maxDelay/2 {
			wait = maxDelay
			break
		}
		wait *= 2
	}
	if wait > maxDelay {
		wait = maxDelay
	}
	// Equal jitter within [wait/2, wait], preserving jitter even when capped at maxDelay.
	half := wait / 2
	span := int64(wait - half)
	if span <= 0 {
		return wait
	}
	return half + time.Duration(rand.Int64N(span+1))
}

func parseRetryAfter(val string, now time.Time) time.Duration {
	val = strings.TrimSpace(val)
	if val == "" {
		return 0
	}
	const maxSeconds = math.MaxInt64 / int64(time.Second)
	if s, err := strconv.ParseInt(val, 10, 64); err == nil && s > 0 {
		if s > maxSeconds {
			return time.Duration(math.MaxInt64)
		}
		return time.Duration(s) * time.Second
	}
	if t, err := http.ParseTime(val); err == nil {
		if d := t.Sub(now); d > 0 {
			return d
		}
	}
	return 0
}

func (c *defaultClient) Stream(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[SSEEvent, error] {
	return func(yield func(SSEEvent, error) bool) {
		streamHeaders := MergeHeaders(headers, map[string]string{
			"Accept": "text/event-stream",
		})

		rc, err := c.Post(ctx, url, streamHeaders, body)
		if err != nil {
			yield(SSEEvent{}, err)
			return
		}
		defer func() { _ = rc.Close() }()

		for ev, err := range ReadSSE(rc) {
			if !yield(ev, err) {
				return
			}
		}
	}
}

// MaxResponseBytes caps non-streaming JSON response bodies to prevent OOM DoS
// while allowing draining to EOF for HTTP/1.1 keep-alive connection reuse.
const MaxResponseBytes int64 = 64 << 20

// DecodeJSONBody reads up to MaxResponseBytes from r (draining to EOF for
// HTTP/1.1 connection reuse) and unmarshals the JSON payload into dst.
func DecodeJSONBody(r io.Reader, dst any) error {
	data, err := io.ReadAll(io.LimitReader(r, MaxResponseBytes+1))
	if err != nil {
		return err
	}
	if int64(len(data)) > MaxResponseBytes {
		return fmt.Errorf("response body exceeds %d bytes", MaxResponseBytes)
	}
	return json.Unmarshal(data, dst)
}

// MergeHeaders merges header maps in order using canonical HTTP header keys so
// overrides with different casing deterministically replace earlier entries.
func MergeHeaders(headerMaps ...map[string]string) map[string]string {
	total := 0
	for _, m := range headerMaps {
		total += len(m)
	}
	out := make(map[string]string, total)
	for _, m := range headerMaps {
		for k, v := range m {
			out[http.CanonicalHeaderKey(k)] = v
		}
	}
	return out
}

func (c Config) client() Client {
	if c.Client != nil {
		return c.Client
	}
	return DefaultClient
}

// BearerHeaders builds a header map with Content-Type, Bearer Authorization (if APIKey is set),
// any provider default headers, and c.Headers overrides.
func (c Config) BearerHeaders(defaults map[string]string) map[string]string {
	base := map[string]string{"Content-Type": "application/json"}
	if c.APIKey != "" {
		base["Authorization"] = "Bearer " + c.APIKey
	}
	return MergeHeaders(base, defaults, c.Headers)
}

// PostJSON marshals payload as JSON and invokes Client.Post.
func (c Config) PostJSON(ctx context.Context, providerName, url string, headers map[string]string, payload map[string]any) (io.ReadCloser, error) {
	data, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("%s: marshal request: %w", providerName, err)
	}
	rc, err := c.client().Post(ctx, url, headers, bytes.NewReader(data))
	if err != nil {
		var apiErr *APIError
		if errors.As(err, &apiErr) && apiErr.Provider == "" {
			apiErr.Provider = providerName
		}
		return nil, err
	}
	return rc, nil
}

// StreamJSON marshals payload as JSON and invokes Client.Stream.
func (c Config) StreamJSON(ctx context.Context, providerName, url string, headers map[string]string, payload map[string]any) iter.Seq2[SSEEvent, error] {
	return func(yield func(SSEEvent, error) bool) {
		data, err := json.Marshal(payload)
		if err != nil {
			yield(SSEEvent{}, fmt.Errorf("%s: marshal request: %w", providerName, err))
			return
		}
		for ev, err := range c.client().Stream(ctx, url, headers, bytes.NewReader(data)) {
			if err != nil {
				var apiErr *APIError
				if errors.As(err, &apiErr) && apiErr.Provider == "" {
					apiErr.Provider = providerName
				}
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

// ResolveOpenAIEndpoint returns the endpoint URL for OpenAI-compatible
// Chat Completions (/chat/completions) or Responses (/responses) APIs.
func ResolveOpenAIEndpoint(baseURL string, apiType APIType) string {
	if strings.Contains(baseURL, "?") {
		if u, err := neturl.Parse(baseURL); err == nil {
			u.Path = resolveOpenAIPath(u.Path, apiType)
			return u.String()
		}
	}
	return resolveOpenAIPath(baseURL, apiType)
}

func resolveOpenAIPath(p string, apiType APIType) string {
	p = strings.TrimRight(p, "/")
	if apiType == APITypeResponses {
		p = strings.TrimSuffix(p, "/chat/completions")
		if strings.HasSuffix(p, "/responses") {
			return p
		}
		return p + "/responses"
	}
	p = strings.TrimSuffix(p, "/responses")
	if strings.HasSuffix(p, "/chat/completions") {
		return p
	}
	return p + "/chat/completions"
}

// GenerateOpenAICompat executes a non-streaming request against an OpenAI-compatible
// Chat Completions or Responses endpoint.
func (c Config) GenerateOpenAICompat(
	ctx context.Context,
	providerName string,
	req *react.Request,
	headers map[string]string,
) (*react.Response, error) {
	endpoint := ResolveOpenAIEndpoint(c.BaseURL, c.APIType)
	var body map[string]any
	if c.APIType == APITypeResponses {
		body = BuildResponsesRequestBody(req, false)
	} else {
		body = BuildChatCompletionsRequestBody(req, false)
	}

	rc, err := c.PostJSON(ctx, providerName, endpoint, headers, body)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rc.Close() }()

	if c.APIType == APITypeResponses {
		return ParseResponsesResponse(rc)
	}
	return ParseChatCompletionsResponse(rc)
}

// StreamOpenAICompat executes a streaming SSE request against an OpenAI-compatible
// Chat Completions or Responses endpoint.
func (c Config) StreamOpenAICompat(
	ctx context.Context,
	providerName string,
	req *react.Request,
	headers map[string]string,
) iter.Seq2[react.StreamEvent, error] {
	endpoint := ResolveOpenAIEndpoint(c.BaseURL, c.APIType)
	var body map[string]any
	if c.APIType == APITypeResponses {
		body = BuildResponsesRequestBody(req, true)
	} else {
		body = BuildChatCompletionsRequestBody(req, true)
	}

	events := c.StreamJSON(ctx, providerName, endpoint, headers, body)
	if c.APIType == APITypeResponses {
		return StreamResponsesEvents(ctx, events)
	}
	return StreamChatCompletionsEvents(ctx, events)
}

// OpenAICompat is a reusable react.Provider implementation for any backend that
// speaks the OpenAI Chat Completions (/chat/completions, default) and/or
// Responses (/responses) API protocols.
type OpenAICompat struct {
	name    string
	cfg     Config
	headers func(ctx context.Context) map[string]string
}

var _ react.Provider = (*OpenAICompat)(nil)

// NewOpenAICompat creates a provider backed by the shared Chat Completions
// (default) and Responses API implementation.
//
// If cfg.BaseURL is empty, defaultBaseURL is used. If cfg.APIType is empty,
// APITypeChatCompletions is selected by default. extraDefaults (optional)
// returns per-request default headers merged beneath cfg.Headers.
func NewOpenAICompat(
	name string,
	defaultBaseURL string,
	cfg Config,
	extraDefaults func(ctx context.Context) map[string]string,
) *OpenAICompat {
	if cfg.BaseURL == "" {
		cfg.BaseURL = defaultBaseURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	if cfg.APIType == "" {
		cfg.APIType = APITypeChatCompletions
	}
	cfg.Headers = maps.Clone(cfg.Headers)
	return &OpenAICompat{
		name:    name,
		cfg:     cfg,
		headers: extraDefaults,
	}
}

// Name implements react.Provider.
func (p *OpenAICompat) Name() string { return p.name }

// Generate implements react.Provider (non-streaming).
func (p *OpenAICompat) Generate(ctx context.Context, req *react.Request) (*react.Response, error) {
	return p.cfg.GenerateOpenAICompat(ctx, p.name, req, p.resolveHeaders(ctx))
}

// Stream implements react.Provider (server-sent events).
func (p *OpenAICompat) Stream(ctx context.Context, req *react.Request) iter.Seq2[react.StreamEvent, error] {
	return p.cfg.StreamOpenAICompat(ctx, p.name, req, p.resolveHeaders(ctx))
}

func (p *OpenAICompat) resolveHeaders(ctx context.Context) map[string]string {
	var defaults map[string]string
	if p.headers != nil {
		defaults = p.headers(ctx)
	}
	return p.cfg.BearerHeaders(defaults)
}

// HasImageParts reports whether parts contains at least one PartImage.
func HasImageParts(parts []react.Part) bool {
	for _, p := range parts {
		if p.Type == react.PartImage {
			return true
		}
	}
	return false
}

// ResolveImageURL returns p.ImageURL if non-empty, or encodes p.Data as a base64 data URI.
func ResolveImageURL(p react.Part) string {
	if p.ImageURL != "" {
		return p.ImageURL
	}
	if len(p.Data) == 0 {
		return ""
	}
	mime := p.MIMEType
	if mime == "" {
		mime = "image/jpeg"
	}
	return fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(p.Data))
}
