// Package openai implements an OpenAI-compatible react.Provider.
// It supports standard OpenAI endpoints as well as compatible APIs
// like vLLM, Ollama, DeepSeek, LocalAI, etc.
package openai

import (
	"context"
	"iter"
	"maps"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is OpenAI's official API base URL.
const DefaultBaseURL = "https://api.openai.com/v1"

// Option configures optional OpenAI-specific behavior.
type Option func(*options)

type options struct {
	sessionCacheKey bool
}

// WithSessionCacheKey forwards RunContext.SessionID as OpenAI's
// prompt_cache_key field when not explicitly overridden in Request.Extra,
// improving server-side KV cache routing affinity for multi-turn sessions.
func WithSessionCacheKey() Option {
	return func(o *options) {
		o.sessionCacheKey = true
	}
}

// Provider implements react.Provider for OpenAI and compatible APIs.
type Provider struct {
	*provider.OpenAICompat
	opts options
}

// New creates a new OpenAI provider. When cfg.APIType is unset, it defaults to
// the Chat Completions API (/chat/completions).
func New(cfg provider.Config, opts ...Option) *Provider {
	var o options
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	return &Provider{
		OpenAICompat: provider.NewOpenAICompat("openai", DefaultBaseURL, cfg, nil),
		opts:         o,
	}
}

// NewResponses creates a new OpenAI provider configured to use the Responses API.
func NewResponses(cfg provider.Config, opts ...Option) *Provider {
	cfg.APIType = provider.APITypeResponses
	return New(cfg, opts...)
}

// Generate implements react.Provider (non-streaming).
func (p *Provider) Generate(ctx context.Context, req *react.Request) (*react.Response, error) {
	return p.OpenAICompat.Generate(ctx, p.withCacheKey(ctx, req))
}

// Stream implements react.Provider (server-sent events).
func (p *Provider) Stream(ctx context.Context, req *react.Request) iter.Seq2[react.StreamEvent, error] {
	return p.OpenAICompat.Stream(ctx, p.withCacheKey(ctx, req))
}

func (p *Provider) withCacheKey(ctx context.Context, req *react.Request) *react.Request {
	if !p.opts.sessionCacheKey || req == nil {
		return req
	}
	rc := react.RunContextFrom(ctx)
	if rc == nil || rc.SessionID == "" {
		return req
	}
	if _, exists := req.Extra["prompt_cache_key"]; exists {
		return req
	}
	cp := *req
	cp.Extra = make(map[string]any, len(req.Extra)+1)
	maps.Copy(cp.Extra, req.Extra)
	cp.Extra["prompt_cache_key"] = rc.SessionID
	return &cp
}
