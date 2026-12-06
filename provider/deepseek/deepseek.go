// Package deepseek implements a DeepSeek-compatible react.Provider.
// It supports DeepSeek chat, reasoning (DeepSeek-R1 / deepseek-reasoner),
// and vision (deepseek-flash) models.
//
// Reference: https://api-docs.deepseek.com/guides/vision
package deepseek

import (
	"context"
	"strings"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is DeepSeek's official API base URL.
const DefaultBaseURL = "https://api.deepseek.com"

// DefaultSessionHeader is the default HTTP header name used when
// WithSessionHeader is enabled with an empty header name.
const DefaultSessionHeader = "x-deepseek-harness-session-id"

// Common DeepSeek model identifiers.
const (
	ModelChat     = "deepseek-chat"     // DeepSeek-V3
	ModelReasoner = "deepseek-reasoner" // DeepSeek-R1 reasoning model
	ModelFlash    = "deepseek-flash"    // Multimodal vision & fast text model
)

// Option configures optional DeepSeek-specific behavior.
type Option func(*options)

type options struct {
	sessionHeader string
}

// WithSessionHeader forwards RunContext.SessionID as an HTTP header (kept
// strictly outside model input) to aid server-side KV cache routing affinity.
// When headerName is empty, DefaultSessionHeader is used.
func WithSessionHeader(headerName string) Option {
	return func(o *options) {
		headerName = strings.TrimSpace(headerName)
		if headerName == "" {
			headerName = DefaultSessionHeader
		}
		o.sessionHeader = headerName
	}
}

// Provider implements react.Provider for the DeepSeek API.
type Provider struct {
	*provider.OpenAICompat
}

// New creates a new DeepSeek provider. When cfg.APIType is unset, it defaults
// to the Chat Completions API (/chat/completions).
func New(cfg provider.Config, opts ...Option) *Provider {
	var o options
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	var headerFn func(context.Context) map[string]string
	if o.sessionHeader != "" {
		hdr := o.sessionHeader
		headerFn = func(ctx context.Context) map[string]string {
			if rc := react.RunContextFrom(ctx); rc != nil && rc.SessionID != "" {
				return map[string]string{hdr: rc.SessionID}
			}
			return nil
		}
	}
	return &Provider{
		OpenAICompat: provider.NewOpenAICompat("deepseek", DefaultBaseURL, cfg, headerFn),
	}
}

// NewResponses creates a new DeepSeek provider configured to use the Responses API.
func NewResponses(cfg provider.Config, opts ...Option) *Provider {
	cfg.APIType = provider.APITypeResponses
	return New(cfg, opts...)
}
