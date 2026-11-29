// Package openrouter implements a react.Provider for OpenRouter.
// OpenRouter provides a unified gateway to hundreds of models over OpenAI-compatible
// Chat Completions (/api/v1/chat/completions, default) and Responses (/api/v1/responses)
// endpoints, including normalized reasoning fields and multi-turn reasoning_details.
//
// Reference: https://openrouter.ai/docs/api_reference/overview
package openrouter

import (
	"context"
	"strings"

	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is OpenRouter's official API base URL.
const DefaultBaseURL = "https://openrouter.ai/api/v1"

// OpenRouter optional app attribution headers.
const (
	HeaderReferer    = "HTTP-Referer"
	HeaderTitle      = "X-OpenRouter-Title"
	HeaderCategories = "X-OpenRouter-Categories"
)

// ModelAuto routes requests automatically via OpenRouter's model router.
const ModelAuto = "openrouter/auto"

// Option configures optional OpenRouter-specific behavior.
type Option func(*options)

type options struct {
	referer    string
	title      string
	categories []string
}

// WithReferer sets the HTTP-Referer attribution header identifying the calling app URL.
func WithReferer(url string) Option {
	return func(o *options) {
		o.referer = strings.TrimSpace(url)
	}
}

// WithTitle sets the X-OpenRouter-Title attribution header identifying the calling app name.
func WithTitle(title string) Option {
	return func(o *options) {
		o.title = strings.TrimSpace(title)
	}
}

// WithCategories sets the X-OpenRouter-Categories attribution header as a comma-separated list.
func WithCategories(categories ...string) Option {
	return func(o *options) {
		o.categories = o.categories[:0]
		for _, c := range categories {
			if c = strings.TrimSpace(c); c != "" {
				o.categories = append(o.categories, c)
			}
		}
	}
}

// Provider implements react.Provider for OpenRouter.
type Provider struct {
	*provider.OpenAICompat
}

// New creates a new OpenRouter provider. When cfg.APIType is unset, it defaults
// to the Chat Completions API (/chat/completions).
func New(cfg provider.Config, opts ...Option) *Provider {
	var o options
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}

	var defaultHeaders map[string]string
	if o.referer != "" || o.title != "" || len(o.categories) > 0 {
		defaultHeaders = make(map[string]string, 3)
		if o.referer != "" {
			defaultHeaders[HeaderReferer] = o.referer
		}
		if o.title != "" {
			defaultHeaders[HeaderTitle] = o.title
		}
		if len(o.categories) > 0 {
			defaultHeaders[HeaderCategories] = strings.Join(o.categories, ",")
		}
	}

	var headerFn func(context.Context) map[string]string
	if len(defaultHeaders) > 0 {
		headerFn = func(context.Context) map[string]string {
			return defaultHeaders
		}
	}

	return &Provider{
		OpenAICompat: provider.NewOpenAICompat("openrouter", DefaultBaseURL, cfg, headerFn),
	}
}

// NewResponses creates a new OpenRouter provider configured to use the Responses API (/responses).
func NewResponses(cfg provider.Config, opts ...Option) *Provider {
	cfg.APIType = provider.APITypeResponses
	return New(cfg, opts...)
}
