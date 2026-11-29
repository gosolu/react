// Package openai implements an OpenAI-compatible react.Provider.
// It supports standard OpenAI endpoints as well as compatible APIs
// like vLLM, Ollama, DeepSeek, LocalAI, etc.
package openai

import (
	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is OpenAI's official API base URL.
const DefaultBaseURL = "https://api.openai.com/v1"

// Provider implements react.Provider for OpenAI and compatible APIs.
type Provider struct {
	*provider.OpenAICompat
}

// New creates a new OpenAI provider. When cfg.APIType is unset, it defaults to
// the Chat Completions API (/chat/completions).
func New(cfg provider.Config) *Provider {
	return &Provider{
		OpenAICompat: provider.NewOpenAICompat("openai", DefaultBaseURL, cfg, nil),
	}
}

// NewResponses creates a new OpenAI provider configured to use the Responses API.
func NewResponses(cfg provider.Config) *Provider {
	cfg.APIType = provider.APITypeResponses
	return New(cfg)
}
