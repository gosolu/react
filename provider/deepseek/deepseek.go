// Package deepseek implements a DeepSeek-compatible react.Provider.
// It supports DeepSeek chat, reasoning (DeepSeek-R1 / deepseek-reasoner),
// and vision (deepseek-flash) models.
//
// Reference: https://api-docs.deepseek.com/guides/vision
package deepseek

import (
	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is DeepSeek's official API base URL.
const DefaultBaseURL = "https://api.deepseek.com"

// Common DeepSeek model identifiers.
const (
	ModelChat     = "deepseek-chat"     // DeepSeek-V3
	ModelReasoner = "deepseek-reasoner" // DeepSeek-R1 reasoning model
	ModelFlash    = "deepseek-flash"    // Multimodal vision & fast text model
)

// Provider implements react.Provider for the DeepSeek API.
type Provider struct {
	*provider.OpenAICompat
}

// New creates a new DeepSeek provider. When cfg.APIType is unset, it defaults
// to the Chat Completions API (/chat/completions).
func New(cfg provider.Config) *Provider {
	return &Provider{
		OpenAICompat: provider.NewOpenAICompat("deepseek", DefaultBaseURL, cfg, nil),
	}
}

// NewResponses creates a new DeepSeek provider configured to use the Responses API.
func NewResponses(cfg provider.Config) *Provider {
	cfg.APIType = provider.APITypeResponses
	return New(cfg)
}
