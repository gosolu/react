package react

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
)

// Provider error sentinels for typed error classification via errors.Is.
var (
	// ErrContextOverflow indicates the provider rejected the request because
	// the prompt exceeded the model's context window.
	ErrContextOverflow = errors.New("provider: context length exceeded")
	// ErrRateLimited indicates the provider rejected the request due to rate
	// limiting (e.g. HTTP 429).
	ErrRateLimited = errors.New("provider: rate limited")
	// ErrProviderOverloaded indicates temporary upstream capacity exhaustion
	// (e.g. HTTP 503/529).
	ErrProviderOverloaded = errors.New("provider: overloaded")
)

// StopReason explains why the model or agent stopped generating.
type StopReason string

const (
	StopEnd           StopReason = "stop"           // Model finished naturally or hit a stop sequence
	StopToolCall      StopReason = "tool_call"      // Model requested tool or function execution
	StopLength        StopReason = "length"         // Generation hit token limit or maximum length
	StopContentFilter StopReason = "content_filter" // Content filter omitted or blocked generation
	StopMaxTurns      StopReason = "max_turns"      // Agent stopped because max turn limit was reached
	StopOther         StopReason = "other"          // Other provider-specific reason

	// Agent-level termination reasons.
	StopBudgetExceeded StopReason = "budget_exceeded" // A BudgetLimits limit was hit
	StopTimeout        StopReason = "timeout"         // A per-call model timeout expired
	StopCanceled       StopReason = "canceled"        // The caller's context was canceled or expired
	StopLoopDetected   StopReason = "loop_detected"   // The doom-loop detector halted a stuck run
	StopError          StopReason = "error"           // The run failed for another reason
)

// Tool choice values for Request.ToolChoice. Any other value is treated as
// the name of a specific tool that must be called.
const (
	ToolChoiceAuto     = "auto"
	ToolChoiceNone     = "none"
	ToolChoiceRequired = "required"
)

// ReasoningEffort constrains how much internal reasoning/thinking a model
// performs before answering. Supported tiers are model-dependent.
type ReasoningEffort string

const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
	ReasoningEffortMax     ReasoningEffort = "max"
)

// Usage reports token consumption.
type Usage struct {
	InputTokens      int `json:"input_tokens"`
	OutputTokens     int `json:"output_tokens"`
	CacheReadTokens  int `json:"cache_read_tokens,omitempty"`
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
}

// Add accumulates o into u.
func (u *Usage) Add(o Usage) {
	u.InputTokens += o.InputTokens
	u.OutputTokens += o.OutputTokens
	u.CacheReadTokens += o.CacheReadTokens
	u.CacheWriteTokens += o.CacheWriteTokens
}

// Total returns input + output tokens.
func (u Usage) Total() int { return u.InputTokens + u.OutputTokens }

// CacheHitRatio returns the fraction of prompt tokens served from the KV cache
// in [0, 1]. It returns 0 when no cached tokens were read.
//
// Providers report InputTokens either inclusively of cached tokens (OpenAI,
// DeepSeek, Gemini) or exclusively of cached tokens (Anthropic). When
// InputTokens is smaller than CacheReadTokens+CacheWriteTokens, the denominator
// sums InputTokens + CacheReadTokens + CacheWriteTokens; otherwise InputTokens
// is used as the total prompt token count.
func (u Usage) CacheHitRatio() float64 {
	if u.CacheReadTokens <= 0 {
		return 0
	}
	totalPrompt := u.InputTokens
	if totalPrompt < u.CacheReadTokens+u.CacheWriteTokens {
		totalPrompt = u.InputTokens + u.CacheReadTokens + u.CacheWriteTokens
	}
	if totalPrompt <= 0 {
		return 0
	}
	return float64(u.CacheReadTokens) / float64(totalPrompt)
}

// ResponseFormat constrains a model's output format (e.g. JSON object or strict JSON Schema).
type ResponseFormat struct {
	// Type is "json_schema" or "json_object". When Schema is non-empty and Type is "",
	// "json_schema" is assumed.
	Type        string          `json:"type,omitempty"`
	Name        string          `json:"name,omitempty"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

// Request is a provider-agnostic model request.
type Request struct {
	Model           string
	System          string
	Messages        []Message
	Tools           []ToolSpec
	ToolChoice      string // "", auto, none, required, or a tool name
	MaxTokens       int
	Temperature     *float64
	ReasoningEffort ReasoningEffort
	ResponseFormat  *ResponseFormat
	// Extra is merged into the provider's request body (provider-specific knobs).
	Extra map[string]any
}

// Response is a complete (non-streamed or accumulated) model response.
type Response struct {
	Message    Message
	Reasoning  string // optional reasoning/thinking text, if the provider exposes it
	StopReason StopReason
	Usage      Usage
}

// Provider is implemented by every model backend.
//
// Generate performs a blocking request. Stream returns an iterator of
// incremental events; breaking out of the iteration must release all
// resources (e.g. close the HTTP body).
type Provider interface {
	Name() string
	Generate(ctx context.Context, req *Request) (*Response, error)
	Stream(ctx context.Context, req *Request) iter.Seq2[StreamEvent, error]
}
