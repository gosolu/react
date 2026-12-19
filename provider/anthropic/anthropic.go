// Package anthropic implements an Anthropic Messages API react.Provider.
package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"strings"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
)

// DefaultBaseURL is Anthropic's official API base URL.
const DefaultBaseURL = "https://api.anthropic.com/v1"

// DefaultVersion is the Anthropic API version.
const DefaultVersion = "2023-06-01"

// Option configures optional Anthropic-specific behavior.
type Option func(*options)

type options struct {
	promptCache bool
	cacheTTL    string
}

// WithPromptCache enables Anthropic prompt caching by attaching ephemeral
// cache_control breakpoints to the tool catalog, system prompt, and trailing
// conversation message.
func WithPromptCache() Option {
	return func(o *options) {
		o.promptCache = true
	}
}

// WithCacheTTL enables Anthropic prompt caching with an explicit TTL
// (for example "5m" or "1h").
func WithCacheTTL(ttl string) Option {
	return func(o *options) {
		o.promptCache = true
		o.cacheTTL = strings.TrimSpace(ttl)
	}
}

// Provider implements react.Provider for the Anthropic Messages API.
type Provider struct {
	cfg  provider.Config
	opts options
}

// New creates a new Anthropic provider.
func New(cfg provider.Config, opts ...Option) *Provider {
	if cfg.BaseURL == "" {
		cfg.BaseURL = DefaultBaseURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	cfg.Headers = maps.Clone(cfg.Headers)
	var o options
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	return &Provider{cfg: cfg, opts: o}
}

// Name implements react.Provider.
func (p *Provider) Name() string {
	return "anthropic"
}

// Generate implements react.Provider (non-streaming).
func (p *Provider) Generate(ctx context.Context, req *react.Request) (*react.Response, error) {
	rc, err := p.cfg.PostJSON(
		ctx,
		p.Name(),
		p.cfg.BaseURL+"/messages",
		p.headers(),
		p.buildRequestBody(req, false),
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rc.Close() }()

	var msgResp messagesResponse
	if err := provider.DecodeJSONBody(rc, &msgResp); err != nil {
		return nil, fmt.Errorf("anthropic: decode response: %w", err)
	}
	if msgResp.Error != nil && msgResp.Error.Message != "" {
		raw := msgResp.Error.Message + " " + msgResp.Error.Type
		if msgResp.Error.Type != "" {
			return nil, provider.WrapClassifiedError(fmt.Errorf("anthropic: api error: %s (%s)", msgResp.Error.Message, msgResp.Error.Type), 0, raw)
		}
		return nil, provider.WrapClassifiedError(fmt.Errorf("anthropic: api error: %s", msgResp.Error.Message), 0, raw)
	}
	if msgResp.Type == "error" {
		return nil, fmt.Errorf("anthropic: api error response")
	}

	msg := react.Message{Role: react.RoleAssistant}
	for _, block := range msgResp.Content {
		switch block.Type {
		case "thinking":
			msg.Reasoning += block.Thinking
			if block.Signature != "" {
				msg.ReasoningSignature = block.Signature
			}
		case "redacted_thinking":
			if block.Data != "" {
				msg.RedactedThinking = append(msg.RedactedThinking, block.Data)
			}
		case "text":
			msg.Content = append(msg.Content, react.TextPart(block.Text))
		case "tool_use":
			input := block.Input
			if len(input) == 0 {
				input = json.RawMessage("{}")
			}
			msg.ToolCalls = append(msg.ToolCalls, react.ToolCall{
				ID:        block.ID,
				Name:      block.Name,
				Arguments: input,
			})
		}
	}

	return &react.Response{
		Message:    msg,
		Reasoning:  msg.Reasoning,
		StopReason: mapStopReason(msgResp.StopReason),
		Usage: react.Usage{
			InputTokens:      msgResp.Usage.InputTokens,
			OutputTokens:     msgResp.Usage.OutputTokens,
			CacheReadTokens:  msgResp.Usage.CacheReadInputTokens,
			CacheWriteTokens: msgResp.Usage.CacheCreationInputTokens,
		},
	}, nil
}

// Stream implements react.Provider (server-sent events).
func (p *Provider) Stream(ctx context.Context, req *react.Request) iter.Seq2[react.StreamEvent, error] {
	return func(yield func(react.StreamEvent, error) bool) {
		var currentUsage react.Usage
		var finishedCleanly bool

		events := p.cfg.StreamJSON(
			ctx,
			p.Name(),
			p.cfg.BaseURL+"/messages",
			p.headers(),
			p.buildRequestBody(req, true),
		)

		for sse, err := range events {
			if err != nil {
				if err != io.EOF {
					if cerr := ctx.Err(); cerr != nil && !errors.Is(err, cerr) {
						yield(react.StreamEvent{}, cerr)
					} else {
						yield(react.StreamEvent{}, err)
					}
				}
				return
			}
			if err := provider.CheckSSEError(sse, "anthropic stream error"); err != nil {
				yield(react.StreamEvent{}, err)
				return
			}

			trimmedData := strings.TrimSpace(sse.Data)
			if trimmedData == "" || strings.HasPrefix(trimmedData, ":") {
				continue
			}

			eventType := sse.Event
			if eventType == "" || eventType == "message" {
				var env struct {
					Type string `json:"type"`
				}
				if err := json.Unmarshal([]byte(trimmedData), &env); err != nil {
					yield(react.StreamEvent{}, fmt.Errorf("anthropic stream invalid json: %w: %s", err, trimmedData))
					return
				}
				eventType = env.Type
			}

			switch eventType {
			case "message_start":
				var start messageStartEvent
				if err := json.Unmarshal([]byte(trimmedData), &start); err != nil {
					yield(react.StreamEvent{}, fmt.Errorf("anthropic stream invalid json: %w: %s", err, trimmedData))
					return
				}
				currentUsage.InputTokens = start.Message.Usage.InputTokens
				currentUsage.OutputTokens = start.Message.Usage.OutputTokens
				currentUsage.CacheReadTokens = start.Message.Usage.CacheReadInputTokens
				currentUsage.CacheWriteTokens = start.Message.Usage.CacheCreationInputTokens
				u := currentUsage
				if !yield(react.StreamEvent{Type: react.StreamUsage, Usage: &u}, nil) {
					return
				}
			case "content_block_start":
				var blockStart contentBlockStartEvent
				if err := json.Unmarshal([]byte(trimmedData), &blockStart); err != nil {
					yield(react.StreamEvent{}, fmt.Errorf("anthropic stream invalid json: %w: %s", err, trimmedData))
					return
				}
				switch blockStart.ContentBlock.Type {
				case "tool_use":
					if !yield(react.StreamEvent{
						Type:       react.StreamToolCallStart,
						Index:      blockStart.Index,
						ToolCallID: blockStart.ContentBlock.ID,
						ToolName:   blockStart.ContentBlock.Name,
					}, nil) {
						return
					}
				case "redacted_thinking":
					if blockStart.ContentBlock.Data != "" {
						if !yield(react.StreamEvent{
							Type:             react.StreamReasoningDelta,
							RedactedThinking: blockStart.ContentBlock.Data,
						}, nil) {
							return
						}
					}
				}
			case "content_block_delta":
				var delta contentBlockDeltaEvent
				if err := json.Unmarshal([]byte(trimmedData), &delta); err != nil {
					yield(react.StreamEvent{}, fmt.Errorf("anthropic stream invalid json: %w: %s", err, trimmedData))
					return
				}
				switch delta.Delta.Type {
				case "text_delta":
					if !yield(react.StreamEvent{Type: react.StreamTextDelta, Text: delta.Delta.Text}, nil) {
						return
					}
				case "thinking_delta":
					if !yield(react.StreamEvent{Type: react.StreamReasoningDelta, Text: delta.Delta.Thinking}, nil) {
						return
					}
				case "signature_delta":
					if !yield(react.StreamEvent{Type: react.StreamReasoningDelta, Signature: delta.Delta.Signature}, nil) {
						return
					}
				case "input_json_delta":
					if !yield(react.StreamEvent{Type: react.StreamToolCallDelta, Index: delta.Index, ArgsDelta: delta.Delta.PartialJSON}, nil) {
						return
					}
				}
			case "message_delta":
				var msgDelta messageDeltaEvent
				if err := json.Unmarshal([]byte(trimmedData), &msgDelta); err != nil {
					yield(react.StreamEvent{}, fmt.Errorf("anthropic stream invalid json: %w: %s", err, trimmedData))
					return
				}
				if msgDelta.Usage.InputTokens > 0 {
					currentUsage.InputTokens = msgDelta.Usage.InputTokens
				}
				if msgDelta.Usage.OutputTokens > 0 {
					currentUsage.OutputTokens = msgDelta.Usage.OutputTokens
				}
				if msgDelta.Usage.CacheReadInputTokens > 0 {
					currentUsage.CacheReadTokens = msgDelta.Usage.CacheReadInputTokens
				}
				if msgDelta.Usage.CacheCreationInputTokens > 0 {
					currentUsage.CacheWriteTokens = msgDelta.Usage.CacheCreationInputTokens
				}
				u := currentUsage
				if !yield(react.StreamEvent{Type: react.StreamUsage, Usage: &u}, nil) {
					return
				}
				if msgDelta.Delta.StopReason != "" {
					finishedCleanly = true
					if !yield(react.StreamEvent{
						Type:       react.StreamDone,
						StopReason: mapStopReason(msgDelta.Delta.StopReason),
					}, nil) {
						return
					}
				}
			case "message_stop":
				if !finishedCleanly {
					if !yield(react.StreamEvent{Type: react.StreamDone, StopReason: react.StopEnd}, nil) {
						return
					}
				}
				return
			}
		}

		if !finishedCleanly {
			if cerr := ctx.Err(); cerr != nil {
				yield(react.StreamEvent{}, cerr)
			} else {
				yield(react.StreamEvent{}, io.ErrUnexpectedEOF)
			}
		}
	}
}

func (p *Provider) headers() map[string]string {
	base := map[string]string{
		"Content-Type":      "application/json",
		"anthropic-version": DefaultVersion,
	}
	if p.cfg.APIKey != "" {
		base["x-api-key"] = p.cfg.APIKey
	}
	return provider.MergeHeaders(base, p.cfg.Headers)
}

func (p *Provider) buildRequestBody(req *react.Request, stream bool) map[string]any {
	body := make(map[string]any)
	maps.Copy(body, req.Extra)

	body["model"] = req.Model
	body["stream"] = stream

	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	} else if body["max_tokens"] == nil {
		body["max_tokens"] = 4096 // Anthropic requires max_tokens
	}

	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.ResponseFormat != nil && body["output_config"] == nil {
		if oc := buildAnthropicOutputConfig(req.ResponseFormat); oc != nil {
			body["output_config"] = oc
		}
	}

	var systemParts []string
	if req.System != "" {
		systemParts = append(systemParts, req.System)
	}

	var messages []map[string]any
	seenNonSystem := false
	for _, m := range req.Messages {
		switch m.Role {
		case react.RoleSystem:
			text := m.Text()
			if !seenNonSystem {
				// Leading system messages belong in the top-level system prompt.
				systemParts = append(systemParts, text)
			} else if strings.TrimSpace(text) != "" {
				// Convert mid-conversation system messages in-place so the
				// top-level system prompt at token 0 is never mutated.
				messages = appendAnthropicMessage(messages, "user", []map[string]any{
					{"type": "text", "text": "<system-reminder>\n" + strings.TrimSpace(text) + "\n</system-reminder>"},
				})
			}
		case react.RoleUser:
			seenNonSystem = true
			blocks := buildAnthropicContentBlocks(m.Content)
			messages = appendAnthropicMessage(messages, "user", blocks)
		case react.RoleAssistant:
			seenNonSystem = true
			var content []map[string]any
			if m.Reasoning != "" && m.ReasoningSignature != "" {
				content = append(content, map[string]any{
					"type":      "thinking",
					"thinking":  m.Reasoning,
					"signature": m.ReasoningSignature,
				})
			}
			for _, rt := range m.RedactedThinking {
				if rt != "" {
					content = append(content, map[string]any{
						"type": "redacted_thinking",
						"data": rt,
					})
				}
			}
			for _, part := range m.Content {
				if part.Type == react.PartText && part.Text != "" {
					content = append(content, map[string]any{"type": "text", "text": part.Text})
				}
			}
			for _, tc := range m.ToolCalls {
				var parsedArgs any
				if err := json.Unmarshal(tc.Arguments, &parsedArgs); err != nil || parsedArgs == nil {
					parsedArgs = map[string]any{}
				}
				content = append(content, map[string]any{
					"type":  "tool_use",
					"id":    tc.ID,
					"name":  tc.Name,
					"input": parsedArgs,
				})
			}
			messages = appendAnthropicMessage(messages, "assistant", content)
		case react.RoleTool:
			seenNonSystem = true
			// In Anthropic, tool results go into a "user" turn with type="tool_result"
			var resBody any = m.Text()
			if provider.HasImageParts(m.Content) {
				resBody = buildAnthropicContentBlocks(m.Content)
			}
			resContent := map[string]any{
				"type":        "tool_result",
				"tool_use_id": m.ToolCallID,
				"content":     resBody,
				"is_error":    m.IsError,
			}
			messages = appendAnthropicMessage(messages, "user", []map[string]any{resContent})
		}
	}

	if len(systemParts) > 0 && body["system"] == nil {
		joined := strings.Join(systemParts, "\n\n")
		if p.opts.promptCache {
			body["system"] = []map[string]any{
				{
					"type":          "text",
					"text":          joined,
					"cache_control": p.cacheControl(),
				},
			}
		} else {
			body["system"] = joined
		}
	}
	if p.opts.promptCache {
		markAnthropicMessageCacheBreakpoint(messages, p.cacheControl())
	}
	body["messages"] = messages

	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			var schema map[string]any
			_ = json.Unmarshal(t.InputSchema, &schema)
			tools = append(tools, map[string]any{
				"name":         t.Name,
				"description":  t.Description,
				"input_schema": schema,
			})
		}
		if p.opts.promptCache && len(tools) > 0 {
			tools[len(tools)-1]["cache_control"] = p.cacheControl()
		}
		body["tools"] = tools

		switch req.ToolChoice {
		case react.ToolChoiceAuto:
			body["tool_choice"] = map[string]string{"type": "auto"}
		case react.ToolChoiceRequired:
			body["tool_choice"] = map[string]string{"type": "any"}
		case react.ToolChoiceNone:
			body["tool_choice"] = map[string]string{"type": "none"}
		case "":
			// omit
		default:
			body["tool_choice"] = map[string]string{
				"type": "tool",
				"name": req.ToolChoice,
			}
		}
	}

	return body
}

func (p *Provider) cacheControl() map[string]any {
	cc := map[string]any{"type": "ephemeral"}
	if p.opts.cacheTTL != "" {
		cc["ttl"] = p.opts.cacheTTL
	}
	return cc
}

// markAnthropicMessageCacheBreakpoint attaches cache_control to the latest
// cacheable content block in messages (skipping thinking blocks, which
// Anthropic does not allow cache_control on).
func markAnthropicMessageCacheBreakpoint(messages []map[string]any, cc map[string]any) {
	for i := len(messages) - 1; i >= 0; i-- {
		blocks, ok := messages[i]["content"].([]map[string]any)
		if !ok {
			continue
		}
		for j := len(blocks) - 1; j >= 0; j-- {
			typ, _ := blocks[j]["type"].(string)
			if typ == "thinking" || typ == "redacted_thinking" {
				continue
			}
			blocks[j]["cache_control"] = cc
			return
		}
	}
}

func appendAnthropicMessage(messages []map[string]any, role string, blocks []map[string]any) []map[string]any {
	if len(blocks) == 0 {
		return messages
	}
	if n := len(messages); n > 0 && messages[n-1]["role"] == role {
		messages[n-1]["content"] = append(messages[n-1]["content"].([]map[string]any), blocks...)
		return messages
	}
	return append(messages, map[string]any{
		"role":    role,
		"content": blocks,
	})
}

func buildAnthropicOutputConfig(rf *react.ResponseFormat) map[string]any {
	typ := rf.Type
	if typ == "" && len(rf.Schema) > 0 {
		typ = "json_schema"
	}
	if typ == "json_schema" && len(rf.Schema) > 0 {
		var schema map[string]any
		if json.Unmarshal(rf.Schema, &schema) == nil {
			provider.NormalizeStrictSchema(schema, false)
			return map[string]any{
				"format": map[string]any{
					"type":   "json_schema",
					"schema": schema,
				},
			}
		}
	}
	if typ == "json_object" {
		return map[string]any{
			"format": map[string]any{
				"type":   "json_schema",
				"schema": map[string]any{"type": "object"},
			},
		}
	}
	return nil
}

func buildAnthropicContentBlocks(parts []react.Part) []map[string]any {
	out := make([]map[string]any, 0, len(parts))
	for _, p := range parts {
		switch p.Type {
		case react.PartText:
			if p.Text != "" {
				out = append(out, map[string]any{"type": "text", "text": p.Text})
			}
		case react.PartImage:
			out = append(out, buildAnthropicImageBlock(p))
		}
	}
	return out
}

func buildAnthropicImageBlock(p react.Part) map[string]any {
	if p.ImageURL != "" {
		return map[string]any{
			"type":   "image",
			"source": map[string]any{"type": "url", "url": p.ImageURL},
		}
	}
	mediaType := p.MIMEType
	if mediaType == "" {
		mediaType = "image/jpeg"
	}
	var b64Data string
	if len(p.Data) > 0 {
		b64Data = base64.StdEncoding.EncodeToString(p.Data)
	}
	return map[string]any{
		"type": "image",
		"source": map[string]any{
			"type":       "base64",
			"media_type": mediaType,
			"data":       b64Data,
		},
	}
}

func mapStopReason(r string) react.StopReason {
	switch r {
	case "end_turn", "stop_sequence":
		return react.StopEnd
	case "tool_use":
		return react.StopToolCall
	case "max_tokens":
		return react.StopLength
	case "refusal":
		return react.StopContentFilter
	default:
		return react.StopOther
	}
}

// Anthropic Wire format structs

type messagesResponse struct {
	ID         string         `json:"id"`
	Type       string         `json:"type"`
	Role       string         `json:"role"`
	Content    []contentBlock `json:"content"`
	StopReason string         `json:"stop_reason"`
	Error      *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
	Usage struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	} `json:"usage"`
}

type contentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	Thinking  string          `json:"thinking,omitempty"`
	Signature string          `json:"signature,omitempty"`
	Data      string          `json:"data,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
}

type messageStartEvent struct {
	Message messagesResponse `json:"message"`
}

type contentBlockStartEvent struct {
	Index        int          `json:"index"`
	ContentBlock contentBlock `json:"content_block"`
}

type contentBlockDeltaEvent struct {
	Index int `json:"index"`
	Delta struct {
		Type        string `json:"type"`
		Text        string `json:"text,omitempty"`
		Thinking    string `json:"thinking,omitempty"`
		Signature   string `json:"signature,omitempty"`
		PartialJSON string `json:"partial_json,omitempty"`
	} `json:"delta"`
}

type messageDeltaEvent struct {
	Delta struct {
		StopReason string `json:"stop_reason"`
	} `json:"delta"`
	Usage struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	} `json:"usage"`
}
