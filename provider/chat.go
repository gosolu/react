package provider

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"slices"
	"strings"

	"github.com/gosolu/react"
)

// BuildChatCompletionsRequestBody constructs a standard OpenAI-compatible
// /chat/completions request body.
func BuildChatCompletionsRequestBody(req *react.Request, stream bool) map[string]any {
	body := make(map[string]any)
	maps.Copy(body, req.Extra)

	body["model"] = req.Model
	body["stream"] = stream
	if stream {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.ReasoningEffort != "" && body["reasoning_effort"] == nil && body["reasoning"] == nil {
		body["reasoning_effort"] = string(req.ReasoningEffort)
	}
	if req.ResponseFormat != nil && body["response_format"] == nil {
		body["response_format"] = buildChatResponseFormat(req.ResponseFormat)
	}

	var messages []map[string]any
	if req.System != "" {
		messages = append(messages, map[string]any{
			"role":    "system",
			"content": req.System,
		})
	}

	for _, m := range req.Messages {
		switch m.Role {
		case react.RoleSystem:
			messages = append(messages, map[string]any{
				"role":    "system",
				"content": m.Text(),
			})
		case react.RoleUser:
			messages = append(messages, map[string]any{
				"role":    "user",
				"content": buildChatContent(m),
			})
		case react.RoleAssistant:
			msgObj := map[string]any{
				"role":    "assistant",
				"content": m.Text(),
			}
			if m.Reasoning != "" {
				msgObj["reasoning_content"] = m.Reasoning
			}
			if len(m.ReasoningDetails) > 0 {
				msgObj["reasoning_details"] = m.ReasoningDetails
			}
			if len(m.ToolCalls) > 0 {
				tcs := make([]map[string]any, 0, len(m.ToolCalls))
				for _, tc := range m.ToolCalls {
					tcMap := map[string]any{
						"id":   tc.ID,
						"type": "function",
						"function": map[string]any{
							"name":      tc.Name,
							"arguments": string(tc.Arguments),
						},
					}
					if tc.ThoughtSignature != "" {
						tcMap["extra_content"] = map[string]any{
							"google": map[string]any{
								"thought_signature": tc.ThoughtSignature,
							},
						}
					}
					tcs = append(tcs, tcMap)
				}
				msgObj["tool_calls"] = tcs
			}
			messages = append(messages, msgObj)
		case react.RoleTool:
			toolMsg := map[string]any{
				"role":         "tool",
				"tool_call_id": m.ToolCallID,
				"content":      buildChatContent(m),
			}
			if m.Name != "" {
				toolMsg["name"] = m.Name
			}
			messages = append(messages, toolMsg)
		}
	}
	body["messages"] = messages

	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        t.Name,
					"description": t.Description,
					"parameters":  t.InputSchema,
				},
			})
		}
		body["tools"] = tools

		switch req.ToolChoice {
		case react.ToolChoiceAuto, react.ToolChoiceNone, react.ToolChoiceRequired:
			body["tool_choice"] = req.ToolChoice
		case "":
			// omit, defaults to auto
		default:
			body["tool_choice"] = map[string]any{
				"type":     "function",
				"function": map[string]any{"name": req.ToolChoice},
			}
		}
	}

	return body
}

func buildChatResponseFormat(rf *react.ResponseFormat) map[string]any {
	typ := rf.Type
	if typ == "" && len(rf.Schema) > 0 {
		typ = "json_schema"
	}
	if typ == "json_schema" && len(rf.Schema) > 0 {
		name := rf.Name
		if name == "" {
			name = "response"
		}
		js := map[string]any{
			"name": name,
		}
		if rf.Description != "" {
			js["description"] = rf.Description
		}
		if rf.Strict != nil {
			js["strict"] = *rf.Strict
		}
		var schema map[string]any
		if json.Unmarshal(rf.Schema, &schema) == nil {
			if rf.Strict != nil && *rf.Strict {
				NormalizeStrictSchema(schema, true)
			}
			js["schema"] = schema
		} else {
			js["schema"] = rf.Schema
		}
		return map[string]any{
			"type":        "json_schema",
			"json_schema": js,
		}
	}
	if typ == "" {
		typ = "json_object"
	}
	return map[string]any{"type": typ}
}

// NormalizeStrictSchema recursively normalizes a JSON Schema object for strict
// structured output mode: it sets additionalProperties: false on every object
// schema (including nested properties, items, combinators, and $defs/definitions).
// When requireAll is true (required by OpenAI strict mode), any property not
// already in required is converted to a nullable schema and added to required.
func NormalizeStrictSchema(m map[string]any, requireAll bool) {
	if m == nil {
		return
	}
	if isObjectSchema(m) {
		if _, exists := m["additionalProperties"]; !exists {
			m["additionalProperties"] = false
		}
	}
	if props, ok := m["properties"].(map[string]any); ok {
		reqSet := make(map[string]bool)
		reqList := make([]string, 0, len(props))
		switch existing := m["required"].(type) {
		case []any:
			for _, item := range existing {
				if s, ok := item.(string); ok && !reqSet[s] {
					reqSet[s] = true
					reqList = append(reqList, s)
				}
			}
		case []string:
			for _, s := range existing {
				if !reqSet[s] {
					reqSet[s] = true
					reqList = append(reqList, s)
				}
			}
		}

		keys := make([]string, 0, len(props))
		for k := range props {
			keys = append(keys, k)
		}
		slices.Sort(keys)

		for _, k := range keys {
			sub, ok := props[k].(map[string]any)
			if !ok {
				continue
			}
			NormalizeStrictSchema(sub, requireAll)
			if requireAll && !reqSet[k] {
				props[k] = makeNullableSchema(sub)
				reqSet[k] = true
				reqList = append(reqList, k)
			}
		}
		if requireAll {
			m["required"] = reqList
		}
	}
	if items, ok := m["items"].(map[string]any); ok {
		NormalizeStrictSchema(items, requireAll)
	}
	for _, key := range []string{"anyOf", "oneOf", "allOf"} {
		if arr, ok := m[key].([]any); ok {
			for _, item := range arr {
				if sub, ok := item.(map[string]any); ok {
					NormalizeStrictSchema(sub, requireAll)
				}
			}
		}
	}
	for _, key := range []string{"$defs", "definitions"} {
		if defs, ok := m[key].(map[string]any); ok {
			for _, v := range defs {
				if sub, ok := v.(map[string]any); ok {
					NormalizeStrictSchema(sub, requireAll)
				}
			}
		}
	}
}

func isObjectSchema(m map[string]any) bool {
	switch typ := m["type"].(type) {
	case string:
		return typ == "object"
	case []any:
		for _, t := range typ {
			if t == "object" {
				return true
			}
		}
	}
	return false
}

func makeNullableSchema(sub map[string]any) map[string]any {
	if sub == nil {
		return nil
	}
	if _, hasRef := sub["$ref"]; hasRef {
		return map[string]any{
			"anyOf": []any{sub, map[string]any{"type": "null"}},
		}
	}
	if anyOf, ok := sub["anyOf"].([]any); ok {
		for _, item := range anyOf {
			if m, ok := item.(map[string]any); ok && m["type"] == "null" {
				return sub
			}
		}
		sub["anyOf"] = append(anyOf, map[string]any{"type": "null"})
		return sub
	}
	if _, hasEnum := sub["enum"]; hasEnum {
		out := map[string]any{
			"anyOf": []any{sub, map[string]any{"type": "null"}},
		}
		if desc, ok := sub["description"]; ok {
			out["description"] = desc
			delete(sub, "description")
		}
		return out
	}
	switch typ := sub["type"].(type) {
	case string:
		if typ != "" && typ != "null" {
			sub["type"] = []any{typ, "null"}
		}
	case []any:
		for _, t := range typ {
			if t == "null" {
				return sub
			}
		}
		sub["type"] = append(typ, "null")
	}
	return sub
}

func buildChatContent(m react.Message) any {
	if !HasImageParts(m.Content) {
		return m.Text()
	}

	parts := make([]map[string]any, 0, len(m.Content))
	for _, p := range m.Content {
		switch p.Type {
		case react.PartText:
			parts = append(parts, map[string]any{"type": "text", "text": p.Text})
		case react.PartImage:
			parts = append(parts, map[string]any{
				"type":      "image_url",
				"image_url": map[string]string{"url": ResolveImageURL(p)},
			})
		}
	}
	return parts
}

// MapFinishReason maps an OpenAI-compatible finish reason string to react.StopReason.
func MapFinishReason(r string) react.StopReason {
	switch r {
	case "stop":
		return react.StopEnd
	case "tool_calls", "function_call":
		return react.StopToolCall
	case "length":
		return react.StopLength
	case "content_filter":
		return react.StopContentFilter
	default:
		return react.StopOther
	}
}

type chatExtraContentWire struct {
	Google *struct {
		ThoughtSignature string `json:"thought_signature"`
	} `json:"google"`
}

func (e *chatExtraContentWire) thoughtSignature() string {
	if e != nil && e.Google != nil {
		return e.Google.ThoughtSignature
	}
	return ""
}

type chatUsageWire struct {
	PromptTokens          int `json:"prompt_tokens"`
	CompletionTokens      int `json:"completion_tokens"`
	PromptCacheHitTokens  int `json:"prompt_cache_hit_tokens"`
	PromptCacheMissTokens int `json:"prompt_cache_miss_tokens"`
	PromptTokensDetails   *struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
	} `json:"prompt_tokens_details"`
}

func (u *chatUsageWire) toUsage() react.Usage {
	if u == nil {
		return react.Usage{}
	}
	cached := u.PromptCacheHitTokens
	if cached == 0 && u.PromptTokensDetails != nil {
		cached = u.PromptTokensDetails.CachedTokens
	}
	cacheWrite := u.PromptCacheMissTokens
	if cacheWrite == 0 && u.PromptTokensDetails != nil {
		cacheWrite = u.PromptTokensDetails.CacheWriteTokens
	}
	return react.Usage{
		InputTokens:      u.PromptTokens,
		OutputTokens:     u.CompletionTokens,
		CacheReadTokens:  cached,
		CacheWriteTokens: cacheWrite,
	}
}

type chatErrorWire struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"`
}

// ChatCompletionResponse represents an OpenAI-compatible /chat/completions response body.
type ChatCompletionResponse struct {
	Choices []struct {
		Message struct {
			Role             string            `json:"role"`
			Content          string            `json:"content"`
			ReasoningContent string            `json:"reasoning_content"`
			Reasoning        string            `json:"reasoning"`
			ReasoningDetails []json.RawMessage `json:"reasoning_details"`
			ToolCalls        []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
				ExtraContent *chatExtraContentWire `json:"extra_content"`
			} `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage chatUsageWire  `json:"usage"`
	Error *chatErrorWire `json:"error"`
}

// ChatCompletionChunk represents a single SSE chunk from /chat/completions.
type ChatCompletionChunk struct {
	Choices []struct {
		Delta struct {
			Role             string            `json:"role"`
			Content          string            `json:"content"`
			ReasoningContent string            `json:"reasoning_content"`
			Reasoning        string            `json:"reasoning"`
			ReasoningDetails []json.RawMessage `json:"reasoning_details"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
				ExtraContent *chatExtraContentWire `json:"extra_content"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *chatUsageWire `json:"usage"`
}

// ParseChatCompletionsResponse parses a non-streaming /chat/completions response.
func ParseChatCompletionsResponse(r io.Reader) (*react.Response, error) {
	var chatResp ChatCompletionResponse
	if err := DecodeJSONBody(r, &chatResp); err != nil {
		return nil, fmt.Errorf("chat completions: decode response: %w", err)
	}
	if chatResp.Error != nil && chatResp.Error.Message != "" {
		raw := fmt.Sprintf("%s %s %v", chatResp.Error.Message, chatResp.Error.Type, chatResp.Error.Code)
		if chatResp.Error.Type != "" {
			return nil, WrapClassifiedError(fmt.Errorf("chat completions: api error: %s (%s)", chatResp.Error.Message, chatResp.Error.Type), 0, raw)
		}
		if chatResp.Error.Code != nil && chatResp.Error.Code != "" && chatResp.Error.Code != float64(0) {
			return nil, WrapClassifiedError(fmt.Errorf("chat completions: api error: %s (code %v)", chatResp.Error.Message, chatResp.Error.Code), 0, raw)
		}
		return nil, WrapClassifiedError(fmt.Errorf("chat completions: api error: %s", chatResp.Error.Message), 0, raw)
	}
	if len(chatResp.Choices) == 0 {
		return nil, fmt.Errorf("chat completions: empty choices returned")
	}

	choice := chatResp.Choices[0]
	if choice.FinishReason == "error" {
		return nil, fmt.Errorf("chat completions: upstream finished with error")
	}
	reasoning := choice.Message.ReasoningContent
	if reasoning == "" {
		reasoning = choice.Message.Reasoning
	}
	msg := react.Message{
		Role:      react.RoleAssistant,
		Reasoning: reasoning,
	}
	if len(choice.Message.ReasoningDetails) > 0 {
		msg.ReasoningDetails = make([]json.RawMessage, len(choice.Message.ReasoningDetails))
		for i, rd := range choice.Message.ReasoningDetails {
			msg.ReasoningDetails[i] = append(json.RawMessage(nil), rd...)
		}
	}
	if choice.Message.Content != "" {
		msg.Content = []react.Part{react.TextPart(choice.Message.Content)}
	}
	for _, tc := range choice.Message.ToolCalls {
		args := strings.TrimSpace(tc.Function.Arguments)
		if args == "" {
			args = "{}"
		}
		msg.ToolCalls = append(msg.ToolCalls, react.ToolCall{
			ID:               tc.ID,
			Name:             tc.Function.Name,
			Arguments:        json.RawMessage(args),
			ThoughtSignature: tc.ExtraContent.thoughtSignature(),
		})
	}

	stopReason := MapFinishReason(choice.FinishReason)
	if len(msg.ToolCalls) > 0 && stopReason == react.StopEnd {
		stopReason = react.StopToolCall
	}

	return &react.Response{
		Message:    msg,
		Reasoning:  reasoning,
		StopReason: stopReason,
		Usage:      chatResp.Usage.toUsage(),
	}, nil
}

// StreamChatCompletions parses an SSE stream of /chat/completions chunks and yields react.StreamEvents.
func StreamChatCompletions(ctx context.Context, r io.Reader) iter.Seq2[react.StreamEvent, error] {
	return StreamChatCompletionsEvents(ctx, ReadSSE(r))
}

// StreamChatCompletionsEvents parses a sequence of SSEEvents from /chat/completions and yields react.StreamEvents.
func StreamChatCompletionsEvents(ctx context.Context, events iter.Seq2[SSEEvent, error]) iter.Seq2[react.StreamEvent, error] {
	return func(yield func(react.StreamEvent, error) bool) {
		seenTools := make(map[int]bool)
		var (
			finishedCleanly bool
			pendingStop     react.StopReason
			doneYielded     bool
		)
		emitDone := func() bool {
			if doneYielded || !finishedCleanly {
				return true
			}
			doneYielded = true
			return yield(react.StreamEvent{
				Type:       react.StreamDone,
				StopReason: pendingStop,
			}, nil)
		}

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
			if sse.Data == "[DONE]" {
				emitDone()
				return
			}
			if err := CheckSSEError(sse, "provider stream error"); err != nil {
				yield(react.StreamEvent{}, err)
				return
			}

			var chunk ChatCompletionChunk
			if err := json.Unmarshal([]byte(sse.Data), &chunk); err != nil {
				if s := strings.TrimSpace(sse.Data); s != "" && !strings.HasPrefix(s, ":") {
					yield(react.StreamEvent{}, fmt.Errorf("provider stream invalid json: %w: %s", err, s))
					return
				}
				continue
			}
			if chunk.Usage != nil {
				u := chunk.Usage.toUsage()
				if !yield(react.StreamEvent{Type: react.StreamUsage, Usage: &u}, nil) {
					return
				}
			}
			if len(chunk.Choices) == 0 {
				continue
			}

			choice := chunk.Choices[0]
			reasoningDelta := choice.Delta.ReasoningContent
			if reasoningDelta == "" {
				reasoningDelta = choice.Delta.Reasoning
			}
			if reasoningDelta != "" || len(choice.Delta.ReasoningDetails) > 0 {
				if !yield(react.StreamEvent{
					Type:             react.StreamReasoningDelta,
					Text:             reasoningDelta,
					ReasoningDetails: choice.Delta.ReasoningDetails,
				}, nil) {
					return
				}
			}
			if choice.Delta.Content != "" {
				if !yield(react.StreamEvent{Type: react.StreamTextDelta, Text: choice.Delta.Content}, nil) {
					return
				}
			}
			for _, tc := range choice.Delta.ToolCalls {
				idx := tc.Index
				sig := tc.ExtraContent.thoughtSignature()
				if !seenTools[idx] {
					if tc.ID == "" && tc.Function.Name == "" && tc.Function.Arguments == "" && sig == "" {
						continue
					}
					seenTools[idx] = true
					if !yield(react.StreamEvent{
						Type:       react.StreamToolCallStart,
						Index:      idx,
						ToolCallID: tc.ID,
						ToolName:   tc.Function.Name,
						Signature:  sig,
						ArgsDelta:  tc.Function.Arguments,
					}, nil) {
						return
					}
				} else if tc.Function.Arguments != "" || sig != "" {
					if !yield(react.StreamEvent{
						Type:      react.StreamToolCallDelta,
						Index:     idx,
						Signature: sig,
						ArgsDelta: tc.Function.Arguments,
					}, nil) {
						return
					}
				}
			}
			if choice.FinishReason != "" {
				if choice.FinishReason == "error" {
					yield(react.StreamEvent{}, fmt.Errorf("provider stream error: upstream finished with error"))
					return
				}
				finishedCleanly = true
				stopReason := MapFinishReason(choice.FinishReason)
				if len(seenTools) > 0 && stopReason == react.StopEnd {
					stopReason = react.StopToolCall
				}
				pendingStop = stopReason
			}
		}

		if finishedCleanly {
			emitDone()
			return
		}
		if cerr := ctx.Err(); cerr != nil {
			yield(react.StreamEvent{}, cerr)
			return
		}
		yield(react.StreamEvent{}, io.ErrUnexpectedEOF)
	}
}
