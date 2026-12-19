package provider

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"strings"

	"github.com/gosolu/react"
)

// BuildResponsesRequestBody creates a request payload for the Responses API.
// See: https://developers.openai.com/api/reference/resources/responses/methods/create
func BuildResponsesRequestBody(req *react.Request, stream bool) map[string]any {
	body := make(map[string]any)
	maps.Copy(body, req.Extra)

	body["model"] = req.Model
	if stream {
		body["stream"] = true
	}
	if req.MaxTokens > 0 {
		body["max_output_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.ReasoningEffort != "" && body["reasoning"] == nil {
		body["reasoning"] = map[string]any{"effort": string(req.ReasoningEffort)}
	}
	if req.System != "" {
		body["instructions"] = req.System
	}
	if req.ResponseFormat != nil && body["text"] == nil {
		body["text"] = map[string]any{
			"format": buildResponsesTextFormat(req.ResponseFormat),
		}
	}

	var input []any
	for _, m := range req.Messages {
		switch m.Role {
		case react.RoleSystem:
			input = append(input, map[string]any{
				"role":    "system",
				"content": m.Text(),
			})
		case react.RoleUser:
			input = append(input, map[string]any{
				"role":    "user",
				"content": buildResponsesPartsContent(m),
			})
		case react.RoleAssistant:
			if m.Text() != "" || len(m.ToolCalls) == 0 {
				input = append(input, map[string]any{
					"type": "message",
					"role": "assistant",
					"content": []map[string]any{
						{"type": "output_text", "text": m.Text()},
					},
				})
			}
			for _, tc := range m.ToolCalls {
				input = append(input, map[string]any{
					"type":      "function_call",
					"call_id":   tc.ID,
					"name":      tc.Name,
					"arguments": string(tc.Arguments),
				})
			}
		case react.RoleTool:
			input = append(input, map[string]any{
				"type":    "function_call_output",
				"call_id": m.ToolCallID,
				"output":  buildResponsesToolOutput(m),
			})
		}
	}
	body["input"] = input

	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, map[string]any{
				"type":        "function",
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.InputSchema,
			})
		}
		body["tools"] = tools

		if req.ToolChoice != "" {
			switch req.ToolChoice {
			case react.ToolChoiceAuto, react.ToolChoiceNone, react.ToolChoiceRequired:
				body["tool_choice"] = req.ToolChoice
			default:
				body["tool_choice"] = map[string]any{
					"type": "function",
					"name": req.ToolChoice,
				}
			}
		}
	}

	return body
}

func buildResponsesTextFormat(rf *react.ResponseFormat) map[string]any {
	typ := rf.Type
	if typ == "" && len(rf.Schema) > 0 {
		typ = "json_schema"
	}
	if typ == "json_schema" && len(rf.Schema) > 0 {
		name := rf.Name
		if name == "" {
			name = "response"
		}
		out := map[string]any{
			"type": "json_schema",
			"name": name,
		}
		if rf.Description != "" {
			out["description"] = rf.Description
		}
		if rf.Strict != nil {
			out["strict"] = *rf.Strict
		}
		var schema map[string]any
		if json.Unmarshal(rf.Schema, &schema) == nil {
			if rf.Strict != nil && *rf.Strict {
				NormalizeStrictSchema(schema, true)
			}
			out["schema"] = schema
		} else {
			out["schema"] = rf.Schema
		}
		return out
	}
	if typ == "" {
		typ = "json_object"
	}
	return map[string]any{"type": typ}
}

func buildResponsesPartsContent(m react.Message) any {
	if !HasImageParts(m.Content) {
		return m.Text()
	}

	parts := make([]map[string]any, 0, len(m.Content))
	for _, part := range m.Content {
		switch part.Type {
		case react.PartText:
			parts = append(parts, map[string]any{
				"type": "input_text",
				"text": part.Text,
			})
		case react.PartImage:
			parts = append(parts, map[string]any{
				"type":      "input_image",
				"image_url": ResolveImageURL(part),
			})
		}
	}
	return parts
}

func buildResponsesToolOutput(m react.Message) string {
	if !HasImageParts(m.Content) {
		return m.Text()
	}
	var b strings.Builder
	for _, part := range m.Content {
		switch part.Type {
		case react.PartText:
			if part.Text != "" {
				if b.Len() > 0 {
					b.WriteByte('\n')
				}
				b.WriteString(part.Text)
			}
		case react.PartImage:
			if url := ResolveImageURL(part); url != "" {
				if b.Len() > 0 {
					b.WriteByte('\n')
				}
				b.WriteString(url)
			}
		}
	}
	return b.String()
}

// ResponsesError describes an error object inside a Responses API envelope.
type ResponsesError struct {
	Code    any    `json:"code"`
	Message string `json:"message"`
	Type    string `json:"type"`
}

// ResponsesResponseEnvelope represents the top-level Response object from /responses.
type ResponsesResponseEnvelope struct {
	ID                string                      `json:"id"`
	Status            string                      `json:"status"`
	Error             *ResponsesError             `json:"error"`
	Output            []ResponsesOutputItem       `json:"output"`
	OutputText        string                      `json:"output_text"`
	IncompleteDetails *ResponsesIncompleteDetails `json:"incomplete_details"`
	Usage             *ResponsesUsage             `json:"usage"`
}

// ResponsesOutputItem is an item within Response.Output.
type ResponsesOutputItem struct {
	Type    string `json:"type"`
	ID      string `json:"id"`
	Role    string `json:"role"`
	Status  string `json:"status"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	// For type == "function_call"
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	// For type == "reasoning"
	Summary []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"summary"`
}

// ResponsesIncompleteDetails describes why a response did not complete normally.
type ResponsesIncompleteDetails struct {
	Reason string `json:"reason"`
}

// ResponsesUsage contains token usage details.
type ResponsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	TotalTokens        int `json:"total_tokens"`
	InputTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

func (u *ResponsesUsage) toUsage() react.Usage {
	if u == nil {
		return react.Usage{}
	}
	var cached int
	if u.InputTokensDetails != nil {
		cached = u.InputTokensDetails.CachedTokens
	}
	return react.Usage{
		InputTokens:     u.InputTokens,
		OutputTokens:    u.OutputTokens,
		CacheReadTokens: cached,
	}
}

func mapResponsesStopReason(hasToolCalls bool, inc *ResponsesIncompleteDetails) react.StopReason {
	if hasToolCalls {
		return react.StopToolCall
	}
	if inc != nil {
		switch inc.Reason {
		case "max_output_tokens", "length":
			return react.StopLength
		case "content_filter":
			return react.StopContentFilter
		default:
			return react.StopOther
		}
	}
	return react.StopEnd
}

// ParseResponsesResponse decodes a JSON response body into a *react.Response.
func ParseResponsesResponse(r io.Reader) (*react.Response, error) {
	var env ResponsesResponseEnvelope
	if err := DecodeJSONBody(r, &env); err != nil {
		return nil, fmt.Errorf("responses: decode response: %w", err)
	}
	if env.Error != nil && env.Error.Message != "" {
		raw := fmt.Sprintf("%s %v", env.Error.Message, env.Error.Code)
		if env.Error.Code != nil && env.Error.Code != "" {
			return nil, WrapClassifiedError(fmt.Errorf("responses: api error: %s (code %v)", env.Error.Message, env.Error.Code), 0, raw)
		}
		return nil, WrapClassifiedError(fmt.Errorf("responses: api error: %s", env.Error.Message), 0, raw)
	}
	if env.Status == "failed" {
		return nil, fmt.Errorf("responses: response failed")
	}

	msg := react.Message{Role: react.RoleAssistant}
	var textBuilder, reasoningBuilder strings.Builder

	for _, item := range env.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				if part.Type == "output_text" || part.Text != "" {
					textBuilder.WriteString(part.Text)
				}
			}
		case "function_call":
			callID := item.CallID
			if callID == "" {
				callID = item.ID
			}
			args := strings.TrimSpace(item.Arguments)
			if args == "" {
				args = "{}"
			}
			msg.ToolCalls = append(msg.ToolCalls, react.ToolCall{
				ID:        callID,
				Name:      item.Name,
				Arguments: json.RawMessage(args),
			})
		case "reasoning":
			for _, part := range item.Content {
				if part.Type == "reasoning_text" || part.Text != "" {
					reasoningBuilder.WriteString(part.Text)
				}
			}
			if reasoningBuilder.Len() == 0 {
				for _, part := range item.Summary {
					if part.Type == "summary_text" || part.Text != "" {
						reasoningBuilder.WriteString(part.Text)
					}
				}
			}
		}
	}

	text := textBuilder.String()
	if text == "" && env.OutputText != "" {
		text = env.OutputText
	}
	if text != "" {
		msg.Content = []react.Part{react.TextPart(text)}
	}
	msg.Reasoning = reasoningBuilder.String()

	return &react.Response{
		Message:    msg,
		Reasoning:  msg.Reasoning,
		StopReason: mapResponsesStopReason(len(msg.ToolCalls) > 0, env.IncompleteDetails),
		Usage:      env.Usage.toUsage(),
	}, nil
}

// StreamResponses parses an SSE stream from the Responses API and yields react.StreamEvents.
func StreamResponses(ctx context.Context, r io.Reader) iter.Seq2[react.StreamEvent, error] {
	return StreamResponsesEvents(ctx, ReadSSE(r))
}

// StreamResponsesEvents parses a sequence of SSEEvents from the Responses API and yields react.StreamEvents.
func StreamResponsesEvents(ctx context.Context, events iter.Seq2[SSEEvent, error]) iter.Seq2[react.StreamEvent, error] {
	return func(yield func(react.StreamEvent, error) bool) {
		var toolCallSeen, finishedCleanly bool
		toolArgsSeen := make(map[int]bool)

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
				return
			}
			if err := CheckSSEError(sse, "provider stream error"); err != nil {
				yield(react.StreamEvent{}, err)
				return
			}

			var base struct {
				Type        string `json:"type"`
				OutputIndex int    `json:"output_index"`
				Delta       string `json:"delta"`
				Arguments   string `json:"arguments"`
				Item        *struct {
					ID        string `json:"id"`
					Type      string `json:"type"`
					CallID    string `json:"call_id"`
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"item"`
				Response *ResponsesResponseEnvelope `json:"response"`
			}
			if err := json.Unmarshal([]byte(sse.Data), &base); err != nil {
				if s := strings.TrimSpace(sse.Data); s != "" && !strings.HasPrefix(s, ":") {
					yield(react.StreamEvent{}, fmt.Errorf("provider stream invalid json: %w: %s", err, s))
					return
				}
				continue
			}

			eventType := sse.Event
			if eventType == "" || eventType == "message" {
				eventType = base.Type
			}

			switch eventType {
			case "error", "response.failed":
				yield(react.StreamEvent{}, WrapClassifiedError(fmt.Errorf("provider stream error: %s", sse.Data), 0, sse.Data))
				return

			case "response.output_text.delta":
				if base.Delta != "" {
					if !yield(react.StreamEvent{Type: react.StreamTextDelta, Text: base.Delta}, nil) {
						return
					}
				}

			case "response.reasoning_text.delta", "response.reasoning.delta", "response.reasoning_summary_text.delta":
				if base.Delta != "" {
					if !yield(react.StreamEvent{Type: react.StreamReasoningDelta, Text: base.Delta}, nil) {
						return
					}
				}

			case "response.output_item.added":
				if base.Item != nil && base.Item.Type == "function_call" {
					toolCallSeen = true
					callID := base.Item.CallID
					if callID == "" {
						callID = base.Item.ID
					}
					if base.Item.Arguments != "" {
						toolArgsSeen[base.OutputIndex] = true
					}
					if !yield(react.StreamEvent{
						Type:       react.StreamToolCallStart,
						Index:      base.OutputIndex,
						ToolCallID: callID,
						ToolName:   base.Item.Name,
						ArgsDelta:  base.Item.Arguments,
					}, nil) {
						return
					}
				}

			case "response.function_call_arguments.delta":
				toolCallSeen = true
				if base.Delta != "" {
					toolArgsSeen[base.OutputIndex] = true
					if !yield(react.StreamEvent{
						Type:      react.StreamToolCallDelta,
						Index:     base.OutputIndex,
						ArgsDelta: base.Delta,
					}, nil) {
						return
					}
				}

			case "response.function_call_arguments.done":
				toolCallSeen = true
				if base.Arguments != "" && !toolArgsSeen[base.OutputIndex] {
					toolArgsSeen[base.OutputIndex] = true
					if !yield(react.StreamEvent{
						Type:      react.StreamToolCallDelta,
						Index:     base.OutputIndex,
						ArgsDelta: base.Arguments,
					}, nil) {
						return
					}
				}

			case "response.completed", "response.done", "response.incomplete":
				finishedCleanly = true
				var inc *ResponsesIncompleteDetails
				if base.Response != nil {
					if base.Response.Usage != nil {
						u := base.Response.Usage.toUsage()
						if !yield(react.StreamEvent{Type: react.StreamUsage, Usage: &u}, nil) {
							return
						}
					}
					inc = base.Response.IncompleteDetails
				}
				if eventType == "response.incomplete" && inc == nil {
					inc = &ResponsesIncompleteDetails{Reason: "incomplete"}
				}
				stopReason := mapResponsesStopReason(toolCallSeen, inc)
				if !yield(react.StreamEvent{Type: react.StreamDone, StopReason: stopReason}, nil) {
					return
				}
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
