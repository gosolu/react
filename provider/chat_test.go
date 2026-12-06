package provider

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"iter"
	"slices"
	"strings"
	"testing"

	"github.com/gosolu/react"
)

func TestStreamChatCompletions_Success(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Hello"}}]}

data: {"choices":[{"delta":{"content":" world!"}}]}

data: {"choices":[{"finish_reason":"stop"}]}

data: [DONE]
`
	var acc react.Accumulator
	for ev, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		acc.Add(ev)
	}
	resp := acc.Response()
	if resp.Message.Text() != "Hello world!" {
		t.Fatalf("got text %q, want 'Hello world!'", resp.Message.Text())
	}
	if resp.StopReason != react.StopEnd {
		t.Fatalf("got stop reason %q, want %q", resp.StopReason, react.StopEnd)
	}
}

func TestStreamChatCompletions_MidStreamErrorPayload(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Partial"}}]}

data: {"error":{"message":"Server overloaded","type":"server_error","code":503}}
`
	var errFound error
	var textParts []string
	for ev, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			errFound = err
			break
		}
		if ev.Type == react.StreamTextDelta {
			textParts = append(textParts, ev.Text)
		}
	}

	if errFound == nil {
		t.Fatal("expected mid-stream error, got nil")
	}
	if !strings.Contains(errFound.Error(), "Server overloaded") {
		t.Fatalf("expected 'Server overloaded' in error, got %v", errFound)
	}
	if strings.Join(textParts, "") != "Partial" {
		t.Fatalf("expected 'Partial' before error, got %v", textParts)
	}
}

func TestStreamChatCompletions_EventError(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Hello"}}]}

event: error
data: {"message":"Rate limit exceeded"}
`
	var errFound error
	for _, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			errFound = err
			break
		}
	}

	if errFound == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(errFound.Error(), "Rate limit exceeded") {
		t.Fatalf("expected rate limit error, got %v", errFound)
	}
}

func TestStreamChatCompletions_UnexpectedEOF(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Unfinished sentence"}}]}
`
	var errFound error
	for _, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			errFound = err
			break
		}
	}

	if errFound == nil {
		t.Fatal("expected io.ErrUnexpectedEOF, got nil")
	}
	if !errors.Is(errFound, io.ErrUnexpectedEOF) {
		t.Fatalf("expected io.ErrUnexpectedEOF, got %v", errFound)
	}
}

func TestStreamChatCompletions_InvalidJSON(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Hello"}}]}

data: <html>502 Bad Gateway</html>
`
	var errFound error
	for _, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			errFound = err
			break
		}
	}

	if errFound == nil {
		t.Fatal("expected invalid json error, got nil")
	}
	if !strings.Contains(errFound.Error(), "invalid json") {
		t.Fatalf("expected 'invalid json' in error, got %v", errFound)
	}
}

func TestBuildChatCompletionsStrictSchemaOptionalFields(t *testing.T) {
	type Nested struct {
		Note string `json:"note,omitempty"`
	}
	type Resp struct {
		Answer   string  `json:"answer"`
		Hint     *string `json:"hint"`
		Priority string  `json:"priority,omitempty" enum:"low,high" desc:"priority level"`
		Nested   Nested  `json:"nested,omitempty"`
	}
	strict := true
	body := BuildChatCompletionsRequestBody(&react.Request{
		Model:    "gpt-4o",
		Messages: []react.Message{react.UserText("hi")},
		ResponseFormat: &react.ResponseFormat{
			Type:   "json_schema",
			Name:   "Resp",
			Schema: react.SchemaFor[Resp](),
			Strict: &strict,
		},
	}, false)

	rf := body["response_format"].(map[string]any)
	js := rf["json_schema"].(map[string]any)
	schema := js["schema"].(map[string]any)
	if schema["additionalProperties"] != false {
		t.Fatalf("expected additionalProperties: false, got %+v", schema)
	}
	reqFields := schema["required"].([]string)
	for _, want := range []string{"answer", "hint", "priority", "nested"} {
		if !slices.Contains(reqFields, want) {
			t.Fatalf("expected %q in strict required list %v", want, reqFields)
		}
	}
	props := schema["properties"].(map[string]any)
	hint := props["hint"].(map[string]any)
	hintTypes, ok := hint["type"].([]any)
	if !ok || !slices.Contains(hintTypes, any("null")) {
		t.Fatalf("expected optional hint to be nullable, got %+v", hint)
	}
	prio := props["priority"].(map[string]any)
	if _, ok := prio["anyOf"].([]any); !ok {
		t.Fatalf("expected optional enum priority to wrap in anyOf with null, got %+v", prio)
	}
	nested := props["nested"].(map[string]any)
	if nested["additionalProperties"] != false {
		t.Fatalf("expected nested object additionalProperties: false, got %+v", nested)
	}
}

func TestParseChatCompletionsEmptyArguments(t *testing.T) {
	payload := `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"ping","arguments":""}}]},"finish_reason":"tool_calls"}]}`
	resp, err := ParseChatCompletionsResponse(strings.NewReader(payload))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if string(resp.Message.ToolCalls[0].Arguments) != "{}" || !json.Valid(resp.Message.ToolCalls[0].Arguments) {
		t.Fatalf("expected valid empty JSON object arguments, got %q", string(resp.Message.ToolCalls[0].Arguments))
	}
}

func TestBuildChatCompletionsReasoningEffortAndDetails(t *testing.T) {
	detail := json.RawMessage(`{"type":"reasoning.text","text":"step 1","signature":"sig"}`)
	body := BuildChatCompletionsRequestBody(&react.Request{
		Model:           "o3-mini",
		ReasoningEffort: react.ReasoningEffortHigh,
		Messages: []react.Message{
			react.UserText("solve"),
			{
				Role:             react.RoleAssistant,
				Reasoning:        "step 1",
				ReasoningDetails: []json.RawMessage{detail},
				ToolCalls:        []react.ToolCall{{ID: "c1", Name: "calc", Arguments: json.RawMessage(`{}`)}},
			},
			react.ToolResultMessage("c1", "calc", []react.Part{react.TextPart("ok")}, false),
		},
	}, false)

	if body["reasoning_effort"] != "high" {
		t.Fatalf("reasoning_effort = %v, want high", body["reasoning_effort"])
	}
	msgs := body["messages"].([]map[string]any)
	asst := msgs[1]
	details, ok := asst["reasoning_details"].([]json.RawMessage)
	if !ok || len(details) != 1 || string(details[0]) != string(detail) {
		t.Fatalf("assistant reasoning_details = %#v", asst["reasoning_details"])
	}

	// Extra["reasoning"] suppresses top-level reasoning_effort.
	bodyWithExtra := BuildChatCompletionsRequestBody(&react.Request{
		Model:           "o3-mini",
		ReasoningEffort: react.ReasoningEffortHigh,
		Extra:           map[string]any{"reasoning": map[string]any{"max_tokens": 1024}},
		Messages:        []react.Message{react.UserText("solve")},
	}, false)
	if _, exists := bodyWithExtra["reasoning_effort"]; exists {
		t.Fatalf("expected reasoning_effort omitted when Extra[reasoning] is set: %+v", bodyWithExtra)
	}
}

func TestParseChatCompletionsErrorsReasoningAndCacheWrite(t *testing.T) {
	if _, err := ParseChatCompletionsResponse(strings.NewReader(`{"error":{"code":503,"message":"upstream error"}}`)); err == nil || !strings.Contains(err.Error(), "upstream error") {
		t.Fatalf("expected upstream error, got %v", err)
	}
	if _, err := ParseChatCompletionsResponse(strings.NewReader(`{"choices":[{"message":{"content":"partial"},"finish_reason":"error"}]}`)); err == nil || !strings.Contains(err.Error(), "upstream finished with error") {
		t.Fatalf("expected upstream finished with error, got %v", err)
	}

	payload := `{
		"choices":[{"message":{"content":"done","reasoning":"thought"},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":50,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":20,"cache_write_tokens":15}}
	}`
	resp, err := ParseChatCompletionsResponse(strings.NewReader(payload))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Reasoning != "thought" || resp.Message.Reasoning != "thought" {
		t.Fatalf("reasoning = %q / %q", resp.Reasoning, resp.Message.Reasoning)
	}
	if resp.Usage.CacheReadTokens != 20 || resp.Usage.CacheWriteTokens != 15 {
		t.Fatalf("unexpected cache usage: %+v", resp.Usage)
	}
}

func TestStreamChatCompletions_FinishReasonError(t *testing.T) {
	sseData := `data: {"choices":[{"delta":{"content":"Partial"}}]}

data: {"choices":[{"delta":{},"finish_reason":"error"}]}
`
	var errFound error
	for _, err := range StreamChatCompletions(context.Background(), strings.NewReader(sseData)) {
		if err != nil {
			errFound = err
			break
		}
	}
	if errFound == nil || !strings.Contains(errFound.Error(), "upstream finished with error") {
		t.Fatalf("expected upstream finished with error, got %v", errFound)
	}
}

func TestChatRequestSchemaParseAndStreamEdgeCases(t *testing.T) {
	temp := 0.3
	req := &react.Request{
		Model:       "gpt-4o",
		System:      "sys top",
		MaxTokens:   128,
		Temperature: &temp,
		Messages: []react.Message{
			react.SystemText("sys inline"),
			react.UserText("hi"),
		},
		Tools: []react.ToolSpec{
			{Name: "calc", Description: "calc", InputSchema: json.RawMessage(`{"type":"object"}`)},
		},
		ToolChoice: react.ToolChoiceRequired,
	}
	body := BuildChatCompletionsRequestBody(req, false)
	if body["max_tokens"] != 128 || body["temperature"] != 0.3 || body["tool_choice"] != react.ToolChoiceRequired {
		t.Fatalf("unexpected chat request fields: %+v", body)
	}
	req.ToolChoice = "calc"
	bodyNamed := BuildChatCompletionsRequestBody(req, false)
	tcMap := bodyNamed["tool_choice"].(map[string]any)
	if tcMap["type"] != "function" {
		t.Fatalf("expected named function tool_choice, got %+v", tcMap)
	}

	// buildChatResponseFormat variants
	strict := true
	rf1 := buildChatResponseFormat(&react.ResponseFormat{
		Schema:      json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`),
		Description: "desc",
		Strict:      &strict,
	})
	js1 := rf1["json_schema"].(map[string]any)
	if js1["name"] != "response" || js1["description"] != "desc" {
		t.Fatalf("unexpected inferred json_schema: %+v", rf1)
	}
	rfBad := buildChatResponseFormat(&react.ResponseFormat{Type: "json_schema", Schema: json.RawMessage(`{bad`)})
	if rfBad["type"] != "json_schema" {
		t.Fatalf("unexpected invalid schema fallback: %+v", rfBad)
	}
	rfEmpty := buildChatResponseFormat(&react.ResponseFormat{})
	if rfEmpty["type"] != "json_object" {
		t.Fatalf("expected default json_object, got %+v", rfEmpty)
	}

	// NormalizeStrictSchema, isObjectSchema, makeNullableSchema edge cases
	NormalizeStrictSchema(nil, true)
	schema := map[string]any{
		"type":     []any{"object", "null"},
		"required": []string{"req1"},
		"properties": map[string]any{
			"req1":      map[string]any{"type": "string"},
			"notAMap":   "ignored",
			"refField":  map[string]any{"$ref": "#/$defs/Item"},
			"anyNoNull": map[string]any{"anyOf": []any{map[string]any{"type": "string"}}},
			"anyNull":   map[string]any{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "null"}}},
			"arrNoNull": map[string]any{"type": []any{"string"}},
			"arrNull":   map[string]any{"type": []any{"string", "null"}},
			"listField": map[string]any{"type": "array", "items": map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "integer"}}}},
		},
		"anyOf": []any{map[string]any{"type": "object", "properties": map[string]any{"y": map[string]any{"type": "boolean"}}}},
		"$defs": map[string]any{
			"Item": map[string]any{"type": "object", "properties": map[string]any{"id": map[string]any{"type": "string"}}},
		},
	}
	NormalizeStrictSchema(schema, true)
	if schema["additionalProperties"] != false {
		t.Fatalf("expected additionalProperties=false on array-typed object schema: %+v", schema)
	}
	if makeNullableSchema(nil) != nil {
		t.Fatal("expected nil for makeNullableSchema(nil)")
	}
	if isObjectSchema(map[string]any{"type": 123}) {
		t.Fatal("expected false for non-string/non-slice type")
	}

	// toUsage nil
	var nilUsage *chatUsageWire
	if u := nilUsage.toUsage(); u.Total() != 0 {
		t.Fatalf("nil toUsage = %+v", u)
	}

	// ParseChatCompletionsResponse error paths
	if _, err := ParseChatCompletionsResponse(strings.NewReader("{bad")); err == nil {
		t.Fatal("expected decode error")
	}
	if _, err := ParseChatCompletionsResponse(strings.NewReader(`{"error":{"message":"rate limit","type":"rate_limit_error"}}`)); err == nil || !strings.Contains(err.Error(), "rate_limit_error") {
		t.Fatalf("expected typed error, got %v", err)
	}
	if _, err := ParseChatCompletionsResponse(strings.NewReader(`{"error":{"message":"plain err"}}`)); err == nil || !strings.Contains(err.Error(), "plain err") {
		t.Fatalf("expected plain error, got %v", err)
	}
	if _, err := ParseChatCompletionsResponse(strings.NewReader(`{"choices":[]}`)); err == nil || !strings.Contains(err.Error(), "empty choices") {
		t.Fatalf("expected empty choices error, got %v", err)
	}

	// StreamChatCompletionsEvents: upstream error, comment data skipped, empty tool delta skipped, StopEnd->StopToolCall coercion, early consumer break
	errEvents := iter.Seq2[SSEEvent, error](func(yield func(SSEEvent, error) bool) {
		yield(SSEEvent{}, errors.New("upstream broke"))
	})
	var gotErr error
	for _, err := range StreamChatCompletionsEvents(context.Background(), errEvents) {
		gotErr = err
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "upstream broke") {
		t.Fatalf("expected upstream error, got %v", gotErr)
	}

	sse := `data: :keepalive

data: {"usage":{"prompt_tokens":1,"completion_tokens":2}}

data: {"choices":[{"delta":{"reasoning":"r","content":"hi","tool_calls":[{"index":0},{"index":0,"id":"c1","function":{"name":"fn","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":""},"extra_content":{"google":{"thought_signature":"sig"}}}]}}]}

data: {"choices":[{"finish_reason":"stop"}]}
`
	var acc react.Accumulator
	for ev, err := range StreamChatCompletions(context.Background(), strings.NewReader(sse)) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		acc.Add(ev)
	}
	if acc.Response().StopReason != react.StopToolCall {
		t.Fatalf("expected StopToolCall coercion, got %q", acc.Response().StopReason)
	}

	// Early break at each event
	for stopAfter := 1; stopAfter <= 6; stopAfter++ {
		n := 0
		for range StreamChatCompletions(context.Background(), strings.NewReader(sse)) {
			n++
			if n >= stopAfter {
				break
			}
		}
	}
}

func TestStreamChatCompletionsUsageBeforeDoneAndCtxErr(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hi"}}]}`,
		``,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`,
		``,
		`data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var order []react.StreamEventType
	for ev, err := range StreamChatCompletions(context.Background(), strings.NewReader(sse)) {
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		order = append(order, ev.Type)
	}
	if len(order) != 3 || order[0] != react.StreamTextDelta || order[1] != react.StreamUsage || order[2] != react.StreamDone {
		t.Fatalf("expected [TextDelta, Usage, Done], got %v", order)
	}

	// Canceled context must yield ctx.Err() instead of silently succeeding
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	var gotErr error
	for _, err := range StreamChatCompletions(cctx, strings.NewReader(`data: {"choices":[{"delta":{"content":"partial"}}]}`+"\n\n")) {
		if err != nil {
			gotErr = err
		}
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Fatalf("expected context.Canceled from canceled stream, got %v", gotErr)
	}
}
