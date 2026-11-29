package provider

import (
	"context"
	"encoding/json"
	"errors"
	"io"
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
