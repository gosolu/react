package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
)

func TestOpenRouterHeadersAndPrecedence(t *testing.T) {
	var capturedHeader http.Header
	var capturedPath string

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedHeader = r.Header.Clone()
		capturedPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer ts.Close()

	p := New(
		provider.Config{
			APIKey:  "or-test-key",
			BaseURL: ts.URL,
			ExtraHeader: map[string]string{
				HeaderTitle: "Overridden App",
			},
		},
		WithReferer("https://example.com/app"),
		WithTitle("Default App"),
		WithCategories("cli-agent", " ", "programming"),
	)

	if p.Name() != "openrouter" {
		t.Fatalf("Name() = %q, want openrouter", p.Name())
	}

	_, err := p.Generate(context.Background(), &react.Request{
		Model:    ModelAuto,
		Messages: []react.Message{react.UserText("hi")},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if capturedPath != "/chat/completions" {
		t.Errorf("path = %q, want /chat/completions", capturedPath)
	}
	if got := capturedHeader.Get("Authorization"); got != "Bearer or-test-key" {
		t.Errorf("Authorization = %q, want Bearer or-test-key", got)
	}
	if got := capturedHeader.Get(HeaderReferer); got != "https://example.com/app" {
		t.Errorf("%s = %q, want https://example.com/app", HeaderReferer, got)
	}
	if got := capturedHeader.Get(HeaderTitle); got != "Overridden App" {
		t.Errorf("%s = %q, want Overridden App (ExtraHeader override)", HeaderTitle, got)
	}
	if got := capturedHeader.Get(HeaderCategories); got != "cli-agent,programming" {
		t.Errorf("%s = %q, want cli-agent,programming", HeaderCategories, got)
	}
}

func TestOpenRouterGenerate(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("path = %q, want /chat/completions", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"choices": [{
				"message": {
					"role": "assistant",
					"content": "Checking weather now.",
					"reasoning": "The user wants weather, so I should call get_weather.",
					"tool_calls": [{
						"id": "call_or_1",
						"type": "function",
						"function": {
							"name": "get_weather",
							"arguments": "{\"city\":\"Tokyo\"}"
						}
					}]
				},
				"finish_reason": "tool_calls"
			}],
			"usage": {
				"prompt_tokens": 120,
				"completion_tokens": 45,
				"prompt_tokens_details": {
					"cached_tokens": 80,
					"cache_write_tokens": 40
				}
			}
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "or-key",
		BaseURL: ts.URL,
	})

	strict := true
	resp, err := p.Generate(context.Background(), &react.Request{
		Model:           "anthropic/claude-sonnet-4",
		Messages:        []react.Message{react.UserText("Weather in Tokyo?")},
		ReasoningEffort: react.ReasoningEffortMedium,
		ResponseFormat: &react.ResponseFormat{
			Type:   "json_schema",
			Name:   "weather_reply",
			Schema: json.RawMessage(`{"type":"object"}`),
			Strict: &strict,
		},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if got := capturedBody["reasoning_effort"]; got != "medium" {
		t.Errorf("reasoning_effort = %v, want medium", got)
	}
	if _, ok := capturedBody["response_format"].(map[string]any); !ok {
		t.Errorf("missing response_format in request: %+v", capturedBody)
	}
	if resp.Message.Text() != "Checking weather now." {
		t.Errorf("text = %q", resp.Message.Text())
	}
	if resp.Reasoning != "The user wants weather, so I should call get_weather." {
		t.Errorf("reasoning = %q", resp.Reasoning)
	}
	if resp.Message.Reasoning != resp.Reasoning {
		t.Errorf("Message.Reasoning = %q, want %q", resp.Message.Reasoning, resp.Reasoning)
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Name != "get_weather" {
		t.Fatalf("tool calls = %+v", resp.Message.ToolCalls)
	}
	if resp.StopReason != react.StopToolCall {
		t.Errorf("StopReason = %v, want StopToolCall", resp.StopReason)
	}
	if resp.Usage.InputTokens != 120 || resp.Usage.OutputTokens != 45 {
		t.Errorf("usage tokens = %+v", resp.Usage)
	}
	if resp.Usage.CacheReadTokens != 80 || resp.Usage.CacheWriteTokens != 40 {
		t.Errorf("cache tokens = read:%d write:%d, want 80/40", resp.Usage.CacheReadTokens, resp.Usage.CacheWriteTokens)
	}
}

func TestOpenRouterReasoningDetailsRoundTrip(t *testing.T) {
	var turn int
	var capturedTurn2 map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turn++
		w.Header().Set("Content-Type", "application/json")
		if turn == 1 {
			_, _ = fmt.Fprintln(w, `{
				"choices": [{
					"message": {
						"role": "assistant",
						"content": "",
						"reasoning": "Need to multiply 6 and 7.",
						"reasoning_details": [
							{
								"type": "reasoning.text",
								"id": "rs_1",
								"format": "anthropic-claude-v1",
								"index": 0,
								"text": "Need to multiply 6 and 7.",
								"signature": "sig_abc123"
							},
							{
								"type": "reasoning.encrypted",
								"id": "rs_2",
								"format": "openai-responses-v1",
								"index": 1,
								"data": "opaque_blob_xyz"
							}
						],
						"tool_calls": [{
							"id": "call_mul",
							"type": "function",
							"function": {
								"name": "multiply",
								"arguments": "{\"a\":6,\"b\":7}"
							}
						}]
					},
					"finish_reason": "tool_calls"
				}],
				"usage": {"prompt_tokens": 20, "completion_tokens": 15}
			}`)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&capturedTurn2); err != nil {
			t.Errorf("decode turn 2: %v", err)
		}
		_, _ = fmt.Fprintln(w, `{
			"choices": [{
				"message": {"role": "assistant", "content": "The product is 42."},
				"finish_reason": "stop"
			}],
			"usage": {"prompt_tokens": 40, "completion_tokens": 6}
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})

	resp1, err := p.Generate(context.Background(), &react.Request{
		Model:    "anthropic/claude-sonnet-4",
		Messages: []react.Message{react.UserText("What is 6 * 7?")},
	})
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	if len(resp1.Message.ReasoningDetails) != 2 {
		t.Fatalf("expected 2 reasoning_details blocks, got %d", len(resp1.Message.ReasoningDetails))
	}

	resp2, err := p.Generate(context.Background(), &react.Request{
		Model: "anthropic/claude-sonnet-4",
		Messages: []react.Message{
			react.UserText("What is 6 * 7?"),
			resp1.Message,
			{
				Role:       react.RoleTool,
				ToolCallID: "call_mul",
				Name:       "multiply",
				Content:    []react.Part{react.TextPart(`{"result":42}`)},
			},
		},
	})
	if err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	if resp2.Message.Text() != "The product is 42." {
		t.Fatalf("turn 2 text = %q", resp2.Message.Text())
	}

	msgs := capturedTurn2["messages"].([]any)
	asst := msgs[1].(map[string]any)
	details, ok := asst["reasoning_details"].([]any)
	if !ok || len(details) != 2 {
		t.Fatalf("expected 2 echoed reasoning_details in turn 2 assistant message, got %+v", asst["reasoning_details"])
	}
	b0 := details[0].(map[string]any)
	if b0["type"] != "reasoning.text" || b0["signature"] != "sig_abc123" || b0["text"] != "Need to multiply 6 and 7." {
		t.Errorf("block 0 mismatch: %+v", b0)
	}
	b1 := details[1].(map[string]any)
	if b1["type"] != "reasoning.encrypted" || b1["data"] != "opaque_blob_xyz" {
		t.Errorf("block 1 mismatch: %+v", b1)
	}
}

func TestOpenRouterExtraReasoningPrecedence(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer ts.Close()

	p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
	_, err := p.Generate(context.Background(), &react.Request{
		Model:           "anthropic/claude-sonnet-4",
		Messages:        []react.Message{react.UserText("hi")},
		ReasoningEffort: react.ReasoningEffortHigh,
		Extra: map[string]any{
			"reasoning": map[string]any{"max_tokens": 2048},
		},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if _, exists := capturedBody["reasoning_effort"]; exists {
		t.Errorf("expected reasoning_effort to be omitted when Extra[reasoning] is set, got %+v", capturedBody)
	}
	rObj, ok := capturedBody["reasoning"].(map[string]any)
	if !ok || rObj["max_tokens"] != float64(2048) {
		t.Errorf("unexpected reasoning object: %+v", capturedBody["reasoning"])
	}
}

func TestOpenRouterGenerateErrors(t *testing.T) {
	t.Run("http 200 error envelope", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintln(w, `{"error":{"code":502,"message":"Provider returned error"}}`)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		_, err := p.Generate(context.Background(), &react.Request{
			Model:    ModelAuto,
			Messages: []react.Message{react.UserText("hi")},
		})
		if err == nil || !strings.Contains(err.Error(), "Provider returned error") {
			t.Fatalf("expected error containing 'Provider returned error', got %v", err)
		}
	})

	t.Run("finish_reason error", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintln(w, `{"choices":[{"message":{"content":"partial"},"finish_reason":"error"}]}`)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		_, err := p.Generate(context.Background(), &react.Request{
			Model:    ModelAuto,
			Messages: []react.Message{react.UserText("hi")},
		})
		if err == nil || !strings.Contains(err.Error(), "upstream finished with error") {
			t.Fatalf("expected upstream finished with error, got %v", err)
		}
	})

	t.Run("http 402 api error provider name", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusPaymentRequired)
			_, _ = fmt.Fprintln(w, `{"error":{"message":"Insufficient credits"}}`)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		_, err := p.Generate(context.Background(), &react.Request{
			Model:    ModelAuto,
			Messages: []react.Message{react.UserText("hi")},
		})
		var apiErr *provider.APIError
		if !errors.As(err, &apiErr) {
			t.Fatalf("expected *provider.APIError, got %T: %v", err, err)
		}
		if apiErr.Provider != "openrouter" || apiErr.StatusCode != http.StatusPaymentRequired {
			t.Fatalf("unexpected APIError: %+v", apiErr)
		}
	})
}

func TestOpenRouterStream(t *testing.T) {
	sseData := `: OPENROUTER PROCESSING

data: {"choices":[{"delta":{"reasoning":"Step 1. ","reasoning_details":[{"type":"reasoning.text","id":"rs_1","format":"anthropic-claude-v1","index":0,"text":"Step 1. "}]}}]}

: OPENROUTER PROCESSING

data: {"choices":[{"delta":{"reasoning":"Step 2.","reasoning_details":[{"type":"reasoning.text","id":"rs_1","format":"anthropic-claude-v1","index":0,"text":"Step 2."}]}}]}

data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","id":"rs_1","format":"anthropic-claude-v1","index":0,"signature":"sig_final"}]}}]}

data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","id":"rs_2","format":"openai-responses-v1","index":1,"data":"enc_blob"}]}}]}

data: {"choices":[{"delta":{"content":"Calling tool."}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{\"id\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"99}"}}]}}]}

data: {"choices":[{"finish_reason":"tool_calls"}]}

data: {"usage":{"prompt_tokens":30,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":10,"cache_write_tokens":5}}}

data: [DONE]

`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(HeaderReferer) != "https://example.com" {
			t.Errorf("missing referer header: %q", r.Header.Get(HeaderReferer))
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL}, WithReferer("https://example.com"))

	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{
		Model:    "anthropic/claude-sonnet-4",
		Messages: []react.Message{react.UserText("hi")},
	}) {
		if err != nil {
			t.Fatalf("Stream error: %v", err)
		}
		acc.Add(ev)
	}

	resp := acc.Response()
	if resp.Message.Text() != "Calling tool." {
		t.Errorf("text = %q, want 'Calling tool.'", resp.Message.Text())
	}
	if resp.Reasoning != "Step 1. Step 2." {
		t.Errorf("reasoning = %q, want 'Step 1. Step 2.'", resp.Reasoning)
	}
	if len(resp.Message.ReasoningDetails) != 2 {
		t.Fatalf("expected 2 assembled reasoning_details blocks, got %d: %s", len(resp.Message.ReasoningDetails), resp.Message.ReasoningDetails)
	}

	var b0, b1 map[string]any
	if err := json.Unmarshal(resp.Message.ReasoningDetails[0], &b0); err != nil {
		t.Fatalf("unmarshal block 0: %v", err)
	}
	if b0["type"] != "reasoning.text" || b0["text"] != "Step 1. Step 2." || b0["signature"] != "sig_final" {
		t.Errorf("unexpected block 0: %+v", b0)
	}
	if err := json.Unmarshal(resp.Message.ReasoningDetails[1], &b1); err != nil {
		t.Fatalf("unmarshal block 1: %v", err)
	}
	if b1["type"] != "reasoning.encrypted" || b1["data"] != "enc_blob" {
		t.Errorf("unexpected block 1: %+v", b1)
	}

	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Name != "lookup" {
		t.Fatalf("tool calls = %+v", resp.Message.ToolCalls)
	}
	if string(resp.Message.ToolCalls[0].Arguments) != `{"id":99}` {
		t.Errorf("tool args = %s, want {\"id\":99}", string(resp.Message.ToolCalls[0].Arguments))
	}
	if resp.StopReason != react.StopToolCall {
		t.Errorf("StopReason = %v, want StopToolCall", resp.StopReason)
	}
	if resp.Usage.InputTokens != 30 || resp.Usage.OutputTokens != 12 || resp.Usage.CacheReadTokens != 10 || resp.Usage.CacheWriteTokens != 5 {
		t.Errorf("usage = %+v", resp.Usage)
	}
}

func TestOpenRouterStreamErrors(t *testing.T) {
	t.Run("mid-stream error payload", func(t *testing.T) {
		sseData := `data: {"choices":[{"delta":{"content":"partial"}}]}

data: {"error":{"code":500,"message":"upstream disconnect"}}

`
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, sseData)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		var streamErr error
		for _, err := range p.Stream(context.Background(), &react.Request{Model: ModelAuto}) {
			if err != nil {
				streamErr = err
				break
			}
		}
		if streamErr == nil || !strings.Contains(streamErr.Error(), "upstream disconnect") {
			t.Fatalf("expected error containing 'upstream disconnect', got %v", streamErr)
		}
	})

	t.Run("mid-stream finish_reason error", func(t *testing.T) {
		sseData := `data: {"choices":[{"delta":{"content":"partial"}}]}

data: {"choices":[{"delta":{},"finish_reason":"error"}]}

`
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, sseData)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		var streamErr error
		for _, err := range p.Stream(context.Background(), &react.Request{Model: ModelAuto}) {
			if err != nil {
				streamErr = err
				break
			}
		}
		if streamErr == nil || !strings.Contains(streamErr.Error(), "upstream finished with error") {
			t.Fatalf("expected error containing 'upstream finished with error', got %v", streamErr)
		}
	})
}

func TestOpenRouterResponsesGenerateAndStream(t *testing.T) {
	t.Run("generate", func(t *testing.T) {
		var capturedBody map[string]any
		var capturedHeader http.Header

		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/responses" {
				t.Errorf("path = %q, want /responses", r.URL.Path)
			}
			capturedHeader = r.Header.Clone()
			_ = json.NewDecoder(r.Body).Decode(&capturedBody)
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintln(w, `{
				"id": "resp_or_1",
				"status": "completed",
				"output": [
					{
						"type": "reasoning",
						"content": [{"type": "reasoning_text", "text": "Deep thought"}]
					},
					{
						"type": "message",
						"role": "assistant",
						"content": [{"type": "output_text", "text": "Hello via Responses"}]
					}
				],
				"usage": {"input_tokens": 11, "output_tokens": 22}
			}`)
		}))
		defer ts.Close()

		p := NewResponses(
			provider.Config{APIKey: "or-key", BaseURL: ts.URL},
			WithReferer("https://example.com"),
			WithTitle("My Agent"),
		)
		resp, err := p.Generate(context.Background(), &react.Request{
			Model:           "openai/o3-mini",
			Messages:        []react.Message{react.UserText("hi")},
			ReasoningEffort: react.ReasoningEffortHigh,
		})
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}
		if capturedHeader.Get(HeaderReferer) != "https://example.com" || capturedHeader.Get(HeaderTitle) != "My Agent" {
			t.Errorf("attribution headers missing: %+v", capturedHeader)
		}
		reasoningObj, ok := capturedBody["reasoning"].(map[string]any)
		if !ok || reasoningObj["effort"] != "high" {
			t.Errorf("expected reasoning.effort=high, got %+v", capturedBody["reasoning"])
		}
		if resp.Message.Text() != "Hello via Responses" || resp.Reasoning != "Deep thought" {
			t.Errorf("unexpected response: text=%q reasoning=%q", resp.Message.Text(), resp.Reasoning)
		}
	})

	t.Run("stream", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/responses" {
				t.Errorf("path = %q, want /responses", r.URL.Path)
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, `: OPENROUTER PROCESSING

event: response.reasoning_text.delta
data: {"type":"response.reasoning_text.delta","delta":"Thinking..."}

event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":"Done!"}

event: response.completed
data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":7,"output_tokens":3}}}

data: [DONE]
`)
		}))
		defer ts.Close()

		p := NewResponses(provider.Config{APIKey: "or-key", BaseURL: ts.URL})
		var acc react.Accumulator
		for ev, err := range p.Stream(context.Background(), &react.Request{
			Model:    "openai/o3-mini",
			Messages: []react.Message{react.UserText("hi")},
		}) {
			if err != nil {
				t.Fatalf("Stream failed: %v", err)
			}
			acc.Add(ev)
		}
		resp := acc.Response()
		if resp.Message.Text() != "Done!" || resp.Reasoning != "Thinking..." || resp.StopReason != react.StopEnd {
			t.Fatalf("unexpected streamed responses output: %+v", resp)
		}
	})
}
