package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
)

func TestGeminiChatCompletionsMode(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/interactions" {
			t.Errorf("path = %q, want /interactions", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "v1_cc_redirect",
			"status": "completed",
			"steps": [{
				"type": "model_output",
				"content": [{"type": "text", "text": "Hello from Gemini Interactions redirect"}]
			}],
			"usage": {"total_input_tokens": 5, "total_output_tokens": 6}
		}`)
	}))
	defer ts.Close()

	p := NewChatCompletions(provider.Config{
		APIKey:  "gemini-key",
		BaseURL: ts.URL,
	})

	resp, err := p.Generate(context.Background(), &react.Request{
		Model:    ModelGemini38Flash,
		Messages: []react.Message{react.UserText("hi")},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "Hello from Gemini Interactions redirect" {
		t.Fatalf("unexpected text: %q", resp.Message.Text())
	}
}

func TestGeminiInteractions_Stream_Error(t *testing.T) {
	sseData := `data: {"error":{"code":400,"message":"Invalid request argument"}}
`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "gemini-key",
		BaseURL: ts.URL,
	})

	var errFound error
	for _, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash}) {
		if err != nil {
			errFound = err
			break
		}
	}

	if errFound == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(errFound.Error(), "Invalid request argument") {
		t.Fatalf("expected 'Invalid request argument' in error, got %v", errFound)
	}
}

func TestGeminiInteractions_Generate_Text(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("missing or bad x-goog-api-key: %v", r.Header.Get("x-goog-api-key"))
		}
		if r.URL.Path != "/interactions" {
			t.Errorf("unexpected endpoint path: %s", r.URL.Path)
		}
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "v1_test_inter_text",
			"model": "gemini-3.8-flash",
			"status": "completed",
			"steps": [
				{
					"type": "model_output",
					"content": [
						{"type": "text", "text": "Hello from Interactions API!"}
					]
				}
			],
			"usage": {
				"total_input_tokens": 12,
				"total_output_tokens": 6,
				"total_thought_tokens": 4,
				"total_cached_tokens": 2
			}
		}`)
	}))
	defer ts.Close()

	// New(cfg) defaults to Interactions API
	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	temp := 0.7
	resp, err := p.Generate(context.Background(), &react.Request{
		Model:       ModelGemini38Flash,
		System:      "Be helpful and concise",
		Messages:    []react.Message{react.UserText("Hello Gemini")},
		MaxTokens:   500,
		Temperature: &temp,
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if resp.Message.Text() != "Hello from Interactions API!" {
		t.Fatalf("text = %q, want 'Hello from Interactions API!'", resp.Message.Text())
	}
	if resp.StopReason != react.StopEnd {
		t.Fatalf("stop = %v, want StopEnd", resp.StopReason)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 10 || resp.Usage.CacheReadTokens != 2 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}

	// Verify captured request body
	if capturedBody["model"] != "gemini-3.8-flash" {
		t.Errorf("captured model = %v, want gemini-3.8-flash", capturedBody["model"])
	}
	if capturedBody["system_instruction"] != "Be helpful and concise" {
		t.Errorf("captured system_instruction = %v, want 'Be helpful and concise'", capturedBody["system_instruction"])
	}
	if capturedBody["input"] != "Hello Gemini" {
		t.Errorf("captured input = %v, want 'Hello Gemini'", capturedBody["input"])
	}
	genCfg, ok := capturedBody["generation_config"].(map[string]any)
	if !ok || genCfg["max_output_tokens"].(float64) != 500 {
		t.Errorf("captured max_output_tokens = %v, want 500", genCfg)
	}
}

func TestGeminiInteractions_Generate_ToolCall(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/interactions" {
			t.Errorf("unexpected endpoint path: %s", r.URL.Path)
		}
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "v1_test_tool",
			"status": "requires_action",
			"steps": [
				{
					"type": "thought",
					"text": "I will check the weather in Paris",
					"signature": "sig_th1"
				},
				{
					"type": "function_call",
					"id": "fc_001",
					"name": "get_weather",
					"arguments": {"city": "Paris"},
					"signature": "sig_fc1"
				}
			],
			"usage": {
				"total_input_tokens": 20,
				"total_output_tokens": 15
			}
		}`)
	}))
	defer ts.Close()

	p := NewInteractions(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	resp, err := p.Generate(context.Background(), &react.Request{
		Model:      ModelGemini38Flash,
		Messages:   []react.Message{react.UserText("weather in Paris?")},
		ToolChoice: react.ToolChoiceRequired,
		Tools: []react.ToolSpec{
			{
				Name:        "get_weather",
				Description: "Get weather for city",
				InputSchema: []byte(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
			},
		},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if resp.StopReason != react.StopToolCall {
		t.Fatalf("stopReason = %v, want StopToolCall", resp.StopReason)
	}
	if resp.Reasoning != "I will check the weather in Paris" {
		t.Fatalf("reasoning = %q", resp.Reasoning)
	}
	if resp.Message.ReasoningSignature != "sig_th1" {
		t.Fatalf("reasoningSignature = %q, want 'sig_th1'", resp.Message.ReasoningSignature)
	}
	if len(resp.Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.Message.ToolCalls))
	}
	tc := resp.Message.ToolCalls[0]
	if tc.ID != "fc_001" || tc.Name != "get_weather" {
		t.Fatalf("unexpected tool call: %+v", tc)
	}
	if tc.ThoughtSignature != "sig_fc1" {
		t.Fatalf("tc thoughtSignature = %q, want 'sig_fc1'", tc.ThoughtSignature)
	}
	if !strings.Contains(string(tc.Arguments), `"Paris"`) {
		t.Fatalf("tc args = %s", string(tc.Arguments))
	}

	// Verify captured tool definition adheres to Interactions API flat polymorphic schema
	tools, ok := capturedBody["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("captured tools = %+v, want 1 tool", capturedBody["tools"])
	}
	t0 := tools[0].(map[string]any)
	if t0["type"] != "function" || t0["name"] != "get_weather" {
		t.Fatalf("tool[0] = %+v, want type: function, name: get_weather", t0)
	}
	genCfg := capturedBody["generation_config"].(map[string]any)
	if genCfg["tool_choice"] != "any" {
		t.Errorf("tool_choice = %v, want 'any'", genCfg["tool_choice"])
	}
}

func TestGeminiInteractions_MultiTurn_Stateless_Input(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "v1_multiturn",
			"status": "completed",
			"steps": [
				{
					"type": "model_output",
					"content": [{"type": "text", "text": "The weather in Tokyo is 18C."}]
				}
			]
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	req := &react.Request{
		Model: ModelGemini38Flash,
		Messages: []react.Message{
			react.UserText("What is the weather in Tokyo?"),
			{
				Role:               react.RoleAssistant,
				Reasoning:          "Need to check Tokyo weather first.",
				ReasoningSignature: "sig_thought_tokyo",
				ToolCalls: []react.ToolCall{
					{
						ID:               "call_tokyo",
						Name:             "get_weather",
						Arguments:        []byte(`{"city":"Tokyo"}`),
						ThoughtSignature: "sig_fc_tokyo",
					},
				},
			},
			{
				Role:       react.RoleTool,
				ToolCallID: "call_tokyo",
				Name:       "get_weather",
				Content:    []react.Part{react.TextPart(`{"temp": "18C"}`)},
			},
		},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "The weather in Tokyo is 18C." {
		t.Fatalf("text = %q", resp.Message.Text())
	}

	// Verify input contains chronological Steps: user_input, thought, function_call, function_result
	inputSteps, ok := capturedBody["input"].([]any)
	if !ok || len(inputSteps) != 4 {
		t.Fatalf("captured input = %+v, want 4 steps", capturedBody["input"])
	}

	s0 := inputSteps[0].(map[string]any)
	if s0["type"] != "user_input" {
		t.Errorf("step 0 type = %v, want user_input", s0["type"])
	}

	s1 := inputSteps[1].(map[string]any)
	if s1["type"] != "thought" || s1["text"] != "Need to check Tokyo weather first." || s1["signature"] != "sig_thought_tokyo" {
		t.Errorf("step 1 = %+v, want thought step with text and signature", s1)
	}

	s2 := inputSteps[2].(map[string]any)
	if s2["type"] != "function_call" || s2["id"] != "call_tokyo" || s2["name"] != "get_weather" || s2["signature"] != "sig_fc_tokyo" {
		t.Errorf("step 2 = %+v, want function_call for call_tokyo with signature", s2)
	}

	s3 := inputSteps[3].(map[string]any)
	if s3["type"] != "function_result" || s3["call_id"] != "call_tokyo" || s3["name"] != "get_weather" {
		t.Errorf("step 3 = %+v, want function_result for call_tokyo", s3)
	}
}

func TestGeminiInteractions_Stream_UnexpectedEOF(t *testing.T) {
	sseData := `event: step.start
data: {"type": "step.start", "index": 0, "step": {"type": "model_output"}}

event: step.delta
data: {"type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Partial stream without completion"}}
`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	var errFound error
	for _, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash, Messages: []react.Message{react.UserText("hi")}}) {
		if err != nil {
			errFound = err
			break
		}
	}

	if !errors.Is(errFound, io.ErrUnexpectedEOF) {
		t.Fatalf("expected io.ErrUnexpectedEOF on truncated stream, got %v", errFound)
	}
}

func TestGeminiInteractions_Stateful_PreviousInteractionID(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "v1_stateful_turn2",
			"status": "completed",
			"steps": [
				{"type": "model_output", "content": [{"type": "text", "text": "4"}]}
			]
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	req := &react.Request{
		Model: ModelGemini38Flash,
		Messages: []react.Message{
			react.UserText("Hi"),
			react.AssistantText("Hello"),
			react.UserText("What is 2+2?"),
		},
		Extra: map[string]any{
			"previous_interaction_id": "int_prev_999",
		},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "4" {
		t.Fatalf("text = %q", resp.Message.Text())
	}

	if capturedBody["previous_interaction_id"] != "int_prev_999" {
		t.Errorf("previous_interaction_id = %v, want int_prev_999", capturedBody["previous_interaction_id"])
	}

	// In stateful mode with previous_interaction_id, only the latest turn is sent!
	inputSteps, ok := capturedBody["input"].([]any)
	if !ok || len(inputSteps) != 1 {
		t.Fatalf("expected 1 step in input, got %d: %+v", len(inputSteps), capturedBody["input"])
	}
	step0 := inputSteps[0].(map[string]any)
	if step0["type"] != "user_input" {
		t.Errorf("step0 type = %v, want user_input", step0["type"])
	}
}

func TestGeminiInteractions_Stream_Text(t *testing.T) {
	sseData := `event: step.start
data: {"type": "step.start", "index": 0, "step": {"type": "thought"}}

event: step.delta
data: {"type": "step.delta", "index": 0, "delta": {"type": "thought", "text": "Thinking..."}}

event: step.start
data: {"type": "step.start", "index": 1, "step": {"type": "model_output"}}

event: step.delta
data: {"type": "step.delta", "index": 1, "delta": {"type": "text", "text": "Hello "}}

event: step.delta
data: {"type": "step.delta", "index": 1, "delta": {"type": "text", "text": "World!"}}

event: interaction.completed
data: {"type": "interaction.completed", "interaction": {"status": "completed", "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_thought_tokens": 3}}}
`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/interactions" {
			t.Errorf("path = %q, want /interactions", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash, Messages: []react.Message{react.UserText("hi")}}) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}

	resp := acc.Response()
	if resp.Message.Text() != "Hello World!" {
		t.Fatalf("text = %q, want 'Hello World!'", resp.Message.Text())
	}
	if resp.Reasoning != "Thinking..." {
		t.Fatalf("reasoning = %q, want 'Thinking...'", resp.Reasoning)
	}
	if resp.StopReason != react.StopEnd {
		t.Fatalf("stopReason = %v, want StopEnd", resp.StopReason)
	}
	if resp.Usage.InputTokens != 10 || resp.Usage.OutputTokens != 8 {
		t.Fatalf("usage = %+v, want input: 10, output: 8", resp.Usage)
	}
}

func TestGeminiInteractions_Stream_FunctionCall(t *testing.T) {
	sseData := `event: step.start
data: {"type": "step.start", "index": 0, "step": {"type": "function_call", "id": "fc_stream", "name": "calc", "signature": "sig_fc"}}

event: step.delta
data: {"type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": "{\"expr\":"}}

event: step.delta
data: {"type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": " \"1+1\"}"}}

event: step.stop
data: {"type": "step.stop", "index": 0, "status": "waiting"}

event: interaction.requires_action
data: {"type": "interaction.requires_action", "interaction": {"status": "requires_action"}}
`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash}) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}

	resp := acc.Response()
	if resp.StopReason != react.StopToolCall {
		t.Fatalf("stopReason = %v, want StopToolCall", resp.StopReason)
	}
	if len(resp.Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.Message.ToolCalls))
	}
	tc := resp.Message.ToolCalls[0]
	if tc.ID != "fc_stream" || tc.Name != "calc" {
		t.Fatalf("unexpected tc: %+v", tc)
	}
	if string(tc.Arguments) != `{"expr": "1+1"}` {
		t.Fatalf("args = %q, want '{\"expr\": \"1+1\"}'", string(tc.Arguments))
	}
	if tc.ThoughtSignature != "sig_fc" {
		t.Fatalf("tc signature = %q, want 'sig_fc'", tc.ThoughtSignature)
	}
}

func TestGeminiInteractions_Multimodal(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"status": "completed",
			"steps": [
				{"type": "model_output", "content": [{"type": "text", "text": "A lovely image"}]}
			]
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "test-key",
		BaseURL: ts.URL,
	})

	rawImage := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}
	req := &react.Request{
		Model: ModelGeminiFlashLatest,
		Messages: []react.Message{
			{
				Role: react.RoleUser,
				Content: []react.Part{
					react.TextPart("Analyze this image:"),
					react.ImageDataPart("image/png", rawImage),
					react.ImageURLPart("https://example.com/test.jpg"),
				},
			},
		},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "A lovely image" {
		t.Fatalf("unexpected text: %q", resp.Message.Text())
	}

	contentItems, ok := capturedBody["input"].([]any)
	if !ok || len(contentItems) != 3 {
		t.Fatalf("expected 3 content items in input, got %v", capturedBody["input"])
	}

	// Item 0: text
	c0 := contentItems[0].(map[string]any)
	if c0["type"] != "text" || c0["text"] != "Analyze this image:" {
		t.Errorf("item 0 = %+v", c0)
	}

	// Item 1: inline image
	c1 := contentItems[1].(map[string]any)
	if c1["type"] != "image" || c1["mime_type"] != "image/png" || c1["data"] == "" {
		t.Errorf("item 1 = %+v", c1)
	}

	// Item 2: URL image
	c2 := contentItems[2].(map[string]any)
	if c2["type"] != "image" || c2["uri"] != "https://example.com/test.jpg" {
		t.Errorf("item 2 = %+v", c2)
	}
}

func TestGeminiInteractions_ResponseFormat(t *testing.T) {
	var capturedBody map[string]any
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{"id":"v1_rf","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"{\"score\":9}"}]}]}`)
	}))
	defer ts.Close()

	p := New(provider.Config{APIKey: "test-key", BaseURL: ts.URL})
	_, err := p.Generate(context.Background(), &react.Request{
		Model:    ModelGemini38Flash,
		Messages: []react.Message{react.UserText("rate this")},
		ResponseFormat: &react.ResponseFormat{
			Type:   "json_schema",
			Name:   "Rating",
			Schema: json.RawMessage(`{"type":"object","properties":{"score":{"type":"integer"}},"required":["score"]}`),
		},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	rf, ok := capturedBody["response_format"].(map[string]any)
	if !ok {
		t.Fatalf("expected top-level response_format, got body: %+v", capturedBody)
	}
	if rf["type"] != "text" || rf["mime_type"] != "application/json" {
		t.Fatalf("unexpected response_format: %+v", rf)
	}
	if _, ok := rf["schema"].(map[string]any); !ok {
		t.Fatalf("expected schema inside response_format, got %+v", rf)
	}
	if gc, ok := capturedBody["generation_config"].(map[string]any); ok {
		if gc["response_mime_type"] != nil || gc["response_schema"] != nil {
			t.Fatalf("response format keys should not be in generation_config: %+v", gc)
		}
	}
}

func TestGeminiInteractions_Stream_IncompleteFailedAndInitialArgs(t *testing.T) {
	t.Run("step.start initial args and interaction.complete incomplete", func(t *testing.T) {
		sseData := `event: step.start
data: {"type":"step.start","index":0,"step":{"type":"function_call","id":"fc_eager","name":"search","arguments":{"q":"go"}}}

event: interaction.complete
data: {"type":"interaction.complete","interaction":{"status":"completed","usage":{"total_input_tokens":7,"total_output_tokens":3}}}
`
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, sseData)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "k", BaseURL: ts.URL})
		var acc react.Accumulator
		for ev, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash}) {
			if err != nil {
				t.Fatal(err)
			}
			acc.Add(ev)
		}
		resp := acc.Response()
		if len(resp.Message.ToolCalls) != 1 || string(resp.Message.ToolCalls[0].Arguments) != `{"q":"go"}` {
			t.Fatalf("unexpected tool calls: %+v", resp.Message.ToolCalls)
		}
		if resp.StopReason != react.StopToolCall {
			t.Fatalf("stop = %q, want StopToolCall", resp.StopReason)
		}
	})

	t.Run("status_update incomplete maps to StopLength", func(t *testing.T) {
		sseData := `event: content.delta
data: {"type":"content.delta","delta":{"type":"text","text":"truncated"}}

event: interaction.status_update
data: {"type":"interaction.status_update","status":"incomplete"}
`
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, sseData)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "k", BaseURL: ts.URL})
		var acc react.Accumulator
		for ev, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			acc.Add(ev)
		}
		if acc.Response().StopReason != react.StopLength {
			t.Fatalf("stop = %q, want StopLength", acc.Response().StopReason)
		}
	})

	t.Run("status_update failed yields error", func(t *testing.T) {
		sseData := `event: interaction.status_update
data: {"type":"interaction.status_update","status":"failed"}
`
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, sseData)
		}))
		defer ts.Close()

		p := New(provider.Config{APIKey: "k", BaseURL: ts.URL})
		var gotErr error
		for _, err := range p.Stream(context.Background(), &react.Request{Model: ModelGemini38Flash}) {
			if err != nil {
				gotErr = err
				break
			}
		}
		if gotErr == nil {
			t.Fatal("expected error on failed interaction")
		}
	})
}

type stubGeminiClient struct {
	postFunc   func(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error)
	streamFunc func(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[provider.SSEEvent, error]
}

func (s *stubGeminiClient) Post(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error) {
	return s.postFunc(ctx, url, headers, body)
}

func (s *stubGeminiClient) Stream(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[provider.SSEEvent, error] {
	return s.streamFunc(ctx, url, headers, body)
}

func TestGeminiHelpersAndHeaderCloning(t *testing.T) {
	// Default BaseURL + cloned Headers + Bearer Authorization
	hdrs := map[string]string{"X-Test": "orig"}
	p := New(provider.Config{APIKey: "Bearer tok123", Headers: hdrs})
	hdrs["X-Test"] = "mutated"
	if p.cfg.BaseURL != DefaultBaseURL {
		t.Fatalf("BaseURL = %q", p.cfg.BaseURL)
	}
	gotH := p.headers()
	if gotH["Authorization"] != "Bearer tok123" || gotH["X-Test"] != "orig" {
		t.Fatalf("unexpected headers: %+v", gotH)
	}

	// collectSystemInstruction with RoleSystem
	sys := collectSystemInstruction(&react.Request{
		System:   "top",
		Messages: []react.Message{react.SystemText("mid"), react.UserText("hi")},
	})
	if sys != "top\n\nmid" {
		t.Fatalf("collectSystemInstruction = %q", sys)
	}

	// resolveToolName fallbacks
	namesByID := map[string]string{"c1": "lookup"}
	if got := resolveToolName(react.Message{ToolCallID: "c1"}, namesByID); got != "lookup" {
		t.Fatalf("resolveToolName via map = %q", got)
	}
	if got := resolveToolName(react.Message{ToolCallID: "c2"}, namesByID); got != "c2" {
		t.Fatalf("resolveToolName fallback ID = %q", got)
	}

	// resolveToolCallSignature fallbacks
	msg := react.Message{ReasoningSignature: "sig0"}
	if got := resolveToolCallSignature(msg, react.ToolCall{}, 0); got != "sig0" {
		t.Fatalf("resolveToolCallSignature idx 0 = %q", got)
	}
	if got := resolveToolCallSignature(msg, react.ToolCall{}, 1); got != "" {
		t.Fatalf("resolveToolCallSignature idx 1 = %q", got)
	}

	// parseToolArgs empty/invalid
	if got := parseToolArgs(nil); len(got.(map[string]any)) != 0 {
		t.Fatalf("parseToolArgs(nil) = %+v", got)
	}

	// parseDataURI variants (including semicolon-less MIME fix)
	if _, _, ok := parseDataURI("https://example.com/a.png"); ok {
		t.Fatal("expected false for non-data URI")
	}
	if _, _, ok := parseDataURI("data:image/png;base64"); ok {
		t.Fatal("expected false for missing comma")
	}
	if mime, data, ok := parseDataURI("data:image/png;base64,YWJj"); !ok || mime != "image/png" || data != "YWJj" {
		t.Fatalf("data URI with ;base64 = (%q, %q, %v)", mime, data, ok)
	}
	if mime, data, ok := parseDataURI("data:image/webp,xyz"); !ok || mime != "image/webp" || data != "xyz" {
		t.Fatalf("data URI without semicolon = (%q, %q, %v)", mime, data, ok)
	}
	if mime, data, ok := parseDataURI("data:,raw"); !ok || mime != "image/jpeg" || data != "raw" {
		t.Fatalf("data URI empty mime fallback = (%q, %q, %v)", mime, data, ok)
	}

	// parseCleanedSchema & cleanGeminiSchema
	if parseCleanedSchema(nil) != nil || parseCleanedSchema(json.RawMessage(`{bad`)) != nil || parseCleanedSchema(json.RawMessage(`{"$schema":"http://x"}`)) != nil {
		t.Fatal("expected nil for empty/invalid/all-stripped schemas")
	}
	cleaned := parseCleanedSchema(json.RawMessage(`{
		"$schema":"http://x",
		"type":"object",
		"additionalProperties":false,
		"properties":{
			"a":{"type":"object","additionalProperties":{}},
			"b":{"type":"array","items":{"type":"object","additionalProperties":false}}
		}
	}`))
	if _, hasAP := cleaned["additionalProperties"]; hasAP {
		t.Fatalf("expected additionalProperties:false stripped: %+v", cleaned)
	}
	if _, hasAP := cleaned["properties"].(map[string]any)["a"].(map[string]any)["additionalProperties"]; hasAP {
		t.Fatalf("expected empty additionalProperties stripped: %+v", cleaned)
	}
}

func TestGeminiInteractionsGenerateBuildAndStreamEdgeCases(t *testing.T) {
	// buildInteractionsRequestBody edge cases: default model, agent override, existing generation_config, all ToolChoice modes,
	// extractLatestTurn, buildInteractionsContent (default MIME, data URI, URI with MIME), existing Extra tools ([]any & []map[string]any)
	p := New(provider.Config{})
	body, err := p.buildInteractionsRequestBody(&react.Request{
		Extra: map[string]any{
			"agent":             "deep-research",
			"generation_config": map[string]any{"top_p": 0.9},
			"tools":             []any{map[string]any{"type": "google_search"}},
		},
		ToolChoice: react.ToolChoiceAuto,
		Messages: []react.Message{
			{Role: react.RoleUser, Content: []react.Part{
				react.ImageDataPart("", []byte("img")),
				react.ImageURLPart("data:image/png;base64,YWJj"),
				{Type: react.PartImage, ImageURL: "https://example.com/p.png", MIMEType: "image/png"},
			}},
		},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, hasModel := body["model"]; hasModel {
		t.Fatal("expected model deleted when Extra.agent is set and req.Model is empty")
	}
	if body["generation_config"].(map[string]any)["top_p"] != 0.9 {
		t.Fatalf("existing generation_config lost: %+v", body["generation_config"])
	}

	for _, choice := range []string{react.ToolChoiceNone, "my_tool"} {
		b, err := p.buildInteractionsRequestBody(&react.Request{
			Model:      "",
			ToolChoice: choice,
			Extra: map[string]any{
				"previous_interaction_id": "prev_1",
				"tools":                   []map[string]any{{"type": "code_execution"}},
			},
			Messages: []react.Message{
				react.UserText("q"),
				{Role: react.RoleAssistant, Content: []react.Part{react.TextPart("calling")}, ToolCalls: []react.ToolCall{{ID: "c1", Name: "my_tool"}}},
				{Role: react.RoleTool, ToolCallID: "c1", IsError: true},
			},
		}, false)
		if err != nil {
			t.Fatal(err)
		}
		if b["model"] != ModelGeminiFlashLatest {
			t.Fatalf("default model = %v", b["model"])
		}
	}

	// extractLatestTurn empty and trailing tool results
	if got := extractLatestTurn(nil); got != nil {
		t.Fatalf("extractLatestTurn(nil) = %v", got)
	}
	trailing := extractLatestTurn([]react.Message{
		react.UserText("u"),
		react.ToolResultMessage("1", "t", nil, false),
		react.ToolResultMessage("2", "t", nil, false),
	})
	if len(trailing) != 2 {
		t.Fatalf("expected 2 trailing tool messages, got %d", len(trailing))
	}

	// generateInteractions error & diverse response steps
	pPostErr := New(provider.Config{
		Client: &stubGeminiClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return nil, errors.New("post boom")
			},
		},
	})
	if _, err := pPostErr.Generate(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}); err == nil {
		t.Fatal("expected post error")
	}

	genCases := []struct {
		name    string
		payload string
		wantErr string
		wantSR  react.StopReason
	}{
		{"bad json", "{bad", "decode interaction response", ""},
		{"wire.Error", `{"error":{"code":400,"message":"bad arg"}}`, "bad arg", ""},
		{"wire.Errors", `{"errors":[{"code":"E1","message":"multi err"}]}`, "multi err", ""},
		{
			"rich steps incomplete",
			`{"status":"incomplete","steps":[
				{"type":"function_call","id":"f1","name":"fn"},
				{"type":"model_output","content":[
					{"type":"image","mime_type":"image/png","data":"YWJj"},
					{"type":"image","uri":"https://example.com/a.png"},
					{"type":"thought","text":"inner thought"}
				]},
				{"type":"custom_step","text":"fallback text"}
			]}`,
			"", react.StopToolCall,
		},
		{"status incomplete no tools", `{"status":"incomplete","steps":[{"type":"custom_step","text":"cut"}]}`, "", react.StopLength},
		{"status cancelled", `{"status":"cancelled","steps":[]}`, "", react.StopContentFilter},
	}
	for _, tc := range genCases {
		t.Run("Generate/"+tc.name, func(t *testing.T) {
			pg := New(provider.Config{
				Client: &stubGeminiClient{
					postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
						return io.NopCloser(strings.NewReader(tc.payload)), nil
					},
				},
			})
			res, err := pg.Generate(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}})
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("expected error %q, got %v", tc.wantErr, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if res.StopReason != tc.wantSR {
				t.Fatalf("StopReason = %q, want %q", res.StopReason, tc.wantSR)
			}
		})
	}

	// streamInteractions edge cases
	runStream := func(evts []provider.SSEEvent, streamErr error) (*react.Response, error) {
		ps := New(provider.Config{
			Client: &stubGeminiClient{
				streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
					return func(yield func(provider.SSEEvent, error) bool) {
						for _, e := range evts {
							if !yield(e, nil) {
								return
							}
						}
						if streamErr != nil {
							yield(provider.SSEEvent{}, streamErr)
						}
					}
				},
			},
		})
		var acc react.Accumulator
		for ev, err := range ps.Stream(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}) {
			if err != nil {
				return nil, err
			}
			acc.Add(ev)
		}
		return acc.Response(), nil
	}

	if _, err := runStream(nil, errors.New("stream net boom")); err == nil || !strings.Contains(err.Error(), "stream net boom") {
		t.Fatalf("expected stream net boom, got %v", err)
	}
	if _, err := runStream([]provider.SSEEvent{{Data: "[DONE]"}}, nil); err != nil {
		t.Fatalf("[DONE] should exit cleanly, got %v", err)
	}
	if _, err := runStream([]provider.SSEEvent{{Data: "not-json"}}, nil); err == nil || !strings.Contains(err.Error(), "invalid json") {
		t.Fatalf("expected invalid json error, got %v", err)
	}
	if _, err := runStream([]provider.SSEEvent{{Event: "interaction.failed", Data: `{"status":"failed"}`}}, nil); err == nil {
		t.Fatal("expected interaction.failed error")
	}
	if _, err := runStream([]provider.SSEEvent{{Event: "interaction.completed", Data: `{"interaction":{"status":"failed"}}`}}, nil); err == nil {
		t.Fatal("expected interaction.completed failed error")
	}

	// Status updates & event_type fallback & thought/signature/partial_arguments/metadata usage
	richEvents := []provider.SSEEvent{
		{Data: `:comment`},
		{Data: `{"type":"step.start","step":{"type":"thought","text":"t1","signature":"s1"}}`},
		{Data: `{"event_type":"step.delta","delta":{"type":"thought_signature","signature":"s2"},"metadata":{"total_usage":{"total_input_tokens":5,"total_output_tokens":3}}}`},
		{Data: `{"type":"step.start","step":{"type":"function_call","id":"c1","name":"fn"}}`},
		{Data: `{"type":"step.delta","delta":{"type":"arguments_delta","partial_arguments":"{\"a\":1}"}}`},
		{Data: `{"type":"interaction.status_update","status":"completed","usage":{"total_input_tokens":6,"total_output_tokens":4}}`},
	}
	resp, err := runStream(richEvents, nil)
	if err != nil || resp.StopReason != react.StopToolCall || resp.Reasoning != "t1" {
		t.Fatalf("unexpected rich stream result: resp=%+v err=%v", resp, err)
	}

	// Additional status_update & interaction.completed stop reasons
	for _, tc := range []struct {
		ev   provider.SSEEvent
		want react.StopReason
	}{
		{provider.SSEEvent{Event: "interaction.status_update", Data: `{"status":"requires_action"}`}, react.StopToolCall},
		{provider.SSEEvent{Event: "interaction.status_update", Data: `{"status":"cancelled"}`}, react.StopContentFilter},
		{provider.SSEEvent{Event: "interaction.requires_action", Data: `{}`}, react.StopToolCall},
		{provider.SSEEvent{Event: "interaction.completed", Data: `{"interaction":{"status":"incomplete"},"usage":{"total_input_tokens":1,"total_output_tokens":1}}`}, react.StopLength},
		{provider.SSEEvent{Event: "interaction.completed", Data: `{"interaction":{"status":"cancelled"}}`}, react.StopContentFilter},
	} {
		r, err := runStream([]provider.SSEEvent{tc.ev}, nil)
		if err != nil || r.StopReason != tc.want {
			t.Fatalf("event %s: got stop=%q err=%v, want %q", tc.ev.Event, r.StopReason, err, tc.want)
		}
	}

	// Early consumer break across rich stream
	psBreak := New(provider.Config{
		Client: &stubGeminiClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					for _, e := range richEvents {
						if !yield(e, nil) {
							return
						}
					}
				}
			},
		},
	})
	for stopAfter := 1; stopAfter <= 6; stopAfter++ {
		n := 0
		for range psBreak.Stream(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}) {
			n++
			if n >= stopAfter {
				break
			}
		}
	}
}

func TestGeminiInteractionsHardening(t *testing.T) {
	// Generate returns error on status=="failed" and decodes numeric errors[].code
	pFail := New(provider.Config{
		Client: &stubGeminiClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return io.NopCloser(strings.NewReader(`{"status":"failed"}`)), nil
			},
		},
	})
	if _, err := pFail.Generate(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}); err == nil || !strings.Contains(err.Error(), "failed") {
		t.Fatalf("expected failed status error in Generate, got %v", err)
	}

	pNumCode := New(provider.Config{
		Client: &stubGeminiClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return io.NopCloser(strings.NewReader(`{"errors":[{"code":429,"message":"quota"}]}`)), nil
			},
		},
	})
	if _, err := pNumCode.Generate(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}); err == nil || !strings.Contains(err.Error(), "quota") || !strings.Contains(err.Error(), "429") {
		t.Fatalf("expected numeric error code in Generate, got %v", err)
	}

	// Stream: parallel tool-call index routing + usage emitted on interaction.requires_action
	events := []provider.SSEEvent{
		{Event: "step.start", Data: `{"index":1,"step":{"type":"function_call","id":"call_a","name":"fn_a"}}`},
		{Event: "step.start", Data: `{"index":2,"step":{"type":"function_call","id":"call_b","name":"fn_b"}}`},
		{Event: "step.delta", Data: `{"index":1,"delta":{"type":"arguments_delta","partial_arguments":"{\"k\":\"a\"}"}}`},
		{Event: "step.delta", Data: `{"index":2,"delta":{"type":"arguments_delta","partial_arguments":"{\"k\":\"b\"}"}}`},
		{Event: "interaction.requires_action", Data: `{"usage":{"total_input_tokens":20,"total_output_tokens":7}}`},
	}
	pStream := New(provider.Config{
		Client: &stubGeminiClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					for _, e := range events {
						if !yield(e, nil) {
							return
						}
					}
				}
			},
		},
	})
	var acc react.Accumulator
	for ev, err := range pStream.Stream(context.Background(), &react.Request{Messages: []react.Message{react.UserText("hi")}}) {
		if err != nil {
			t.Fatalf("unexpected stream err: %v", err)
		}
		acc.Add(ev)
	}
	resp := acc.Response()
	if len(resp.Message.ToolCalls) != 2 {
		t.Fatalf("expected 2 tool calls, got %d", len(resp.Message.ToolCalls))
	}
	if string(resp.Message.ToolCalls[0].Arguments) != `{"k":"a"}` || string(resp.Message.ToolCalls[1].Arguments) != `{"k":"b"}` {
		t.Fatalf("parallel tool call deltas misrouted: %+v", resp.Message.ToolCalls)
	}
	if resp.Usage.InputTokens != 20 || resp.Usage.OutputTokens != 7 {
		t.Fatalf("expected usage from interaction.requires_action, got %+v", resp.Usage)
	}
}

func TestGeminiMidHistorySystemPreservesSystemInstruction(t *testing.T) {
	var capturedBody map[string]any

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "int_mid_sys",
			"status": "completed",
			"steps": [{"type": "model_output", "content": [{"type": "text", "text": "ok"}]}]
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{APIKey: "test-key", BaseURL: ts.URL})
	req := &react.Request{
		Model:  ModelGemini38Flash,
		System: "Base system.",
		Messages: []react.Message{
			react.SystemText("Leading system."),
			react.UserText("hello"),
			react.AssistantText("hi"),
			react.SystemText("Mid-conversation policy change."),
		},
	}
	if _, err := p.Generate(context.Background(), req); err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if got := capturedBody["system_instruction"]; got != "Base system.\n\nLeading system." {
		t.Fatalf("system_instruction = %q, expected only base + leading system", got)
	}
	steps, ok := capturedBody["input"].([]any)
	if !ok || len(steps) != 3 {
		t.Fatalf("expected 3 interaction steps, got %+v", capturedBody["input"])
	}
	last := steps[2].(map[string]any)
	if last["type"] != "user_input" {
		t.Fatalf("expected mid-conversation system converted to user_input step, got %+v", last)
	}
	content := last["content"].([]any)[0].(map[string]any)
	if !strings.Contains(content["text"].(string), "<system-reminder>\nMid-conversation policy change.\n</system-reminder>") {
		t.Fatalf("unexpected converted mid-history system text: %q", content["text"])
	}
}
