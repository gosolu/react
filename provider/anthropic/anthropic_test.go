package anthropic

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

type stubClient struct {
	postFunc   func(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error)
	streamFunc func(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[provider.SSEEvent, error]
}

func (s *stubClient) Post(ctx context.Context, url string, headers map[string]string, body io.Reader) (io.ReadCloser, error) {
	return s.postFunc(ctx, url, headers, body)
}

func (s *stubClient) Stream(ctx context.Context, url string, headers map[string]string, body io.Reader) iter.Seq2[provider.SSEEvent, error] {
	return s.streamFunc(ctx, url, headers, body)
}

func TestAnthropicGenerate(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-api-key") != "ant-key" {
			t.Errorf("missing or bad x-api-key: %v", r.Header.Get("x-api-key"))
		}
		if r.Header.Get("anthropic-version") != DefaultVersion {
			t.Errorf("unexpected anthropic-version header: %q", r.Header.Get("anthropic-version"))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintln(w, `{
			"id": "msg_123",
			"type": "message",
			"role": "assistant",
			"content": [
				{"type": "text", "text": "I will check."},
				{"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Paris"}}
			],
			"stop_reason": "tool_use",
			"usage": {
				"input_tokens": 15,
				"output_tokens": 8
			}
		}`)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "ant-key",
		BaseURL: ts.URL,
	})

	resp, err := p.Generate(context.Background(), &react.Request{
		Model:    "claude-3-5-sonnet-20241022",
		Messages: []react.Message{react.UserText("weather in Paris?")},
	})
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Message.Text() != "I will check." {
		t.Fatalf("text = %q", resp.Message.Text())
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Name != "weather" {
		t.Fatalf("unexpected tool calls: %+v", resp.Message.ToolCalls)
	}
	if resp.StopReason != react.StopToolCall {
		t.Fatalf("stop reason = %v", resp.StopReason)
	}
	if resp.Usage.InputTokens != 15 || resp.Usage.OutputTokens != 8 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
}

func TestAnthropicStream(t *testing.T) {
	sseData := `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","usage":{"input_tokens":20,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Bonjour"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu_1","name":"echo"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"msg\":\"hi\"}"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}}

event: message_stop
data: {"type":"message_stop"}

`
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseData)
	}))
	defer ts.Close()

	p := New(provider.Config{
		APIKey:  "ant-key",
		BaseURL: ts.URL,
	})

	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{Model: "claude-3-5-sonnet"}) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}

	resp := acc.Response()
	if resp.Message.Text() != "Bonjour" {
		t.Fatalf("text = %q, want Bonjour", resp.Message.Text())
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Name != "echo" {
		t.Fatalf("calls = %+v", resp.Message.ToolCalls)
	}
	if !strings.Contains(string(resp.Message.ToolCalls[0].Arguments), `"msg":"hi"`) {
		t.Fatalf("args = %s", string(resp.Message.ToolCalls[0].Arguments))
	}
	if resp.StopReason != react.StopToolCall {
		t.Fatalf("stop = %v", resp.StopReason)
	}
	if resp.Usage.InputTokens != 20 || resp.Usage.OutputTokens != 12 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
}

func TestAnthropicThinkingAndTurnCollapse(t *testing.T) {
	var capturedBody map[string]any

	mockClient := &stubClient{
		postFunc: func(_ context.Context, _ string, _ map[string]string, body io.Reader) (io.ReadCloser, error) {
			_ = json.NewDecoder(body).Decode(&capturedBody)
			respJSON := `{
				"id": "msg_456",
				"type": "message",
				"role": "assistant",
				"content": [
					{"type": "thinking", "thinking": "Thinking step 1", "signature": "sig_abc"},
					{"type": "text", "text": "Done."}
				],
				"stop_reason": "end_turn",
				"usage": {
					"input_tokens": 100,
					"output_tokens": 50,
					"cache_creation_input_tokens": 40,
					"cache_read_input_tokens": 60
				}
			}`
			return io.NopCloser(strings.NewReader(respJSON)), nil
		},
	}

	p := New(provider.Config{
		APIKey: "ant-key",
		Client: mockClient,
	})

	req := &react.Request{
		Model: "claude-3-7-sonnet",
		Messages: []react.Message{
			react.UserText("look at this"),
			{
				Role:               react.RoleAssistant,
				Reasoning:          "Prior thought",
				ReasoningSignature: "sig_123",
				ToolCalls: []react.ToolCall{
					{ID: "c1", Name: "t1", Arguments: []byte(`{}`)},
					{ID: "c2", Name: "t2", Arguments: []byte(`{}`)},
				},
			},
			{
				Role:       react.RoleTool,
				ToolCallID: "c1",
				Content:    []react.Part{react.TextPart("result 1")},
			},
			{
				Role:       react.RoleTool,
				ToolCallID: "c2",
				Content: []react.Part{
					react.TextPart("screenshot:"),
					react.ImageDataPart("image/png", []byte("fake-png-data")),
				},
			},
		},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	// 1. Verify response captured thinking and cache tokens
	if resp.Message.Reasoning != "Thinking step 1" {
		t.Errorf("expected Reasoning 'Thinking step 1', got %q", resp.Message.Reasoning)
	}
	if resp.Message.ReasoningSignature != "sig_abc" {
		t.Errorf("expected Signature 'sig_abc', got %q", resp.Message.ReasoningSignature)
	}
	if resp.Usage.CacheWriteTokens != 40 || resp.Usage.CacheReadTokens != 60 {
		t.Errorf("expected cache tokens 40/60, got %+v", resp.Usage)
	}

	// 2. Verify request body formatting
	messages, ok := capturedBody["messages"].([]any)
	if !ok {
		t.Fatalf("messages not a slice: %T", capturedBody["messages"])
	}

	// Should have exactly 3 messages: user, assistant, user (the 2 tool results collapsed into 1 user message!)
	if len(messages) != 3 {
		t.Fatalf("expected 3 collapsed messages, got %d", len(messages))
	}

	// Check assistant turn: thinking block must precede tool_use
	asstMsg := messages[1].(map[string]any)
	if asstMsg["role"] != "assistant" {
		t.Errorf("expected assistant role, got %v", asstMsg["role"])
	}
	asstContent := asstMsg["content"].([]any)
	if len(asstContent) < 3 {
		t.Fatalf("expected at least 3 blocks (thinking + 2 tool_use), got %d", len(asstContent))
	}
	firstBlock := asstContent[0].(map[string]any)
	if firstBlock["type"] != "thinking" || firstBlock["thinking"] != "Prior thought" || firstBlock["signature"] != "sig_123" {
		t.Errorf("expected first block to be thinking block with signature, got %+v", firstBlock)
	}

	// Check collapsed user turn: should have both tool results in one message
	userToolMsg := messages[2].(map[string]any)
	if userToolMsg["role"] != "user" {
		t.Errorf("expected user role for tool results, got %v", userToolMsg["role"])
	}
	toolResults := userToolMsg["content"].([]any)
	if len(toolResults) != 2 {
		t.Fatalf("expected 2 tool_results in single user turn, got %d", len(toolResults))
	}

	// Check second tool result has image block
	secondRes := toolResults[1].(map[string]any)
	if secondRes["tool_use_id"] != "c2" {
		t.Errorf("expected tool_use_id c2, got %v", secondRes["tool_use_id"])
	}
	secondContent, ok := secondRes["content"].([]any)
	if !ok || len(secondContent) != 2 {
		t.Fatalf("expected multimodal content array with 2 parts, got %+v", secondRes["content"])
	}
	imgBlock := secondContent[1].(map[string]any)
	if imgBlock["type"] != "image" {
		t.Errorf("expected image block, got %v", imgBlock["type"])
	}
}

func TestAnthropicImageURL(t *testing.T) {
	var capturedBody map[string]any
	mockClient := &stubClient{
		postFunc: func(_ context.Context, _ string, _ map[string]string, body io.Reader) (io.ReadCloser, error) {
			b, _ := io.ReadAll(body)
			_ = json.Unmarshal(b, &capturedBody)
			resp := messagesResponse{
				ID:         "msg_img",
				Type:       "message",
				Role:       "assistant",
				Content:    []contentBlock{{Type: "text", Text: "image seen"}},
				StopReason: "end_turn",
			}
			data, _ := json.Marshal(resp)
			return io.NopCloser(strings.NewReader(string(data))), nil
		},
	}

	p := New(provider.Config{
		APIKey: "ant-key",
		Client: mockClient,
	})

	userMsg := react.Message{
		Role: react.RoleUser,
		Content: []react.Part{
			react.TextPart("look at this:"),
			react.ImageURLPart("https://example.com/diagram.png"),
		},
	}
	toolMsg := react.ToolResultMessage("tu_1", "camera", []react.Part{
		react.ImageURLPart("https://example.com/photo.png"),
	}, false)

	req := &react.Request{
		Model:    "claude-3-5-sonnet",
		Messages: []react.Message{userMsg, toolMsg},
	}

	_, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}

	msgs, ok := capturedBody["messages"].([]any)
	if !ok || len(msgs) != 1 {
		t.Fatalf("expected 1 collapsed user message, got %+v", capturedBody["messages"])
	}

	// Verify user message image
	userParts := msgs[0].(map[string]any)["content"].([]any)
	if len(userParts) < 3 {
		t.Fatalf("expected at least 3 content blocks, got %+v", userParts)
	}
	imgPart := userParts[1].(map[string]any)
	if imgPart["type"] != "image" {
		t.Fatalf("expected type image, got %v", imgPart["type"])
	}
	source := imgPart["source"].(map[string]any)
	if source["type"] != "url" || source["url"] != "https://example.com/diagram.png" {
		t.Fatalf("expected URL source, got %+v", source)
	}

	// Verify tool result image
	toolRes := userParts[2].(map[string]any)
	toolContentList := toolRes["content"].([]any)
	toolImgPart := toolContentList[0].(map[string]any)
	toolImgSource := toolImgPart["source"].(map[string]any)
	if toolImgSource["type"] != "url" || toolImgSource["url"] != "https://example.com/photo.png" {
		t.Fatalf("expected tool URL source, got %+v", toolImgSource)
	}
}

func TestAnthropicStream_Error(t *testing.T) {
	sseData := `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","usage":{"input_tokens":10,"output_tokens":0}}}

event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}
`
	p := New(provider.Config{
		APIKey: "ant-key",
		Client: &stubClient{
			streamFunc: func(_ context.Context, _ string, _ map[string]string, _ io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return provider.ReadSSE(strings.NewReader(sseData))
			},
		},
	})

	var errFound error
	for _, err := range p.Stream(context.Background(), &react.Request{Model: "claude-3-5-sonnet"}) {
		if err != nil {
			errFound = err
			break
		}
	}

	if errFound == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(errFound.Error(), "Overloaded") {
		t.Fatalf("expected 'Overloaded' in error, got %v", errFound)
	}
}

func TestAnthropicStream_UnexpectedEOF(t *testing.T) {
	sseData := `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","usage":{"input_tokens":10,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Incomplete response"}}
`
	p := New(provider.Config{
		APIKey: "ant-key",
		Client: &stubClient{
			streamFunc: func(_ context.Context, _ string, _ map[string]string, _ io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return provider.ReadSSE(strings.NewReader(sseData))
			},
		},
	})

	var errFound error
	for _, err := range p.Stream(context.Background(), &react.Request{Model: "claude-3-5-sonnet"}) {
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

func TestAnthropicRedactedThinkingAndUnsignedReasoning(t *testing.T) {
	var capturedBody map[string]any

	mockClient := &stubClient{
		postFunc: func(_ context.Context, _ string, _ map[string]string, body io.Reader) (io.ReadCloser, error) {
			_ = json.NewDecoder(body).Decode(&capturedBody)
			respJSON := `{
				"id": "msg_redacted",
				"type": "message",
				"role": "assistant",
				"content": [
					{"type": "thinking", "thinking": "Step 1. ", "signature": "sig_part1"},
					{"type": "redacted_thinking", "data": "encrypted_blob_xyz"},
					{"type": "thinking", "thinking": "Step 2.", "signature": "sig_final"},
					{"type": "text", "text": "Final answer."}
				],
				"stop_reason": "end_turn",
				"usage": {"input_tokens": 10, "output_tokens": 20}
			}`
			return io.NopCloser(strings.NewReader(respJSON)), nil
		},
	}

	p := New(provider.Config{
		APIKey: "ant-key",
		Client: mockClient,
	})

	// 1. Send an assistant turn with unsigned reasoning (e.g. from another provider)
	// and another turn with signed reasoning + redacted_thinking.
	req := &react.Request{
		Model: "claude-3-7-sonnet",
		Messages: []react.Message{
			react.UserText("q1"),
			{
				Role:      react.RoleAssistant,
				Reasoning: "Unsigned reasoning from DeepSeek",
				Content:   []react.Part{react.TextPart("a1")},
			},
			react.UserText("q2"),
			{
				Role:               react.RoleAssistant,
				Reasoning:          "Signed thought",
				ReasoningSignature: "sig_valid",
				RedactedThinking:   []string{"redacted_data_1"},
				Content:            []react.Part{react.TextPart("a2")},
			},
			react.UserText("q3"),
		},
		ResponseFormat: &react.ResponseFormat{
			Type:   "json_schema",
			Name:   "answer_schema",
			Schema: json.RawMessage(`{"type":"object","properties":{"ans":{"type":"string"}},"required":["ans"]}`),
		},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	// Verify multiple thinking blocks are concatenated and redacted_thinking is preserved
	if resp.Message.Reasoning != "Step 1. Step 2." {
		t.Errorf("Reasoning = %q, want 'Step 1. Step 2.'", resp.Message.Reasoning)
	}
	if resp.Message.ReasoningSignature != "sig_final" {
		t.Errorf("ReasoningSignature = %q, want 'sig_final'", resp.Message.ReasoningSignature)
	}
	if len(resp.Message.RedactedThinking) != 1 || resp.Message.RedactedThinking[0] != "encrypted_blob_xyz" {
		t.Errorf("RedactedThinking = %+v, want ['encrypted_blob_xyz']", resp.Message.RedactedThinking)
	}

	// Verify unsigned thinking block was omitted on first assistant message
	msgs := capturedBody["messages"].([]any)
	asst1 := msgs[1].(map[string]any)["content"].([]any)
	if len(asst1) != 1 || asst1[0].(map[string]any)["type"] != "text" {
		t.Fatalf("expected unsigned thinking block to be omitted in asst1, got %+v", asst1)
	}

	// Verify signed thinking + redacted_thinking were sent on second assistant message
	asst2 := msgs[3].(map[string]any)["content"].([]any)
	if len(asst2) != 3 {
		t.Fatalf("expected 3 blocks (thinking, redacted_thinking, text) in asst2, got %+v", asst2)
	}
	if asst2[0].(map[string]any)["type"] != "thinking" || asst2[0].(map[string]any)["signature"] != "sig_valid" {
		t.Errorf("unexpected thinking block: %+v", asst2[0])
	}
	if asst2[1].(map[string]any)["type"] != "redacted_thinking" || asst2[1].(map[string]any)["data"] != "redacted_data_1" {
		t.Errorf("unexpected redacted_thinking block: %+v", asst2[1])
	}

	// Verify output_config for ResponseFormat
	outCfg, ok := capturedBody["output_config"].(map[string]any)
	if !ok {
		t.Fatalf("expected output_config in request body, got %+v", capturedBody["output_config"])
	}
	fmtMap, ok := outCfg["format"].(map[string]any)
	if !ok || fmtMap["type"] != "json_schema" {
		t.Fatalf("expected format.type == json_schema, got %+v", outCfg)
	}
	schemaMap := fmtMap["schema"].(map[string]any)
	if schemaMap["additionalProperties"] != false {
		t.Errorf("expected additionalProperties: false on schema, got %+v", schemaMap)
	}
}

func TestAnthropicStream_RedactedThinking(t *testing.T) {
	sseData := `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","usage":{"input_tokens":10,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"stream_redacted_blob"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}
`
	p := New(provider.Config{
		APIKey: "ant-key",
		Client: &stubClient{
			streamFunc: func(_ context.Context, _ string, _ map[string]string, _ io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return provider.ReadSSE(strings.NewReader(sseData))
			},
		},
	})

	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{Model: "claude-3-7-sonnet"}) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}

	resp := acc.Response()
	if len(resp.Message.RedactedThinking) != 1 || resp.Message.RedactedThinking[0] != "stream_redacted_blob" {
		t.Fatalf("expected RedactedThinking ['stream_redacted_blob'], got %+v", resp.Message.RedactedThinking)
	}
}

func TestAnthropicConsecutiveUserCollapseAndEmptyBlocks(t *testing.T) {
	var capturedBody map[string]any
	p := New(provider.Config{
		APIKey: "ant-key",
		Client: &stubClient{
			postFunc: func(_ context.Context, _ string, _ map[string]string, body io.Reader) (io.ReadCloser, error) {
				_ = json.NewDecoder(body).Decode(&capturedBody)
				return io.NopCloser(strings.NewReader(`{"id":"m1","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"refusal"}`)), nil
			},
		},
	})

	req := &react.Request{
		Model: "claude-3-7-sonnet",
		Messages: []react.Message{
			react.UserText("hello"),
			react.UserText("<system-reminder>\ncontext\n</system-reminder>"),
			{
				Role:      react.RoleAssistant,
				Reasoning: "unsigned only, should not emit empty assistant turn",
			},
			{
				Role:    react.RoleAssistant,
				Content: []react.Part{react.TextPart("calling tool")},
				ToolCalls: []react.ToolCall{
					{ID: "tu_1", Name: "t1", Arguments: json.RawMessage(`{}`)},
				},
			},
			react.ToolResultMessage("tu_1", "t1", []react.Part{react.TextPart("result")}, false),
			react.UserText("<system-reminder>\nafter tool\n</system-reminder>"),
		},
		Tools: []react.ToolSpec{
			{Name: "t1", Description: "d", InputSchema: json.RawMessage(`{"type":"object"}`)},
		},
		ToolChoice: react.ToolChoiceNone,
		Extra:      map[string]any{"max_tokens": 16000},
	}

	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.StopReason != react.StopContentFilter {
		t.Fatalf("expected refusal -> StopContentFilter, got %q", resp.StopReason)
	}

	// Extra max_tokens must not be overwritten by 4096 default
	if got := capturedBody["max_tokens"].(float64); got != 16000 {
		t.Fatalf("max_tokens = %v, want 16000", got)
	}

	// ToolChoiceNone must send {"type":"none"}
	tc, ok := capturedBody["tool_choice"].(map[string]any)
	if !ok || tc["type"] != "none" {
		t.Fatalf("tool_choice = %+v, want {type: none}", capturedBody["tool_choice"])
	}

	// Messages must strictly alternate: [user (2 text blocks), assistant, user (tool_result + reminder)]
	msgs := capturedBody["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("expected 3 alternating messages, got %d: %+v", len(msgs), msgs)
	}
	if msgs[0].(map[string]any)["role"] != "user" || len(msgs[0].(map[string]any)["content"].([]any)) != 2 {
		t.Fatalf("msg 0 = %+v", msgs[0])
	}
	if msgs[1].(map[string]any)["role"] != "assistant" {
		t.Fatalf("msg 1 = %+v", msgs[1])
	}
	if msgs[2].(map[string]any)["role"] != "user" || len(msgs[2].(map[string]any)["content"].([]any)) != 2 {
		t.Fatalf("msg 2 = %+v", msgs[2])
	}
}

func TestAnthropicStreamUsageNonAliasingAndEventFallback(t *testing.T) {
	// No "event:" lines — relies on JSON "type" fallback
	sseData := `data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","usage":{"input_tokens":10,"output_tokens":1}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":25}}

data: {"type":"message_stop"}
`
	p := New(provider.Config{
		APIKey: "ant-key",
		Client: &stubClient{
			streamFunc: func(_ context.Context, _ string, _ map[string]string, _ io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return provider.ReadSSE(strings.NewReader(sseData))
			},
		},
	})

	var usageEvents []*react.Usage
	var acc react.Accumulator
	for ev, err := range p.Stream(context.Background(), &react.Request{Model: "claude-3-7-sonnet"}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Type == react.StreamUsage {
			usageEvents = append(usageEvents, ev.Usage)
		}
		acc.Add(ev)
	}
	if len(usageEvents) != 2 {
		t.Fatalf("expected 2 usage events, got %d", len(usageEvents))
	}
	if usageEvents[0].OutputTokens != 1 || usageEvents[1].OutputTokens != 25 {
		t.Fatalf("StreamUsage pointer aliased across events: first=%+v second=%+v", usageEvents[0], usageEvents[1])
	}
	if acc.Response().Message.Text() != "Hi" {
		t.Fatalf("text = %q, want Hi", acc.Response().Message.Text())
	}
}

func TestAnthropicEdgeCasesAndHeaderCloning(t *testing.T) {
	// Constructor clones cfg.Headers so post-construction mutation does not affect requests
	hdrs := map[string]string{"X-Custom": "v1"}
	pClone := New(provider.Config{APIKey: "k", Headers: hdrs})
	hdrs["X-Custom"] = "mutated"
	if got := pClone.headers()["X-Custom"]; got != "v1" {
		t.Fatalf("expected cloned header 'v1', got %q", got)
	}

	// Generate HTTP error & decode error & empty tool_use input default
	pErr := New(provider.Config{
		Client: &stubClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return nil, errors.New("post fail")
			},
		},
	})
	if _, err := pErr.Generate(context.Background(), &react.Request{Model: "claude"}); err == nil || !strings.Contains(err.Error(), "post fail") {
		t.Fatalf("expected post fail, got %v", err)
	}

	pBadJSON := New(provider.Config{
		Client: &stubClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return io.NopCloser(strings.NewReader("{bad")), nil
			},
		},
	})
	if _, err := pBadJSON.Generate(context.Background(), &react.Request{Model: "claude"}); err == nil || !strings.Contains(err.Error(), "decode response") {
		t.Fatalf("expected decode error, got %v", err)
	}

	pEmptyToolInput := New(provider.Config{
		Client: &stubClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return io.NopCloser(strings.NewReader(`{"content":[{"type":"tool_use","id":"t1","name":"ping"}],"stop_reason":"tool_use"}`)), nil
			},
		},
	})
	resp, err := pEmptyToolInput.Generate(context.Background(), &react.Request{Model: "claude"})
	if err != nil || len(resp.Message.ToolCalls) != 1 || string(resp.Message.ToolCalls[0].Arguments) != "{}" {
		t.Fatalf("expected default '{}' tool input, got resp=%+v err=%v", resp, err)
	}

	// Stream upstream error, thinking/signature deltas, full message_delta usage, message_stop without stop_reason, early consumer break
	pStreamErr := New(provider.Config{
		Client: &stubClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					yield(provider.SSEEvent{}, errors.New("stream net fail"))
				}
			},
		},
	})
	var gotSErr error
	for _, err := range pStreamErr.Stream(context.Background(), &react.Request{Model: "claude"}) {
		gotSErr = err
	}
	if gotSErr == nil || !strings.Contains(gotSErr.Error(), "stream net fail") {
		t.Fatalf("expected stream net fail, got %v", gotSErr)
	}

	events := []provider.SSEEvent{
		{Event: "message_start", Data: `{"message":{"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":2,"cache_creation_input_tokens":3}}}`},
		{Event: "content_block_start", Data: `{"index":0,"content_block":{"type":"redacted_thinking","data":"enc1"}}`},
		{Event: "content_block_delta", Data: `{"index":1,"delta":{"type":"thinking_delta","thinking":"deep thought"}}`},
		{Event: "content_block_delta", Data: `{"index":1,"delta":{"type":"signature_delta","signature":"sig_abc"}}`},
		{Event: "content_block_delta", Data: `{"index":2,"delta":{"type":"text_delta","text":"hi"}}`},
		{Event: "content_block_start", Data: `{"index":3,"content_block":{"type":"tool_use","id":"tu1","name":"fn"}}`},
		{Event: "content_block_delta", Data: `{"index":3,"delta":{"type":"input_json_delta","partial_json":"{}"}}`},
		{Event: "message_delta", Data: `{"delta":{"stop_reason":"max_tokens"},"usage":{"input_tokens":11,"output_tokens":20,"cache_read_input_tokens":4,"cache_creation_input_tokens":5}}`},
		{Event: "message_stop", Data: `{}`},
	}
	pRich := New(provider.Config{
		Client: &stubClient{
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
	for ev, err := range pRich.Stream(context.Background(), &react.Request{Model: "claude"}) {
		if err != nil {
			t.Fatalf("unexpected stream error: %v", err)
		}
		acc.Add(ev)
	}
	out := acc.Response()
	if out.Reasoning != "deep thought" || out.Message.ReasoningSignature != "sig_abc" || out.StopReason != react.StopLength {
		t.Fatalf("unexpected streamed response: %+v", out)
	}
	for stopAfter := 1; stopAfter <= 9; stopAfter++ {
		n := 0
		for range pRich.Stream(context.Background(), &react.Request{Model: "claude"}) {
			n++
			if n >= stopAfter {
				break
			}
		}
	}

	// message_stop without prior stop_reason in message_delta emits StopEnd
	pStopOnly := New(provider.Config{
		Client: &stubClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					yield(provider.SSEEvent{Event: "message_stop", Data: `{}`}, nil)
				}
			},
		},
	})
	var stopEv react.StreamEvent
	for ev, err := range pStopOnly.Stream(context.Background(), &react.Request{Model: "claude"}) {
		if err != nil {
			t.Fatal(err)
		}
		stopEv = ev
	}
	if stopEv.Type != react.StreamDone || stopEv.StopReason != react.StopEnd {
		t.Fatalf("expected StopEnd on message_stop, got %+v", stopEv)
	}

	// buildRequestBody options: MaxTokens, Temperature, System + RoleSystem, invalid tool args, ToolChoice variants, OutputConfig, default image mime, mapStopReason
	temp := 0.5
	req := &react.Request{
		Model:       "claude",
		System:      "top sys",
		MaxTokens:   512,
		Temperature: &temp,
		Messages: []react.Message{
			react.SystemText("inline sys"),
			{Role: react.RoleUser, Content: []react.Part{react.ImageDataPart("", []byte("img"))}},
			{Role: react.RoleAssistant, ToolCalls: []react.ToolCall{{ID: "1", Name: "fn", Arguments: json.RawMessage(`{invalid`)}}},
		},
		Tools:      []react.ToolSpec{{Name: "fn", Description: "d", InputSchema: json.RawMessage(`{"type":"object"}`)}},
		ToolChoice: react.ToolChoiceAuto,
	}
	bAuto := pClone.buildRequestBody(req, false)
	if bAuto["max_tokens"] != 512 || bAuto["temperature"] != 0.5 || bAuto["system"] != "top sys\n\ninline sys" {
		t.Fatalf("unexpected buildRequestBody: %+v", bAuto)
	}
	for _, choice := range []string{react.ToolChoiceRequired, "fn", ""} {
		req.ToolChoice = choice
		_ = pClone.buildRequestBody(req, false)
	}

	if oc := buildAnthropicOutputConfig(&react.ResponseFormat{Schema: json.RawMessage(`{"type":"object"}`)}); oc == nil {
		t.Fatal("expected inferred json_schema output_config")
	}
	if oc := buildAnthropicOutputConfig(&react.ResponseFormat{Type: "json_object"}); oc == nil {
		t.Fatal("expected json_object output_config")
	}
	if oc := buildAnthropicOutputConfig(&react.ResponseFormat{Type: "unknown"}); oc != nil {
		t.Fatalf("expected nil output_config for unknown type, got %+v", oc)
	}
	if mapStopReason("max_tokens") != react.StopLength || mapStopReason("something_else") != react.StopOther {
		t.Fatal("unexpected mapStopReason")
	}
}

func TestAnthropicHardeningErrorsAndHeaders(t *testing.T) {
	// Canonical header override via mixed case
	p := New(provider.Config{
		APIKey:  "default-key",
		Headers: map[string]string{"Anthropic-Version": "2024-01-01", "X-Api-Key": "override-key"},
	})
	h := p.headers()
	if h["Anthropic-Version"] != "2024-01-01" || h["X-Api-Key"] != "override-key" || len(h) != 3 {
		t.Fatalf("expected deterministic canonical override, got %+v", h)
	}

	// HTTP 200 error payload in Generate must return an error
	p200Err := New(provider.Config{
		Client: &stubClient{
			postFunc: func(context.Context, string, map[string]string, io.Reader) (io.ReadCloser, error) {
				return io.NopCloser(strings.NewReader(`{"type":"error","error":{"type":"overloaded_error","message":"busy"}}`)), nil
			},
		},
	})
	if _, err := p200Err.Generate(context.Background(), &react.Request{Model: "claude"}); err == nil || !strings.Contains(err.Error(), "busy") {
		t.Fatalf("expected HTTP 200 error payload to fail Generate, got %v", err)
	}

	// Invalid JSON in Stream must surface an error instead of being silently dropped
	pBadStream := New(provider.Config{
		Client: &stubClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					yield(provider.SSEEvent{Event: "content_block_delta", Data: `{not-json`}, nil)
				}
			},
		},
	})
	var streamErr error
	for _, err := range pBadStream.Stream(context.Background(), &react.Request{Model: "claude"}) {
		if err != nil {
			streamErr = err
		}
	}
	if streamErr == nil || !strings.Contains(streamErr.Error(), "invalid json") {
		t.Fatalf("expected invalid json stream error, got %v", streamErr)
	}

	// Canceled context must propagate context.Canceled
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	pCancel := New(provider.Config{
		Client: &stubClient{
			streamFunc: func(context.Context, string, map[string]string, io.Reader) iter.Seq2[provider.SSEEvent, error] {
				return func(yield func(provider.SSEEvent, error) bool) {
					yield(provider.SSEEvent{}, context.Canceled)
				}
			},
		},
	})
	var cancelErr error
	for _, err := range pCancel.Stream(cctx, &react.Request{Model: "claude"}) {
		if err != nil {
			cancelErr = err
		}
	}
	if !errors.Is(cancelErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", cancelErr)
	}
}

func TestAnthropicPromptCacheAndMidHistorySystem(t *testing.T) {
	var capturedBody map[string]any

	mockClient := &stubClient{
		postFunc: func(_ context.Context, _ string, _ map[string]string, body io.Reader) (io.ReadCloser, error) {
			_ = json.NewDecoder(body).Decode(&capturedBody)
			return io.NopCloser(strings.NewReader(`{
				"id": "msg_cache",
				"type": "message",
				"role": "assistant",
				"content": [{"type": "text", "text": "ok"}],
				"stop_reason": "end_turn",
				"usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 90}
			}`)), nil
		},
	}

	p := New(provider.Config{APIKey: "ant-key", Client: mockClient}, WithCacheTTL("1h"))
	req := &react.Request{
		Model:  "claude-sonnet-4-5",
		System: "Base system.",
		Tools: []react.ToolSpec{
			{Name: "alpha", Description: "first", InputSchema: json.RawMessage(`{"type":"object"}`)},
			{Name: "beta", Description: "second", InputSchema: json.RawMessage(`{"type":"object"}`)},
		},
		Messages: []react.Message{
			react.SystemText("Leading system."),
			react.UserText("hello"),
			react.AssistantText("hi"),
			react.SystemText("Mid-conversation update."),
		},
	}
	if _, err := p.Generate(context.Background(), req); err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	// 1. System prompt is serialized as cached content blocks containing ONLY base + leading system.
	sysBlocks, ok := capturedBody["system"].([]any)
	if !ok || len(sysBlocks) != 1 {
		t.Fatalf("expected 1 cached system block, got %+v", capturedBody["system"])
	}
	sys0 := sysBlocks[0].(map[string]any)
	if sys0["text"] != "Base system.\n\nLeading system." {
		t.Fatalf("mid-conversation system leaked into top-level system: %q", sys0["text"])
	}
	sysCC := sys0["cache_control"].(map[string]any)
	if sysCC["type"] != "ephemeral" || sysCC["ttl"] != "1h" {
		t.Fatalf("unexpected system cache_control: %+v", sysCC)
	}

	// 2. Last tool carries cache_control, earlier tool does not.
	tools := capturedBody["tools"].([]any)
	if _, has := tools[0].(map[string]any)["cache_control"]; has {
		t.Fatalf("expected cache_control only on last tool, got on first: %+v", tools[0])
	}
	toolCC := tools[1].(map[string]any)["cache_control"].(map[string]any)
	if toolCC["type"] != "ephemeral" || toolCC["ttl"] != "1h" {
		t.Fatalf("unexpected tool cache_control: %+v", toolCC)
	}

	// 3. Mid-conversation RoleSystem converted in-place to <system-reminder> user message with cache_control.
	msgs := capturedBody["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("expected 3 messages (user, assistant, user reminder), got %d: %+v", len(msgs), msgs)
	}
	lastMsg := msgs[2].(map[string]any)
	if lastMsg["role"] != "user" {
		t.Fatalf("expected mid-conversation system converted to user role, got %v", lastMsg["role"])
	}
	lastBlocks := lastMsg["content"].([]any)
	lastBlk := lastBlocks[len(lastBlocks)-1].(map[string]any)
	if !strings.Contains(lastBlk["text"].(string), "<system-reminder>\nMid-conversation update.\n</system-reminder>") {
		t.Fatalf("expected <system-reminder> wrapper, got %q", lastBlk["text"])
	}
	msgCC := lastBlk["cache_control"].(map[string]any)
	if msgCC["type"] != "ephemeral" || msgCC["ttl"] != "1h" {
		t.Fatalf("unexpected message cache_control: %+v", msgCC)
	}
}
