package react

import (
	"encoding/json"
	"testing"
)

func TestAccumulatorRoundTrip(t *testing.T) {
	resp := &Response{
		Message: Message{
			Role:    RoleAssistant,
			Content: []Part{TextPart("héllo wörld, let me check")},
			ToolCalls: []ToolCall{
				{ID: "a", Name: "add", Arguments: []byte(`{"a":1,"b":2}`)},
				{ID: "b", Name: "echo", Arguments: []byte(`{"s":"x"}`)},
			},
		},
		Reasoning:  "thinking...",
		StopReason: StopToolCall,
		Usage:      Usage{InputTokens: 7, OutputTokens: 3},
	}
	var acc Accumulator
	for ev, err := range StreamResponse(resp, 3) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}
	got := acc.Response()
	if got.Message.Text() != resp.Message.Text() {
		t.Fatalf("text = %q", got.Message.Text())
	}
	if got.Reasoning != resp.Reasoning {
		t.Fatalf("reasoning = %q", got.Reasoning)
	}
	if len(got.Message.ToolCalls) != 2 || string(got.Message.ToolCalls[1].Arguments) != `{"s":"x"}` || got.Message.ToolCalls[0].ID != "a" {
		t.Fatalf("calls = %+v", got.Message.ToolCalls)
	}
	if got.StopReason != StopToolCall || got.Usage != resp.Usage {
		t.Fatalf("stop=%v usage=%+v", got.StopReason, got.Usage)
	}
}

func TestAccumulatorDefaults(t *testing.T) {
	var acc Accumulator
	acc.Add(StreamEvent{Type: StreamToolCallStart, Index: 5, ToolCallID: "x", ToolName: "noargs"})
	r := acc.Response()
	if string(r.Message.ToolCalls[0].Arguments) != "{}" || r.StopReason != StopToolCall {
		t.Fatalf("%+v", r)
	}
}

func TestAccumulatorReasoningDetailsAndClone(t *testing.T) {
	var acc Accumulator
	acc.Add(StreamEvent{
		Type: StreamReasoningDelta,
		Text: "Part A. ",
		ReasoningDetails: []json.RawMessage{
			json.RawMessage(`{"type":"reasoning.text","id":"r1","format":"anthropic-claude-v1","index":0,"text":"Part A. "}`),
		},
	})
	acc.Add(StreamEvent{
		Type: StreamReasoningDelta,
		Text: "Part B.",
		ReasoningDetails: []json.RawMessage{
			json.RawMessage(`{"type":"reasoning.text","id":"r1","format":"anthropic-claude-v1","index":0,"text":"Part B."}`),
		},
	})
	acc.Add(StreamEvent{
		Type: StreamReasoningDelta,
		ReasoningDetails: []json.RawMessage{
			json.RawMessage(`{"type":"reasoning.text","id":"r1","format":"anthropic-claude-v1","index":0,"signature":"sig_123"}`),
		},
	})
	encRaw := `{"type":"reasoning.encrypted","id":"r2","format":"openai-responses-v1","index":1,"data":"opaque","custom_field":true}`
	acc.Add(StreamEvent{
		Type:             StreamReasoningDelta,
		ReasoningDetails: []json.RawMessage{json.RawMessage(encRaw)},
	})
	acc.Add(StreamEvent{Type: StreamTextDelta, Text: "Done"})
	acc.Add(StreamEvent{Type: StreamDone, StopReason: StopEnd})

	resp := acc.Response()
	if resp.Reasoning != "Part A. Part B." || resp.Message.Reasoning != "Part A. Part B." {
		t.Fatalf("reasoning = %q / %q", resp.Reasoning, resp.Message.Reasoning)
	}
	if len(resp.Message.ReasoningDetails) != 2 {
		t.Fatalf("expected 2 reasoning details, got %d: %s", len(resp.Message.ReasoningDetails), resp.Message.ReasoningDetails)
	}

	var b0 map[string]any
	if err := json.Unmarshal(resp.Message.ReasoningDetails[0], &b0); err != nil {
		t.Fatalf("unmarshal b0: %v", err)
	}
	if b0["text"] != "Part A. Part B." || b0["signature"] != "sig_123" || b0["id"] != "r1" {
		t.Fatalf("unexpected merged block 0: %+v", b0)
	}
	// Single unmerged encrypted block should preserve exact original bytes verbatim.
	if string(resp.Message.ReasoningDetails[1]) != encRaw {
		t.Fatalf("unmerged block 1 mutated:\ngot:  %s\nwant: %s", string(resp.Message.ReasoningDetails[1]), encRaw)
	}

	// Verify StreamResponse round-trips ReasoningDetails cleanly.
	var acc2 Accumulator
	for ev, err := range StreamResponse(resp, 4) {
		if err != nil {
			t.Fatal(err)
		}
		acc2.Add(ev)
	}
	rt := acc2.Response()
	if len(rt.Message.ReasoningDetails) != 2 || string(rt.Message.ReasoningDetails[1]) != encRaw {
		t.Fatalf("round-tripped ReasoningDetails mismatch: %s", rt.Message.ReasoningDetails)
	}

	// Verify Message.Clone deep-copies ReasoningDetails.
	cloned := resp.Message.Clone()
	cloned.ReasoningDetails[0][0] = 'X'
	if resp.Message.ReasoningDetails[0][0] == 'X' {
		t.Fatal("Message.Clone aliased ReasoningDetails bytes")
	}
}

func TestAccumulatorAndStreamResponseEdgeCases(t *testing.T) {
	var acc Accumulator
	acc.Add(StreamEvent{Type: StreamTextDelta, Text: "hello"})
	if acc.Text() != "hello" {
		t.Fatalf("Text() = %q", acc.Text())
	}
	acc.Add(StreamEvent{Type: StreamToolCallStart, Index: 0, ToolCallID: "c1", ToolName: "fn"})
	acc.Add(StreamEvent{Type: StreamToolCallDelta, Index: 0, Signature: "sig_tool", ArgsDelta: `{"a":1}`})
	// Reasoning details edge cases: empty, null, non-JSON raw, merge by type+id without index, signature concat + dedup
	acc.Add(StreamEvent{
		Type: StreamReasoningDelta,
		ReasoningDetails: []json.RawMessage{
			json.RawMessage(`   `),
			json.RawMessage(`null`),
			json.RawMessage(`"raw-string"`),
			json.RawMessage(`{"type":"reasoning.summary","id":"s1","summary":"A","signature":"sig1","meta":null}`),
			json.RawMessage(`{"type":"reasoning.summary","id":"s1","summary":"B","signature":"sig1","extra":"added"}`),
			json.RawMessage(`{"type":"reasoning.summary","id":"s1","signature":"_part2"}`),
		},
	})
	// Tool call with StopEnd coerced to StopToolCall when tools exist
	acc.Add(StreamEvent{Type: StreamDone, StopReason: StopEnd})
	resp := acc.Response()
	if resp.Message.ToolCalls[0].ThoughtSignature != "sig_tool" {
		t.Fatalf("ThoughtSignature = %q", resp.Message.ToolCalls[0].ThoughtSignature)
	}
	if resp.StopReason != StopToolCall {
		t.Fatalf("expected StopToolCall coercion, got %q", resp.StopReason)
	}
	if len(resp.Message.ReasoningDetails) != 2 {
		t.Fatalf("expected 2 reasoning details (raw + merged), got %d", len(resp.Message.ReasoningDetails))
	}
	var merged map[string]any
	if err := json.Unmarshal(resp.Message.ReasoningDetails[1], &merged); err != nil {
		t.Fatal(err)
	}
	if merged["summary"] != "AB" || merged["signature"] != "sig1_part2" || merged["extra"] != "added" {
		t.Fatalf("unexpected merged reasoning detail: %+v", merged)
	}

	// StreamResponse: signature-only reasoning, RedactedThinking, and early break at every yield point
	richResp := &Response{
		Message: Message{
			Role:               RoleAssistant,
			ReasoningSignature: "sig-only",
			RedactedThinking:   []string{"enc-block"},
			ReasoningDetails:   []json.RawMessage{json.RawMessage(`{"type":"r"}`)},
			Content:            []Part{TextPart("abcdef")},
			ToolCalls:          []ToolCall{{ID: "1", Name: "fn", Arguments: json.RawMessage(`{"x":1}`)}},
		},
		Usage:      Usage{InputTokens: 1, OutputTokens: 2},
		StopReason: StopToolCall,
	}
	for stopAfter := 1; stopAfter <= 10; stopAfter++ {
		count := 0
		for range StreamResponse(richResp, 2) {
			count++
			if count >= stopAfter {
				break
			}
		}
	}

	// StreamResponse with reasoning text + signature across chunks and early break
	textReasonResp := &Response{
		Message: Message{Role: RoleAssistant, Reasoning: "abcdef", ReasoningSignature: "sig"},
	}
	for range StreamResponse(textReasonResp, 2) {
		break
	}

	// chunk edge cases: empty string and n smaller than a multi-byte UTF-8 rune
	if got := chunk("", 4); got != nil {
		t.Fatalf("chunk empty = %v", got)
	}
	if got := chunk("你好", 1); len(got) != 2 || got[0] != "你" || got[1] != "好" {
		t.Fatalf("chunk multibyte with n=1 = %v", got)
	}
}
