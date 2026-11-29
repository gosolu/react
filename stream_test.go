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
