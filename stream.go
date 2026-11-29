package react

import (
	"bytes"
	"encoding/json"
	"iter"
	"strings"
	"unicode/utf8"
)

// StreamEventType identifies a StreamEvent.
type StreamEventType int

const (
	// StreamTextDelta carries a fragment of assistant text in Text.
	StreamTextDelta StreamEventType = iota + 1
	// StreamReasoningDelta carries a fragment of reasoning text in Text.
	StreamReasoningDelta
	// StreamToolCallStart announces a new tool call at Index with ToolCallID/ToolName.
	StreamToolCallStart
	// StreamToolCallDelta carries a fragment of JSON arguments for the call at Index.
	StreamToolCallDelta
	// StreamUsage reports token usage (fields that are zero are "unknown").
	StreamUsage
	// StreamDone signals the end of the response with StopReason.
	StreamDone
)

// StreamEvent is a single incremental event from a streaming provider.
type StreamEvent struct {
	Type             StreamEventType
	Text             string
	Signature        string            // cryptographic signature for reasoning (Anthropic)
	RedactedThinking string            // encrypted redacted thinking payload (Anthropic)
	ReasoningDetails []json.RawMessage // structured reasoning blocks (OpenRouter)
	Index            int
	ToolCallID       string
	ToolName         string
	ArgsDelta        string
	Usage            *Usage
	StopReason       StopReason
}

type toolAcc struct {
	id, name   string
	thoughtSig string
	args       strings.Builder
}

type reasoningDetailAcc struct {
	typ      string
	id       string
	index    int
	hasIndex bool
	raw      json.RawMessage
	fields   map[string]any
	merged   bool
}

// Accumulator folds a sequence of StreamEvents into a Response.
// The zero value is ready to use.
type Accumulator struct {
	text             strings.Builder
	reasoning        strings.Builder
	reasoningSig     strings.Builder
	redactedThinking []string
	reasoningDetails []*reasoningDetailAcc
	calls            []*toolAcc
	byIndex          map[int]*toolAcc
	usage            Usage
	stop             StopReason
}

// Add applies an event.
func (a *Accumulator) Add(ev StreamEvent) {
	switch ev.Type {
	case StreamTextDelta:
		a.text.WriteString(ev.Text)
	case StreamReasoningDelta:
		a.reasoning.WriteString(ev.Text)
		if ev.Signature != "" {
			a.reasoningSig.WriteString(ev.Signature)
		}
		if ev.RedactedThinking != "" {
			a.redactedThinking = append(a.redactedThinking, ev.RedactedThinking)
		}
		for _, rd := range ev.ReasoningDetails {
			a.addReasoningDetail(rd)
		}
	case StreamToolCallStart:
		c := a.call(ev.Index)
		if ev.ToolCallID != "" {
			c.id = ev.ToolCallID
		}
		if ev.ToolName != "" {
			c.name = ev.ToolName
		}
		if ev.Signature != "" {
			c.thoughtSig = ev.Signature
		}
		c.args.WriteString(ev.ArgsDelta)
	case StreamToolCallDelta:
		c := a.call(ev.Index)
		if ev.Signature != "" {
			c.thoughtSig = ev.Signature
		}
		c.args.WriteString(ev.ArgsDelta)
	case StreamUsage:
		if ev.Usage != nil {
			if ev.Usage.InputTokens > 0 {
				a.usage.InputTokens = ev.Usage.InputTokens
			}
			if ev.Usage.OutputTokens > 0 {
				a.usage.OutputTokens = ev.Usage.OutputTokens
			}
			if ev.Usage.CacheReadTokens > 0 {
				a.usage.CacheReadTokens = ev.Usage.CacheReadTokens
			}
			if ev.Usage.CacheWriteTokens > 0 {
				a.usage.CacheWriteTokens = ev.Usage.CacheWriteTokens
			}
		}
	case StreamDone:
		if ev.StopReason != "" {
			a.stop = ev.StopReason
		}
	}
}

func (a *Accumulator) addReasoningDetail(raw json.RawMessage) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return
	}
	rawCopy := append(json.RawMessage(nil), trimmed...)
	var fields map[string]any
	if err := json.Unmarshal(rawCopy, &fields); err != nil || fields == nil {
		a.reasoningDetails = append(a.reasoningDetails, &reasoningDetailAcc{raw: rawCopy})
		return
	}
	typ, _ := fields["type"].(string)
	id, _ := fields["id"].(string)
	var idx int
	var hasIdx bool
	if f, ok := fields["index"].(float64); ok {
		idx = int(f)
		hasIdx = true
	}

	var target *reasoningDetailAcc
	if typ != "" && hasIdx {
		for _, existing := range a.reasoningDetails {
			if existing.fields != nil && existing.typ == typ && existing.hasIndex && existing.index == idx &&
				(existing.id == "" || id == "" || existing.id == id) {
				target = existing
				break
			}
		}
	} else if typ != "" && id != "" {
		for _, existing := range a.reasoningDetails {
			if existing.fields != nil && existing.typ == typ && existing.id == id {
				target = existing
				break
			}
		}
	}

	if target == nil {
		a.reasoningDetails = append(a.reasoningDetails, &reasoningDetailAcc{
			typ:      typ,
			id:       id,
			index:    idx,
			hasIndex: hasIdx,
			raw:      rawCopy,
			fields:   fields,
		})
		return
	}

	target.merged = true
	if target.id == "" && id != "" {
		target.id = id
	}
	for k, v := range fields {
		if v == nil {
			continue
		}
		switch k {
		case "text", "summary", "data":
			if s, ok := v.(string); ok && s != "" {
				prev, _ := target.fields[k].(string)
				target.fields[k] = prev + s
			}
		case "signature":
			if s, ok := v.(string); ok && s != "" {
				prev, _ := target.fields[k].(string)
				if prev == "" {
					target.fields[k] = s
				} else if s != prev {
					target.fields[k] = prev + s
				}
			}
		default:
			if existingVal, exists := target.fields[k]; !exists || existingVal == nil || existingVal == "" {
				target.fields[k] = v
			}
		}
	}
}

func (a *Accumulator) call(idx int) *toolAcc {
	if a.byIndex == nil {
		a.byIndex = map[int]*toolAcc{}
	}
	c, ok := a.byIndex[idx]
	if !ok {
		c = &toolAcc{}
		a.byIndex[idx] = c
		a.calls = append(a.calls, c)
	}
	return c
}

// Text returns the assistant text accumulated so far.
func (a *Accumulator) Text() string { return a.text.String() }

// Response builds the final response.
func (a *Accumulator) Response() *Response {
	msg := Message{
		Role:               RoleAssistant,
		Reasoning:          a.reasoning.String(),
		ReasoningSignature: a.reasoningSig.String(),
	}
	if len(a.redactedThinking) > 0 {
		msg.RedactedThinking = append([]string(nil), a.redactedThinking...)
	}
	if len(a.reasoningDetails) > 0 {
		msg.ReasoningDetails = make([]json.RawMessage, 0, len(a.reasoningDetails))
		for _, rd := range a.reasoningDetails {
			if !rd.merged || rd.fields == nil {
				msg.ReasoningDetails = append(msg.ReasoningDetails, append(json.RawMessage(nil), rd.raw...))
				continue
			}
			if b, err := json.Marshal(rd.fields); err == nil {
				msg.ReasoningDetails = append(msg.ReasoningDetails, json.RawMessage(b))
			} else {
				msg.ReasoningDetails = append(msg.ReasoningDetails, append(json.RawMessage(nil), rd.raw...))
			}
		}
	}
	if t := a.text.String(); t != "" {
		msg.Content = []Part{TextPart(t)}
	}
	for _, c := range a.calls {
		args := strings.TrimSpace(c.args.String())
		if args == "" {
			args = "{}"
		}
		msg.ToolCalls = append(msg.ToolCalls, ToolCall{
			ID:               c.id,
			Name:             c.name,
			Arguments:        json.RawMessage(args),
			ThoughtSignature: c.thoughtSig,
		})
	}
	stop := a.stop
	if stop == "" || (stop == StopEnd && len(msg.ToolCalls) > 0) {
		if len(msg.ToolCalls) > 0 {
			stop = StopToolCall
		} else {
			stop = StopEnd
		}
	}
	return &Response{Message: msg, Reasoning: a.reasoning.String(), StopReason: stop, Usage: a.usage}
}

// StreamResponse converts a complete Response into a stream of events,
// splitting text and arguments into chunks of chunkSize bytes (<=0 means one
// chunk). Useful for providers without native streaming and for tests.
func StreamResponse(resp *Response, chunkSize int) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		reasoning := resp.Reasoning
		if reasoning == "" {
			reasoning = resp.Message.Reasoning
		}
		sig := resp.Message.ReasoningSignature
		if reasoning != "" || sig != "" {
			chunks := chunk(reasoning, chunkSize)
			if len(chunks) == 0 {
				if !yield(StreamEvent{Type: StreamReasoningDelta, Signature: sig}, nil) {
					return
				}
			} else {
				for i, c := range chunks {
					chunkSig := ""
					if i == len(chunks)-1 {
						chunkSig = sig
					}
					if !yield(StreamEvent{Type: StreamReasoningDelta, Text: c, Signature: chunkSig}, nil) {
						return
					}
				}
			}
		}
		for _, rt := range resp.Message.RedactedThinking {
			if rt != "" {
				if !yield(StreamEvent{Type: StreamReasoningDelta, RedactedThinking: rt}, nil) {
					return
				}
			}
		}
		if len(resp.Message.ReasoningDetails) > 0 {
			details := make([]json.RawMessage, len(resp.Message.ReasoningDetails))
			for i, rd := range resp.Message.ReasoningDetails {
				details[i] = append(json.RawMessage(nil), rd...)
			}
			if !yield(StreamEvent{Type: StreamReasoningDelta, ReasoningDetails: details}, nil) {
				return
			}
		}
		if text := resp.Message.Text(); text != "" {
			for _, c := range chunk(text, chunkSize) {
				if !yield(StreamEvent{Type: StreamTextDelta, Text: c}, nil) {
					return
				}
			}
		}
		for i, call := range resp.Message.ToolCalls {
			if !yield(StreamEvent{Type: StreamToolCallStart, Index: i, ToolCallID: call.ID, ToolName: call.Name, Signature: call.ThoughtSignature}, nil) {
				return
			}
			for _, c := range chunk(string(call.Arguments), chunkSize) {
				if !yield(StreamEvent{Type: StreamToolCallDelta, Index: i, ArgsDelta: c}, nil) {
					return
				}
			}
		}
		if resp.Usage.Total() > 0 || resp.Usage.CacheReadTokens > 0 || resp.Usage.CacheWriteTokens > 0 {
			u := resp.Usage
			if !yield(StreamEvent{Type: StreamUsage, Usage: &u}, nil) {
				return
			}
		}
		yield(StreamEvent{Type: StreamDone, StopReason: resp.StopReason}, nil)
	}
}

func chunk(s string, n int) []string {
	if n <= 0 || len(s) <= n {
		if s == "" {
			return nil
		}
		return []string{s}
	}
	var out []string
	for len(s) > n {
		cut := n
		for cut > 0 && !utf8.RuneStart(s[cut]) {
			cut--
		}
		if cut == 0 {
			_, size := utf8.DecodeRuneInString(s)
			cut = size
		}
		out = append(out, s[:cut])
		s = s[cut:]
	}
	if len(s) > 0 {
		out = append(out, s)
	}
	return out
}
