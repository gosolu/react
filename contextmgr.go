// Context management keeps conversation history within a model's context
// window.
package react

import (
	"context"
	"slices"
)

// ContextManager trims or compacts messages so that system+messages fit within
// budget tokens. A budget <= 0 disables management. Implementations must not
// split an assistant tool-call message from its tool results and must not
// mutate the input slice.
type ContextManager interface {
	Fit(ctx context.Context, system string, msgs []Message, budget int) ([]Message, error)
}

// PromptFitInput carries the full prompt envelope for cache-aware context
// managers that account for tool schemas and reuse the warm prompt prefix
// during compaction.
type PromptFitInput struct {
	Model  string
	System string
	Tools  []ToolSpec
	Msgs   []Message
	Budget int
}

// RequestContextManager is optionally implemented by ContextManagers that
// consume the full prompt envelope (system, tools, model, and messages) and
// report whether compaction occurred.
type RequestContextManager interface {
	FitPrompt(ctx context.Context, in PromptFitInput) (msgs []Message, compacted bool, err error)
}

func estimateToolsTokens(tools []ToolSpec) int {
	n := 0
	for _, t := range tools {
		n += EstimateText(t.Name) + EstimateText(t.Description) + EstimateText(string(t.InputSchema))
	}
	return n
}

func fitPrompt(ctx context.Context, m ContextManager, in PromptFitInput) ([]Message, bool, error) {
	if rcm, ok := m.(RequestContextManager); ok {
		return rcm.FitPrompt(ctx, in)
	}
	out, err := m.Fit(ctx, in.System, in.Msgs, in.Budget)
	if err != nil {
		return nil, false, err
	}
	compacted := len(out) < len(in.Msgs)
	return out, compacted, nil
}

// TokenEstimator estimates the token count of a message.
type TokenEstimator func(Message) int

// EstimateTokens is a cheap heuristic (~4 bytes per token plus overhead).
func EstimateTokens(m Message) int {
	n := 4
	for _, p := range m.Content {
		switch p.Type {
		case PartText:
			n += len(p.Text) / 4
		case PartImage:
			n += 1000
		}
	}
	for _, c := range m.ToolCalls {
		n += (len(c.Name) + len(c.Arguments)) / 4
	}
	if len(m.Reasoning) > 0 {
		n += len(m.Reasoning) / 4
	}
	return n
}

// EstimateText estimates tokens for a plain string.
func EstimateText(s string) int { return len(s) / 4 }

func estimator(e TokenEstimator) TokenEstimator {
	if e == nil {
		return EstimateTokens
	}
	return e
}

// unit is a span [start, end) of messages that must be kept or dropped together.
type unit struct{ start, end, tokens int }

func splitUnits(msgs []Message, est TokenEstimator) []unit {
	var us []unit
	for i := 0; i < len(msgs); {
		j := i + 1
		if msgs[i].Role == RoleAssistant && len(msgs[i].ToolCalls) > 0 {
			for j < len(msgs) && msgs[j].Role == RoleTool {
				j++
			}
		}
		t := 0
		for k := i; k < j; k++ {
			t += est(msgs[k])
		}
		us = append(us, unit{i, j, t})
		i = j
	}
	return us
}

// lastUserUnit returns the index of the last unit that starts with a user message.
func lastUserUnit(msgs []Message, us []unit) int {
	for i, u := range slices.Backward(us) {
		if msgs[u.start].Role == RoleUser {
			return i
		}
	}
	return len(us) - 1
}

// ContextWindow drops the oldest messages until the conversation fits. It always
// keeps the most recent user message and everything after it, and makes the
// retained history start with a user message.
//
// Setting TargetRatio in (0, 1) (for example 0.7) adds hysteresis: once the
// history exceeds budget, ContextWindow trims down to TargetRatio*avail so
// subsequent turns append onto a stable KV prefix instead of shifting the
// window on every turn.
type ContextWindow struct {
	Estimator   TokenEstimator
	TargetRatio float64
}

// Fit implements ContextManager.
func (w ContextWindow) Fit(_ context.Context, system string, msgs []Message, budget int) ([]Message, error) {
	out, _ := windowWithTarget(system, nil, msgs, budget, w.TargetRatio, estimator(w.Estimator))
	return out, nil
}

// FitPrompt implements RequestContextManager.
func (w ContextWindow) FitPrompt(_ context.Context, in PromptFitInput) ([]Message, bool, error) {
	out, compacted := windowWithTarget(in.System, in.Tools, in.Msgs, in.Budget, w.TargetRatio, estimator(w.Estimator))
	return out, compacted, nil
}

func windowWithTarget(system string, tools []ToolSpec, msgs []Message, budget int, targetRatio float64, est TokenEstimator) ([]Message, bool) {
	if budget <= 0 || len(msgs) == 0 {
		return msgs, false
	}
	avail := budget - EstimateText(system) - estimateToolsTokens(tools)
	us := splitUnits(msgs, est)
	total := 0
	for _, u := range us {
		total += u.tokens
	}
	if total <= avail {
		return msgs, false
	}
	target := avail
	if targetRatio > 0 && targetRatio < 1 && avail > 0 {
		target = int(targetRatio * float64(avail))
	}
	keep := lastUserUnit(msgs, us)
	start := 0
	for total > target && start < keep {
		total -= us[start].tokens
		start++
	}
	for start < keep && msgs[us[start].start].Role != RoleUser {
		total -= us[start].tokens
		start++
	}
	// If the latest user turn itself has multiple tool-calling units and still
	// exceeds target, preserve the user message and newest unit while dropping
	// oldest intermediate tool units.
	if total > target && start == keep && keep+1 < len(us)-1 {
		midStart := keep + 1
		for total > target && midStart < len(us)-1 {
			total -= us[midStart].tokens
			midStart++
		}
		if midStart > keep+1 {
			head := msgs[us[keep].start:us[keep].end]
			tail := msgs[us[midStart].start:]
			out := make([]Message, 0, len(head)+len(tail))
			out = append(out, head...)
			out = append(out, tail...)
			return out, true
		}
	}
	out := msgs[us[start].start:]
	return out, len(out) < len(msgs)
}
