// Context management keeps conversation history within a model's context
// window.
package react

import (
	"context"
	"math"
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

	// KnownPrefixTokens is the provider-reported prompt token count (inclusive
	// of system, tools, and cached tokens) for the first KnownPrefixMsgs
	// messages of Msgs. Zero disables actual-token calibration.
	KnownPrefixTokens int
	KnownPrefixMsgs   int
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
	out, _ := windowWithTarget(PromptFitInput{System: system, Msgs: msgs, Budget: budget}, w.TargetRatio, estimator(w.Estimator))
	return out, nil
}

// FitPrompt implements RequestContextManager.
func (w ContextWindow) FitPrompt(_ context.Context, in PromptFitInput) ([]Message, bool, error) {
	out, compacted := windowWithTarget(in, w.TargetRatio, estimator(w.Estimator))
	return out, compacted, nil
}

// promptUsageTokens returns total prompt tokens reported by a provider,
// normalizing both inclusive (OpenAI/DeepSeek/Gemini) and exclusive
// (Anthropic) cache token accounting.
func promptUsageTokens(u Usage) int {
	total := u.InputTokens
	if total < u.CacheReadTokens+u.CacheWriteTokens {
		total = u.InputTokens + u.CacheReadTokens + u.CacheWriteTokens
	}
	return total
}

type calibratedPrompt struct {
	avail int
	total int
	scale float64
	units []unit
}

// calibratePrompt builds message units and available/total token counts,
// anchoring to KnownPrefixTokens when present so compaction tracks real
// provider tokenization instead of drifting on heuristic byte ratios.
func calibratePrompt(in PromptFitInput, est TokenEstimator) calibratedPrompt {
	us := splitUnits(in.Msgs, est)
	overhead := EstimateText(in.System) + estimateToolsTokens(in.Tools)

	heurAllMsgs := 0
	for _, u := range us {
		heurAllMsgs += u.tokens
	}

	if in.KnownPrefixTokens <= 0 || in.KnownPrefixMsgs <= 0 || in.KnownPrefixMsgs > len(in.Msgs) {
		return calibratedPrompt{
			avail: in.Budget - overhead,
			total: heurAllMsgs,
			scale: 1.0,
			units: us,
		}
	}

	heurPrefixMsgs := 0
	for i := range in.KnownPrefixMsgs {
		heurPrefixMsgs += est(in.Msgs[i])
	}
	heurDelta := heurAllMsgs - heurPrefixMsgs
	heurPrefix := overhead + heurPrefixMsgs

	deltaScale := 1.0
	if heurPrefix > 0 {
		deltaScale = float64(in.KnownPrefixTokens) / float64(heurPrefix)
		if deltaScale < 0.5 {
			deltaScale = 0.5
		} else if deltaScale > 4.0 {
			deltaScale = 4.0
		}
	}

	calibratedPromptTotal := in.KnownPrefixTokens + int(math.Round(float64(heurDelta)*deltaScale))
	scaledOverhead := int(math.Round(float64(overhead) * deltaScale))
	if scaledOverhead > in.KnownPrefixTokens {
		scaledOverhead = in.KnownPrefixTokens
	}
	calibratedMsgTokens := max(0, calibratedPromptTotal-scaledOverhead)

	msgScale := deltaScale
	if heurAllMsgs > 0 {
		msgScale = float64(calibratedMsgTokens) / float64(heurAllMsgs)
	}

	total := 0
	for i := range us {
		if us[i].tokens > 0 {
			us[i].tokens = max(1, int(math.Round(float64(us[i].tokens)*msgScale)))
		}
		total += us[i].tokens
	}
	if calibratedMsgTokens > total {
		total = calibratedMsgTokens
	}

	return calibratedPrompt{
		avail: in.Budget - scaledOverhead,
		total: total,
		scale: msgScale,
		units: us,
	}
}

func windowWithTarget(in PromptFitInput, targetRatio float64, est TokenEstimator) ([]Message, bool) {
	if in.Budget <= 0 || len(in.Msgs) == 0 {
		return in.Msgs, false
	}
	cal := calibratePrompt(in, est)
	avail := cal.avail
	us := cal.units
	total := cal.total
	if total <= avail {
		return in.Msgs, false
	}
	target := avail
	if targetRatio > 0 && targetRatio < 1 && avail > 0 {
		target = int(targetRatio * float64(avail))
	}
	keep := lastUserUnit(in.Msgs, us)
	start := 0
	for total > target && start < keep {
		total -= us[start].tokens
		start++
	}
	for start < keep && in.Msgs[us[start].start].Role != RoleUser {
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
			head := in.Msgs[us[keep].start:us[keep].end]
			tail := in.Msgs[us[midStart].start:]
			out := make([]Message, 0, len(head)+len(tail))
			out = append(out, head...)
			out = append(out, tail...)
			return out, true
		}
	}
	out := in.Msgs[us[start].start:]
	return out, len(out) < len(in.Msgs)
}
