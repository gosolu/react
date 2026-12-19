package react

import (
	"context"
	"fmt"
	"math"
	"unicode/utf8"

	"github.com/gosolu/react/pkg/utf8util"
)

// ToolResultPruner is a pressure-gated Phase-1 ContextManager that shrinks
// large, older tool outputs only after total tokens exceed the budget.
//
// Unlike eager per-turn truncation (which continuously mutates older messages
// and destroys the KV prefix cache), ToolResultPruner is a strict no-op below
// budget. When pressure crosses budget, it keeps the leading HeadBytes and
// trailing TailBytes of older tool results while leaving the most recent
// ProtectRecentUnits untouched. If pruning alone is insufficient and Fallback
// is set, it delegates to Fallback (e.g. ContextSummarizer or ContextWindow).
type ToolResultPruner struct {
	ThresholdBytes     int            // minimum tool-result text bytes before pruning (default 8192)
	HeadBytes          int            // preserved leading bytes (default 4096)
	TailBytes          int            // preserved trailing bytes (default 1024)
	ProtectRecentUnits int            // number of trailing units left untouched (default 2)
	Estimator          TokenEstimator // defaults to EstimateTokens
	Fallback           ContextManager // optional Phase-2 manager when pruning alone does not fit
}

// Fit implements ContextManager.
func (p ToolResultPruner) Fit(ctx context.Context, system string, msgs []Message, budget int) ([]Message, error) {
	out, _, err := p.FitPrompt(ctx, PromptFitInput{
		System: system,
		Msgs:   msgs,
		Budget: budget,
	})
	return out, err
}

// FitPrompt implements RequestContextManager.
func (p ToolResultPruner) FitPrompt(ctx context.Context, in PromptFitInput) ([]Message, bool, error) {
	est := estimator(p.Estimator)
	if in.Budget <= 0 || len(in.Msgs) == 0 {
		return in.Msgs, false, nil
	}
	cal := calibratePrompt(in, est)
	avail := cal.avail
	us := cal.units
	if cal.total <= avail {
		return in.Msgs, false, nil
	}

	threshold := p.ThresholdBytes
	if threshold <= 0 {
		threshold = 8192
	}
	head := p.HeadBytes
	if head <= 0 {
		head = 4096
	}
	tail := p.TailBytes
	if tail <= 0 {
		tail = 1024
	}
	if head+tail >= threshold {
		head = threshold / 2
		tail = threshold / 4
	}
	protect := p.ProtectRecentUnits
	if protect <= 0 {
		protect = 2
	}

	pruneUntil := len(us) - protect
	if pruneUntil < 0 {
		pruneUntil = 0
	}

	out := CloneMessages(in.Msgs)
	pruned := false
	for uIdx := range pruneUntil {
		u := us[uIdx]
		for mIdx := u.start; mIdx < u.end; mIdx++ {
			if out[mIdx].Role != RoleTool {
				continue
			}
			for pIdx := range out[mIdx].Content {
				part := &out[mIdx].Content[pIdx]
				if part.Type != PartText || len(part.Text) <= threshold {
					continue
				}
				part.Text = pruneTextHeadTail(part.Text, head, tail)
				pruned = true
			}
		}
	}

	newHeur := 0
	for _, m := range out {
		newHeur += est(m)
	}
	newTotal := int(math.Round(float64(newHeur) * cal.scale))
	if newTotal <= avail || p.Fallback == nil {
		if !pruned {
			return in.Msgs, false, nil
		}
		return out, true, nil
	}

	fbIn := in
	if pruned {
		fbIn.Msgs = out
		// Re-anchor fallback calibration to the pruned message size rather than
		// the stale pre-prune token count.
		if in.KnownPrefixTokens > 0 {
			fbIn.KnownPrefixTokens = newTotal + (in.Budget - avail)
			fbIn.KnownPrefixMsgs = len(out)
		}
	}
	fbOut, fbCompacted, err := fitPrompt(ctx, p.Fallback, fbIn)
	if err != nil {
		return nil, false, err
	}
	return fbOut, pruned || fbCompacted, nil
}

func pruneTextHeadTail(s string, headBytes, tailBytes int) string {
	if headBytes+tailBytes >= len(s) {
		return s
	}
	headStr := utf8util.TruncateString(s, headBytes)
	tailStr := truncateTailUTF8(s, tailBytes)
	omitted := len(s) - len(headStr) - len(tailStr)
	if omitted <= 0 {
		return s
	}
	return fmt.Sprintf("%s\n...[pruned %d bytes for context budget]...\n%s", headStr, omitted, tailStr)
}

func truncateTailUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	start := len(s) - maxBytes
	for start < len(s) && !utf8.RuneStart(s[start]) {
		start++
	}
	return s[start:]
}
