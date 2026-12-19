package react

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"strings"
)

// ErrLoopDetected is returned when the doom-loop detector halts a run because
// the agent is stuck repeating identical or oscillating tool calls.
var ErrLoopDetected = errors.New("agent: tool loop detected")

// OverflowRecoveryConfig controls automatic emergency compaction and retry
// when a provider rejects a model request with ErrContextOverflow.
type OverflowRecoveryConfig struct {
	// MaxRetries bounds emergency compaction retries within a single turn.
	// Zero uses the default (2).
	MaxRetries int
	// ShrinkFactor multiplies the current prompt size on each emergency retry
	// to compute a tighter target budget. Zero uses the default (0.70); valid
	// non-zero values lie in (0, 1).
	ShrinkFactor float64
	// Compactor overrides the ContextManager invoked during emergency recovery.
	// When nil, the agent's configured ContextManager is tried first, followed
	// by a built-in aggressive pruner/window fallback if needed.
	Compactor ContextManager
}

// DefaultOverflowRecoveryConfig returns recommended defaults for reactive
// context-overflow recovery.
func DefaultOverflowRecoveryConfig() OverflowRecoveryConfig {
	return OverflowRecoveryConfig{
		MaxRetries:   2,
		ShrinkFactor: 0.70,
	}
}

func (c OverflowRecoveryConfig) withDefaults() OverflowRecoveryConfig {
	out := c
	if out.MaxRetries <= 0 {
		out.MaxRetries = 2
	}
	if out.ShrinkFactor <= 0 {
		out.ShrinkFactor = 0.70
	}
	return out
}

// emergencyCompact shrinks in.Msgs to recover from ErrContextOverflow.
// It returns compacted=true only when the resulting message slice is strictly
// smaller than in.Msgs (preventing infinite retry loops).
func emergencyCompact(
	ctx context.Context,
	primary ContextManager,
	cfg OverflowRecoveryConfig,
	in PromptFitInput,
) ([]Message, bool, error) {
	if len(in.Msgs) == 0 {
		return in.Msgs, false, nil
	}
	cfg = cfg.withDefaults()

	curEst := estimatePromptFitTokens(in)
	base := curEst
	if in.KnownPrefixTokens > 0 && in.KnownPrefixMsgs == len(in.Msgs) && in.KnownPrefixTokens > base {
		base = in.KnownPrefixTokens
	}
	if in.Budget > 0 && in.Budget < base {
		base = in.Budget
	}
	target := max(1, int(math.Floor(float64(base)*cfg.ShrinkFactor)))

	emIn := in
	emIn.Budget = target

	compactor := cfg.Compactor
	if compactor == nil {
		compactor = primary
	}
	if compactor != nil {
		out, _, err := fitPrompt(ctx, compactor, emIn)
		if err != nil {
			return nil, false, err
		}
		if strictlySmallerHistory(out, in.Msgs) {
			return out, true, nil
		}
	}

	// Fallback: aggressively prune old tool results and drop oldest turns.
	fallback := ToolResultPruner{
		ThresholdBytes:     1024,
		HeadBytes:          512,
		TailBytes:          256,
		ProtectRecentUnits: 1,
		Fallback:           ContextWindow{TargetRatio: 0.65},
	}
	fbOut, _, err := fitPrompt(ctx, fallback, emIn)
	if err != nil {
		return nil, false, err
	}
	if strictlySmallerHistory(fbOut, in.Msgs) {
		return fbOut, true, nil
	}

	// Last resort: prune oversized tool results across all units, including
	// the newest unit, so a single massive tool output can still recover.
	pruned := emergencyPruneAllToolResults(in.Msgs, 1024, 512, 256)
	if strictlySmallerHistory(pruned, in.Msgs) {
		return pruned, true, nil
	}
	return in.Msgs, false, nil
}

func estimatePromptFitTokens(in PromptFitInput) int {
	n := EstimateText(in.System) + estimateToolsTokens(in.Tools)
	for _, m := range in.Msgs {
		n += EstimateTokens(m)
	}
	return n
}

func historyContentBytes(msgs []Message) int {
	total := 0
	for _, m := range msgs {
		for _, p := range m.Content {
			total += len(p.Text) + len(p.ImageURL) + len(p.Data)
		}
		for _, c := range m.ToolCalls {
			total += len(c.Name) + len(c.Arguments)
		}
		total += len(m.Reasoning)
	}
	return total
}

func strictlySmallerHistory(after, before []Message) bool {
	if len(after) == 0 {
		return false
	}
	if len(after) < len(before) {
		return true
	}
	return historyContentBytes(after) < historyContentBytes(before)
}

func emergencyPruneAllToolResults(msgs []Message, threshold, head, tail int) []Message {
	out := CloneMessages(msgs)
	for i := range out {
		if out[i].Role != RoleTool {
			continue
		}
		for j := range out[i].Content {
			p := &out[i].Content[j]
			if p.Type == PartText && len(p.Text) > threshold {
				p.Text = pruneTextHeadTail(p.Text, head, tail)
			}
		}
	}
	return out
}

// LoopAction controls how the agent responds when a tool-call loop is detected.
type LoopAction int

const (
	// LoopActionWarn injects a durable <system-reminder> warning telling the
	// model to change strategy. If the loop persists past MaxWarnings, the run
	// stops with ErrLoopDetected.
	LoopActionWarn LoopAction = iota
	// LoopActionStop halts the run immediately with ErrLoopDetected.
	LoopActionStop
)

// LoopDetectorConfig configures doom-loop / stuck-agent detection on tool call
// batches.
type LoopDetectorConfig struct {
	// MaxIdenticalCalls triggers when the same (tool, canonicalArgs) batch
	// repeats consecutively with either all errors or identical outputs.
	// Zero uses the default (3).
	MaxIdenticalCalls int
	// MaxCycleRepeats triggers when a 2-turn alternating tool pattern
	// (A -> B -> A -> B) repeats this many cycles. Zero uses the default (3).
	MaxCycleRepeats int
	// Action selects warning-then-stop vs immediate stop (default LoopActionWarn).
	Action LoopAction
	// MaxWarnings bounds how many warnings are injected before stopping under
	// LoopActionWarn. Zero uses the default (1); a negative value warns without
	// ever forcing a hard stop.
	MaxWarnings int
}

// DefaultLoopDetectorConfig returns recommended defaults for doom-loop detection.
func DefaultLoopDetectorConfig() LoopDetectorConfig {
	return LoopDetectorConfig{
		MaxIdenticalCalls: 3,
		MaxCycleRepeats:   3,
		Action:            LoopActionWarn,
		MaxWarnings:       1,
	}
}

type loopVerdict int

const (
	loopNone loopVerdict = iota
	loopWarn
	loopStop
)

type turnToolDigest struct {
	callSig    string
	outcomeSig string
	allErrors  bool
	summary    string
}

type loopDetector struct {
	maxIdentical int
	maxCycles    int
	action       LoopAction
	maxWarnings  int
	warnings     int
	history      []turnToolDigest
}

func newLoopDetector(cfg LoopDetectorConfig) *loopDetector {
	maxIdent := cfg.MaxIdenticalCalls
	if maxIdent <= 0 {
		maxIdent = 3
	}
	maxCycles := cfg.MaxCycleRepeats
	if maxCycles <= 0 {
		maxCycles = 3
	}
	maxWarn := cfg.MaxWarnings
	if maxWarn == 0 {
		maxWarn = 1
	}
	return &loopDetector{
		maxIdentical: maxIdent,
		maxCycles:    maxCycles,
		action:       cfg.Action,
		maxWarnings:  maxWarn,
	}
}

const maxLoopHistory = 32

func (d *loopDetector) observe(results []ToolCallResult) (loopVerdict, string) {
	if d == nil || len(results) == 0 {
		return loopNone, ""
	}
	rec := digestToolBatch(results)
	d.history = append(d.history, rec)
	if len(d.history) > maxLoopHistory {
		d.history = d.history[len(d.history)-maxLoopHistory:]
	}

	reason := d.detect()
	if reason == "" {
		return loopNone, ""
	}
	if d.action == LoopActionStop {
		return loopStop, reason
	}
	if d.maxWarnings < 0 || d.warnings < d.maxWarnings {
		d.warnings++
		return loopWarn, reason
	}
	return loopStop, reason
}

func (d *loopDetector) detect() string {
	n := len(d.history)
	if n == 0 {
		return ""
	}
	last := d.history[n-1]

	// 1. Consecutive identical failing tool calls.
	if last.allErrors {
		streak := 1
		for i := n - 2; i >= 0; i-- {
			if d.history[i].allErrors && d.history[i].callSig == last.callSig {
				streak++
			} else {
				break
			}
		}
		if streak >= d.maxIdentical {
			return fmt.Sprintf("repeated failing tool call(s) %s %d times in a row", last.summary, streak)
		}
	}

	// 2. Consecutive identical tool calls with unchanged output.
	sameOutcome := 1
	for i := n - 2; i >= 0; i-- {
		if d.history[i].outcomeSig == last.outcomeSig {
			sameOutcome++
		} else {
			break
		}
	}
	if sameOutcome >= d.maxIdentical {
		return fmt.Sprintf("repeated identical tool call(s) %s with unchanged output %d times in a row", last.summary, sameOutcome)
	}

	// 3. Period-2 alternating oscillation cycle (A -> B -> A -> B ...).
	cycleLen := 2 * d.maxCycles
	if n >= cycleLen {
		sigA := d.history[n-2].outcomeSig
		sigB := d.history[n-1].outcomeSig
		if sigA != sigB {
			oscillating := true
			for k := range cycleLen {
				expected := sigB
				if k%2 == 1 {
					expected = sigA
				}
				if d.history[n-1-k].outcomeSig != expected {
					oscillating = false
					break
				}
			}
			if oscillating {
				return fmt.Sprintf("oscillating tool call cycle (%s <-> %s) repeated %d times", d.history[n-2].summary, last.summary, d.maxCycles)
			}
		}
	}

	return ""
}

func digestToolBatch(results []ToolCallResult) turnToolDigest {
	callHash := sha256.New()
	outcomeHash := sha256.New()
	allErr := true
	seen := make(map[string]bool, len(results))
	names := make([]string, 0, len(results))

	for _, cr := range results {
		canonArgs := canonicalizeJSON(cr.Call.Arguments)
		_, _ = fmt.Fprintf(callHash, "%d:%s|%d:", len(cr.Call.Name), cr.Call.Name, len(canonArgs))
		_, _ = callHash.Write(canonArgs)
		_, _ = callHash.Write([]byte{'\n'})

		resText := cr.Result.Text()
		_, _ = fmt.Fprintf(outcomeHash, "%d:%s|%d:", len(cr.Call.Name), cr.Call.Name, len(canonArgs))
		_, _ = outcomeHash.Write(canonArgs)
		_, _ = fmt.Fprintf(outcomeHash, "|%t|%s\n", cr.Result.IsError, sha256Hex(resText))

		if !cr.Result.IsError {
			allErr = false
		}
		if !seen[cr.Call.Name] {
			seen[cr.Call.Name] = true
			names = append(names, cr.Call.Name)
		}
	}

	return turnToolDigest{
		callSig:    hex.EncodeToString(callHash.Sum(nil)),
		outcomeSig: hex.EncodeToString(outcomeHash.Sum(nil)),
		allErrors:  allErr,
		summary:    "[" + strings.Join(names, ", ") + "]",
	}
}
