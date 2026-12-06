package react

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"time"
)

// DefaultTimeContextInterval is the default throttle interval for
// TimeContextSource (10 minutes), matching DeepSeek Harness's clock refresh
// policy so rapid multi-turn coding loops incur zero clock cache churn.
const DefaultTimeContextInterval = 10 * time.Minute

// ContextSource supplies dynamic or session-local runtime context (such as
// working directory, wall-clock time, sandbox policy, workspace instructions,
// or dynamic skill catalogs) that should stay out of the cached system prompt.
//
// Outputs are diff-gated by SHA-256 digest and delivered as durable tail
// <system-reminder> messages only when their content changes or after
// compaction shadows earlier reminders.
type ContextSource interface {
	Name() string
	Order() int
	Provide(ctx context.Context, rc *RunContext) (string, error)
}

type contextSourcePolicy interface {
	minInterval() time.Duration
	oncePerRun() bool
	now() time.Time
}

// ContextSourceSpec configures a function-backed ContextSource with optional
// time throttling and turn gating.
type ContextSourceSpec struct {
	// SourceName uniquely identifies this source for deterministic ordering and
	// per-session SHA-256 diff gating.
	SourceName string
	// SourceOrder controls relative ordering among dynamic context blocks
	// (ascending; ties break by SourceName).
	SourceOrder int
	// MinInterval throttles re-evaluation after a value has been emitted.
	// Zero disables time throttling (re-evaluated on every turn, still diff-gated).
	MinInterval time.Duration
	// OncePerRun restricts evaluation to Turn 1 of each run (useful for
	// environment snapshots such as tmux layout or git status).
	OncePerRun bool
	// Now overrides time.Now for deterministic testing.
	Now func() time.Time
	// Fn produces the context text. Returning "" suppresses emission.
	Fn func(ctx context.Context, rc *RunContext) (string, error)
}

// Name implements ContextSource.
func (s *ContextSourceSpec) Name() string { return s.SourceName }

// Order implements ContextSource.
func (s *ContextSourceSpec) Order() int { return s.SourceOrder }

// Provide implements ContextSource.
func (s *ContextSourceSpec) Provide(ctx context.Context, rc *RunContext) (string, error) {
	if s.Fn == nil {
		return "", nil
	}
	return s.Fn(ctx, rc)
}

func (s *ContextSourceSpec) minInterval() time.Duration { return s.MinInterval }
func (s *ContextSourceSpec) oncePerRun() bool           { return s.OncePerRun }
func (s *ContextSourceSpec) now() time.Time {
	if s.Now != nil {
		return s.Now()
	}
	return time.Now()
}

// NewContextSource constructs a ContextSource from spec.
func NewContextSource(spec ContextSourceSpec) ContextSource {
	cp := spec
	return &cp
}

// StaticContextSource returns a ContextSource that emits fixed session-local
// content once per session (and re-emits automatically after compaction),
// contributing zero bytes on all subsequent unchanged turns.
func StaticContextSource(name string, order int, content string) ContextSource {
	trimmed := strings.TrimSpace(content)
	return NewContextSource(ContextSourceSpec{
		SourceName:  name,
		SourceOrder: order,
		Fn: func(context.Context, *RunContext) (string, error) {
			return trimmed, nil
		},
	})
}

// TimeContextSource returns a ContextSource that emits the current wall-clock
// time and timezone at the conversation tail, throttled by interval (default
// DefaultTimeContextInterval = 10 minutes). Keeping wall-clock time out of the
// system prompt prevents per-minute or per-second KV prefix invalidation.
func TimeContextSource(interval time.Duration, loc *time.Location) ContextSource {
	if interval <= 0 {
		interval = DefaultTimeContextInterval
	}
	return NewContextSource(ContextSourceSpec{
		SourceName:  "time",
		SourceOrder: 9000,
		MinInterval: interval,
		Fn: func(context.Context, *RunContext) (string, error) {
			now := time.Now()
			if loc != nil {
				now = now.In(loc)
			}
			return fmt.Sprintf("Current time: %s", now.Format("2006-01-02 15:04 MST (Monday)")), nil
		},
	})
}

func skillCatalogContextSource(skills *SkillRegistry) ContextSource {
	return NewContextSource(ContextSourceSpec{
		SourceName:  "available_skills",
		SourceOrder: PromptOrderSkills,
		Fn: func(context.Context, *RunContext) (string, error) {
			if skills == nil {
				return "", nil
			}
			return strings.TrimSpace(skills.Catalog()), nil
		},
	})
}

func sortContextSources(sources []ContextSource) []ContextSource {
	var out []ContextSource
	for _, s := range sources {
		if s != nil {
			out = append(out, s)
		}
	}
	slices.SortFunc(out, func(a, b ContextSource) int {
		if c := cmp.Compare(a.Order(), b.Order()); c != 0 {
			return c
		}
		return cmp.Compare(a.Name(), b.Name())
	})
	return out
}

// collectTailReminders evaluates dynamic ContextSources, consumes mid-session
// system section deltas, and collects explicit RunContext reminders, returning
// a single durable <system-reminder> user message (or ok=false if nothing changed).
func collectTailReminders(
	ctx context.Context,
	rc *RunContext,
	state *sessionPromptState,
	sources []ContextSource,
) (Message, bool, error) {
	var blocks []string

	// 1. Explicit reminders queued by hooks or tools (BeforePrompt, BeforeTool, AddContext).
	if explicit := rc.ConsumeContext(); len(explicit) > 0 {
		blocks = append(blocks, explicit...)
	}

	// 2. Mid-session system section deltas (diff-gated; never mutates Request.System).
	if deltas := rc.consumeSystemDeltas(); len(deltas) > 0 {
		for _, d := range deltas {
			name := strings.TrimSpace(d.name)
			if name == "" {
				continue
			}
			if d.retire {
				if _, existed := state.sections[name]; existed {
					delete(state.sections, name)
					blocks = append(blocks, fmt.Sprintf(
						"<system-update section=%q action=\"retire\">\nThe earlier instructions for section %q no longer apply.\n</system-update>",
						name, name,
					))
				}
				continue
			}
			text := strings.TrimSpace(d.content)
			if text == "" {
				continue
			}
			digest := sha256Hex(text)
			if state.sections[name] == digest {
				continue
			}
			state.sections[name] = digest
			blocks = append(blocks, fmt.Sprintf("<system-update section=%q>\n%s\n</system-update>", name, text))
		}
	}

	// 3. Diff-gated and throttled dynamic ContextSources.
	for _, src := range sources {
		if src == nil {
			continue
		}
		name := strings.TrimSpace(src.Name())
		if name == "" {
			name = "context"
		}
		var (
			interval time.Duration
			once     bool
			nowFn    = time.Now
		)
		if p, ok := src.(contextSourcePolicy); ok {
			interval = p.minInterval()
			once = p.oncePerRun()
			nowFn = p.now
		}
		if once && rc.Turn > 1 {
			continue
		}
		now := nowFn()
		if interval > 0 {
			if prev, ok := state.sources[name]; ok && !prev.emittedAt.IsZero() && now.Sub(prev.emittedAt) < interval {
				continue
			}
		}

		raw, err := src.Provide(ctx, rc)
		if err != nil {
			return Message{}, false, fmt.Errorf("agent: context source %q: %w", name, err)
		}
		text := strings.TrimSpace(raw)
		if text == "" {
			continue
		}
		digest := sha256Hex(text)
		if prev, ok := state.sources[name]; ok && prev.digest == digest {
			continue
		}
		state.sources[name] = contextSourceState{
			digest:    digest,
			emittedAt: now,
		}
		blocks = append(blocks, fmt.Sprintf("<context name=%q>\n%s\n</context>", name, text))
	}

	if len(blocks) == 0 {
		return Message{}, false, nil
	}

	var b strings.Builder
	b.WriteString("<system-reminder>\n")
	for _, blk := range blocks {
		b.WriteString(blk)
		b.WriteString("\n")
	}
	b.WriteString("</system-reminder>")
	return UserText(b.String()), true, nil
}
