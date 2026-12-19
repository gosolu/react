package react

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestStaticFirstPromptSectionOrderingAndOverrides(t *testing.T) {
	t.Parallel()

	plugin := Func("alpha", func(_ context.Context, r Registrar) error {
		r.AddSystemPrompt("Plugin legacy prompt.")
		if sr, ok := r.(PromptSectionRegistrar); ok {
			sr.AddPromptSection(PromptSection{
				Name:    "plugin:policy",
				Order:   PromptOrderPolicy,
				Content: "Policy from plugin.",
			})
			sr.AddPromptSection(PromptSection{
				Name:    "workspace:cwd",
				Order:   PromptOrderWorkspace,
				Content: "Working directory: /repo/override",
			})
		}
		return nil
	})

	a, err := New(
		WithProvider(newStubProvider()),
		WithSystemPrompt("Core base instructions."),
		WithPromptSections(
			PromptSection{Name: "workspace:cwd", Order: PromptOrderWorkspace, Content: "Working directory: /repo/initial"},
			PromptSection{Name: "identity", Order: PromptOrderIdentity, Content: "Global agent identity."},
			PromptSection{Name: "tie:b", Order: PromptOrderTools, Content: "Tool guidance B."},
			PromptSection{Name: "tie:a", Order: PromptOrderTools, Content: "Tool guidance A."},
			PromptSection{Name: "removed", Order: PromptOrderPolicy, Content: "Will be cleared."},
			PromptSection{Name: "removed", Order: PromptOrderPolicy, Content: "   "},
		),
		WithPlugins(plugin),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	got := a.SystemPrompt()
	wantParts := []string{
		"Global agent identity.",
		"Core base instructions.",
		"Policy from plugin.",
		"Tool guidance A.",
		"Tool guidance B.",
		"Plugin legacy prompt.",
		"Working directory: /repo/override",
	}
	want := strings.Join(wantParts, "\n\n")
	if got != want {
		t.Fatalf("assembled system prompt mismatch:\ngot:\n%s\n\nwant:\n%s", got, want)
	}
	if strings.Contains(got, "Will be cleared") || strings.Contains(got, "/repo/initial") {
		t.Fatalf("overridden or cleared section leaked into system prompt: %q", got)
	}
}

func TestDurableTailRemindersPreservePrefix(t *testing.T) {
	t.Parallel()

	ping := NewTool("ping", "ping tool", func(context.Context, struct{}) (string, error) {
		return "pong", nil
	}, ReadOnly())

	prov := newStubProvider(
		stubTools(ToolCall{ID: "c1", Name: "ping", Arguments: json.RawMessage(`{}`)}),
		stubTools(ToolCall{ID: "c2", Name: "ping", Arguments: json.RawMessage(`{}`)}),
		stubText("all done"),
	)

	var breaks []string
	mem := NewInMemory()
	a, err := New(
		WithProvider(prov),
		WithModel("test-model"),
		WithStore(mem),
		WithTools(ping),
		WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
			breaks = append(breaks, reason)
		}),
		WithHooks(Hooks{
			BeforePrompt: func(_ context.Context, _ *RunContext, _ string) (HookPromptDecision, error) {
				return HookPromptDecision{
					Action:            HookContinue,
					AdditionalContext: "session policy: read-only",
				}, nil
			},
			BeforeTool: func(_ context.Context, _ *RunContext, call *ToolCall) (HookDecision, error) {
				if call.ID == "c1" {
					return HookDecision{
						Action:            HookContinue,
						AdditionalContext: "tool c1 ran cleanly",
					}, nil
				}
				return HookDecision{Action: HookContinue}, nil
			},
		}),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	res, err := a.Run(context.Background(), "s-durable", "hello")
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if res.Output != "all done" {
		t.Fatalf("Output = %q, want all done", res.Output)
	}
	if len(breaks) > 0 {
		t.Fatalf("unexpected prefix stability breaks: %v", breaks)
	}

	reqs := prov.Requests()
	if len(reqs) != 3 {
		t.Fatalf("expected 3 model requests, got %d", len(reqs))
	}

	// Turn 2 must strictly extend Turn 1 (Turn 1's BeforePrompt reminder stays at index 1).
	assertStrictPrefixExtension(t, reqs[0], reqs[1])
	// Turn 3 must strictly extend Turn 2 (Turn 2's BeforeTool reminder stays in place).
	assertStrictPrefixExtension(t, reqs[1], reqs[2])

	// Persisted session store must retain durable reminders for future runs.
	stored, err := mem.Load(context.Background(), "s-durable")
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	var foundPromptRem, foundToolRem bool
	for _, m := range stored {
		if strings.Contains(m.Text(), "session policy: read-only") {
			foundPromptRem = true
		}
		if strings.Contains(m.Text(), "tool c1 ran cleanly") {
			foundToolRem = true
		}
	}
	if !foundPromptRem || !foundToolRem {
		t.Fatalf("expected both durable reminders in store, got prompt=%v tool=%v", foundPromptRem, foundToolRem)
	}
}

func TestInHistorySystemSectionDeltasAndRetire(t *testing.T) {
	t.Parallel()

	stepTool := NewTool("step", "step tool", func(ctx context.Context, in struct{ Phase string }) (string, error) {
		rc := RunContextFrom(ctx)
		switch in.Phase {
		case "same":
			// Setting identical content to initial committed section must emit 0 bytes.
			rc.SetSystemSection("mode", "mode: build")
		case "plan":
			rc.SetSystemSection("mode", "mode: plan")
		case "retire":
			rc.RetireSystemSection("mode")
		case "retire-again":
			// Retiring already-retired section must emit 0 bytes.
			rc.RetireSystemSection("mode")
		}
		return "ok", nil
	}, ReadOnly())

	prov := newStubProvider(
		stubTools(ToolCall{ID: "1", Name: "step", Arguments: json.RawMessage(`{"Phase":"same"}`)}),
		stubTools(ToolCall{ID: "2", Name: "step", Arguments: json.RawMessage(`{"Phase":"plan"}`)}),
		stubTools(ToolCall{ID: "3", Name: "step", Arguments: json.RawMessage(`{"Phase":"retire"}`)}),
		stubTools(ToolCall{ID: "4", Name: "step", Arguments: json.RawMessage(`{"Phase":"retire-again"}`)}),
		stubText("finished"),
	)

	var breaks []string
	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithTools(stepTool),
		WithPromptSections(
			PromptSection{Name: "base", Order: PromptOrderBase, Content: "Base instructions."},
			PromptSection{Name: "mode", Order: PromptOrderPolicy, Content: "mode: build"},
		),
		WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
			breaks = append(breaks, reason)
		}),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	if _, err := a.Run(context.Background(), "s-delta", "go"); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if len(breaks) > 0 {
		t.Fatalf("unexpected prefix breaks: %v", breaks)
	}

	reqs := prov.Requests()
	if len(reqs) != 5 {
		t.Fatalf("expected 5 requests, got %d", len(reqs))
	}

	// Token-0 System prompt must never change across any turn.
	for i := 1; i < len(reqs); i++ {
		if reqs[i].System != reqs[0].System {
			t.Fatalf("turn %d mutated req.System", i+1)
		}
		assertStrictPrefixExtension(t, reqs[i-1], reqs[i])
	}

	// Turn 2 ("same"): no <system-update> appended (diff-gated).
	if strings.Contains(reqs[1].Messages[len(reqs[1].Messages)-1].Text(), "<system-update") {
		t.Fatalf("expected 0 bytes for unchanged section, got: %q", reqs[1].Messages[len(reqs[1].Messages)-1].Text())
	}
	// Turn 3 ("plan"): appended <system-update section="mode"> with "mode: plan".
	lastT3 := reqs[2].Messages[len(reqs[2].Messages)-1].Text()
	if !strings.Contains(lastT3, `<system-update section="mode">`) || !strings.Contains(lastT3, "mode: plan") {
		t.Fatalf("expected plan mode delta on turn 3, got: %q", lastT3)
	}
	// Turn 4 ("retire"): appended retire notice.
	lastT4 := reqs[3].Messages[len(reqs[3].Messages)-1].Text()
	if !strings.Contains(lastT4, `action="retire"`) {
		t.Fatalf("expected retire notice on turn 4, got: %q", lastT4)
	}
	// Turn 5 ("retire-again"): no duplicate retire message.
	lastT5 := reqs[4].Messages[len(reqs[4].Messages)-1].Text()
	if strings.Contains(lastT5, `action="retire"`) {
		t.Fatalf("expected no duplicate retire notice on turn 5, got: %q", lastT5)
	}
}

func TestDynamicContextSourcesDiffThrottleOnceAndCompactionReset(t *testing.T) {
	t.Parallel()

	var (
		mu       sync.Mutex
		now      = time.Date(2026, 12, 6, 14, 0, 0, 0, time.UTC)
		cwdVal   = "/workspace/a"
		clockVal = "14:00 UTC"
		onceRuns = 0
	)

	skillDir := t.TempDir()
	sub := filepath.Join(skillDir, "cache-expert")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, FileName), []byte("---\nname: cache-expert\ndescription: helps optimize KV cache\n---\nInstructions."), 0o644); err != nil {
		t.Fatal(err)
	}

	cwdSource := NewContextSource(ContextSourceSpec{
		SourceName:  "cwd",
		SourceOrder: 100,
		Fn: func(context.Context, *RunContext) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			return "cwd: " + cwdVal, nil
		},
	})
	throttledClock := NewContextSource(ContextSourceSpec{
		SourceName:  "clock",
		SourceOrder: 200,
		MinInterval: 10 * time.Minute,
		Now: func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return now
		},
		Fn: func(context.Context, *RunContext) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			return "time: " + clockVal, nil
		},
	})
	onceSource := NewContextSource(ContextSourceSpec{
		SourceName:  "tmux",
		SourceOrder: 300,
		OncePerRun:  true,
		Fn: func(context.Context, *RunContext) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			onceRuns++
			return "panes: 1", nil
		},
	})

	step := NewTool("tick", "advances state", func(_ context.Context, in struct{ Action string }) (string, error) {
		mu.Lock()
		defer mu.Unlock()
		switch in.Action {
		case "noop":
			// Advance clock by 2 minutes (< 10m MinInterval) and change clockVal; should still be throttled.
			now = now.Add(2 * time.Minute)
			clockVal = "14:02 UTC"
		case "advance":
			// Advance past 10m and change cwd.
			now = now.Add(15 * time.Minute)
			clockVal = "14:17 UTC"
			cwdVal = "/workspace/b"
		}
		return "ticked", nil
	}, ReadOnly())

	prov := newStubProvider(
		stubTools(ToolCall{ID: "1", Name: "tick", Arguments: json.RawMessage(`{"Action":"noop"}`)}),
		stubTools(ToolCall{ID: "2", Name: "tick", Arguments: json.RawMessage(`{"Action":"advance"}`)}),
		stubText("done"),
	)

	mem := NewInMemory()
	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithStore(mem),
		WithSystemPrompt("Static base."),
		WithSkillDirs(skillDir),
		WithDynamicSkillCatalog(),
		WithTools(step),
		WithContextSources(onceSource, throttledClock, cwdSource),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	// Dynamic skill catalog must stay out of Agent.SystemPrompt().
	if strings.Contains(a.SystemPrompt(), "cache-expert") {
		t.Fatalf("expected dynamic skill catalog excluded from SystemPrompt, got: %q", a.SystemPrompt())
	}

	if _, err := a.Run(context.Background(), "s-ctx", "start"); err != nil {
		t.Fatalf("Run failed: %v", err)
	}

	reqs := prov.Requests()
	if len(reqs) != 3 {
		t.Fatalf("expected 3 requests, got %d", len(reqs))
	}
	assertStrictPrefixExtension(t, reqs[0], reqs[1])
	assertStrictPrefixExtension(t, reqs[1], reqs[2])

	// Turn 1: emits cwd, clock, tmux, and available_skills in order.
	t1Rem := reqs[0].Messages[1].Text()
	for _, want := range []string{`<context name="cwd">`, `<context name="clock">`, `<context name="tmux">`, `<context name="available_skills">`, "cache-expert"} {
		if !strings.Contains(t1Rem, want) {
			t.Fatalf("turn 1 reminder missing %q: %s", want, t1Rem)
		}
	}
	if strings.Index(t1Rem, `name="cwd"`) > strings.Index(t1Rem, `name="clock"`) ||
		strings.Index(t1Rem, `name="clock"`) > strings.Index(t1Rem, `name="tmux"`) {
		t.Fatalf("expected context blocks sorted by Order: %s", t1Rem)
	}

	// Turn 2: cwd unchanged, clock throttled (<10m), tmux OncePerRun, skills unchanged -> 0 reminder messages appended!
	if reqs[1].Messages[len(reqs[1].Messages)-1].Role != RoleTool {
		t.Fatalf("expected no reminder on turn 2, got last msg: %+v", reqs[1].Messages[len(reqs[1].Messages)-1])
	}
	if onceRuns != 1 {
		t.Fatalf("expected OncePerRun source polled once, got %d", onceRuns)
	}

	// Turn 3: cwd changed and clock passed 10m -> both emitted, skills still suppressed!
	t3Rem := reqs[2].Messages[len(reqs[2].Messages)-1].Text()
	if !strings.Contains(t3Rem, "/workspace/b") || !strings.Contains(t3Rem, "14:17 UTC") {
		t.Fatalf("expected updated cwd and clock on turn 3, got: %s", t3Rem)
	}
	if strings.Contains(t3Rem, "available_skills") {
		t.Fatalf("unchanged skill catalog should not re-emit on turn 3: %s", t3Rem)
	}

	// Cold session resume with a brand-new Agent sharing the same Store:
	// hydrates digests from history and suppresses unchanged static/skill context!
	prov2 := newStubProvider(stubText("resumed"))
	a2, err := New(
		WithProvider(prov2),
		WithModel("m"),
		WithStore(mem),
		WithSystemPrompt("Static base."),
		WithSkillDirs(skillDir),
		WithDynamicSkillCatalog(),
		WithContextSources(
			StaticContextSource("cwd", 100, "cwd: /workspace/b"),
			TimeContextSource(10*time.Minute, time.UTC),
		),
	)
	if err != nil {
		t.Fatalf("New a2 failed: %v", err)
	}
	if _, err := a2.Run(context.Background(), "s-ctx", "follow-up"); err != nil {
		t.Fatalf("Run a2 failed: %v", err)
	}
	r2 := prov2.Requests()[0]
	lastR2 := r2.Messages[len(r2.Messages)-1].Text()
	if strings.Contains(lastR2, `name="cwd"`) || strings.Contains(lastR2, `name="available_skills"`) {
		t.Fatalf("cold resume should hydrate unchanged context digests from history, got: %s", lastR2)
	}
	if !strings.Contains(lastR2, `name="time"`) {
		t.Fatalf("expected TimeContextSource to emit on cold resume, got: %s", lastR2)
	}

	// Compaction must reset dynamic context digests so active context re-emits post-compaction.
	prov3 := newStubProvider(stubText("after-compact"))
	a3, err := New(
		WithProvider(prov3),
		WithModel("m"),
		WithStore(mem),
		WithContextManager(ContextWindow{}, 40),
		WithContextSources(StaticContextSource("env", 10, "env: prod")),
	)
	if err != nil {
		t.Fatalf("New a3 failed: %v", err)
	}
	// Seed a prior env block in history so hydration marks it seen before compaction drops it.
	if err := mem.Append(context.Background(), "s-compact-ctx",
		UserText(strings.Repeat("x", 600)),
		UserText("<system-reminder>\n<context name=\"env\">\nenv: prod\n</context>\n</system-reminder>"),
		AssistantText(strings.Repeat("y", 600)),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := a3.Run(context.Background(), "s-compact-ctx", "short"); err != nil {
		t.Fatalf("Run a3 failed: %v", err)
	}
	r3 := prov3.Requests()[0]
	if !strings.Contains(r3.Messages[len(r3.Messages)-1].Text(), "env: prod") {
		t.Fatalf("expected active dynamic context to re-emit after compaction, got: %+v", r3.Messages)
	}
}

func TestDeterministicToolOrderAndCanonicalSchemas(t *testing.T) {
	t.Parallel()

	tA := NewRawTool(ToolSpec{
		Name:        "alpha",
		Description: "a",
		InputSchema: json.RawMessage(`{ "properties": { "z": {"type": "string"}, "a": {"type": "integer"} }, "type": "object" }`),
	}, func(context.Context, json.RawMessage) (ToolResult, error) { return TextResult("a"), nil })
	tB := NewRawTool(ToolSpec{
		Name:        "beta",
		Description: "b",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"b":{"type":"string"}}}`),
	}, func(context.Context, json.RawMessage) (ToolResult, error) { return TextResult("b"), nil })
	tC := NewRawTool(ToolSpec{
		Name:        "gamma",
		Description: "c",
		InputSchema: json.RawMessage(`{"type":"object","properties":{}}`),
	}, func(context.Context, json.RawMessage) (ToolResult, error) { return TextResult("c"), nil })

	// Same tool schema with differently ordered keys/whitespace must canonicalize identically.
	tAAlt := NewRawTool(ToolSpec{
		Name:        "alpha",
		Description: "a",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"},"z":{"type":"string"}}}`),
	}, func(context.Context, json.RawMessage) (ToolResult, error) { return TextResult("a"), nil })

	p1 := newStubProvider(stubText("ok"))
	a1, err := New(WithProvider(p1), WithTools(tC, tA, tB))
	if err != nil {
		t.Fatal(err)
	}
	p2 := newStubProvider(stubText("ok"))
	a2, err := New(WithProvider(p2), WithTools(tB, tC, tAAlt))
	if err != nil {
		t.Fatal(err)
	}

	if _, err := a1.Run(context.Background(), "", "hi"); err != nil {
		t.Fatal(err)
	}
	if _, err := a2.Run(context.Background(), "", "hi"); err != nil {
		t.Fatal(err)
	}

	b1, _ := json.Marshal(p1.Requests()[0].Tools)
	b2, _ := json.Marshal(p2.Requests()[0].Tools)
	if !bytes.Equal(b1, b2) {
		t.Fatalf("expected byte-identical tool catalogs regardless of registration order:\n1: %s\n2: %s", b1, b2)
	}

	// Explicit WithToolOrder puts listed tools first, unlisted sorted alphabetically after.
	p3 := newStubProvider(stubText("ok"))
	a3, err := New(WithProvider(p3), WithTools(tA, tB, tC), WithToolOrder("gamma"))
	if err != nil {
		t.Fatal(err)
	}
	if got := []string{a3.Tools()[0].Name, a3.Tools()[1].Name, a3.Tools()[2].Name}; got[0] != "gamma" || got[1] != "alpha" || got[2] != "beta" {
		t.Fatalf("unexpected WithToolOrder result: %v", got)
	}

	// WithRunTools appends sorted run tools AFTER base tools without shifting base positions.
	runZ := NewRawTool(ToolSpec{Name: "aa_run_first", Description: "r"}, func(context.Context, json.RawMessage) (ToolResult, error) { return TextResult("r"), nil })
	if _, err := a3.Run(context.Background(), "", "hi", WithRunTools(runZ)); err != nil {
		t.Fatal(err)
	}
	runTools := p3.Requests()[0].Tools
	if len(runTools) != 4 || runTools[0].Name != "gamma" || runTools[1].Name != "alpha" || runTools[2].Name != "beta" || runTools[3].Name != "aa_run_first" {
		t.Fatalf("run tool shifted base tool order: %+v", runTools)
	}
}

func TestInRunCompactionStabilityAndWindowTargetRatio(t *testing.T) {
	t.Parallel()

	// Test ContextWindow.TargetRatio hysteresis: when over budget, trims down to TargetRatio*avail
	// so the next appended turn fits without re-compacting.
	msgs := history()
	cw := ContextWindow{TargetRatio: 0.5}
	trimmed, compacted, err := cw.FitPrompt(context.Background(), PromptFitInput{
		Msgs:   msgs,
		Budget: 600,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !compacted || len(trimmed) >= len(msgs) {
		t.Fatalf("expected hysteresis trim, got compacted=%v len=%d", compacted, len(trimmed))
	}
	// Adding one more short turn must fit with zero compaction!
	nextMsgs := append(CloneMessages(trimmed), AssistantText("short reply"), UserText("short follow-up"))
	nextOut, nextCompacted, err := cw.FitPrompt(context.Background(), PromptFitInput{
		Msgs:   nextMsgs,
		Budget: 600,
	})
	if err != nil {
		t.Fatal(err)
	}
	if nextCompacted || len(nextOut) != len(nextMsgs) {
		t.Fatalf("expected append-only runway after hysteresis trim, got compacted=%v len=%d/%d", nextCompacted, len(nextOut), len(nextMsgs))
	}

	// In-run compaction must update working history even when WithPersistCompaction() is NOT enabled,
	// so Turn 2 strictly extends Turn 1's compacted prefix without re-compacting.
	noop := NewTool("noop", "noop", func(context.Context, struct{}) (string, error) { return "ok", nil }, ReadOnly())
	prov := newStubProvider(
		stubTools(ToolCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)}),
		stubText("done"),
	)
	var breaks []string
	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithTools(noop),
		WithContextManager(ContextWindow{TargetRatio: 0.5}, 400),
		WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
			breaks = append(breaks, reason)
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Run(context.Background(), "", "latest", WithHistory(history())); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if len(breaks) > 0 {
		t.Fatalf("unexpected prefix breaks after in-run compaction: %v", breaks)
	}
	reqs := prov.Requests()
	if len(reqs) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(reqs))
	}
	assertStrictPrefixExtension(t, reqs[0], reqs[1])
}

func TestToolResultPrunerPressureGatedAndFallback(t *testing.T) {
	t.Parallel()

	largeUTF8 := strings.Repeat("你", 4000) // 12,000 bytes (> 8192)
	msgs := []Message{
		UserText("goal"),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "1", Name: "grep", Arguments: json.RawMessage(`{}`)}}},
		ToolResultMessage("1", "grep", []Part{TextPart(largeUTF8)}, false),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "2", Name: "read", Arguments: json.RawMessage(`{}`)}}},
		ToolResultMessage("2", "read", []Part{TextPart(largeUTF8)}, false),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "3", Name: "test", Arguments: json.RawMessage(`{}`)}}},
		ToolResultMessage("3", "test", []Part{TextPart(largeUTF8)}, false),
	}

	pruner := ToolResultPruner{
		ThresholdBytes:     8192,
		HeadBytes:          1024,
		TailBytes:          512,
		ProtectRecentUnits: 1,
	}

	// 1. Below budget: strict no-op (zero prefix mutation!).
	under, compacted, err := pruner.FitPrompt(context.Background(), PromptFitInput{
		Msgs:   msgs,
		Budget: 100_000,
	})
	if err != nil || compacted || len(under) != len(msgs) || under[2].Text() != largeUTF8 {
		t.Fatalf("expected strict no-op below budget, got compacted=%v", compacted)
	}

	// 2. Over budget: prunes older units (tool 1 & 2) while leaving most recent unit (tool 3) untouched.
	pruned, compacted, err := pruner.FitPrompt(context.Background(), PromptFitInput{
		Msgs:   msgs,
		Budget: 5000,
	})
	if err != nil {
		t.Fatalf("FitPrompt failed: %v", err)
	}
	if !compacted {
		t.Fatal("expected compaction when over budget")
	}
	if !strings.Contains(pruned[2].Text(), "pruned") || !strings.Contains(pruned[4].Text(), "pruned") {
		t.Fatalf("expected older tool results pruned: t1=%d t2=%d", len(pruned[2].Text()), len(pruned[4].Text()))
	}
	if pruned[6].Text() != largeUTF8 {
		t.Fatalf("expected newest protected unit untouched, got len=%d", len(pruned[6].Text()))
	}

	// 3. When pruning alone is insufficient, delegates to Fallback.
	prunerWithFB := pruner
	prunerWithFB.Fallback = ContextWindow{}
	fbOut, fbCompacted, err := prunerWithFB.FitPrompt(context.Background(), PromptFitInput{
		Msgs:   msgs,
		Budget: 3200,
	})
	if err != nil || !fbCompacted || len(fbOut) >= len(msgs) {
		t.Fatalf("expected fallback ContextWindow to trim remaining overflow: compacted=%v len=%d/%d err=%v", fbCompacted, len(fbOut), len(msgs), err)
	}
}

func TestPrefixReusingSummarizer(t *testing.T) {
	t.Parallel()

	var captured []*Request
	sumProv := &stubProvider{
		fn: func(_ context.Context, req *Request) (*Response, error) {
			cp := *req
			cp.Messages = CloneMessages(req.Messages)
			cp.Tools = cloneToolSpecs(req.Tools)
			captured = append(captured, &cp)
			return &Response{Message: AssistantText("PREFIX_REUSED_SUMMARY")}, nil
		},
	}

	s := NewPrefixReusingSummarizer(sumProv)
	tools := orderToolSpecs([]ToolSpec{
		{Name: "read", Description: "read file", InputSchema: json.RawMessage(`{"type":"object"}`)},
	}, nil)
	in := PromptFitInput{
		Model:  "deepseek-chat",
		System: "You are a coding agent.",
		Tools:  tools,
		Msgs:   history(),
		Budget: 500,
	}

	out, compacted, err := s.FitPrompt(context.Background(), in)
	if err != nil {
		t.Fatalf("FitPrompt failed: %v", err)
	}
	if !compacted || len(captured) != 1 {
		t.Fatalf("expected 1 prefix-reusing summarization call, got compacted=%v calls=%d", compacted, len(captured))
	}
	req := captured[0]
	if req.Model != "deepseek-chat" {
		t.Fatalf("expected agent model preserved, got %q", req.Model)
	}
	if req.System != in.System {
		t.Fatalf("expected exact agent System replayed for KV cache reuse, got %q", req.System)
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "read" {
		t.Fatalf("expected exact agent Tools replayed for KV cache reuse, got %+v", req.Tools)
	}
	// Shadowed messages must be replayed verbatim starting from index 0, followed by the compaction directive.
	if len(req.Messages) < 2 || req.Messages[0].Text() != in.Msgs[0].Text() {
		t.Fatalf("expected shadowed conversation prefix replayed verbatim from index 0, got %+v", req.Messages)
	}
	if !strings.Contains(req.Messages[len(req.Messages)-1].Text(), "compress conversation history") {
		t.Fatalf("expected compaction instruction as final user message, got %q", req.Messages[len(req.Messages)-1].Text())
	}
	if !strings.Contains(out[0].Text(), "PREFIX_REUSED_SUMMARY") {
		t.Fatalf("summary missing from compacted output: %+v", out[0])
	}

	// Second identical FitPrompt must hit the summary cache (0 new provider calls).
	if _, _, err := s.FitPrompt(context.Background(), in); err != nil {
		t.Fatal(err)
	}
	if len(captured) != 1 {
		t.Fatalf("expected cached summary reuse, got %d provider calls", len(captured))
	}
}

func TestPrefixStabilityCallbackDetectsMutations(t *testing.T) {
	t.Parallel()

	ping := NewTool("ping", "ping", func(context.Context, struct{}) (string, error) { return "pong", nil }, ReadOnly())
	prov := newStubProvider(
		stubTools(ToolCall{ID: "1", Name: "ping", Arguments: json.RawMessage(`{}`)}),
		stubText("done"),
	)

	var reasons []string
	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithSystemPrompt("stable"),
		WithTools(ping),
		WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
			reasons = append(reasons, reason)
		}),
		WithHooks(Hooks{
			BeforeModel: func(_ context.Context, rc *RunContext, req *Request) error {
				if rc.Turn == 2 {
					req.System = "mutated on turn 2!"
				}
				return nil
			},
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Run(context.Background(), "", "go"); err != nil {
		t.Fatal(err)
	}
	if len(reasons) != 1 || !strings.Contains(reasons[0], "system prompt mutated") {
		t.Fatalf("expected system prompt mutation warning, got %v", reasons)
	}
}

func TestSubagentAsForkToolSharesParentPrefix(t *testing.T) {
	t.Parallel()

	childProv := newStubProvider(stubText("child found bug in foo.go"))
	child, err := New(
		WithName("researcher"),
		WithProvider(childProv),
		WithModel("child-override-ignored-on-fork"),
		WithSystemPrompt("Focus only on Go files."),
	)
	if err != nil {
		t.Fatal(err)
	}

	parentProv := newStubProvider(
		stubTools(ToolCall{ID: "c1", Name: "fork_research", Arguments: json.RawMessage(`{"task":"find the bug"}`)}),
		stubText("parent done"),
	)
	parent, err := New(
		WithName("lead"),
		WithProvider(parentProv),
		WithModel("deepseek-chat"),
		WithSystemPrompt("Shared parent coding prompt."),
		WithTools(child.AsForkTool("fork_research", "fork a cache-sharing researcher")),
	)
	if err != nil {
		t.Fatal(err)
	}

	prior := []Message{
		UserText("inspect the repo"),
		AssistantText("I have read main.go and loop.go."),
	}
	res, err := parent.Run(context.Background(), "", "now find the bug", WithHistory(prior))
	if err != nil {
		t.Fatalf("parent Run failed: %v", err)
	}
	if res.Output != "parent done" {
		t.Fatalf("parent Output = %q", res.Output)
	}

	pReqs := parentProv.Requests()
	cReqs := childProv.Requests()
	if len(cReqs) != 1 {
		t.Fatalf("expected 1 child request, got %d", len(cReqs))
	}

	parentTurn1 := pReqs[0]
	childTurn1 := cReqs[0]

	// Forked child must share parent's exact Model, System, and completed-turn Messages prefix!
	if childTurn1.Model != parentTurn1.Model {
		t.Fatalf("child model = %q, want parent model %q", childTurn1.Model, parentTurn1.Model)
	}
	if childTurn1.System != parentTurn1.System {
		t.Fatalf("child system = %q, want exact parent system %q", childTurn1.System, parentTurn1.System)
	}
	if len(childTurn1.Messages) <= len(parentTurn1.Messages) {
		t.Fatalf("expected child messages to extend parent prefix: child=%d parent=%d", len(childTurn1.Messages), len(parentTurn1.Messages))
	}
	for i := range parentTurn1.Messages {
		if hashMessage(childTurn1.Messages[i]) != hashMessage(parentTurn1.Messages[i]) {
			t.Fatalf("forked child diverged from parent prefix at message %d", i)
		}
	}
	// Child's own instructions + identity must appear at the tail inside <system-reminder>.
	tail := childTurn1.Messages[len(childTurn1.Messages)-1].Text()
	if !strings.Contains(tail, "<system-reminder>") || !strings.Contains(tail, "Focus only on Go files.") || !strings.Contains(tail, "fork_research") {
		t.Fatalf("expected child identity and instructions at tail, got: %q", tail)
	}
}

func TestUsageCacheHitRatio(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		usage Usage
		want  float64
	}{
		{name: "zero cache read", usage: Usage{InputTokens: 100}, want: 0},
		{name: "deepseek inclusive", usage: Usage{InputTokens: 1000, CacheReadTokens: 970, CacheWriteTokens: 30}, want: 0.97},
		{name: "openai inclusive", usage: Usage{InputTokens: 1000, CacheReadTokens: 800}, want: 0.80},
		{name: "anthropic exclusive", usage: Usage{InputTokens: 20, CacheReadTokens: 950, CacheWriteTokens: 30}, want: 0.95},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.usage.CacheHitRatio()
			if math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("CacheHitRatio() = %v, want %v", got, tc.want)
			}
		})
	}
}

func assertStrictPrefixExtension(t *testing.T, prev, next Request) {
	t.Helper()
	if prev.Model != next.Model {
		t.Fatalf("model changed: %q -> %q", prev.Model, next.Model)
	}
	if prev.System != next.System {
		t.Fatalf("system changed:\nprev: %q\nnext: %q", prev.System, next.System)
	}
	if hashToolSpecs(prev.Tools) != hashToolSpecs(next.Tools) {
		t.Fatalf("tools changed:\nprev: %+v\nnext: %+v", prev.Tools, next.Tools)
	}
	if len(next.Messages) < len(prev.Messages) {
		t.Fatalf("messages shrunk: %d -> %d", len(prev.Messages), len(next.Messages))
	}
	for i := range prev.Messages {
		if hashMessage(prev.Messages[i]) != hashMessage(next.Messages[i]) {
			t.Fatalf("message prefix mutated at index %d:\nprev: %+v\nnext: %+v", i, prev.Messages[i], next.Messages[i])
		}
	}
}

func TestStopLengthAndLoopWarningPreserveKVPrefix(t *testing.T) {
	t.Parallel()

	t.Run("StopLength continuation is strict append-only prefix extension", func(t *testing.T) {
		var reqs []Request
		var calls int
		prov := &stubProvider{
			fn: func(_ context.Context, req *Request) (*Response, error) {
				calls++
				reqs = append(reqs, Request{
					Model:    req.Model,
					System:   req.System,
					Tools:    cloneToolSpecs(req.Tools),
					Messages: CloneMessages(req.Messages),
				})
				if calls < 3 {
					return &Response{Message: AssistantText("chunk "), StopReason: StopLength}, nil
				}
				return &Response{Message: AssistantText("end"), StopReason: StopEnd}, nil
			},
		}

		var breaks []string
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithSystemPrompt("Static prompt."),
			WithAutoContinueOnLength(3),
			WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
				breaks = append(breaks, reason)
			}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := a.Run(context.Background(), "s-len-kv", "go"); err != nil {
			t.Fatal(err)
		}
		if len(breaks) != 0 {
			t.Fatalf("expected zero prefix breaks during StopLength continuation, got %v", breaks)
		}
		if len(reqs) != 3 {
			t.Fatalf("expected 3 requests, got %d", len(reqs))
		}
		assertStrictPrefixExtension(t, reqs[0], reqs[1])
		assertStrictPrefixExtension(t, reqs[1], reqs[2])
	})

	t.Run("LoopActionWarn reminder is strict append-only prefix extension", func(t *testing.T) {
		flaky := NewTool("flaky", "flaky tool", func(_ context.Context, in struct {
			Step string `json:"step"`
		}) (string, error) {
			if in.Step == "a" {
				return "", context.DeadlineExceeded
			}
			return "ok", nil
		}, ReadOnly())

		var reqs []Request
		var calls int
		prov := &stubProvider{
			fn: func(_ context.Context, req *Request) (*Response, error) {
				calls++
				reqs = append(reqs, Request{
					Model:    req.Model,
					System:   req.System,
					Tools:    cloneToolSpecs(req.Tools),
					Messages: CloneMessages(req.Messages),
				})
				if calls <= 2 {
					return &Response{
						Message: Message{
							Role:      RoleAssistant,
							ToolCalls: []ToolCall{{ID: "c", Name: "flaky", Arguments: json.RawMessage(`{"step":"a"}`)}},
						},
						StopReason: StopToolCall,
					}, nil
				}
				return &Response{Message: AssistantText("done"), StopReason: StopEnd}, nil
			},
		}

		var breaks []string
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithSystemPrompt("Static prompt."),
			WithTools(flaky),
			WithLoopDetector(LoopDetectorConfig{MaxIdenticalCalls: 2, Action: LoopActionWarn, MaxWarnings: 1}),
			WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
				breaks = append(breaks, reason)
			}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := a.Run(context.Background(), "s-loop-kv", "go"); err != nil {
			t.Fatal(err)
		}
		if len(breaks) != 0 {
			t.Fatalf("expected zero prefix breaks during LoopActionWarn, got %v", breaks)
		}
		for i := 1; i < len(reqs); i++ {
			assertStrictPrefixExtension(t, reqs[i-1], reqs[i])
		}
	})

	t.Run("reactive overflow recovery signals compaction and re-emits active ContextSources", func(t *testing.T) {
		var reqs []Request
		var calls int
		prov := &stubProvider{
			fn: func(_ context.Context, req *Request) (*Response, error) {
				calls++
				reqs = append(reqs, Request{
					Model:    req.Model,
					System:   req.System,
					Tools:    cloneToolSpecs(req.Tools),
					Messages: CloneMessages(req.Messages),
				})
				if calls == 1 {
					return nil, ErrContextOverflow
				}
				return &Response{Message: AssistantText("ok"), StopReason: StopEnd}, nil
			},
		}

		mem := NewInMemory()
		_ = mem.Replace(context.Background(), "s-ov-kv", []Message{
			UserText(strings.Repeat("old ", 1000)),
			AssistantText(strings.Repeat("ans ", 1000)),
		})

		var breaks []string
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithStore(mem),
			WithContextSources(StaticContextSource("workspace", 100, "cwd=/repo/app")),
			WithOverflowRecovery(DefaultOverflowRecoveryConfig()),
			WithPrefixStabilityCallback(func(_ context.Context, _ *RunContext, reason string) {
				breaks = append(breaks, reason)
			}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := a.Run(context.Background(), "s-ov-kv", "new question"); err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if len(breaks) != 0 {
			t.Fatalf("reactive overflow recovery must not trigger false prefix break warning, got %v", breaks)
		}
		if len(reqs) != 2 {
			t.Fatalf("expected 2 requests, got %d", len(reqs))
		}
		// Active ContextSource must be re-emitted after reactive compaction.
		foundCtx := false
		for _, m := range reqs[1].Messages {
			if strings.Contains(m.Text(), "cwd=/repo/app") {
				foundCtx = true
				break
			}
		}
		if !foundCtx {
			t.Fatalf("expected active ContextSource re-emitted after reactive overflow compaction, got %+v", reqs[1].Messages)
		}
	})
}
