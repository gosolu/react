package react

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestOverflowRecoveryCompactsAndRetries(t *testing.T) {
	t.Parallel()

	var attempts int
	prov := &stubProvider{
		fn: func(_ context.Context, req *Request) (*Response, error) {
			attempts++
			if attempts == 1 {
				return nil, fmt.Errorf("openai: HTTP 400: %w", ErrContextOverflow)
			}
			return &Response{
				Message:    AssistantText(fmt.Sprintf("recovered with %d msgs", len(req.Messages))),
				StopReason: StopEnd,
				Usage:      Usage{InputTokens: 120, OutputTokens: 10},
			}, nil
		},
	}

	mem := NewInMemory()
	prior := []Message{
		UserText("old turn 1: " + strings.Repeat("a", 4000)),
		AssistantText("old reply 1: " + strings.Repeat("b", 4000)),
		UserText("old turn 2: " + strings.Repeat("c", 4000)),
		AssistantText("old reply 2: " + strings.Repeat("d", 4000)),
	}
	if err := mem.Replace(context.Background(), "s-ov", prior); err != nil {
		t.Fatal(err)
	}

	var (
		preCalls   int
		postCalls  int
		compEvents []CompactionEvent
	)
	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithStore(mem),
		WithPersistCompaction(),
		WithOverflowRecovery(DefaultOverflowRecoveryConfig()),
		WithHooks(Hooks{
			PreCompact:  func(context.Context, *RunContext, int) { preCalls++ },
			PostCompact: func(context.Context, *RunContext, int, int) { postCalls++ },
		}),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	res, err := a.Run(context.Background(), "s-ov", "latest question", WithEventHandler(func(ev Event) {
		if ev.Type == EventCompaction && ev.Compaction != nil {
			compEvents = append(compEvents, *ev.Compaction)
		}
	}))
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if attempts != 2 {
		t.Fatalf("expected 2 model attempts (1 overflow + 1 retry), got %d", attempts)
	}
	if !strings.HasPrefix(res.Output, "recovered with ") {
		t.Fatalf("unexpected output: %q", res.Output)
	}
	if len(compEvents) != 1 || !compEvents[0].Reactive || compEvents[0].Attempt != 1 {
		t.Fatalf("expected 1 reactive compaction event (attempt 1), got %+v", compEvents)
	}
	if compEvents[0].AfterMessages >= compEvents[0].BeforeMessages {
		t.Fatalf("expected message count to shrink, got %+v", compEvents[0])
	}
	if preCalls < 2 || postCalls < 2 {
		t.Fatalf("expected PreCompact/PostCompact to fire for proactive + reactive passes, got pre=%d post=%d", preCalls, postCalls)
	}

	// Verify persisted store history was updated by WithPersistCompaction.
	stored, err := mem.Load(context.Background(), "s-ov")
	if err != nil {
		t.Fatal(err)
	}
	if len(stored) >= len(prior)+2 {
		t.Fatalf("expected compacted history persisted in store, got %d messages", len(stored))
	}
}

func TestOverflowRecoverySingleHugeToolResultInStreamMode(t *testing.T) {
	t.Parallel()

	bigTool := NewTool("dump", "returns large text", func(context.Context, struct{}) (string, error) {
		return "HEADER_" + strings.Repeat("Z", 12000) + "_FOOTER", nil
	}, ReadOnly())

	var calls int
	prov := &stubProvider{
		fn: func(_ context.Context, req *Request) (*Response, error) {
			calls++
			switch calls {
			case 1:
				return &Response{
					Message: Message{
						Role:      RoleAssistant,
						ToolCalls: []ToolCall{{ID: "c1", Name: "dump", Arguments: json.RawMessage(`{}`)}},
					},
					StopReason: StopToolCall,
					Usage:      Usage{InputTokens: 50, OutputTokens: 10},
				}, nil
			case 2:
				// Simulate overflow caused by the huge tool output in the single active unit.
				return nil, fmt.Errorf("provider: %w", ErrContextOverflow)
			default:
				last := req.Messages[len(req.Messages)-1]
				if !strings.Contains(last.Text(), "HEADER_") || !strings.Contains(last.Text(), "_FOOTER") || !strings.Contains(last.Text(), "pruned") {
					return nil, fmt.Errorf("expected emergency pruned tool result with head+tail, got len=%d", len(last.Text()))
				}
				return &Response{
					Message:    AssistantText("stream recovered"),
					StopReason: StopEnd,
					Usage:      Usage{InputTokens: 200, OutputTokens: 10},
				}, nil
			}
		},
	}

	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithTools(bigTool),
		WithOverflowRecovery(DefaultOverflowRecoveryConfig()),
	)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	var gotOutput string
	var gotReactive bool
	for ev, serr := range a.Stream(context.Background(), "s-stream-ov", "run dump") {
		if serr != nil {
			t.Fatalf("Stream failed: %v", serr)
		}
		if ev.Type == EventCompaction && ev.Compaction != nil && ev.Compaction.Reactive {
			gotReactive = true
		}
		if ev.Type == EventRunEnd && ev.Result != nil {
			gotOutput = ev.Result.Output
		}
	}
	if !gotReactive || gotOutput != "stream recovered" {
		t.Fatalf("expected reactive stream recovery, gotReactive=%v output=%q", gotReactive, gotOutput)
	}
}

func TestOverflowRecoveryStopsWhenNotShrinkableOrBudgetExhausted(t *testing.T) {
	t.Parallel()

	t.Run("non-shrinkable single message returns ErrContextOverflow", func(t *testing.T) {
		var calls int
		prov := &stubProvider{
			fn: func(context.Context, *Request) (*Response, error) {
				calls++
				return nil, fmt.Errorf("upstream: %w", ErrContextOverflow)
			},
		}
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithOverflowRecovery(OverflowRecoveryConfig{MaxRetries: 3, ShrinkFactor: 0.5}),
		)
		if err != nil {
			t.Fatal(err)
		}
		_, err = a.Run(context.Background(), "", "tiny")
		if !errors.Is(err, ErrContextOverflow) {
			t.Fatalf("expected ErrContextOverflow, got %v", err)
		}
		if calls != 1 {
			t.Fatalf("expected immediate stop when history cannot shrink, got %d calls", calls)
		}
	})

	t.Run("respects MaxModelCalls budget on retry", func(t *testing.T) {
		prov := &stubProvider{
			fn: func(context.Context, *Request) (*Response, error) {
				return nil, fmt.Errorf("upstream: %w", ErrContextOverflow)
			},
		}
		mem := NewInMemory()
		_ = mem.Replace(context.Background(), "s-b", []Message{
			UserText(strings.Repeat("x", 4000)),
			AssistantText(strings.Repeat("y", 4000)),
		})
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithStore(mem),
			WithBudget(BudgetLimits{MaxModelCalls: 1}),
			WithOverflowRecovery(DefaultOverflowRecoveryConfig()),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "s-b", "next")
		if !errors.Is(err, ErrBudgetExceeded) {
			t.Fatalf("expected ErrBudgetExceeded on retry, got %v", err)
		}
		if res == nil || res.StopReason != StopBudgetExceeded {
			t.Fatalf("expected StopBudgetExceeded, got %+v", res)
		}
	})
}

func TestActualTokenCalibrationEndToEndInLoop(t *testing.T) {
	t.Parallel()

	ping := NewTool("ping", "ping", func(context.Context, struct{}) (string, error) {
		return "ok", nil
	}, ReadOnly())

	var seenCounts []int
	var calls int
	prov := &stubProvider{
		fn: func(_ context.Context, req *Request) (*Response, error) {
			calls++
			seenCounts = append(seenCounts, len(req.Messages))
			if calls == 1 {
				// Report far higher actual InputTokens than len/4 (~40 tokens) so
				// calibration forces compaction on Turn 2 under budget=1000.
				return &Response{
					Message: Message{
						Role:      RoleAssistant,
						ToolCalls: []ToolCall{{ID: "c1", Name: "ping", Arguments: json.RawMessage(`{}`)}},
					},
					StopReason: StopToolCall,
					Usage:      Usage{InputTokens: 1100, OutputTokens: 10},
				}, nil
			}
			return &Response{
				Message:    AssistantText("done"),
				StopReason: StopEnd,
				Usage:      Usage{InputTokens: 200, OutputTokens: 10},
			}, nil
		},
	}

	mem := NewInMemory()
	_ = mem.Replace(context.Background(), "s-cal", []Message{
		UserText("earlier question"),
		AssistantText("earlier answer"),
	})

	a, err := New(
		WithProvider(prov),
		WithModel("m"),
		WithStore(mem),
		WithTools(ping),
		WithContextManager(ContextWindow{}, 1000),
	)
	if err != nil {
		t.Fatal(err)
	}

	res, err := a.Run(context.Background(), "s-cal", "current question")
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if res.Output != "done" {
		t.Fatalf("unexpected output: %q", res.Output)
	}
	// Turn 1 had 3 messages (2 prior + current user).
	// Without calibration, Turn 2 would have 5 messages (3 + assistant + tool).
	// With calibration (1100 > 1000), the 2 prior messages are dropped, leaving 3 messages.
	if len(seenCounts) != 2 || seenCounts[0] != 3 || seenCounts[1] != 3 {
		t.Fatalf("expected calibrated compaction on turn 2 (msg counts [3, 3]), got %v", seenCounts)
	}
}

func TestAutoContinueOnLength(t *testing.T) {
	t.Parallel()

	t.Run("joins multi-chunk StopLength output and passes full text to BeforeStop", func(t *testing.T) {
		prov := newStubProvider(
			stubStep{resp: &Response{Message: AssistantText("Hello "), StopReason: StopLength, Usage: Usage{InputTokens: 10, OutputTokens: 5}}},
			stubStep{resp: &Response{Message: AssistantText("world"), StopReason: StopLength, Usage: Usage{InputTokens: 20, OutputTokens: 5}}},
			stubStep{resp: &Response{Message: AssistantText("!"), StopReason: StopEnd, Usage: Usage{InputTokens: 30, OutputTokens: 2}}},
		)
		var beforeStopOutput string
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithAutoContinueOnLength(3),
			WithHooks(Hooks{
				BeforeStop: func(_ context.Context, _ *RunContext, out string) (HookDecision, error) {
					beforeStopOutput = out
					return HookDecision{Action: HookContinue}, nil
				},
			}),
		)
		if err != nil {
			t.Fatal(err)
		}

		res, err := a.Run(context.Background(), "s-len", "write greeting")
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if res.Output != "Hello world!" {
			t.Fatalf("Output = %q, want %q", res.Output, "Hello world!")
		}
		if beforeStopOutput != "Hello world!" {
			t.Fatalf("BeforeStop saw %q, want %q", beforeStopOutput, "Hello world!")
		}
		if res.StopReason != StopEnd || res.Turns != 3 {
			t.Fatalf("StopReason=%q Turns=%d, want stop/3", res.StopReason, res.Turns)
		}
	})

	t.Run("respects maxContinuations limit", func(t *testing.T) {
		prov := newStubProvider(
			stubStep{resp: &Response{Message: AssistantText("part1 "), StopReason: StopLength}},
			stubStep{resp: &Response{Message: AssistantText("part2"), StopReason: StopLength}},
		)
		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithAutoContinueOnLength(1),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "", "go")
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if res.Output != "part1 part2" || res.StopReason != StopLength || res.Turns != 2 {
			t.Fatalf("unexpected result: Output=%q StopReason=%q Turns=%d", res.Output, res.StopReason, res.Turns)
		}
	})

	t.Run("truncated tool call arguments hint on StopLength", func(t *testing.T) {
		echo := NewTool("echo", "echo", func(_ context.Context, in struct {
			Text string `json:"text"`
		}) (string, error) {
			return in.Text, nil
		}, ReadOnly())

		var secondReq *Request
		var calls int
		prov := &stubProvider{
			fn: func(_ context.Context, req *Request) (*Response, error) {
				calls++
				if calls == 1 {
					return &Response{
						Message: Message{
							Role:      RoleAssistant,
							ToolCalls: []ToolCall{{ID: "c1", Name: "echo", Arguments: json.RawMessage(`{"text":"unterminated`)}},
						},
						StopReason: StopLength,
					}, nil
				}
				cp := *req
				secondReq = &cp
				return &Response{Message: AssistantText("retried ok"), StopReason: StopEnd}, nil
			},
		}
		a, err := New(WithProvider(prov), WithModel("m"), WithTools(echo))
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "", "run echo")
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if res.Output != "retried ok" || secondReq == nil {
			t.Fatalf("unexpected run outcome: %+v", res)
		}
		toolMsg := secondReq.Messages[len(secondReq.Messages)-1]
		if !toolMsg.IsError || !strings.Contains(toolMsg.Text(), "truncated by max output token limit") {
			t.Fatalf("expected StopLength JSON truncation hint, got %q", toolMsg.Text())
		}
	})
}

func TestLoopDetector(t *testing.T) {
	t.Parallel()

	t.Run("warns on repeated failing calls and allows recovery", func(t *testing.T) {
		failTool := NewTool("run_cmd", "run cmd", func(_ context.Context, in struct {
			Cmd string `json:"cmd"`
		}) (string, error) {
			if in.Cmd == "bad" {
				return "", errors.New("exit status 1")
			}
			return "success", nil
		}, ReadOnly())

		var sawWarning bool
		var calls int
		prov := &stubProvider{
			fn: func(_ context.Context, req *Request) (*Response, error) {
				calls++
				for _, m := range req.Messages {
					if m.Role == RoleUser && strings.Contains(m.Text(), "Loop detected") {
						sawWarning = true
					}
				}
				if calls <= 3 {
					return &Response{
						Message: Message{
							Role:      RoleAssistant,
							ToolCalls: []ToolCall{{ID: fmt.Sprintf("c%d", calls), Name: "run_cmd", Arguments: json.RawMessage(`{"cmd":"bad"}`)}},
						},
						StopReason: StopToolCall,
					}, nil
				}
				if calls == 4 {
					return &Response{
						Message: Message{
							Role:      RoleAssistant,
							ToolCalls: []ToolCall{{ID: "c4", Name: "run_cmd", Arguments: json.RawMessage(`{"cmd":"good"}`)}},
						},
						StopReason: StopToolCall,
					}, nil
				}
				return &Response{Message: AssistantText("fixed it"), StopReason: StopEnd}, nil
			},
		}

		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithTools(failTool),
			WithLoopDetector(DefaultLoopDetectorConfig()),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "s-loop-recover", "do work")
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if !sawWarning || res.Output != "fixed it" {
			t.Fatalf("expected warning then recovery, sawWarning=%v output=%q", sawWarning, res.Output)
		}
	})

	t.Run("stops after ignored warning", func(t *testing.T) {
		failTool := NewTool("run_cmd", "run cmd", func(context.Context, struct{}) (string, error) {
			return "", errors.New("still failing")
		}, ReadOnly())

		var calls int
		prov := &stubProvider{
			fn: func(context.Context, *Request) (*Response, error) {
				calls++
				return &Response{
					Message: Message{
						Role:      RoleAssistant,
						ToolCalls: []ToolCall{{ID: fmt.Sprintf("c%d", calls), Name: "run_cmd", Arguments: json.RawMessage(`{}`)}},
					},
					StopReason: StopToolCall,
				}, nil
			},
		}

		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithTools(failTool),
			WithLoopDetector(LoopDetectorConfig{MaxIdenticalCalls: 3, Action: LoopActionWarn, MaxWarnings: 1}),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "s-loop-stop", "loop forever")
		if !errors.Is(err, ErrLoopDetected) {
			t.Fatalf("expected ErrLoopDetected, got %v", err)
		}
		if res == nil || res.StopReason != StopLoopDetected {
			t.Fatalf("expected StopLoopDetected, got %+v", res)
		}
		// 3 calls trigger warning, 4th identical call halts.
		if calls != 4 {
			t.Fatalf("expected 4 turns (3 -> warn, 4th -> stop), got %d", calls)
		}
	})

	t.Run("LoopActionStop halts immediately on identical succeeding calls", func(t *testing.T) {
		readTool := NewTool("status", "status", func(context.Context, struct{}) (string, error) {
			return "unchanged", nil
		}, ReadOnly())

		var calls int
		prov := &stubProvider{
			fn: func(context.Context, *Request) (*Response, error) {
				calls++
				return &Response{
					Message: Message{
						Role:      RoleAssistant,
						ToolCalls: []ToolCall{{ID: fmt.Sprintf("c%d", calls), Name: "status", Arguments: json.RawMessage(`{}`)}},
					},
					StopReason: StopToolCall,
				}, nil
			},
		}

		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithTools(readTool),
			WithLoopDetector(LoopDetectorConfig{MaxIdenticalCalls: 2, Action: LoopActionStop}),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "", "check")
		if !errors.Is(err, ErrLoopDetected) || res.StopReason != StopLoopDetected || calls != 2 {
			t.Fatalf("expected stop after 2 identical calls, err=%v res=%+v calls=%d", err, res, calls)
		}
	})

	t.Run("detects alternating A-B oscillation cycle", func(t *testing.T) {
		toolA := NewTool("tool_a", "a", func(context.Context, struct{}) (string, error) { return "res_a", nil }, ReadOnly())
		toolB := NewTool("tool_b", "b", func(context.Context, struct{}) (string, error) { return "res_b", nil }, ReadOnly())

		var calls int
		prov := &stubProvider{
			fn: func(context.Context, *Request) (*Response, error) {
				calls++
				name := "tool_a"
				if calls%2 == 0 {
					name = "tool_b"
				}
				return &Response{
					Message: Message{
						Role:      RoleAssistant,
						ToolCalls: []ToolCall{{ID: fmt.Sprintf("c%d", calls), Name: name, Arguments: json.RawMessage(`{}`)}},
					},
					StopReason: StopToolCall,
				}, nil
			},
		}

		a, err := New(
			WithProvider(prov),
			WithModel("m"),
			WithTools(toolA, toolB),
			WithLoopDetector(LoopDetectorConfig{MaxIdenticalCalls: 5, MaxCycleRepeats: 2, Action: LoopActionStop}),
		)
		if err != nil {
			t.Fatal(err)
		}
		res, err := a.Run(context.Background(), "", "oscillate")
		if !errors.Is(err, ErrLoopDetected) || res.StopReason != StopLoopDetected {
			t.Fatalf("expected ErrLoopDetected on oscillation, got err=%v res=%+v", err, res)
		}
		if calls != 4 {
			t.Fatalf("expected stop after 2 cycles (4 calls), got %d", calls)
		}
	})
}

func TestResilienceConfigValidation(t *testing.T) {
	t.Parallel()

	p := newStubProvider()
	badOpts := []struct {
		name string
		opt  Option
	}{
		{"negative length continuations", WithAutoContinueOnLength(-1)},
		{"negative overflow max retries", WithOverflowRecovery(OverflowRecoveryConfig{MaxRetries: -1})},
		{"overflow shrink >= 1", WithOverflowRecovery(OverflowRecoveryConfig{ShrinkFactor: 1.0})},
		{"overflow shrink NaN", WithOverflowRecovery(OverflowRecoveryConfig{ShrinkFactor: math.NaN()})},
		{"overflow nil summarizer provider", WithOverflowRecovery(OverflowRecoveryConfig{Compactor: &ContextSummarizer{}})},
		{"negative loop max identical", WithLoopDetector(LoopDetectorConfig{MaxIdenticalCalls: -1})},
		{"negative loop max cycles", WithLoopDetector(LoopDetectorConfig{MaxCycleRepeats: -1})},
		{"invalid loop action", WithLoopDetector(LoopDetectorConfig{Action: LoopAction(99)})},
	}

	for _, tc := range badOpts {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := New(WithProvider(p), tc.opt); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}
}
