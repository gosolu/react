package react

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"
)

func long(s string) string { return strings.Repeat(s, 400) } // ~100 tokens

func history() []Message {
	return []Message{
		UserText(long("a")),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "1", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("1", "t", []Part{TextPart(long("r"))}, false),
		AssistantText(long("b")),
		UserText(long("c")),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "2", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("2", "t", []Part{TextPart(long("r"))}, false),
		AssistantText(long("d")),
		UserText(long("e")),
	}
}

func validate(t *testing.T, out []Message) {
	t.Helper()
	if len(out) == 0 || out[0].Role != RoleUser {
		t.Fatalf("history must start with user: %+v", out)
	}
	for i, m := range out {
		if m.Role == RoleTool {
			prev := out[i-1]
			if prev.Role != RoleTool && len(prev.ToolCalls) == 0 {
				t.Fatalf("orphan tool result at %d", i)
			}
		}
	}
	if out[len(out)-1].Text() != long("e") {
		t.Fatal("latest user message dropped")
	}
}

func TestWindow(t *testing.T) {
	msgs := history()
	all, _ := ContextWindow{}.Fit(context.Background(), "", msgs, 100000)
	if len(all) != len(msgs) {
		t.Fatal("dropped messages despite budget")
	}
	for _, budget := range []int{50, 250, 450, 600} {
		out, _ := ContextWindow{}.Fit(context.Background(), "", msgs, budget)
		validate(t, out)
	}
	out, _ := ContextWindow{}.Fit(context.Background(), "", msgs, 450)
	if len(out) != 5 {
		t.Fatalf("expected trim to second turn, got %d msgs", len(out))
	}
}

type testSummarizeProvider struct {
	calls int
	text  string
}

func (p *testSummarizeProvider) Name() string { return "test-summarize" }
func (p *testSummarizeProvider) Generate(ctx context.Context, req *Request) (*Response, error) {
	p.calls++
	if p.calls > 1 {
		return nil, errors.New("exhausted")
	}
	return &Response{Message: AssistantText(p.text)}, nil
}
func (p *testSummarizeProvider) Stream(ctx context.Context, req *Request) iter.Seq2[StreamEvent, error] {
	return StreamResponse(&Response{Message: AssistantText(p.text)}, 0)
}

func TestSummarize(t *testing.T) {
	p := &testSummarizeProvider{text: "SUMMARY"}
	s := &ContextSummarizer{Provider: p, Model: "m"}
	out, err := s.Fit(context.Background(), "", history(), 500)
	if err != nil {
		t.Fatal(err)
	}
	validate(t, out)
	if !strings.Contains(out[0].Text(), "SUMMARY") {
		t.Fatalf("no summary: %q", out[0].Text())
	}
	// Second call hits the cache (the provider would return exhausted otherwise).
	if _, err := s.Fit(context.Background(), "", history(), 500); err != nil {
		t.Fatal(err)
	}
	if p.calls != 1 {
		t.Fatalf("summarizer called %d times", p.calls)
	}
}

func TestContextSummarizerNilProviderAndZeroAvail(t *testing.T) {
	// Nil provider returns error instead of panicking
	nilSum := &ContextSummarizer{}
	if _, err := nilSum.Fit(context.Background(), "", history(), 200); err == nil {
		t.Fatal("expected error when ContextSummarizer.Provider is nil")
	}

	// System prompt larger than budget (avail <= 0) must not waste an LLM call
	p := &testSummarizeProvider{text: "SHOULD NOT BE CALLED"}
	s := &ContextSummarizer{Provider: p, Model: "m"}
	out, err := s.Fit(context.Background(), strings.Repeat("x", 4000), history(), 100)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p.calls != 0 {
		t.Fatalf("expected 0 provider calls when avail <= 0, got %d", p.calls)
	}
	validate(t, out)
}

func TestContextWindowAndSummarizerEdgeCases(t *testing.T) {
	// EstimateTokens with image & reasoning
	imgMsg := Message{
		Role:      RoleUser,
		Content:   []Part{TextPart("abcd"), ImageURLPart("https://example.com/a.png")},
		Reasoning: "12345678",
	}
	if tok := EstimateTokens(imgMsg); tok < 1000 {
		t.Fatalf("expected image token estimate >= 1000, got %d", tok)
	}

	// Custom Estimator and lastUserUnit when no user message exists
	customCW := ContextWindow{Estimator: func(Message) int { return 10 }}
	onlyAssistant := []Message{AssistantText("a"), AssistantText("b")}
	out, err := customCW.Fit(context.Background(), "", onlyAssistant, 15)
	if err != nil || len(out) != 1 {
		t.Fatalf("expected custom window fallback to last msg, got len=%d err=%v", len(out), err)
	}

	// ContextSummarizer: budget <= 0, fits within budget, cutMsg == 0, RecentRatio keeping earlier user unit
	p := &stubProvider{
		fn: func(_ context.Context, req *Request) (*Response, error) {
			return &Response{
				Message: AssistantText("sum:" + req.Messages[0].Text()[:min(8, len(req.Messages[0].Text()))]),
				Usage:   Usage{InputTokens: 5, OutputTokens: 5},
			}, nil
		},
	}
	s := &ContextSummarizer{Provider: p, RecentRatio: 0.7}
	msgs := history()
	if got, err := s.Fit(context.Background(), "", msgs, 0); err != nil || len(got) != len(msgs) {
		t.Fatalf("budget=0: got len=%d err=%v", len(got), err)
	}
	if got, err := s.Fit(context.Background(), "", msgs, 100000); err != nil || len(got) != len(msgs) {
		t.Fatalf("fits budget: got len=%d err=%v", len(got), err)
	}
	// Single user message exceeding budget => cutMsg == 0 fallback to window
	single := []Message{UserText(long("z"))}
	if got, err := s.Fit(context.Background(), "", single, 20); err != nil || len(got) != 1 {
		t.Fatalf("cutMsg==0: got len=%d err=%v", len(got), err)
	}
	// RecentRatio keeps earlier user unit when suffix fits within ratio*avail
	if got, err := s.Fit(context.Background(), "", msgs, 650); err != nil || len(got) == 0 {
		t.Fatalf("RecentRatio fit failed: len=%d err=%v", len(got), err)
	}

	// Budget checks inside summarize: MaxRequestTokens, MaxModelCalls, MaxTotalTokens
	_, rbReq, _ := newRunBudget(context.Background(), BudgetLimits{MaxRequestTokens: 1}, time.Now())
	if _, err := s.summarize(withRunBudget(context.Background(), rbReq), msgs[:2]); !errors.Is(err, ErrBudgetExceeded) {
		t.Fatalf("expected MaxRequestTokens budget error, got %v", err)
	}
	_, rbCalls, _ := newRunBudget(context.Background(), BudgetLimits{MaxModelCalls: 1}, time.Now())
	_, _ = rbCalls.reserveModelCall(0)
	if _, err := s.summarize(withRunBudget(context.Background(), rbCalls), msgs[:2]); !errors.Is(err, ErrBudgetExceeded) {
		t.Fatalf("expected MaxModelCalls budget error, got %v", err)
	}
	_, rbTok, _ := newRunBudget(context.Background(), BudgetLimits{MaxTotalTokens: 1}, time.Now())
	if _, err := s.summarize(withRunBudget(context.Background(), rbTok), msgs[:2]); !errors.Is(err, ErrBudgetExceeded) {
		t.Fatalf("expected MaxTotalTokens budget error, got %v", err)
	}

	// Provider error inside summarize
	errSum := &ContextSummarizer{Provider: newStubProvider(stubStep{err: errors.New("llm down")})}
	if _, err := errSum.Fit(context.Background(), "", msgs, 500); err == nil || !strings.Contains(err.Error(), "llm down") {
		t.Fatalf("expected provider error, got %v", err)
	}

	// Cache eviction past 64 distinct keys
	cacheSum := &ContextSummarizer{Provider: p}
	for i := range 66 {
		if _, err := cacheSum.summarize(context.Background(), []Message{UserText(fmt.Sprintf("unique-%d", i))}); err != nil {
			t.Fatalf("summarize %d failed: %v", i, err)
		}
	}
	if len(cacheSum.cache) != 64 {
		t.Fatalf("expected cache capped at 64, got %d", len(cacheSum.cache))
	}

	// Render with error tool result and truncation
	rendered := Render([]Message{
		ToolResultMessage("1", "bash", []Part{TextPart("1234567890")}, true),
	}, 5)
	if !strings.Contains(rendered, "[tool bash error]") || !strings.Contains(rendered, "...[truncated]") {
		t.Fatalf("unexpected Render output: %q", rendered)
	}
}

func TestSinglePromptMultiTurnToolLoopCompaction(t *testing.T) {
	// 1 user message followed by 4 tool-call + tool-result turns (~400+ tokens total).
	msgs := []Message{
		UserText("initial goal"),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "1", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("1", "t", []Part{TextPart(long("a"))}, false),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "2", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("2", "t", []Part{TextPart(long("b"))}, false),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "3", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("3", "t", []Part{TextPart(long("c"))}, false),
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "4", Name: "t", Arguments: []byte(`{}`)}}},
		ToolResultMessage("4", "t", []Part{TextPart(long("d"))}, false),
	}

	// ContextWindow must trim intermediate tool units while preserving the initial user prompt and newest unit.
	out, err := ContextWindow{}.Fit(context.Background(), "", msgs, 230)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) >= len(msgs) {
		t.Fatalf("expected ContextWindow to trim single-prompt tool loop, got len=%d (orig %d)", len(out), len(msgs))
	}
	if out[0].Role != RoleUser || out[0].Text() != "initial goal" {
		t.Fatalf("expected initial user prompt preserved, got %+v", out[0])
	}
	if out[len(out)-1].ToolCallID != "4" {
		t.Fatalf("expected latest tool result preserved, got %+v", out[len(out)-1])
	}
	for i, m := range out {
		if m.Role == RoleTool && (i == 0 || (out[i-1].Role != RoleTool && len(out[i-1].ToolCalls) == 0)) {
			t.Fatalf("orphan tool result at index %d", i)
		}
	}

	// ContextSummarizer must summarize intermediate tool units instead of falling back to no-op.
	p := &testSummarizeProvider{text: "STEP_SUMMARY"}
	s := &ContextSummarizer{Provider: p, Model: "m"}
	sumOut, err := s.Fit(context.Background(), "", msgs, 230)
	if err != nil {
		t.Fatal(err)
	}
	if p.calls != 1 {
		t.Fatalf("expected summarizer to run once, got %d calls", p.calls)
	}
	if sumOut[0].Role != RoleUser || sumOut[0].Text() != "initial goal" {
		t.Fatalf("expected initial user prompt at index 0, got %+v", sumOut[0])
	}
	if !strings.Contains(sumOut[1].Text(), "STEP_SUMMARY") {
		t.Fatalf("expected summary message at index 1, got %+v", sumOut[1])
	}
	if sumOut[len(sumOut)-1].ToolCallID != "4" {
		t.Fatalf("expected latest tool unit preserved, got %+v", sumOut[len(sumOut)-1])
	}
}

func TestContextSummarizerDoesNotDiscardFreshSummary(t *testing.T) {
	// Even when the summary + recent suffix slightly exceeds budget, the freshly
	// generated summary must be preserved instead of immediately dropped by window().
	p := &testSummarizeProvider{text: strings.Repeat("S", 600)} // ~150 tokens
	s := &ContextSummarizer{Provider: p, Model: "m", RecentRatio: 0.7}
	out, err := s.Fit(context.Background(), "", history(), 300)
	if err != nil {
		t.Fatal(err)
	}
	validate(t, out)
	if !strings.Contains(out[0].Text(), "SSSSSS") {
		t.Fatalf("freshly generated summary was discarded: out[0]=%q", out[0].Text())
	}
}
