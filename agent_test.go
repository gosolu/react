package react

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

type stubStep struct {
	resp *Response
	err  error
}

type stubProvider struct {
	mu       sync.Mutex
	steps    []stubStep
	next     int
	fn       func(ctx context.Context, req *Request) (*Response, error)
	streamFn func(ctx context.Context, req *Request) iter.Seq2[StreamEvent, error]
	requests []Request
}

func newStubProvider(steps ...stubStep) *stubProvider {
	return &stubProvider{steps: steps}
}

func stubText(s string) stubStep {
	return stubStep{resp: &Response{
		Message:    AssistantText(s),
		StopReason: StopEnd,
		Usage:      Usage{InputTokens: 10, OutputTokens: 5},
	}}
}

func stubTools(calls ...ToolCall) stubStep {
	return stubStep{resp: &Response{
		Message:    Message{Role: RoleAssistant, ToolCalls: calls},
		StopReason: StopToolCall,
		Usage:      Usage{InputTokens: 10, OutputTokens: 5},
	}}
}

func (p *stubProvider) Name() string { return "stub" }

func (p *stubProvider) Requests() []Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]Request(nil), p.requests...)
}

func (p *stubProvider) Generate(ctx context.Context, req *Request) (*Response, error) {
	cp := *req
	cp.Messages = CloneMessages(req.Messages)
	cp.Tools = append([]ToolSpec(nil), req.Tools...)

	p.mu.Lock()
	p.requests = append(p.requests, cp)
	fn := p.fn
	var st stubStep
	var exhausted bool
	if fn == nil {
		if p.next >= len(p.steps) {
			exhausted = true
		} else {
			st = p.steps[p.next]
			p.next++
		}
	}
	p.mu.Unlock()

	if fn != nil {
		return fn(ctx, &cp)
	}
	if exhausted {
		return nil, errors.New("stub: exhausted")
	}
	if st.err != nil {
		return nil, st.err
	}
	r := *st.resp
	r.Message = r.Message.Clone()
	return &r, nil
}

func (p *stubProvider) Stream(ctx context.Context, req *Request) iter.Seq2[StreamEvent, error] {
	if p.streamFn != nil {
		return p.streamFn(ctx, req)
	}
	return func(yield func(StreamEvent, error) bool) {
		resp, err := p.Generate(ctx, req)
		if err != nil {
			yield(StreamEvent{}, err)
			return
		}
		for ev, serr := range StreamResponse(resp, 4) {
			if !yield(ev, serr) {
				return
			}
		}
	}
}

type closerPlugin struct {
	name     string
	initFn   func(ctx context.Context, r Registrar) error
	closeFn  func() error
	closeLog *[]string
}

func (p *closerPlugin) Name() string { return p.name }

func (p *closerPlugin) Init(ctx context.Context, r Registrar) error {
	if p.initFn != nil {
		return p.initFn(ctx, r)
	}
	return nil
}

func (p *closerPlugin) Close() error {
	if p.closeLog != nil {
		*p.closeLog = append(*p.closeLog, p.name)
	}
	if p.closeFn != nil {
		return p.closeFn()
	}
	return nil
}

func TestAgentNewErrorsAndAccessors(t *testing.T) {
	if _, err := New(); !errors.Is(err, ErrNoProvider) {
		t.Fatalf("expected ErrNoProvider, got %v", err)
	}

	dupTool := NewTool("dup", "d", func(context.Context, struct{}) (string, error) { return "ok", nil })
	if _, err := New(WithProvider(newStubProvider()), WithTools(dupTool, dupTool)); err == nil {
		t.Fatal("expected duplicate tool error")
	}

	// StrictSkills fails when skill fails to load
	badSrc := SkillSourceFunc(func() ([]*Skill, error) {
		return nil, errors.New("boom")
	})
	if _, err := New(WithProvider(newStubProvider()), WithSkillSources(badSrc), WithStrictSkills()); err == nil {
		t.Fatal("expected strict skills load error")
	}

	// Skill tool conflict (activate_skill already registered)
	conflictTool := NewTool(ActivateToolName, "conflict", func(context.Context, struct{}) (string, error) { return "", nil })
	goodSkillDir := t.TempDir()
	skillSub := filepath.Join(goodSkillDir, "demo")
	if err := os.MkdirAll(skillSub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillSub, FileName), []byte("---\nname: demo\ndescription: demo skill\n---\nbody"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := New(WithProvider(newStubProvider()), WithTools(conflictTool), WithSkillDirs(goodSkillDir)); err == nil {
		t.Fatal("expected skill tool name conflict error")
	}

	mem := NewInMemory()
	a, err := New(
		nil,
		WithName("custom-agent"),
		WithProvider(newStubProvider()),
		WithModel("test-model"),
		WithSystemPrompt("  Base system prompt  "),
		WithMemory(mem),
		WithSkillDirs(goodSkillDir),
		WithStrictPermissions(),
		WithApprover(AlwaysApprove()),
		WithMaxTokens(256),
		WithTemperature(0.25),
		WithPersistCompaction(),
		WithExtra(nil),
		WithExtra(map[string]any{"k": "v"}),
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if a.Name() != "custom-agent" {
		t.Fatalf("Name() = %q", a.Name())
	}
	if !strings.Contains(a.SystemPrompt(), "Base system prompt") || !strings.Contains(a.SystemPrompt(), "demo: demo skill") {
		t.Fatalf("SystemPrompt() = %q", a.SystemPrompt())
	}
	if a.Memory() != mem || a.Store() != mem {
		t.Fatal("Memory()/Store() mismatch")
	}
	if len(a.Skills()) != 1 || a.Skills()[0].Name != "demo" {
		t.Fatalf("Skills() = %+v", a.Skills())
	}
	if len(a.Tools()) != 2 {
		t.Fatalf("expected 2 skill tools, got %d", len(a.Tools()))
	}
}

func TestPluginLifecycleAndRegistrar(t *testing.T) {
	skillDir := t.TempDir()
	sub := filepath.Join(skillDir, "math-helper")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, FileName), []byte("---\nname: math-helper\ndescription: helps with math\n---\nAdd numbers."), 0o644); err != nil {
		t.Fatal(err)
	}

	var mwCalled, hookCalled bool
	var closeOrder []string
	var gotCfg any
	var gotCfgOK, missingCfgOK bool

	p1 := &closerPlugin{
		name:     "p1",
		closeLog: &closeOrder,
		initFn: func(_ context.Context, r Registrar) error {
			gotCfg, gotCfgOK = r.Config("token")
			_, missingCfgOK = r.Config("missing")

			tool := NewTool("ping", "ping tool", func(context.Context, struct{}) (string, error) {
				return "pong", nil
			}, ReadOnly())
			if err := r.AddTool(tool); err != nil {
				return err
			}
			// Duplicate registration through registrar returns wrapped error
			if err := r.AddTool(tool); err == nil || !strings.Contains(err.Error(), `plugin "p1"`) {
				t.Errorf("expected plugin-wrapped duplicate error, got %v", err)
			}
			r.AddToolMiddleware(func(next ToolHandler) ToolHandler {
				return func(ctx context.Context, call ToolCall) (ToolResult, error) {
					mwCalled = true
					return next(ctx, call)
				}
			})
			r.AddSkillSource(SkillDir(skillDir))
			r.AddHooks(Hooks{
				OnRunStart: func(context.Context, *RunContext) error {
					hookCalled = true
					return nil
				},
			})
			r.AddSystemPrompt("Plugin prompt section.")
			r.AddSystemPrompt("   ") // ignored
			return nil
		},
	}

	p2 := Func("p2-func", func(_ context.Context, r Registrar) error {
		r.AddSystemPrompt("Second plugin prompt.")
		return nil
	})
	if p2.Name() != "p2-func" {
		t.Fatalf("Func plugin Name() = %q", p2.Name())
	}

	p3 := &closerPlugin{
		name:     "p3",
		closeLog: &closeOrder,
		closeFn:  func() error { return errors.New("p3 close fail") },
	}

	prov := newStubProvider(
		stubTools(ToolCall{ID: "c1", Name: "ping", Arguments: json.RawMessage(`{}`)}),
		stubText("done"),
	)

	a, err := New(
		WithProvider(prov),
		WithPluginConfig("token", "abc123"),
		WithPlugins(p1, p2, p3),
	)
	if err != nil {
		t.Fatalf("New with plugins failed: %v", err)
	}
	if !gotCfgOK || gotCfg != "abc123" || missingCfgOK {
		t.Fatalf("Config lookup unexpected: got=(%v,%v) missing=%v", gotCfg, gotCfgOK, missingCfgOK)
	}
	if !strings.Contains(a.SystemPrompt(), "Plugin prompt section.") || !strings.Contains(a.SystemPrompt(), "Second plugin prompt.") {
		t.Fatalf("plugin prompts missing: %q", a.SystemPrompt())
	}

	res, err := a.Run(context.Background(), "", "run ping")
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if res.Output != "done" || !mwCalled || !hookCalled {
		t.Fatalf("expected plugin mw/hook to run: out=%q mw=%v hook=%v", res.Output, mwCalled, hookCalled)
	}

	// Close runs closers in reverse order and is idempotent
	err1 := a.Close()
	if err1 == nil || !strings.Contains(err1.Error(), "p3 close fail") {
		t.Fatalf("expected p3 close error, got %v", err1)
	}
	err2 := a.Close()
	if err2 != err1 {
		t.Fatalf("Close not idempotent: %v != %v", err2, err1)
	}
	if !slices.Equal(closeOrder, []string{"p3", "p1"}) {
		t.Fatalf("expected reverse close order [p3 p1], got %v", closeOrder)
	}

	// Running after Close fails with ErrAgentClosed
	if _, err := a.Run(context.Background(), "", "after close"); !errors.Is(err, ErrAgentClosed) {
		t.Fatalf("expected ErrAgentClosed, got %v", err)
	}
}

func TestPluginInitFailureAndNilPluginRollback(t *testing.T) {
	var closed []string
	okPlugin := &closerPlugin{name: "ok", closeLog: &closed}

	// Nil plugin triggers rollback of previously initialized plugins
	if _, err := New(WithProvider(newStubProvider()), WithPlugins(okPlugin, nil)); err == nil {
		t.Fatal("expected nil plugin error")
	}
	if !slices.Equal(closed, []string{"ok"}) {
		t.Fatalf("expected rollback close of ok plugin, got %v", closed)
	}

	// Plugin Init error triggers rollback
	closed = nil
	failPlugin := &closerPlugin{
		name:   "fail",
		initFn: func(context.Context, Registrar) error { return errors.New("init boom") },
	}
	if _, err := New(WithProvider(newStubProvider()), WithPlugins(okPlugin, failPlugin)); err == nil || !strings.Contains(err.Error(), "init boom") {
		t.Fatalf("expected init boom error, got %v", err)
	}
	if !slices.Equal(closed, []string{"ok"}) {
		t.Fatalf("expected rollback close of ok plugin, got %v", closed)
	}
}

func TestRunOptionsAndSchemaHelpers(t *testing.T) {
	type NamedOut struct {
		Answer string `json:"answer"`
	}

	var seenMW bool
	prov := newStubProvider(stubText(`{"answer":"ok"}`))
	a, err := New(
		WithProvider(prov),
		WithModel("base-model"),
		WithToolMiddleware(func(next ToolHandler) ToolHandler {
			return func(ctx context.Context, call ToolCall) (ToolResult, error) {
				seenMW = true
				return next(ctx, call)
			}
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	_ = seenMW

	res, err := a.Run(context.Background(), "", "",
		nil,
		WithInputParts(TextPart("hello"), ImageURLPart("https://example.com/a.png")),
		WithRunModel("override-model"),
		WithToolChoice(ToolChoiceAuto),
		WithRunResponseSchema[*NamedOut]("", "desc"),
		WithRunExtra(nil),
		WithRunExtra(map[string]any{"x": 1}),
	)
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if res.Output != `{"answer":"ok"}` {
		t.Fatalf("unexpected output: %q", res.Output)
	}
	reqs := prov.Requests()
	if len(reqs) != 1 {
		t.Fatalf("expected 1 request, got %d", len(reqs))
	}
	if reqs[0].Model != "override-model" {
		t.Fatalf("Model = %q", reqs[0].Model)
	}
	if reqs[0].ResponseFormat == nil || reqs[0].ResponseFormat.Name != "NamedOut" {
		t.Fatalf("unexpected ResponseFormat: %+v", reqs[0].ResponseFormat)
	}

	// Anonymous struct defaults schema name to "response"
	anonRF := schemaResponseFormat[struct{ X int }]("", "")
	if anonRF.Name != "response" {
		t.Fatalf("expected anonymous schema name 'response', got %q", anonRF.Name)
	}
}

func TestMessageSystemTextAndClone(t *testing.T) {
	sys := SystemText("sys prompt")
	if sys.Role != RoleSystem || sys.Text() != "sys prompt" {
		t.Fatalf("unexpected SystemText: %+v", sys)
	}

	orig := Message{
		Role:             RoleAssistant,
		Content:          []Part{ImageDataPart("image/png", []byte{1, 2, 3})},
		ToolCalls:        []ToolCall{{ID: "1", Name: "t", Arguments: json.RawMessage(`{"a":1}`)}},
		RedactedThinking: []string{"enc1"},
		ReasoningDetails: []json.RawMessage{json.RawMessage(`{"type":"reasoning"}`)},
	}
	cp := orig.Clone()
	cp.Content[0].Data[0] = 9
	cp.ToolCalls[0].Arguments[0] = 'x'
	cp.RedactedThinking[0] = "changed"
	cp.ReasoningDetails[0][0] = 'y'

	if orig.Content[0].Data[0] != 1 {
		t.Fatal("Clone did not deep-copy Part.Data")
	}
	if orig.ToolCalls[0].Arguments[0] != '{' {
		t.Fatal("Clone did not deep-copy ToolCalls.Arguments")
	}
	if orig.RedactedThinking[0] != "enc1" {
		t.Fatal("Clone did not deep-copy RedactedThinking")
	}
	if orig.ReasoningDetails[0][0] != '{' {
		t.Fatal("Clone did not deep-copy ReasoningDetails")
	}
}

func TestLockSessionContextCanceled(t *testing.T) {
	a, err := New(WithProvider(newStubProvider()))
	if err != nil {
		t.Fatal(err)
	}

	// Empty session ID returns no-op unlock
	noop, err := a.lockSession(context.Background(), "")
	if err != nil {
		t.Fatal(err)
	}
	noop()

	unlock, err := a.lockSession(context.Background(), "s1")
	if err != nil {
		t.Fatal(err)
	}

	cctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := a.lockSession(cctx, "s1"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded waiting for session lock, got %v", err)
	}

	unlock()

	a.sessionMu.Lock()
	remaining := len(a.sessionGates)
	a.sessionMu.Unlock()
	if remaining != 0 {
		t.Fatalf("expected sessionGates to be cleaned up, got %d", remaining)
	}
}
