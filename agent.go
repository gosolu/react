// Package react implements a modular, minimal-dependency AI agent core in Go:
// a unified ReAct (Reasoning + Acting) loop with support for streaming and
// non-streaming modes, typed tools with JSON Schema generation, progressive
// disclosure skills, in-process plugins, lifecycle hooks, session memory,
// permission policies, and sub-agents.
package react

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Errors returned by the agent.
var (
	ErrMaxTurns    = errors.New("agent: max turns exceeded")
	ErrMaxDepth    = errors.New("agent: max sub-agent depth exceeded")
	ErrNoProvider  = errors.New("agent: provider is required")
	ErrAgentClosed = errors.New("agent: closed")
)

// Agent is an immutable, concurrency-safe agent. Create with New.
type Agent struct {
	cfg              config
	registry         *ToolRegistry
	skills           *SkillRegistry
	system           string
	baseSections     map[string]promptSectionSnapshot
	contextSources   []ContextSource
	orderedBaseSpecs []ToolSpec
	middleware       []ToolMiddleware
	hooks            HookChain
	plugins          []Plugin

	promptStates promptStateStore
	sessionMu    sync.Mutex
	sessionGates map[string]*sessionGate
	closeOnce    sync.Once
	closeErr     error
	closed       atomic.Bool
}

type sessionGate struct {
	ch       chan struct{}
	refCount int
}

// New builds an agent, initialising plugins and loading skills.
func New(opts ...Option) (*Agent, error) {
	cfg := config{
		name:          "agent",
		maxTurns:      20,
		maxParallel:   4,
		toolTimeout:   2 * time.Minute,
		modelTimeout:  2 * time.Minute,
		maxDepth:      3,
		maxToolOutput: 64 * 1024,
	}
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	if cfg.provider == nil {
		return nil, ErrNoProvider
	}
	if cfg.store == nil {
		cfg.store = NewInMemory()
	}
	if cfg.ctxManager == nil {
		cfg.ctxManager = ContextWindow{}
	}
	if cfg.policy == nil {
		cfg.policy = DefaultPermissionPolicy()
	}

	a := &Agent{
		cfg:        cfg,
		registry:   NewToolRegistry(),
		skills:     NewSkillRegistry(),
		middleware: append([]ToolMiddleware(nil), cfg.middleware...),
		hooks:      append(HookChain(nil), cfg.hooks...),
	}
	for _, t := range cfg.tools {
		if err := a.registry.Register(t); err != nil {
			return nil, err
		}
	}

	reg := &registrar{
		a:                  a,
		skillSources:       append([]SkillSource(nil), cfg.skillSources...),
		pluginPromptCounts: map[string]int{},
	}
	for _, p := range cfg.plugins {
		if p == nil {
			_ = a.Close()
			return nil, errors.New("agent: nil plugin")
		}
		reg.current = p.Name()
		if err := p.Init(context.Background(), reg); err != nil {
			_ = a.Close()
			return nil, fmt.Errorf("agent: plugin %q: %w", p.Name(), err)
		}
		a.plugins = append(a.plugins, p)
	}

	if err := a.skills.Load(reg.skillSources...); err != nil && cfg.strictSkills {
		_ = a.Close()
		return nil, fmt.Errorf("agent: load skills: %w", err)
	}
	if !cfg.strictSkills {
		a.skills.pruneInvalid()
	}
	if a.skills.Len() > 0 {
		for _, t := range a.skills.Tools() {
			if err := a.registry.Register(t); err != nil {
				_ = a.Close()
				return nil, err
			}
		}
	}

	sections := make([]PromptSection, 0, 2+len(cfg.promptSections)+len(reg.sections))
	if s := strings.TrimSpace(cfg.system); s != "" {
		sections = append(sections, PromptSection{
			Name:    "base",
			Order:   PromptOrderBase,
			Content: s,
		})
	}
	sections = append(sections, cfg.promptSections...)
	sections = append(sections, reg.sections...)

	allSources := make([]ContextSource, 0, len(cfg.contextSources)+len(reg.contextSources)+1)
	allSources = append(allSources, cfg.contextSources...)
	allSources = append(allSources, reg.contextSources...)

	if cat := a.skills.Catalog(); cat != "" {
		if cfg.dynamicSkillCatalog {
			allSources = append(allSources, skillCatalogContextSource(a.skills))
		} else {
			sections = append(sections, PromptSection{
				Name:    "skills:catalog",
				Order:   PromptOrderSkills,
				Content: cat,
			})
		}
	}

	a.system, a.baseSections = assemblePromptSections(sections)
	a.contextSources = sortContextSources(allSources)
	a.orderedBaseSpecs = orderToolSpecs(a.registry.Specs(), cfg.toolOrder)

	if err := a.Validate(); err != nil {
		_ = a.Close()
		return nil, err
	}
	return a, nil
}

// Name returns the agent's name.
func (a *Agent) Name() string { return a.cfg.name }

// SystemPrompt returns the fully assembled system prompt.
func (a *Agent) SystemPrompt() string { return a.system }

// Tools returns the deterministically ordered specs of all registered base tools.
func (a *Agent) Tools() []ToolSpec { return cloneToolSpecs(a.orderedBaseSpecs) }

// Skills returns all loaded skills.
func (a *Agent) Skills() []*Skill { return a.skills.List() }

// Memory returns the session store.
func (a *Agent) Memory() Store { return a.cfg.store }

// Store returns the session store (alias for Memory).
func (a *Agent) Store() Store { return a.cfg.store }

// lockSession acquires an exclusive gate for sessionID that respects context cancellation.
func (a *Agent) lockSession(ctx context.Context, id string) (func(), error) {
	if id == "" {
		return func() {}, nil
	}
	a.sessionMu.Lock()
	if a.sessionGates == nil {
		a.sessionGates = make(map[string]*sessionGate)
	}
	gate, ok := a.sessionGates[id]
	if !ok {
		gate = &sessionGate{ch: make(chan struct{}, 1)}
		a.sessionGates[id] = gate
	}
	gate.refCount++
	a.sessionMu.Unlock()

	cleanup := func() {
		a.sessionMu.Lock()
		gate.refCount--
		if gate.refCount == 0 {
			delete(a.sessionGates, id)
		}
		a.sessionMu.Unlock()
	}

	select {
	case gate.ch <- struct{}{}:
		return func() {
			<-gate.ch
			cleanup()
		}, nil
	case <-ctx.Done():
		cleanup()
		return nil, ctx.Err()
	}
}

// Close releases plugin resources (in reverse order). It is idempotent.
func (a *Agent) Close() error {
	a.closeOnce.Do(func() {
		a.closed.Store(true)
		var errs []error
		for _, v := range slices.Backward(a.plugins) {
			if c, ok := v.(Closer); ok {
				if err := c.Close(); err != nil {
					errs = append(errs, fmt.Errorf("plugin %q: %w", v.Name(), err))
				}
			}
		}
		a.closeErr = errors.Join(errs...)
	})
	return a.closeErr
}

// registrar implements Registrar and PromptSectionRegistrar during New.
type registrar struct {
	a                  *Agent
	current            string
	pluginPromptCounts map[string]int
	sections           []PromptSection
	contextSources     []ContextSource
	skillSources       []SkillSource
}

var _ PromptSectionRegistrar = (*registrar)(nil)

func (r *registrar) AddTool(t Tool) error {
	if err := r.a.registry.Register(t); err != nil {
		return fmt.Errorf("plugin %q: %w", r.current, err)
	}
	return nil
}

func (r *registrar) AddToolMiddleware(m ToolMiddleware) { r.a.middleware = append(r.a.middleware, m) }

func (r *registrar) AddSkillSource(src SkillSource) { r.skillSources = append(r.skillSources, src) }
func (r *registrar) AddHooks(h Hooks)               { r.a.hooks = append(r.a.hooks, h) }
func (r *registrar) AddSystemPrompt(s string) {
	if s = strings.TrimSpace(s); s != "" {
		idx := r.pluginPromptCounts[r.current]
		r.pluginPromptCounts[r.current] = idx + 1
		r.sections = append(r.sections, PromptSection{
			Name:    fmt.Sprintf("plugin:%s:%04d", r.current, idx),
			Order:   PromptOrderPlugins,
			Content: s,
		})
	}
}

func (r *registrar) AddPromptSection(section PromptSection) {
	r.sections = append(r.sections, section)
}

func (r *registrar) AddContextSource(src ContextSource) {
	if src != nil {
		r.contextSources = append(r.contextSources, src)
	}
}

func (r *registrar) Config(key string) (any, bool) {
	v, ok := r.a.cfg.pluginConfig[key]
	return v, ok
}
