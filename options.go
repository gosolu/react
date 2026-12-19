package react

import (
	"encoding/json"
	"maps"
	"reflect"
	"time"
)

// Option configures an Agent.
type Option func(*config)

type config struct {
	name                   string
	provider               Provider
	model                  string
	system                 string
	promptSections         []PromptSection
	contextSources         []ContextSource
	dynamicSkillCatalog    bool
	toolOrder              []string
	prefixStabilityCB      PrefixStabilityCallback
	tools                  []Tool
	middleware             []ToolMiddleware
	skillSources           []SkillSource
	plugins                []Plugin
	pluginConfig           map[string]any
	hooks                  HookChain
	store                  Store
	ctxManager             ContextManager
	contextBudget          int
	policy                 PermissionPolicy
	approver               PermissionApprover
	maxTurns               int
	maxParallel            int
	toolTimeout            time.Duration
	modelTimeout           time.Duration
	budget                 BudgetLimits
	maxTokens              int
	temperature            *float64
	reasoningEffort        ReasoningEffort
	maxDepth               int
	strictSkills           bool
	maxToolOutput          int
	persistCompaction      bool
	overflowRecovery       *OverflowRecoveryConfig
	maxLengthContinuations int
	loopDetector           *LoopDetectorConfig
	responseFormat         *ResponseFormat
	extra                  map[string]any
}

// WithName sets the agent name (shown in events; default "agent").
func WithName(name string) Option { return func(c *config) { c.name = name } }

// WithProvider sets the model provider (required).
func WithProvider(p Provider) Option { return func(c *config) { c.provider = p } }

// WithModel sets the model identifier.
func WithModel(m string) Option { return func(c *config) { c.model = m } }

// WithSystemPrompt sets the base system prompt (at PromptOrderBase).
func WithSystemPrompt(s string) Option { return func(c *config) { c.system = s } }

// WithPromptSections registers named, ranked static system prompt sections.
// Sections are assembled in ascending Order (globally static first,
// workspace-local last) with ties broken deterministically by Name.
func WithPromptSections(sections ...PromptSection) Option {
	return func(c *config) { c.promptSections = append(c.promptSections, sections...) }
}

// WithContextSources registers diff-gated dynamic runtime context sources
// delivered as durable tail <system-reminder> messages rather than in the
// cached system prompt.
func WithContextSources(sources ...ContextSource) Option {
	return func(c *config) { c.contextSources = append(c.contextSources, sources...) }
}

// WithDynamicSkillCatalog moves the loaded skills summary catalog out of
// Request.System into a SHA-256 digest-gated tail ContextSource so the base
// system prompt stays shareable across workspaces with different skills.
func WithDynamicSkillCatalog() Option {
	return func(c *config) { c.dynamicSkillCatalog = true }
}

// WithToolOrder sets an explicit leading order for registered base tools in
// Request.Tools. Any unlisted tools follow sorted deterministically by UTF-8
// byte order.
func WithToolOrder(names ...string) Option {
	return func(c *config) { c.toolOrder = append(c.toolOrder, names...) }
}

// WithPrefixStabilityCallback registers a callback invoked whenever consecutive
// turns in a run break prompt prefix continuity without compaction (e.g. a
// BeforeModel hook mutating Request.System or earlier messages).
func WithPrefixStabilityCallback(fn PrefixStabilityCallback) Option {
	return func(c *config) { c.prefixStabilityCB = fn }
}

// WithTools registers tools.
func WithTools(ts ...Tool) Option { return func(c *config) { c.tools = append(c.tools, ts...) } }

// WithToolMiddleware wraps every tool call; the first middleware is outermost.
func WithToolMiddleware(ms ...ToolMiddleware) Option {
	return func(c *config) { c.middleware = append(c.middleware, ms...) }
}

// WithSkillDirs loads SKILL.md skills from OS directories (missing dirs are ignored).
func WithSkillDirs(dirs ...string) Option {
	return func(c *config) {
		for _, d := range dirs {
			c.skillSources = append(c.skillSources, SkillDir(d))
		}
	}
}

// WithSkillSources loads skills from arbitrary sources (e.g. embedded FS).
func WithSkillSources(srcs ...SkillSource) Option {
	return func(c *config) { c.skillSources = append(c.skillSources, srcs...) }
}

// WithStrictSkills makes New fail if any skill fails to load (default: skip invalid skills).
func WithStrictSkills() Option { return func(c *config) { c.strictSkills = true } }

// WithPlugins registers plugins, initialised in order during New.
func WithPlugins(ps ...Plugin) Option {
	return func(c *config) { c.plugins = append(c.plugins, ps...) }
}

// WithPluginConfig supplies a value readable by plugins via Registrar.Config.
func WithPluginConfig(key string, v any) Option {
	return func(c *config) {
		if c.pluginConfig == nil {
			c.pluginConfig = map[string]any{}
		}
		c.pluginConfig[key] = v
	}
}

// WithHooks adds lifecycle hooks.
func WithHooks(hs ...Hooks) Option { return func(c *config) { c.hooks = append(c.hooks, hs...) } }

// WithStore sets the session store (default: in-memory).
func WithStore(s Store) Option { return func(c *config) { c.store = s } }

// WithMemory sets the session store (alias for WithStore).
func WithMemory(s Store) Option { return func(c *config) { c.store = s } }

// WithContextManager sets the context manager and token budget for history.
func WithContextManager(m ContextManager, budget int) Option {
	return func(c *config) { c.ctxManager, c.contextBudget = m, budget }
}

// WithPermission sets the tool permission policy and approver (default:
// DefaultPermissionPolicy with no approver, so "ask" decisions are denied).
func WithPermission(p PermissionPolicy, a PermissionApprover) Option {
	return func(c *config) { c.policy, c.approver = p, a }
}

// WithPolicy sets the tool permission policy without changing the approver.
func WithPolicy(p PermissionPolicy) Option { return func(c *config) { c.policy = p } }

// WithStrictPermissions configures StrictPermissionPolicy, which defaults
// unannotated tools to PolicyAsk and only auto-allows ReadOnly tools.
func WithStrictPermissions() Option {
	return func(c *config) { c.policy = StrictPermissionPolicy() }
}

// WithApprover sets the human-in-the-loop approver for "ask" decisions.
func WithApprover(a PermissionApprover) Option { return func(c *config) { c.approver = a } }

// WithMaxTurns bounds model calls per run (default 20).
func WithMaxTurns(n int) Option { return func(c *config) { c.maxTurns = n } }

// WithMaxParallelTools bounds concurrent tool calls (default 4; 1 = sequential).
func WithMaxParallelTools(n int) Option { return func(c *config) { c.maxParallel = n } }

// WithToolTimeout bounds each tool call (default 2m; 0 disables).
func WithToolTimeout(d time.Duration) Option { return func(c *config) { c.toolTimeout = d } }

// WithModelTimeout bounds each model call (0 disables). A timed-out call
// returns ErrModelTimeout and sets Result.StopReason to StopTimeout.
func WithModelTimeout(d time.Duration) Option { return func(c *config) { c.modelTimeout = d } }

// WithBudget bounds a run and its sub-agents. Zero fields are unlimited.
func WithBudget(l BudgetLimits) Option { return func(c *config) { c.budget = l } }

// WithMaxTokens sets the per-response output token limit.
func WithMaxTokens(n int) Option { return func(c *config) { c.maxTokens = n } }

// WithTemperature sets the sampling temperature.
func WithTemperature(t float64) Option { return func(c *config) { c.temperature = &t } }

// WithReasoningEffort sets the default reasoning effort tier for reasoning models.
func WithReasoningEffort(effort ReasoningEffort) Option {
	return func(c *config) { c.reasoningEffort = effort }
}

// WithMaxDepth bounds sub-agent nesting (default 3).
func WithMaxDepth(n int) Option { return func(c *config) { c.maxDepth = n } }

// WithMaxToolOutput bounds the text of tool results (default 64KB, 0 disables).
// EventToolResult and the message history carry the bounded copy.
func WithMaxToolOutput(bytes int) Option { return func(c *config) { c.maxToolOutput = bytes } }

// WithPersistCompaction enables saving compacted history back to Store when Fit shrinks the history.
func WithPersistCompaction() Option { return func(c *config) { c.persistCompaction = true } }

// WithOverflowRecovery enables reactive context-overflow auto-recovery when a
// provider rejects a request with ErrContextOverflow. Zero fields in cfg use
// DefaultOverflowRecoveryConfig defaults.
func WithOverflowRecovery(cfg OverflowRecoveryConfig) Option {
	return func(c *config) {
		cp := cfg
		c.overflowRecovery = &cp
	}
}

// WithAutoContinueOnLength automatically prompts the model to continue when a
// non-tool response is truncated with StopLength, up to maxContinuations
// consecutive times. Zero disables auto-continuation.
func WithAutoContinueOnLength(maxContinuations int) Option {
	return func(c *config) { c.maxLengthContinuations = maxContinuations }
}

// WithLoopDetector enables doom-loop detection for repeated failing, identical,
// or oscillating tool call batches. Zero fields in cfg use
// DefaultLoopDetectorConfig defaults.
func WithLoopDetector(cfg LoopDetectorConfig) Option {
	return func(c *config) {
		cp := cfg
		c.loopDetector = &cp
	}
}

// WithResponseFormat sets the default structured output format for the agent.
func WithResponseFormat(rf ResponseFormat) Option {
	return func(c *config) { c.responseFormat = &rf }
}

// WithResponseSchema constrains the agent's default output to the JSON Schema derived from T.
func WithResponseSchema[T any](name, description string) Option {
	return WithResponseFormat(schemaResponseFormat[T](name, description))
}

// WithExtra sets default provider-specific request fields merged into Request.Extra.
func WithExtra(extra map[string]any) Option {
	return func(c *config) {
		if len(extra) == 0 {
			return
		}
		if c.extra == nil {
			c.extra = make(map[string]any, len(extra))
		}
		maps.Copy(c.extra, extra)
	}
}

// RunOption customises a single run.
type RunOption func(*runConfig)

type runConfig struct {
	parts           []Part
	history         []Message
	model           string
	toolChoice      string
	tools           []Tool
	onEvent         func(Event)
	reasoningEffort ReasoningEffort
	responseFormat  *ResponseFormat
	extra           map[string]any

	// Internal overrides used by AsForkTool to preserve the parent's exact
	// system prompt prefix for KV cache reuse.
	forkSystem   *string
	forkIdentity string
}

// WithInputParts appends extra content (e.g. images) to the user message.
func WithInputParts(parts ...Part) RunOption {
	return func(r *runConfig) { r.parts = append(r.parts, parts...) }
}

// WithHistory supplies prior messages for a stateless run (empty session ID).
// It is ignored when a session ID is given.
func WithHistory(msgs []Message) RunOption { return func(r *runConfig) { r.history = msgs } }

// WithRunModel overrides the model for this run.
func WithRunModel(m string) RunOption { return func(r *runConfig) { r.model = m } }

// WithToolChoice sets the tool choice for this run (auto, none, required, or a tool name).
func WithToolChoice(choice string) RunOption { return func(r *runConfig) { r.toolChoice = choice } }

// WithRunTools injects additional tools for this specific run.
func WithRunTools(ts ...Tool) RunOption {
	return func(r *runConfig) { r.tools = append(r.tools, ts...) }
}

// WithEventHandler observes events during Run (non-stream mode). Calls are
// serialized. It is also honoured by Stream, in addition to the iterator.
func WithEventHandler(fn func(Event)) RunOption { return func(r *runConfig) { r.onEvent = fn } }

// WithRunResponseFormat overrides the structured output format for this run.
func WithRunResponseFormat(rf ResponseFormat) RunOption {
	return func(r *runConfig) { r.responseFormat = &rf }
}

// WithRunReasoningEffort overrides the reasoning effort tier for this run.
func WithRunReasoningEffort(effort ReasoningEffort) RunOption {
	return func(r *runConfig) { r.reasoningEffort = effort }
}

// WithRunResponseSchema constrains this run's final output to the JSON Schema derived from T.
func WithRunResponseSchema[T any](name, description string) RunOption {
	return WithRunResponseFormat(schemaResponseFormat[T](name, description))
}

// WithJSONObject constrains this run's final output to a valid JSON object.
func WithJSONObject() RunOption {
	return WithRunResponseFormat(ResponseFormat{Type: "json_object"})
}

// WithRunExtra sets provider-specific request fields merged into Request.Extra for this run,
// overriding any matching keys from WithExtra.
func WithRunExtra(extra map[string]any) RunOption {
	return func(r *runConfig) {
		if len(extra) == 0 {
			return
		}
		if r.extra == nil {
			r.extra = make(map[string]any, len(extra))
		}
		maps.Copy(r.extra, extra)
	}
}

func schemaResponseFormat[T any](name, description string) ResponseFormat {
	if name == "" {
		t := reflect.TypeFor[T]()
		for t.Kind() == reflect.Pointer {
			t = t.Elem()
		}
		name = t.Name()
		if name == "" {
			name = "response"
		}
	}
	strict := true
	return ResponseFormat{
		Type:        "json_schema",
		Name:        name,
		Description: description,
		Schema:      append(json.RawMessage(nil), SchemaFor[T]()...),
		Strict:      &strict,
	}
}
