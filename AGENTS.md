# AGENTS.md

Guide for coding agents and contributors working in `github.com/gosolu/react`.

## Hard Constraints

- **Go 1.23 baseline (`go.mod`):** CI tests on Go `1.23` and `stable`. Do not use Go 1.24+ standard library APIs (for example `t.Context()`, `sync.WaitGroup.Go`, or `errors.AsType`).
- **Zero external dependencies:** Use only the Go standard library. `go mod tidy && git diff --exit-code go.mod go.sum` must pass cleanly.
- **Unified top-level package (`package react`):** Core primitives (`Agent`, `Tool`, `Skill`, `PermissionPolicy`, `Store`, `Hooks`, `Event`, `Plugin`, `ContextManager`, `PromptSection`, `ContextSource`) live at the repository root. LLM backends live under `provider/*`, UTF-8 helpers under `pkg/utf8util`, and black-box integration tests under `tests/`.
- **Backward compatibility on exported interfaces:** Never add breaking methods directly to exported interfaces (`Provider`, `Store`, `ContextManager`, `Registrar`, `PermissionPolicy`, `PermissionApprover`). Introduce optional extension interfaces (like `RequestContextManager` or `PromptSectionRegistrar`) and type-assert at call sites.

## Repository Map

```text
react/
├── agent.go, loop.go, run.go, options.go, event.go   # Agent constructor, unified ReAct loop, Run/Stream, options, events
├── prompt.go, context_source.go                      # Static-first PromptSections, per-session prompt state, diff-gated ContextSources, prefixTracker
├── contextmgr.go, contextmgr_prune.go,               # ContextWindow (with TargetRatio hysteresis), pressure-gated ToolResultPruner,
│   contextmgr_summarize.go                           #   ContextSummarizer (with ReusePrefix replay)
├── budget.go, validate.go, subagent.go               # Run budgets/timeouts, config validation, AsTool & prefix-sharing AsForkTool
├── tool.go, tool_func.go, tool_schema.go,            # Typed tools, canonical JSON schema generation, deterministic tool ordering,
│   tool_registry.go, tool_executor.go,               #   bounded parallel executor, middleware
│   tool_middleware.go
├── skill.go, skill_registry.go, skill_tools.go       # Built-in YAML frontmatter parser, SKILL.md discovery, activate/read_skill_file tools
├── hook.go, permission.go, plugin.go                 # RunContext, lifecycle hooks, permission rules/approvers, plugin Registrar
├── memory.go, memory_file.go                         # Store interface, InMemory store, atomic FileStore
├── provider.go, message.go, stream.go                # Provider interface, Request/Response/Usage, Message model, stream Accumulator
├── prompt_cache_test.go, *_test.go                   # White-box unit & prompt-cache stability tests
├── tests/                                            # Black-box integration tests (package tests)
├── pkg/utf8util/                                     # UTF-8-safe string truncation
├── cmd/react/                                        # Interactive CLI REPL
├── examples/{basic,plugin,streaming}/                # Runnable usage examples
└── provider/                                         # Shared HTTP/SSE/OpenAICompat transport & backend clients
    ├── provider.go, chat.go, responses.go, sse.go
    ├── anthropic/                                    # Anthropic Messages API
    ├── deepseek/                                     # DeepSeek Chat Completions & Responses API
    ├── gemini/                                       # Google Gemini Interactions API (/v1beta/interactions)
    ├── mock/                                         # Scripted provider for offline tests
    ├── openai/                                       # OpenAI-compatible Chat Completions & Responses API
    ├── opencode/                                     # OpenCode Go gateway
    └── openrouter/                                   # OpenRouter gateway
```

## Architecture & Invariants

### Unified ReAct Loop
- `Agent.execute()` in `loop.go` powers both `Run` and `Stream` (via Go 1.23 `iter.Seq2[Event, error]`).
- `Agent` is immutable and concurrency-safe after `New()`; concurrent calls on the same non-empty `sessionID` are serialized by `lockSession`.
- Always preserve assistant tool-call / `RoleTool` pairing across compaction (`splitUnits`), budget cutoffs (`emitBudgetToolResults`), and interrupted-run finalization (`finalize`).

### KV Prompt-Cache Stability Invariants
Treat prefix stability as a structural invariant across all changes touching prompts, tools, context, or providers:

1. **Static-first system prompt (`prompt.go`):** Assemble `Request.System` from ranked `PromptSection`s (`PromptOrderIdentity` -> `PromptOrderBase` -> `PromptOrderPolicy` -> `PromptOrderTools` -> `PromptOrderPlugins` -> `PromptOrderSkills` -> `PromptOrderWorkspace`) with byte-order `Name` tie-breaking. Never place volatile runtime facts (wall-clock time, cwd, mutable mode state) in `Request.System`.
2. **Never rewrite token 0 mid-session:** Emit mid-session instruction changes through `RunContext.SetSystemSection` / `RetireSystemSection` (diff-gated `<system-update>` tail reminders) and volatile runtime state through diff-gated / time-throttled `ContextSource`s (`context_source.go`).
3. **Model-visible reminders must be durable (`loop.go`):** Append `<system-reminder>` messages from `rc.ConsumeContext()`, system deltas, and `ContextSource`s to `history`, `pending`, and `result.Messages` so Turn `k+1` is always a strict byte-identical prefix extension of Turn `k`.
4. **Deterministic tool catalog (`tool_registry.go`, `tool_schema.go`, `loop.go`):** Canonicalize `ToolSpec.InputSchema` JSON, sort base tools deterministically by UTF-8 byte order (or `WithToolOrder`), and append `WithRunTools` *after* base tools so run-scoped tools never shift base tool offsets.
5. **Pressure-gated, cache-aware compaction (`contextmgr*.go`, `loop.go`):** Never eagerly rewrite older tool outputs below budget. When compaction triggers, update in-run working `history` (preventing per-turn thrashing even without `WithPersistCompaction()`), reset dynamic context digests so active context re-emits, and preserve prefix-reusing summarization (`ContextSummarizer.ReusePrefix`).
6. **Provider wire hygiene (`provider/*`):** Never hoist mid-conversation `RoleSystem` messages back into top-level `system` (`provider/anthropic`) or `system_instruction` (`provider/gemini`) — keep only leading `RoleSystem` messages at token 0 and convert mid-history `RoleSystem` messages in-place to `<system-reminder>` user turns. Keep transport/session metadata in HTTP headers or sibling top-level fields outside model messages.
7. **Defensive request copies & prefix guard:** Clone `Request.Messages` and `Request.Tools` before `BeforeModel`, and keep `prefixTracker` enabled to surface accidental mid-run prefix mutations.

### Security & Resource Hygiene
- Sanitize untrusted user input and tool outputs with `sanitizeSystemReminderTags` to prevent `<system-reminder>` spoofing.
- Re-evaluate `PermissionPolicy` after `BeforeTool` or `OnPermissionRequest` rewrites tool names or arguments; redact sensitive keys in logs (`redactSecrets`).
- Drain and close all HTTP response bodies (`bodyclose` linter); keep HTTP redirects disabled on default provider clients to avoid leaking API keys.

## Providers Reference

| Package | Wire Protocol | Cache / Routing Notes |
|---|---|---|
| `provider/openai` | `OpenAICompat` (`/chat/completions` default, `/responses`) | Optional `WithSessionCacheKey()` -> `prompt_cache_key` |
| `provider/deepseek` | `OpenAICompat` (`/chat/completions` default, `/responses`) | Optional `WithSessionHeader(...)` -> HTTP session header; preserves `reasoning_content` |
| `provider/anthropic` | Anthropic Messages (`/messages`) | Optional `WithPromptCache()` / `WithCacheTTL(...)` (`cache_control` breakpoints); preserves thinking signatures & `redacted_thinking`; in-place mid-history `RoleSystem` fallback |
| `provider/gemini` | Gemini Interactions (`/v1beta/interactions`) | Preserves `thoughtSignature`; cleans unsupported JSON Schema keywords; in-place mid-history `RoleSystem` fallback |
| `provider/openrouter` | `OpenAICompat` (`/chat/completions`, `/responses`) | Attribution headers (`WithReferer`, `WithTitle`, `WithCategories`); preserves `reasoning_details` |
| `provider/opencode` | `OpenAICompat` (`/chat/completions`, `/responses`) | Automatic `User-Agent` and `x-opencode-session` routing from `RunContext.SessionID` |
| `provider/mock` | In-process scripted provider | Deterministic offline unit/integration testing |

## Development & Verification

Run the same gates enforced by `.github/workflows/ci.yml` and `.golangci.yml` before finishing any change:

```bash
# Formatting (CI fails if gofmt -l . is non-empty)
gofmt -l .

# Vet and build all packages (including cmd/react and examples)
go vet ./...
go build ./...

# Full test suite with race detector and shuffled execution
go test -race -count=1 -shuffle=on ./...

# Static analysis (.golangci.yml uses golangci-lint v2)
golangci-lint run ./...

# Verify zero-dependency module integrity
go mod tidy && git diff --exit-code go.mod go.sum
```

Cross-compile the CLI binary the same way CI does:

```bash
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" ./cmd/react
```

## Coding & Testing Conventions

- Wrap returned errors with `fmt.Errorf("...: %w", err)` and inspect errors with `errors.Is` / `errors.As`.
- Pass `ctx context.Context` as the first parameter on all I/O and network operations; never store `context.Context` in struct fields.
- Write complete-sentence GoDoc comments on all exported symbols starting with the identifier's name.
- Use `provider/mock` (black-box `tests/`) or `stubProvider` (white-box `package react`) for deterministic tests; add prefix-stability regression tests in `prompt_cache_test.go` when changing prompt assembly, compaction, or wire serialization.
- Follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`).
