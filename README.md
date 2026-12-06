# ReAct: Go Agent Core

[![CI](https://github.com/gosolu/react/actions/workflows/ci.yml/badge.svg)](https://github.com/gosolu/react/actions/workflows/ci.yml)

A modular, minimal-dependency AI agent core written from scratch in Go.

Features a unified ReAct (Reasoning + Acting) loop with support for both streaming and non-streaming modes, typed tools with automatic JSON Schema generation, progressive disclosure skills, in-process plugins, lifecycle hooks, session memory, permission policies, and sub-agents.

---

## Features

- **Streaming & Non-Streaming ReAct Loop:** Unified execution via `Agent.Run` and `Agent.Stream` (with cancellation on break).
- **Multi-Provider Support:** Built-in clients for OpenAI, Anthropic, DeepSeek, Google Gemini, OpenRouter, OpenCode Go, and an offline `provider/mock` for testing.
- **Type-Safe Tools:** Generics-based tool definitions (`react.NewTool[In, Out](...)`) with automatic JSON Schema generation (`desc`, `enum`, `omitempty`, `required`), bounded parallel execution, timeouts, and panic recovery.
- **KV Prompt-Cache Friendly Assembly:** Static-first ranked `PromptSection`s, diff-gated and throttled dynamic `ContextSource`s, durable `<system-reminder>` reminders, deterministic tool ordering, prefix-reusing summarization, and Anthropic/OpenAI/DeepSeek cache controls.
- **Bounded Runs & Output Limits:** Opt-in limits for model calls, tool calls, request tokens, total tokens, and wall time (`react.WithBudget`), per-call model timeouts (`react.WithModelTimeout`), and bounded tool outputs (`react.WithMaxToolOutput`).
- **Progressive Disclosure Skills:** `SKILL.md` folders advertised via a compact catalog and loaded lazily on demand with `activate_skill` and directory-traversal-protected `read_skill_file`.
- **In-Process Plugins & Lifecycle Hooks:** Bundle tools, middleware, skills, hooks, prompt sections, and context sources in plugins; intercept prompts, tool calls, model calls, approvals, compaction, and stopping via `react.Hooks`.
- **Pluggable Session Memory & Context Management:** Concurrency-safe `InMemory` and atomic `FileStore` backends behind `react.Store`, plus `ContextWindow`, pressure-gated `ToolResultPruner`, and `ContextSummarizer`.
- **Permissions & Sub-Agents:** Rule-based policies (`ReadOnly` / `Destructive`), human-in-the-loop `PermissionApprover`, and agent delegation via `Agent.AsTool` and prefix-sharing `Agent.AsForkTool`.
- **CLI REPL (`cmd/react`):** Terminal interface with live streaming, slash commands (`/tools`, `/skills`, `/reset`, `/exit`), and interactive `[y/N/a]` tool approval prompts.

---

## Installation

Requires **Go 1.23+**:

```bash
go get github.com/gosolu/react
```

---

## Quick Start

### 1. Basic Agent (Streaming)

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/gosolu/react"
	"github.com/gosolu/react/provider"
	"github.com/gosolu/react/provider/openai"
)

type WeatherInput struct {
	City string `json:"city" desc:"The city name to check weather for"`
}

func main() {
	p := openai.New(provider.Config{
		APIKey: os.Getenv("OPENAI_API_KEY"),
	})

	weatherTool := react.NewTool("get_weather", "Get current weather for a city", func(ctx context.Context, in WeatherInput) (string, error) {
		return fmt.Sprintf("The weather in %s is sunny, 22°C", in.City), nil
	}, react.ReadOnly())

	a, err := react.New(
		react.WithProvider(p),
		react.WithModel("gpt-4o"),
		react.WithTools(weatherTool),
	)
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	for ev, err := range a.Stream(ctx, "session-1", "What is the weather in Tokyo?") {
		if err != nil {
			log.Fatal(err)
		}
		switch ev.Type {
		case react.EventTextDelta:
			fmt.Print(ev.Text)
		case react.EventToolCallStart:
			fmt.Printf("\n[Calling tool: %s]\n", ev.ToolCall.Name)
		case react.EventToolResult:
			fmt.Printf("[Tool result: %s]\n", ev.ToolResult.Text())
		}
	}
	fmt.Println()
}
```

### 2. Defining Custom Typed Tools

Define input parameters with Go structs. JSON Schema is derived automatically via reflection:

```go
type CalculatorInput struct {
	Operation string  `json:"operation" enum:"add,sub,mul,div" desc:"The arithmetic operation"`
	A         float64 `json:"a" desc:"First operand"`
	B         float64 `json:"b" desc:"Second operand"`
}

calcTool := react.NewTool("calc", "Performs basic arithmetic", func(ctx context.Context, in CalculatorInput) (float64, error) {
	switch in.Operation {
	case "add":
		return in.A + in.B, nil
	case "sub":
		return in.A - in.B, nil
	case "mul":
		return in.A * in.B, nil
	case "div":
		if in.B == 0 {
			return 0, fmt.Errorf("division by zero")
		}
		return in.A / in.B, nil
	default:
		return 0, fmt.Errorf("unsupported operation: %s", in.Operation)
	}
}, react.ReadOnly())
```

### 3. Non-Streaming Execution (`Run`)

```go
res, err := a.Run(context.Background(), "session-1", "Calculate 42 * 2")
if err != nil {
    log.Fatal(err)
}
fmt.Println("Answer:", res.Output)
fmt.Println("Turns taken:", res.Turns)
fmt.Println("Tokens used:", res.Usage.Total())
```

---

## Skills (`SKILL.md`)

Organize domain instructions into folders with a `SKILL.md` file:

```markdown
---
name: code-reviewer
description: Review code changes for security, performance, and style issues.
allowed-tools: read_file list_dir
license: Apache-2.0
compatibility: Designed for reactive agents
---
# Code Reviewer Instructions

When reviewing code:
1. Examine the file changes thoroughly.
2. Flag potential null/nil pointer dereferences and concurrency races.
3. Check for proper error handling.
```

Load skills into the agent:

```go
a, err := react.New(
    react.WithProvider(provider),
    react.WithSkillDirs("./skills"),
)
```

The model automatically receives catalog summaries in its system prompt and calls `activate_skill("code-reviewer")` when relevant.

---

## Writing an In-Process Plugin

Plugins implement `react.Plugin`:

```go
type MyPlugin struct{}

func (p *MyPlugin) Name() string { return "my_plugin" }

func (p *MyPlugin) Init(ctx context.Context, r react.Registrar) error {
    // Add tools
    r.AddTool(myCustomTool)

    // Add lifecycle hooks
    r.AddHooks(react.Hooks{
        BeforeTool: func(ctx context.Context, rc *react.RunContext, call *react.ToolCall) (react.HookDecision, error) {
            log.Printf("Executing tool %s in turn %d", call.Name, rc.Turn)
            return react.HookDecision{Action: react.HookContinue}, nil
        },
    })

    // Add system prompt fragments
    r.AddSystemPrompt("Always prioritize concise answers.")
    return nil
}
```

---

## Lifecycle Hooks

Attach granular lifecycle hooks via `react.WithHooks(...)` to control prompts, tool calls, model requests, and termination:

```go
agent, _ := react.New(
    react.WithProvider(provider),
    react.WithModel("gpt-4o"),
    react.WithTools(tools...),
    react.WithHooks(react.Hooks{
        // 1. Inspect or sanitize user prompts before agent processes them
        BeforePrompt: func(ctx context.Context, rc *react.RunContext, prompt string) (react.HookPromptDecision, error) {
            if strings.Contains(prompt, "drop database") {
                return react.HookPromptDecision{Action: react.HookDeny, Reason: "disallowed command"}, nil
            }
            return react.HookPromptDecision{Action: react.HookContinue}, nil
        },

        // 2. Filter tool execution with MatchTool (glob pattern matching)
        BeforeTool: react.MatchTool("bash*", func(ctx context.Context, rc *react.RunContext, call *react.ToolCall) (react.HookDecision, error) {
            // Can Deny, Override with synthetic result, or rewrite UpdatedArguments
            return react.HookDecision{Action: react.HookContinue, AdditionalContext: "Running in sandbox"}, nil
        }),

        // 3. Inspect batches of parallel tool calls after they complete
        AfterToolBatch: func(ctx context.Context, rc *react.RunContext, results []react.ToolCallResult) error {
            log.Printf("Turn %d completed %d tool calls", rc.Turn, len(results))
            return nil
        },

        // 4. BeforeStop: Prevent agent from stopping prematurely if tasks are unfinished
        BeforeStop: func(ctx context.Context, rc *react.RunContext, output string) (react.HookDecision, error) {
            if !testsPassed() {
                // Keep agent working: injects <system-reminder> feedback into next turn
                return react.HookDecision{
                    Action: react.HookContinueWorking,
                    Reason: "Tests have not passed yet. Please run tests and fix errors before finishing.",
                }, nil
            }
            return react.HookDecision{Action: react.HookContinue}, nil
        },
    }),
)
```

---

## Budgets, Timeouts & Run Results

Bound a run and its sub-agents with `react.WithBudget`. Zero limits are
unlimited:

```go
a, err := react.New(
    react.WithProvider(provider),
    react.WithBudget(react.BudgetLimits{
        MaxModelCalls:    12,
        MaxToolCalls:     40,
        MaxRequestTokens: 32_000,
        MaxTotalTokens:   120_000,
        MaxWallTime:      3 * time.Minute,
    }),
    react.WithModelTimeout(45*time.Second),
)
if err != nil {
    log.Fatal(err)
}

res, err := a.Run(ctx, "session-1", "Do the task")
if errors.Is(err, react.ErrBudgetExceeded) {
    // res is the partial result; res.Budget.Exceeded names the hit limit.
}
```

Model-call and tool-call counts are reserved before execution, so parallel
sub-agents cannot exceed them. Token limits are checked before each request and
after each response. A tool batch that would exceed `MaxToolCalls` is not run;
the agent appends error tool results instead so the conversation remains valid.

`Result.Usage` and `Result.Budget` include the usage of sub-agents invoked via
`Agent.AsTool`. `Result` carries `RunID`, `Duration`, `Budget`, and a terminal
`StopReason`:

```go
fmt.Println(res.RunID, res.Duration, res.Budget.Exceeded, res.StopReason)
```

Tool output is bounded before it is emitted or added to the message history.
`EventToolResult` carries that bounded result with the `Truncated` flag and the
call duration; the library does not retain an untruncated copy:

```go
a.Run(ctx, "session-1", "Do the task", react.WithEventHandler(func(ev react.Event) {
    if ev.Type == react.EventToolResult {
        fmt.Println(ev.ToolCall.Name, ev.Duration, ev.ToolResult.Truncated, ev.ToolResult.Text())
    }
}))
```

Override the model-facing limit for one tool with
`react.WithToolMaxOutput(n)`. Every path that returns a `Result` sets a terminal
`StopReason` (`StopBudgetExceeded`, `StopTimeout`, `StopCanceled`, `StopError`,
and the existing model/provider reasons). `Agent.Validate` checks in-memory
invariants (tool schemas, skills, limits) and `New` calls it before the first
model call.

---

## Persistent Storage

### File-Based Session Storage

Persist conversation histories across process restarts using atomic writes:

```go
store, err := react.NewFileStore("./sessions")
agent, err := react.New(
    react.WithProvider(provider),
    react.WithStore(store),
)
```

---

## Sub-Agents (Agent-as-a-Tool)

Delegate complex tasks to specialized child agents:

```go
researcher, _ := react.New(
    react.WithName("researcher"),
    react.WithProvider(provider),
    react.WithTools(researchTool),
)

mainAgent, _ := react.New(
    react.WithName("main"),
    react.WithProvider(provider),
    react.WithTools(
        researcher.AsTool("research_codebase", "Delegate codebase research tasks to a specialist agent"),
    ),
)
```

---

## Running the REPL CLI

The built-in CLI supports OpenAI, Anthropic, DeepSeek, OpenCode, OpenRouter, Gemini, and Mock providers with session memory:

```bash
# Using OpenRouter (Chat Completions default, with optional reasoning effort)
export OPENROUTER_API_KEY="your-api-key"
go run ./cmd/react --provider openrouter --model openrouter/auto --reasoning-effort medium

# Using Google Gemini (Gemini 3.8 / 4 series)
export GEMINI_API_KEY="your-api-key"
go run ./cmd/react --provider gemini --model gemini-3.8-flash

# Using OpenAI (or compatible API)
export OPENAI_API_KEY="your-api-key"
go run ./cmd/react --provider openai --model gpt-4o

# Using DeepSeek (Chat or Reasoner with thinking display)
export DEEPSEEK_API_KEY="your-api-key"
go run ./cmd/react --provider deepseek --model deepseek-reasoner

# Using OpenCode
export OPENCODE_API_KEY="your-api-key"
go run ./cmd/react --provider opencode --model deepseek-v4-pro

# Using Anthropic
export ANTHROPIC_API_KEY="your-api-key"
go run ./cmd/react --provider anthropic --model claude-3-7-sonnet-20250219

# Persisting sessions across CLI runs
go run ./cmd/react --provider mock --store-dir ./data/sessions

# Offline testing with mock provider
go run ./cmd/react --provider mock
```

Interactive features:
- Interactive permissions: Destructive tools prompt with `[y/N/a]`, where `a` remembers approval for the remainder of the session.
- `/tools`: List registered tools
- `/skills`: List available skills
- `/reset`: Clear the active session history
- `/exit`: Quit the REPL

---

## License

MIT License. See [LICENSE](LICENSE) for details. For contributor and coding-agent guidelines (repository layout, architecture invariants, and test/lint commands), see [AGENTS.md](AGENTS.md).
