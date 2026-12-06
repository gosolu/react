package react

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
)

type depthKey struct{}
type maxDepthKey struct{}
type streamModeKey struct{}
type emitterKey struct{}
type hooksKey struct{}
type forkSnapshotKey struct{}

// forkSnapshot captures the parent's exact completed-turn prompt prefix so a
// forked sub-agent can inherit it and hit the parent's warm KV cache on turn 1.
type forkSnapshot struct {
	model   string
	system  string
	history []Message
}

func withForkSnapshot(ctx context.Context, snap *forkSnapshot) context.Context {
	return context.WithValue(ctx, forkSnapshotKey{}, snap)
}

func forkSnapshotFrom(ctx context.Context) *forkSnapshot {
	s, _ := ctx.Value(forkSnapshotKey{}).(*forkSnapshot)
	return s
}

func depthFrom(ctx context.Context) int {
	d, _ := ctx.Value(depthKey{}).(int)
	return d
}

func withMaxDepth(ctx context.Context, d int) context.Context {
	return context.WithValue(ctx, maxDepthKey{}, d)
}

func maxDepthFrom(ctx context.Context) (int, bool) {
	d, ok := ctx.Value(maxDepthKey{}).(int)
	return d, ok
}

func withStreamMode(ctx context.Context, stream bool) context.Context {
	return context.WithValue(ctx, streamModeKey{}, stream)
}

func streamModeFrom(ctx context.Context) bool {
	s, _ := ctx.Value(streamModeKey{}).(bool)
	return s
}

func emitterFrom(ctx context.Context) emitFunc {
	e, _ := ctx.Value(emitterKey{}).(emitFunc)
	return e
}

func withHooks(ctx context.Context, h HookChain) context.Context {
	return context.WithValue(ctx, hooksKey{}, h)
}

func hooksFrom(ctx context.Context) HookChain {
	h, _ := ctx.Value(hooksKey{}).(HookChain)
	return h
}

type subAgentInput struct {
	Task string `json:"task" desc:"A complete, self-contained description of the task to delegate, including all needed context."`
}

// AsTool exposes the agent as a tool that another agent can call to delegate
// work. Each call runs in a fresh, ephemeral session; the tool result is the
// sub-agent's final answer. The sub-agent's events are forwarded to the
// parent's event stream with Depth incremented, and nesting is bounded by
// WithMaxDepth.
func (a *Agent) AsTool(name, description string) Tool {
	return NewTool(name, description, func(ctx context.Context, in subAgentInput) (string, error) {
		if strings.TrimSpace(in.Task) == "" {
			return "", errors.New("task is required")
		}
		rc := RunContextFrom(ctx)
		parentHooks := hooksFrom(ctx)
		parentHooks.SubagentStart(ctx, rc, name, in.Task)
		a.hooks.SubagentStart(ctx, rc, name, in.Task)
		var subErr error
		var output string
		defer func() {
			parentHooks.SubagentStop(ctx, rc, name, in.Task, output, subErr)
			a.hooks.SubagentStop(ctx, rc, name, in.Task, output, subErr)
		}()

		cctx := context.WithValue(ctx, depthKey{}, depthFrom(ctx)+1)
		var active atomic.Bool
		active.Store(true)
		defer active.Store(false)
		sink := emitFunc(func(Event) bool { return true })
		if parent := emitterFrom(ctx); parent != nil {
			sink = func(ev Event) bool {
				if !active.Load() || ctx.Err() != nil {
					return false
				}
				return parent(ev)
			}
		}
		res, err := a.execute(cctx, "", in.Task, runConfig{}, streamModeFrom(ctx), sink)
		if err != nil {
			subErr = err
			if res != nil && res.Output != "" {
				output = res.Output
				return fmt.Sprintf("%s\n\n(sub-agent stopped early: %v)", res.Output, err), nil
			}
			return "", fmt.Errorf("sub-agent %s: %w", a.cfg.name, err)
		}
		output = res.Output
		return res.Output, nil
	})
}

// AsForkTool exposes the agent as a prefix-sharing sub-agent tool inspired by
// DeepSeek Harness's subagent_fork. When invoked from a parent agent run, the
// child inherits the parent's exact model, system prompt, and completed-turn
// conversation prefix so its first model call immediately hits the parent's
// warm KV cache. Any distinct child system prompt and child identity are
// appended at the tail as a <system-reminder> rather than rewriting token 0.
//
// When invoked outside a parent run, AsForkTool falls back to a fresh session.
func (a *Agent) AsForkTool(name, description string) Tool {
	return NewTool(name, description, func(ctx context.Context, in subAgentInput) (string, error) {
		if strings.TrimSpace(in.Task) == "" {
			return "", errors.New("task is required")
		}
		rc := RunContextFrom(ctx)
		parentHooks := hooksFrom(ctx)
		parentHooks.SubagentStart(ctx, rc, name, in.Task)
		a.hooks.SubagentStart(ctx, rc, name, in.Task)
		var subErr error
		var output string
		defer func() {
			parentHooks.SubagentStop(ctx, rc, name, in.Task, output, subErr)
			a.hooks.SubagentStop(ctx, rc, name, in.Task, output, subErr)
		}()

		cctx := context.WithValue(ctx, depthKey{}, depthFrom(ctx)+1)
		var active atomic.Bool
		active.Store(true)
		defer active.Store(false)
		sink := emitFunc(func(Event) bool { return true })
		if parent := emitterFrom(ctx); parent != nil {
			sink = func(ev Event) bool {
				if !active.Load() || ctx.Err() != nil {
					return false
				}
				return parent(ev)
			}
		}

		var rcfg runConfig
		if snap := forkSnapshotFrom(ctx); snap != nil {
			sys := snap.system
			rcfg.model = snap.model
			rcfg.forkSystem = &sys
			rcfg.history = CloneMessages(snap.history)

			var idBuf strings.Builder
			fmt.Fprintf(&idBuf, "You are running as delegated sub-agent %q (depth %d). Focus exclusively on the delegated task below and return a concise, self-contained result.", name, depthFrom(ctx)+1)
			if a.system != "" && a.system != snap.system {
				idBuf.WriteString("\n\n")
				idBuf.WriteString(a.system)
			}
			rcfg.forkIdentity = idBuf.String()
		}

		res, err := a.execute(cctx, "", in.Task, rcfg, streamModeFrom(ctx), sink)
		if err != nil {
			subErr = err
			if res != nil && res.Output != "" {
				output = res.Output
				return fmt.Sprintf("%s\n\n(sub-agent stopped early: %v)", res.Output, err), nil
			}
			return "", fmt.Errorf("sub-agent %s: %w", a.cfg.name, err)
		}
		output = res.Output
		return res.Output, nil
	})
}
