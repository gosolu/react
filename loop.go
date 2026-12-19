package react

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"regexp"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gosolu/react/pkg/utf8util"
)

type emitFunc func(Event) bool

// execute is the single ReAct loop shared by Run and Stream.
func (a *Agent) execute(ctx context.Context, sessionID, input string, rcfg runConfig, stream bool, sink emitFunc) (result *Result, err error) {
	if a.closed.Load() {
		return nil, ErrAgentClosed
	}
	depth := depthFrom(ctx)
	effectiveMaxDepth := a.cfg.maxDepth
	if parentMax, ok := maxDepthFrom(ctx); ok && parentMax < effectiveMaxDepth {
		effectiveMaxDepth = parentMax
	}
	if depth > effectiveMaxDepth {
		return nil, ErrMaxDepth
	}
	if strings.TrimSpace(input) == "" && len(rcfg.parts) == 0 {
		return nil, errors.New("agent: empty input")
	}
	if err := validateResponseFormat(rcfg.responseFormat); err != nil {
		return nil, err
	}
	activeReg := a.registry
	if len(rcfg.tools) > 0 {
		activeReg = NewToolRegistry()
		for _, t := range a.registry.List() {
			if err := activeReg.Register(t); err != nil {
				return nil, err
			}
		}
		for _, t := range rcfg.tools {
			if t == nil {
				return nil, errors.New("agent: run tool is nil")
			}
			if err := validateToolSpec(t.Spec()); err != nil {
				return nil, err
			}
			if err := activeReg.Register(t); err != nil {
				return nil, fmt.Errorf("agent: run tool: %w", err)
			}
		}
	}

	if sessionID != "" {
		unlock, lerr := a.lockSession(ctx, sessionID)
		if lerr != nil {
			return nil, lerr
		}
		defer unlock()
	}

	runStart := time.Now()
	ctx, rb, budgetCancel := newRunBudget(ctx, a.cfg.budget, runStart)
	if budgetCancel != nil {
		defer budgetCancel()
	}

	rc := &RunContext{AgentName: a.cfg.name, SessionID: sessionID, RunID: newID(), Depth: depth}
	var emitMu sync.Mutex
	notifyObservers := func(ev Event) {
		emitMu.Lock()
		defer emitMu.Unlock()
		a.hooks.Event(ctx, ev)
		if rcfg.onEvent != nil {
			rcfg.onEvent(ev)
		}
	}
	emit := func(ev Event) bool {
		if ev.RunID == "" { // events forwarded from sub-agents keep their identity
			ev.Agent, ev.Depth, ev.RunID = rc.AgentName, rc.Depth, rc.RunID
			if ev.Turn == 0 {
				ev.Turn = rc.Turn
			}
		}
		emitMu.Lock()
		defer emitMu.Unlock()
		a.hooks.Event(ctx, ev)
		if rcfg.onEvent != nil {
			rcfg.onEvent(ev)
		}
		return sink(ev)
	}

	ctx = WithRunContext(ctx, rc)
	ctx = withHooks(ctx, a.hooks)
	ctx = context.WithValue(ctx, depthKey{}, depth)
	ctx = withMaxDepth(ctx, effectiveMaxDepth)
	ctx = withStreamMode(ctx, stream)
	ctx = context.WithValue(ctx, emitterKey{}, emitFunc(emit))

	var pending []Message
	var flush func() error
	var activeModelRes *modelReservation
	finalized := false
	inTurn := false
	finalize := func() {
		if finalized {
			return
		}
		finalized = true
		if inTurn {
			inTurn = false
			emit(Event{Type: EventTurnEnd})
		}
		if result == nil {
			return
		}
		if len(pending) > 0 {
			// Ensure every assistant tool call in pending has a matching tool result before persisting.
			presentToolIDs := make(map[string]bool)
			for _, p := range pending {
				if p.Role == RoleTool && p.ToolCallID != "" {
					presentToolIDs[p.ToolCallID] = true
				}
			}
			var repaired []Message
			for _, m := range pending {
				if m.Role == RoleAssistant && len(m.ToolCalls) > 0 {
					reason := "interrupted"
					if err != nil {
						reason = err.Error()
					}
					for _, tc := range m.ToolCalls {
						if !presentToolIDs[tc.ID] {
							presentToolIDs[tc.ID] = true
							repaired = append(repaired, ToolResultMessage(tc.ID, tc.Name, []Part{TextPart("Error: tool execution interrupted: " + reason)}, true))
						}
					}
				}
			}
			if len(repaired) > 0 {
				pending = append(pending, repaired...)
				result.Messages = append(result.Messages, repaired...)
			}
			if flush != nil && sessionID != "" {
				if ferr := flush(); ferr != nil && err == nil {
					err = ferr
				}
			}
		}
		result.RunID = rc.RunID
		result.Usage = rb.usage()
		result.Budget = rb.budgetUsage()
		result.Duration = time.Since(runStart)
		result.StopReason = terminalStopReason(err, result.StopReason)
	}

	defer func() {
		activeModelRes.Release()
		if r := recover(); r != nil {
			err = fmt.Errorf("agent: runtime panic recovered: %v\n%s", r, debug.Stack())
			if result == nil {
				result = &Result{RunID: rc.RunID}
			}
			result.StopReason = StopError
		}
		recordHookPanic := func(pErr error) {
			if pErr == nil {
				return
			}
			err = errors.Join(err, pErr)
			if result == nil {
				result = &Result{RunID: rc.RunID}
			}
			result.StopReason = StopError
		}
		recordHookPanic(recoverHookPanic(finalize))
		if err != nil {
			runErr := err
			recordHookPanic(recoverHookPanic(func() {
				notifyObservers(Event{
					Type:  EventError,
					Agent: rc.AgentName,
					RunID: rc.RunID,
					Depth: rc.Depth,
					Turn:  rc.Turn,
					Err:   runErr,
				})
			}))
			for _, h := range a.hooks {
				if h.OnStopFailure != nil {
					fn := h.OnStopFailure
					recordHookPanic(recoverHookPanic(func() { fn(ctx, rc, runErr) }))
				}
			}
		}
		for _, h := range a.hooks {
			if h.OnRunEnd != nil {
				fn := h.OnRunEnd
				runErr := err
				recordHookPanic(recoverHookPanic(func() { fn(ctx, rc, runErr) }))
			}
		}
	}()

	if err = a.hooks.RunStart(ctx, rc); err != nil {
		return nil, err
	}

	pdec, perr := a.hooks.BeforePrompt(ctx, rc, input)
	if perr != nil {
		err = perr
		return nil, err
	}
	if pdec.Action == HookDeny {
		reason := pdec.Reason
		if reason == "" {
			reason = "prompt blocked by hook"
		}
		err = fmt.Errorf("prompt blocked: %s", reason)
		return nil, err
	}
	if pdec.UpdatedPrompt != "" {
		input = pdec.UpdatedPrompt
	}

	// Load history.
	var history []Message
	if sessionID != "" {
		if history, err = a.cfg.store.Load(ctx, sessionID); err != nil {
			return nil, fmt.Errorf("agent: load session: %w", err)
		}
	} else {
		history = CloneMessages(rcfg.history)
	}
	promptState := a.promptStates.getOrCreate(sessionID, a.baseSections, history)

	if rcfg.forkIdentity != "" {
		rc.AddContext(rcfg.forkIdentity)
	}

	user := Message{Role: RoleUser}
	if input != "" {
		user.Content = append(user.Content, TextPart(sanitizeSystemReminderTags(input)))
	}
	for _, p := range rcfg.parts {
		if p.Type == PartText {
			p.Text = sanitizeSystemReminderTags(p.Text)
		}
		user.Content = append(user.Content, p)
	}
	history = append(history, user)

	result = &Result{RunID: rc.RunID, Messages: []Message{user}}
	pending = []Message{user}
	// flush persists completed turns. It uses a non-cancellable context so a
	// finished turn is saved even if the run is cancelled right after.
	flush = func() error {
		defer func() { pending = nil }()
		if sessionID == "" || len(pending) == 0 {
			return nil
		}
		if err := a.cfg.store.Append(context.WithoutCancel(ctx), sessionID, pending...); err != nil {
			return fmt.Errorf("agent: save session: %w", err)
		}
		return nil
	}

	model := a.cfg.model
	if rcfg.model != "" {
		model = rcfg.model
	}
	effectiveSystem := a.system
	if rcfg.forkSystem != nil {
		effectiveSystem = *rcfg.forkSystem
	}
	specs := a.orderedBaseSpecs
	if len(rcfg.tools) > 0 {
		runSpecs := make([]ToolSpec, len(rcfg.tools))
		for i, t := range rcfg.tools {
			runSpecs[i] = t.Spec()
		}
		// Keep run-scoped tools appended after sorted base tools so adding run
		// tools never shifts base tool schema offsets in the KV cache.
		runSpecs = orderToolSpecs(runSpecs, nil)
		specs = make([]ToolSpec, 0, len(a.orderedBaseSpecs)+len(runSpecs))
		specs = append(specs, a.orderedBaseSpecs...)
		specs = append(specs, runSpecs...)
	}

	var (
		pTracker            prefixTracker
		lastPromptTokens    int
		lastPromptMsgCount  int
		lengthContinuations int
		lengthAcc           strings.Builder
		detector            *loopDetector
	)
	if a.cfg.loopDetector != nil {
		detector = newLoopDetector(*a.cfg.loopDetector)
	}
	emit(Event{Type: EventRunStart})

turnLoop:
	for turn := 1; ; turn++ {
		if turn > a.cfg.maxTurns {
			result.StopReason = StopMaxTurns
			err = ErrMaxTurns
			break
		}
		rc.Turn = turn
		result.Turns = turn
		inTurn = true
		emit(Event{Type: EventTurnStart})

		if limit := rb.precheck(); limit != "" {
			result.StopReason = StopBudgetExceeded
			err = budgetError(limit)
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			break
		}

		beforeCompact := len(history)
		a.hooks.PreCompact(ctx, rc, beforeCompact)
		msgs, compacted, ferr := fitPrompt(ctx, a.cfg.ctxManager, PromptFitInput{
			Model:             model,
			System:            effectiveSystem,
			Tools:             specs,
			Msgs:              history,
			Budget:            a.cfg.contextBudget,
			KnownPrefixTokens: lastPromptTokens,
			KnownPrefixMsgs:   lastPromptMsgCount,
		})
		if ferr != nil {
			if errors.Is(ferr, ErrBudgetExceeded) {
				result.StopReason = StopBudgetExceeded
			}
			return result, fmt.Errorf("agent: context manager: %w", ferr)
		}
		a.hooks.PostCompact(ctx, rc, beforeCompact, len(msgs))

		if compacted {
			// Always update working history so subsequent turns in this run
			// append onto the compacted prefix rather than re-compacting every turn.
			history = slices.Clone(msgs)
			lastPromptTokens = 0
			lastPromptMsgCount = 0
			promptState.resetAfterCompaction()
			if a.cfg.persistCompaction && sessionID != "" {
				if perr := a.cfg.store.Replace(context.WithoutCancel(ctx), sessionID, history); perr != nil {
					return result, fmt.Errorf("agent: persist compaction: %w", perr)
				}
				pending = nil
			}
			emit(Event{
				Type: EventCompaction,
				Compaction: &CompactionEvent{
					BeforeMessages: beforeCompact,
					AfterMessages:  len(history),
					Reactive:       false,
					Attempt:        0,
				},
			})
		}

		reminderMsg, hasReminder, remErr := collectTailReminders(ctx, rc, promptState, a.contextSources)
		if remErr != nil {
			return result, remErr
		}
		if hasReminder {
			// Persist tail reminders durably into history & pending so Turn k+1
			// remains a strict append-extension of Turn k's KV prefix.
			history = append(history, reminderMsg)
			pending = append(pending, reminderMsg)
			result.Messages = append(result.Messages, reminderMsg)
			msgs = append(slices.Clone(msgs), reminderMsg)
		}

		respFmt := a.cfg.responseFormat
		if rcfg.responseFormat != nil {
			respFmt = rcfg.responseFormat
		}
		reasoningEffort := a.cfg.reasoningEffort
		if rcfg.reasoningEffort != "" {
			reasoningEffort = rcfg.reasoningEffort
		}
		var extra map[string]any
		if len(a.cfg.extra) > 0 || len(rcfg.extra) > 0 {
			extra = make(map[string]any, len(a.cfg.extra)+len(rcfg.extra))
			maps.Copy(extra, a.cfg.extra)
			maps.Copy(extra, rcfg.extra)
		}

		var (
			req             *Request
			resp            *Response
			merr            error
			modelDuration   time.Duration
			modelTimedOut   bool
			budgetHit       BudgetLimit
			overflowAttempt int
			turnCompacted   = compacted
		)
		for {
			req = &Request{
				Model:           model,
				System:          effectiveSystem,
				Messages:        CloneMessages(msgs),
				Tools:           cloneToolSpecs(specs),
				MaxTokens:       a.cfg.maxTokens,
				Temperature:     a.cfg.temperature,
				ReasoningEffort: reasoningEffort,
				ResponseFormat:  respFmt,
				Extra:           maps.Clone(extra),
			}
			// A forced tool choice applies to the first turn only, otherwise the
			// model could never produce a final answer.
			if rcfg.toolChoice != "" && (turn == 1 || rcfg.toolChoice == ToolChoiceNone || rcfg.toolChoice == ToolChoiceAuto) {
				req.ToolChoice = rcfg.toolChoice
			}
			if berr := a.hooks.BeforeModel(ctx, rc, req); berr != nil {
				return result, berr
			}
			pTracker.check(ctx, rc, req, turnCompacted, a.cfg.prefixStabilityCB)
			limit, modelRes := rb.reserveModelCall(estimateRequestTokens(req))
			if limit != "" {
				budgetHit = limit
				break
			}
			activeModelRes = modelRes

			modelStart := time.Now()
			callCtx := ctx
			var modelCancel context.CancelFunc
			if a.cfg.modelTimeout > 0 {
				callCtx, modelCancel = context.WithTimeout(ctx, a.cfg.modelTimeout)
			}
			resp, merr = a.callModel(callCtx, req, stream, emit)
			modelTimedOut = a.cfg.modelTimeout > 0 && errors.Is(callCtx.Err(), context.DeadlineExceeded) && ctx.Err() == nil
			if modelCancel != nil {
				modelCancel()
			}
			modelDuration = time.Since(modelStart)
			if merr == nil {
				modelRes.Commit(resp.Usage)
				activeModelRes = nil
				break
			}
			modelRes.Release()
			activeModelRes = nil

			// Reactive context-overflow recovery: shrink history and retry.
			if a.cfg.overflowRecovery != nil && errors.Is(merr, ErrContextOverflow) && ctx.Err() == nil && !rb.wallExpired() {
				ovCfg := a.cfg.overflowRecovery.withDefaults()
				if overflowAttempt < ovCfg.MaxRetries {
					overflowAttempt++
					beforeRecovery := len(history)
					a.hooks.PreCompact(ctx, rc, beforeRecovery)
					recovered, didShrink, recErr := emergencyCompact(ctx, a.cfg.ctxManager, ovCfg, PromptFitInput{
						Model:             model,
						System:            effectiveSystem,
						Tools:             specs,
						Msgs:              history,
						Budget:            a.cfg.contextBudget,
						KnownPrefixTokens: lastPromptTokens,
						KnownPrefixMsgs:   lastPromptMsgCount,
					})
					if recErr != nil {
						if errors.Is(recErr, ErrBudgetExceeded) {
							result.StopReason = StopBudgetExceeded
						}
						return result, fmt.Errorf("agent: overflow recovery: %w", recErr)
					}
					a.hooks.PostCompact(ctx, rc, beforeRecovery, len(recovered))
					if didShrink {
						history = slices.Clone(recovered)
						msgs = history
						lastPromptTokens = 0
						lastPromptMsgCount = 0
						promptState.resetAfterCompaction()
						if a.cfg.persistCompaction && sessionID != "" {
							if perr := a.cfg.store.Replace(context.WithoutCancel(ctx), sessionID, history); perr != nil {
								return result, fmt.Errorf("agent: persist compaction: %w", perr)
							}
							pending = nil
						}
						emit(Event{
							Type: EventCompaction,
							Compaction: &CompactionEvent{
								BeforeMessages: beforeRecovery,
								AfterMessages:  len(history),
								Reactive:       true,
								Attempt:        overflowAttempt,
							},
						})
						remMsg, hasRem, remErr := collectTailReminders(ctx, rc, promptState, a.contextSources)
						if remErr != nil {
							return result, remErr
						}
						if hasRem {
							history = append(history, remMsg)
							pending = append(pending, remMsg)
							result.Messages = append(result.Messages, remMsg)
							msgs = append(slices.Clone(msgs), remMsg)
						}
						turnCompacted = true
						continue
					}
				}
			}
			break
		}

		if budgetHit != "" {
			result.StopReason = StopBudgetExceeded
			err = budgetError(budgetHit)
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			break
		}
		if merr != nil {
			if rb.wallExpired() {
				result.StopReason = StopBudgetExceeded
				err = budgetError(BudgetWallTime)
				inTurn = false
				emit(Event{Type: EventTurnEnd})
				break
			}
			if modelTimedOut || (errors.Is(merr, context.DeadlineExceeded) && ctx.Err() == nil) {
				result.StopReason = StopTimeout
				err = fmt.Errorf("agent: model call: %w", ErrModelTimeout)
				inTurn = false
				emit(Event{Type: EventTurnEnd})
				break
			}
			return result, fmt.Errorf("agent: model call: %w", merr)
		}

		if pt := promptUsageTokens(resp.Usage); pt > 0 && len(req.Messages) == len(history) {
			lastPromptTokens = pt
			lastPromptMsgCount = len(req.Messages)
		}
		result.Usage.Add(resp.Usage)
		if aerr := a.hooks.AfterModel(ctx, rc, resp); aerr != nil {
			return result, aerr
		}

		msg := resp.Message
		msg.Role = RoleAssistant
		if msg.Reasoning == "" && resp.Reasoning != "" {
			msg.Reasoning = resp.Reasoning
		}
		for i := range msg.ToolCalls {
			if msg.ToolCalls[i].ID == "" {
				msg.ToolCalls[i].ID = fmt.Sprintf("call_%s_%d_%d", rc.RunID[:8], turn, i)
			}
			if len(msg.ToolCalls[i].Arguments) == 0 {
				msg.ToolCalls[i].Arguments = json.RawMessage("{}")
			}
		}
		result.StopReason = resp.StopReason
		history = append(history, msg)
		pending = append(pending, msg)
		result.Messages = append(result.Messages, msg)
		usage := resp.Usage
		emit(Event{Type: EventMessageComplete, Message: &msg, Usage: &usage, Duration: modelDuration})
		if t := msg.Text(); t != "" {
			if lengthAcc.Len() > 0 {
				result.Output = lengthAcc.String() + t
			} else {
				result.Output = t
			}
		}
		if limit := rb.exceeded(); limit != "" {
			if len(msg.ToolCalls) == 0 {
				inTurn = false
				emit(Event{Type: EventTurnEnd})
				result.StopReason = StopBudgetExceeded
				err = budgetError(limit)
				break
			}
			toolMsgs := emitBudgetToolResults(msg.ToolCalls, limit, emit, true)
			pending = append(pending, toolMsgs...)
			result.Messages = append(result.Messages, toolMsgs...)
			if ferr := flush(); ferr != nil {
				return result, ferr
			}
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			result.StopReason = StopBudgetExceeded
			err = budgetError(limit)
			break
		}

		if len(msg.ToolCalls) == 0 {
			if resp.StopReason == StopLength && a.cfg.maxLengthContinuations > 0 && lengthContinuations < a.cfg.maxLengthContinuations {
				lengthAcc.WriteString(msg.Text())
				result.Output = lengthAcc.String()
				lengthContinuations++
				contMsg := UserText("<system-reminder>\nYour previous response was truncated because it reached the maximum output token limit. Continue seamlessly from where you stopped without repeating prior text.\n</system-reminder>")
				history = append(history, contMsg)
				pending = append(pending, contMsg)
				result.Messages = append(result.Messages, contMsg)
				inTurn = false
				emit(Event{Type: EventTurnEnd})
				continue
			}
			if lengthAcc.Len() > 0 {
				lengthAcc.WriteString(msg.Text())
				result.Output = lengthAcc.String()
				lengthAcc.Reset()
			} else {
				result.Output = msg.Text()
			}
			lengthContinuations = 0
			stopDec, stopErr := a.hooks.BeforeStop(ctx, rc, result.Output)
			if stopErr != nil {
				return result, stopErr
			}
			if stopDec.Action == HookDeny || stopDec.Action == HookContinueWorking {
				feedback := stopDec.Reason
				if feedback == "" {
					feedback = "Please continue working."
				}
				feedbackMsg := UserText(fmt.Sprintf("<system-reminder>\n%s\n</system-reminder>", feedback))
				history = append(history, feedbackMsg)
				pending = append(pending, feedbackMsg)
				result.Messages = append(result.Messages, feedbackMsg)
				inTurn = false
				emit(Event{Type: EventTurnEnd})
				continue
			}
			if err = flush(); err != nil {
				return result, err
			}
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			break
		}

		lengthContinuations = 0
		lengthAcc.Reset()

		for i := range msg.ToolCalls {
			c := msg.ToolCalls[i]
			emit(Event{Type: EventToolCallReady, ToolCall: &c, ToolIndex: i})
		}
		if limit := rb.reserveToolCalls(len(msg.ToolCalls)); limit != "" {
			toolMsgs := emitBudgetToolResults(msg.ToolCalls, limit, emit, false)
			pending = append(pending, toolMsgs...)
			result.Messages = append(result.Messages, toolMsgs...)
			if ferr := flush(); ferr != nil {
				return result, ferr
			}
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			result.StopReason = StopBudgetExceeded
			err = budgetError(limit)
			break
		}
		// Attach the exact completed-turn prefix (before the open assistant
		// tool-call message) so AsForkTool sub-agents can share the warm KV cache.
		toolCtx := withForkSnapshot(ctx, &forkSnapshot{
			model:   model,
			system:  effectiveSystem,
			history: CloneMessages(history[:len(history)-1]),
		})
		toolMsgs, toolResults, batchErr := a.runTools(toolCtx, rc, activeReg, msg.ToolCalls, resp.StopReason == StopLength, emit)
		history = append(history, toolMsgs...)
		pending = append(pending, toolMsgs...)
		result.Messages = append(result.Messages, toolMsgs...)
		if err := flush(); err != nil {
			return result, err
		}
		if batchErr != nil {
			inTurn = false
			emit(Event{Type: EventTurnEnd})
			return result, batchErr
		}
		if detector != nil {
			if verdict, reason := detector.observe(toolResults); verdict != loopNone {
				switch verdict {
				case loopWarn:
					rc.AddContext(fmt.Sprintf(
						"Loop detected (%s). Stop repeating the same tool call(s) and try a different approach, inspect the underlying cause, or explain why you cannot proceed.",
						reason,
					))
				case loopStop:
					result.StopReason = StopLoopDetected
					err = fmt.Errorf("%w: %s", ErrLoopDetected, reason)
					inTurn = false
					emit(Event{Type: EventTurnEnd})
					break turnLoop
				}
			}
		}
		inTurn = false
		emit(Event{Type: EventTurnEnd})
		if limit := rb.precheck(); limit != "" {
			result.StopReason = StopBudgetExceeded
			err = budgetError(limit)
			break
		}
		if cerr := ctx.Err(); cerr != nil {
			if rb.wallExpired() {
				result.StopReason = StopBudgetExceeded
				err = budgetError(BudgetWallTime)
				break
			}
			return result, cerr
		}
	}

	finalize()
	usage := result.Usage
	emit(Event{Type: EventRunEnd, Result: result, Usage: &usage, Duration: time.Since(runStart)})
	return result, err
}

// callModel performs one model call in the requested mode. In stream mode
// deltas are emitted as they arrive and accumulated into a Response, so both
// modes produce the same Response shape.
func (a *Agent) callModel(ctx context.Context, req *Request, stream bool, emit emitFunc) (*Response, error) {
	if !stream {
		return a.cfg.provider.Generate(ctx, req)
	}
	var acc Accumulator
	for ev, err := range a.cfg.provider.Stream(ctx, req) {
		if err != nil {
			return nil, err
		}
		acc.Add(ev)
		ok := true
		switch ev.Type {
		case StreamTextDelta:
			ok = emit(Event{Type: EventTextDelta, Text: ev.Text})
		case StreamReasoningDelta:
			if ev.Text != "" {
				ok = emit(Event{Type: EventReasoningDelta, Text: ev.Text})
			}
		case StreamToolCallStart:
			ok = emit(Event{Type: EventToolCallStart, ToolIndex: ev.Index, ToolCall: &ToolCall{ID: ev.ToolCallID, Name: ev.ToolName, ThoughtSignature: ev.Signature}})
			if ok && ev.ArgsDelta != "" {
				ok = emit(Event{Type: EventToolCallDelta, ToolIndex: ev.Index, Text: ev.ArgsDelta})
			}
		case StreamToolCallDelta:
			ok = emit(Event{Type: EventToolCallDelta, ToolIndex: ev.Index, Text: ev.ArgsDelta})
		}
		if !ok {
			if cerr := ctx.Err(); cerr != nil {
				return nil, cerr
			}
			return nil, context.Canceled
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return acc.Response(), nil
}

// runTools executes a batch of tool calls and returns tool-result messages in
// call order along with the raw call results. EventToolResult and the messages
// carry the bounded result.
func (a *Agent) runTools(ctx context.Context, rc *RunContext, reg *ToolRegistry, calls []ToolCall, truncatedByLength bool, emit emitFunc) ([]Message, []ToolCallResult, error) {
	mws := a.middleware
	if a.cfg.toolTimeout > 0 {
		// Innermost, so approval waits do not count against the tool timeout.
		mws = append(append([]ToolMiddleware(nil), mws...), TimeoutMiddleware(a.cfg.toolTimeout))
	}
	exec := ChainToolMiddleware(func(ctx context.Context, call ToolCall) (ToolResult, error) {
		t, ok := reg.Get(call.Name)
		if !ok {
			return ErrorResult(fmt.Sprintf("Error: unknown tool %q", call.Name)), nil
		}
		return t.Call(ctx, call.Arguments)
	}, mws...)

	pipeline := func(ctx context.Context, _ int, call ToolCall) (ToolCall, ToolResult, error) {
		return a.handleCall(ctx, rc, reg, call, truncatedByLength, exec, emit)
	}
	isSeq := func(name string) bool {
		t, ok := reg.Get(name)
		return ok && t.Spec().Annotations.Sequential
	}
	ex := ToolExecutor{MaxParallel: a.cfg.maxParallel}
	results := ex.runIndexed(ctx, calls, isSeq, pipeline, func(i int, cr *ToolCallResult) {
		content, truncated := truncateParts(cr.Result.Content, a.toolOutputLimit(reg, cr.Call.Name))
		cr.Result.Content = content
		cr.Result.Truncated = truncated
		call, res := cr.Call, cr.Result
		emit(Event{Type: EventToolResult, ToolCall: &call, ToolIndex: i, ToolResult: &res, Duration: cr.Duration})
	})

	batchErr := a.hooks.AfterToolBatch(ctx, rc, results)

	msgs := make([]Message, len(results))
	for i, cr := range results {
		content := cr.Result.Content
		if len(content) == 0 {
			content = []Part{TextPart("(no output)")}
		}
		msgs[i] = ToolResultMessage(calls[i].ID, calls[i].Name, content, cr.Result.IsError)
	}
	return msgs, results, batchErr
}

// toolOutputLimit resolves the model-facing output limit for one tool.
func (a *Agent) toolOutputLimit(reg *ToolRegistry, name string) int {
	limit := a.cfg.maxToolOutput
	if t, ok := reg.Get(name); ok {
		if n := t.Spec().MaxOutput; n > 0 {
			limit = n
		}
	}
	return limit
}

// emitBudgetToolResults builds and emits error tool results for calls that
// were not executed because the tool-call budget was exhausted. Every call gets
// a result so the assistant tool-use block stays valid.
func emitBudgetToolResults(calls []ToolCall, limit BudgetLimit, emit emitFunc, ready bool) []Message {
	text := fmt.Sprintf("Error: tool budget exceeded (%s)", limit)
	msgs := make([]Message, len(calls))
	for i, call := range calls {
		if ready {
			emit(Event{Type: EventToolCallReady, ToolCall: &call, ToolIndex: i})
		}
		res := ErrorResult(text)
		msgs[i] = ToolResultMessage(call.ID, call.Name, res.Content, true)
		emit(Event{Type: EventToolResult, ToolCall: &call, ToolIndex: i, ToolResult: &res})
	}
	return msgs
}

// truncateParts returns a bounded, sanitized copy of the text parts of a tool result.
func truncateParts(parts []Part, limit int) ([]Part, bool) {
	if len(parts) == 0 {
		return nil, false
	}
	out := make([]Part, 0, len(parts))
	truncated := false
	remaining := limit
	for _, p := range parts {
		if p.Type == PartText {
			p.Text = sanitizeSystemReminderTags(p.Text)
			if limit > 0 {
				if remaining <= 0 {
					if !truncated {
						out = append(out, TextPart("...[output truncated]"))
					}
					truncated = true
					continue
				}
				if len(p.Text) > remaining {
					origLen := len(p.Text)
					p.Text = fmt.Sprintf("%s\n...[output truncated from %d bytes]", utf8util.TruncateString(p.Text, remaining), origLen)
					remaining = 0
					truncated = true
				} else {
					remaining -= len(p.Text)
				}
			}
		}
		out = append(out, p)
	}
	return out, truncated
}

func (a *Agent) checkPolicy(ctx context.Context, spec ToolSpec, call ToolCall) PolicyDecision {
	return a.cfg.policy.Check(ctx, spec, call)
}

// handleCall applies validation, hooks, permission policy, and middleware to a
// single call. Hook rewrites (BeforeTool) are applied first, followed by policy
// evaluation on final arguments.
func (a *Agent) handleCall(ctx context.Context, rc *RunContext, reg *ToolRegistry, call ToolCall, truncatedByLength bool, exec ToolHandler, emit emitFunc) (ToolCall, ToolResult, error) {
	t, ok := reg.Get(call.Name)
	if !ok {
		var names []string
		for _, s := range reg.Specs() {
			names = append(names, s.Name)
		}
		return call, ErrorResult(fmt.Sprintf("Error: unknown tool %q. Available tools: %s", call.Name, strings.Join(names, ", "))), nil
	}
	if !json.Valid(call.Arguments) {
		if truncatedByLength {
			return call, ErrorResult(fmt.Sprintf("Error: arguments for %s are not valid JSON (response was truncated by max output token limit; retry with smaller arguments): %s", call.Name, call.Arguments)), nil
		}
		return call, ErrorResult(fmt.Sprintf("Error: arguments for %s are not valid JSON: %s", call.Name, call.Arguments)), nil
	}
	spec := t.Spec()

	// 1. Apply BeforeTool hook rewrites first so policy evaluates final arguments.
	origName := call.Name
	origArgs := call.Arguments
	d, err := a.hooks.BeforeTool(ctx, rc, &call)
	if err != nil {
		return call, ToolResult{}, err
	}
	switch d.Action {
	case HookDeny:
		reason := d.Reason
		if reason == "" {
			reason = "blocked by hook"
		}
		return call, ErrorResult("Error: tool call blocked: " + reason), nil
	case HookOverride:
		res := d.Result
		if err := a.hooks.AfterTool(ctx, rc, call, &res); err != nil {
			return call, res, err
		}
		return call, res, nil
	}

	if call.Name != origName {
		var newOk bool
		t, newOk = reg.Get(call.Name)
		if !newOk {
			return call, ErrorResult(fmt.Sprintf("Error: hook changed tool name to unknown tool %q", call.Name)), nil
		}
		spec = t.Spec()
	}

	if !bytes.Equal(call.Arguments, origArgs) {
		if !json.Valid(call.Arguments) {
			return call, ErrorResult(fmt.Sprintf("Error: hook rewrote arguments for %s to invalid JSON: %s", call.Name, call.Arguments)), nil
		}
		slog.Info("tool call arguments rewritten by BeforeTool", "tool", call.Name, "from", redactSecrets(origArgs), "to", redactSecrets(call.Arguments))
		rewrittenCall := call
		emit(Event{
			Type:         EventToolCallRewritten,
			ToolCall:     &rewrittenCall,
			OriginalArgs: origArgs,
			Text:         fmt.Sprintf("BeforeTool rewrote arguments for %s from %s to %s", call.Name, redactSecrets(origArgs), redactSecrets(call.Arguments)),
		})
	}

	// 2. Evaluate permission policy on the final arguments.
	dec := a.checkPolicy(ctx, spec, call)

	switch dec {
	case PolicyDeny:
		a.hooks.PermissionDenied(ctx, rc, call, "denied by policy")
		return call, ErrorResult("Error: this tool call was denied by policy."), nil
	case PolicyAsk:
		req := ApprovalRequest{AgentName: a.cfg.name, Spec: spec, Call: call}
		hookDec, decErr := a.hooks.PermissionRequest(ctx, rc, req)
		if decErr != nil {
			return call, ToolResult{}, decErr
		}
		var approved bool
		if hookDec.Handled {
			approved = hookDec.Approved
			if len(hookDec.UpdatedArguments) > 0 && !bytes.Equal(hookDec.UpdatedArguments, call.Arguments) {
				reqArgs := call.Arguments
				call.Arguments = hookDec.UpdatedArguments
				if !json.Valid(call.Arguments) {
					return call, ErrorResult(fmt.Sprintf("Error: OnPermissionRequest rewrote arguments for %s to invalid JSON: %s", call.Name, call.Arguments)), nil
				}
				slog.Info("tool call arguments rewritten by OnPermissionRequest", "tool", call.Name, "from", redactSecrets(reqArgs), "to", redactSecrets(call.Arguments))
				rewrittenCall := call
				emit(Event{
					Type:         EventToolCallRewritten,
					ToolCall:     &rewrittenCall,
					OriginalArgs: reqArgs,
					Text:         fmt.Sprintf("OnPermissionRequest rewrote arguments for %s from %s to %s", call.Name, redactSecrets(reqArgs), redactSecrets(call.Arguments)),
				})

				// Re-evaluate policy on updated arguments.
				newDec := a.checkPolicy(ctx, spec, call)
				if newDec == PolicyDeny {
					a.hooks.PermissionDenied(ctx, rc, call, "denied by policy after argument rewrite")
					return call, ErrorResult("Error: this tool call was denied by policy after argument rewrite."), nil
				}
				if newDec == PolicyAsk && !approved {
					a.hooks.PermissionDenied(ctx, rc, call, "denied by policy")
					return call, ErrorResult("Error: this tool call was denied by policy."), nil
				}
			}
		} else {
			var err error
			approved, err = a.askApproval(ctx, spec, call, emit)
			if err != nil {
				return call, ToolResult{}, fmt.Errorf("approval failed: %w", err)
			}
		}
		if !approved {
			a.hooks.PermissionDenied(ctx, rc, call, "denied by user")
			return call, ErrorResult("Error: the user denied this tool call."), nil
		}
	}

	// 3. Execute tool handler with approved final arguments.
	res, err := exec(ctx, call)
	if err != nil {
		if ferr := a.hooks.ToolFailure(ctx, rc, call, err); ferr != nil {
			return call, res, ferr
		}
		return call, res, err
	}
	if err := a.hooks.AfterTool(ctx, rc, call, &res); err != nil {
		return call, res, err
	}
	return call, res, nil
}

func (a *Agent) askApproval(ctx context.Context, spec ToolSpec, call ToolCall, emit emitFunc) (bool, error) {
	if a.cfg.approver == nil {
		return false, nil
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	req := ApprovalRequest{AgentName: a.cfg.name, Spec: spec, Call: call}
	emit(Event{Type: EventApprovalRequested, ToolCall: &call, Approval: &req})
	return a.cfg.approver.Approve(ctx, req)
}

var systemReminderRegex = regexp.MustCompile(`(?i)<\s*(/?)\s*system-reminder(\s*[^>]*)>`)

// sanitizeSystemReminderTags escapes literal <system-reminder> tags in untrusted
// user or tool content so they cannot spoof framework system reminders.
func sanitizeSystemReminderTags(s string) string {
	if !strings.Contains(strings.ToLower(s), "system-reminder") {
		return s
	}
	return systemReminderRegex.ReplaceAllString(s, "&lt;$1system-reminder$2&gt;")
}

// redactSecrets masks sensitive fields recursively in JSON arguments before logging.
func redactSecrets(raw json.RawMessage) string {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return string(raw)
	}
	if !redactValue(v) {
		return string(raw)
	}
	b, err := json.Marshal(v)
	if err != nil {
		return string(raw)
	}
	return string(b)
}

func redactValue(v any) bool {
	switch x := v.(type) {
	case map[string]any:
		redacted := false
		for k, val := range x {
			if isSensitiveKey(k) {
				x[k] = "[REDACTED]"
				redacted = true
				continue
			}
			if redactValue(val) {
				redacted = true
			}
		}
		return redacted
	case []any:
		redacted := false
		for _, item := range x {
			if redactValue(item) {
				redacted = true
			}
		}
		return redacted
	default:
		return false
	}
}

func isSensitiveKey(k string) bool {
	lower := strings.ToLower(k)
	return strings.Contains(lower, "password") || strings.Contains(lower, "secret") ||
		strings.Contains(lower, "token") || strings.Contains(lower, "api_key") ||
		strings.Contains(lower, "apikey") || strings.Contains(lower, "authorization") ||
		strings.Contains(lower, "credential") || strings.Contains(lower, "private_key")
}

// terminalStopReason maps a run error to a stop reason. Explicit terminal
// reasons set by the loop are preserved when there is no error.
func terminalStopReason(err error, current StopReason) StopReason {
	if err == nil {
		if current == "" {
			return StopEnd
		}
		return current
	}
	switch {
	case errors.Is(err, ErrBudgetExceeded):
		return StopBudgetExceeded
	case errors.Is(err, ErrModelTimeout):
		return StopTimeout
	case errors.Is(err, ErrMaxTurns):
		return StopMaxTurns
	case errors.Is(err, ErrLoopDetected):
		return StopLoopDetected
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return StopCanceled
	default:
		return StopError
	}
}

func recoverHookPanic(fn func()) (panicErr error) {
	defer func() {
		if r := recover(); r != nil {
			panicErr = fmt.Errorf("agent: hook panic recovered: %v\n%s", r, debug.Stack())
		}
	}()
	fn()
	return nil
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
