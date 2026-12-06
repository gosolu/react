package react

import (
	"context"
	"fmt"
	"iter"
	"runtime/debug"
	"sync"
)

// Run executes the agent to completion using the provider's non-streaming
// API and returns the final result. sessionID selects the conversation in the
// memory store; an empty sessionID runs statelessly (see WithHistory).
//
// On ErrMaxTurns, ErrBudgetExceeded, or ErrModelTimeout the partial Result is
// returned alongside the error.
func (a *Agent) Run(ctx context.Context, sessionID, input string, opts ...RunOption) (*Result, error) {
	rcfg := newRunConfig(opts)
	return a.execute(ctx, sessionID, input, rcfg, false, func(Event) bool { return true })
}

// Stream executes the agent using the provider's streaming API and yields
// events as they happen. The final event of a successful run is EventRunEnd
// carrying the Result. If the run fails, a final EventError is yielded with
// the error. Breaking out of the loop cancels the run and waits for it to
// stop.
//
// Events from sub-agents are forwarded with their own Agent name and Depth>0.
func (a *Agent) Stream(ctx context.Context, sessionID, input string, opts ...RunOption) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		rcfg := newRunConfig(opts)

		ch := make(chan Event)
		done := make(chan struct{})
		var (
			chMu     sync.RWMutex
			chClosed bool
			runRes   *Result
			runErr   error
		)
		closeStream := func() {
			close(done)
			chMu.Lock()
			if !chClosed {
				chClosed = true
				close(ch)
			}
			chMu.Unlock()
		}
		sendEvent := func(ev Event) bool {
			chMu.RLock()
			defer chMu.RUnlock()
			if chClosed || ctx.Err() != nil {
				return false
			}
			select {
			case ch <- ev:
				return ctx.Err() == nil
			case <-done:
				return false
			case <-ctx.Done():
				return false
			}
		}
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer closeStream()
			defer func() {
				if r := recover(); r != nil {
					runErr = fmt.Errorf("agent: stream panic recovered: %v\n%s", r, debug.Stack())
				}
			}()
			runRes, runErr = a.execute(ctx, sessionID, input, rcfg, true, sendEvent)
		}()

		for ev := range ch {
			if !yield(ev, nil) {
				cancel()
				for range ch {
				}
				wg.Wait()
				return
			}
		}
		wg.Wait()
		if runErr != nil {
			errEv := Event{
				Type:  EventError,
				Agent: a.cfg.name,
				Depth: depthFrom(ctx),
				Err:   runErr,
			}
			if runRes != nil {
				errEv.RunID = runRes.RunID
				errEv.Turn = runRes.Turns
			}
			yield(errEv, runErr)
		}
	}
}

func newRunConfig(opts []RunOption) runConfig {
	var r runConfig
	for _, o := range opts {
		if o != nil {
			o(&r)
		}
	}
	return r
}
