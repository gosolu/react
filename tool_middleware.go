package react

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/gosolu/react/pkg/utf8util"
)

// ToolHandler executes a tool call.
type ToolHandler func(ctx context.Context, call ToolCall) (ToolResult, error)

// ToolMiddleware wraps a ToolHandler.
type ToolMiddleware func(next ToolHandler) ToolHandler

// ChainToolMiddleware wraps h with mws; the first middleware is the outermost.
func ChainToolMiddleware(h ToolHandler, mws ...ToolMiddleware) ToolHandler {
	for _, mw := range slices.Backward(mws) {
		h = mw(h)
	}
	return h
}

// TimeoutMiddleware bounds every call to d. If d <= 0, it is a no-op.
// Calls run in a goroutine so unresponsive tools cannot block past the deadline.
func TimeoutMiddleware(d time.Duration) ToolMiddleware {
	if d <= 0 {
		return func(next ToolHandler) ToolHandler { return next }
	}
	return func(next ToolHandler) ToolHandler {
		return func(ctx context.Context, call ToolCall) (ToolResult, error) {
			tctx, cancel := context.WithTimeout(ctx, d)
			defer cancel()

			type outcome struct {
				res   ToolResult
				err   error
				panic any
			}
			done := make(chan outcome, 1)
			go func() {
				var o outcome
				defer func() {
					if r := recover(); r != nil {
						o.panic = r
					}
					done <- o
				}()
				o.res, o.err = next(tctx, call)
			}()

			select {
			case o := <-done:
				if o.panic != nil {
					panic(o.panic)
				}
				return o.res, o.err
			case <-tctx.Done():
				return ToolResult{}, tctx.Err()
			}
		}
	}
}

// TruncateMiddleware caps each text part of a result at maxBytes.
// If maxBytes <= 0, it is a no-op.
func TruncateMiddleware(maxBytes int) ToolMiddleware {
	if maxBytes <= 0 {
		return func(next ToolHandler) ToolHandler { return next }
	}
	return func(next ToolHandler) ToolHandler {
		return func(ctx context.Context, call ToolCall) (ToolResult, error) {
			res, err := next(ctx, call)
			if len(res.Content) == 0 {
				return res, err
			}
			var cloned []Part
			for i, p := range res.Content {
				if p.Type == PartText && len(p.Text) > maxBytes {
					if cloned == nil {
						cloned = append([]Part(nil), res.Content...)
					}
					truncated := utf8util.TruncateString(p.Text, maxBytes)
					cloned[i].Text = fmt.Sprintf("%s\n...[truncated %d bytes]", truncated, len(p.Text)-len(truncated))
					res.Truncated = true
				}
			}
			if cloned != nil {
				res.Content = cloned
			}
			return res, err
		}
	}
}
