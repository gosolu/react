package provider

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"strings"
)

// SSEEvent is a single server-sent event.
type SSEEvent struct {
	Event string
	Data  string
}

const maxSSEEventBytes = 16 * 1024 * 1024

// ReadSSE parses a text/event-stream body.
func ReadSSE(r io.Reader) iter.Seq2[SSEEvent, error] {
	return func(yield func(SSEEvent, error) bool) {
		sc := bufio.NewScanner(r)
		sc.Buffer(make([]byte, 64*1024), maxSSEEventBytes)
		var ev SSEEvent
		var data []string
		var eventBytes int
		flush := func() bool {
			if len(data) == 0 && ev.Event == "" {
				return true
			}
			ev.Data = strings.Join(data, "\n")
			ok := yield(ev, nil)
			ev, data, eventBytes = SSEEvent{}, nil, 0
			return ok
		}
		for sc.Scan() {
			line := sc.Text()
			if line == "" {
				if !flush() {
					return
				}
				continue
			}
			if strings.HasPrefix(line, ":") {
				continue // comment
			}
			field, value, _ := strings.Cut(line, ":")
			value = strings.TrimPrefix(value, " ")
			switch field {
			case "event":
				ev.Event = value
			case "data":
				eventBytes += len(value) + 1
				if eventBytes > maxSSEEventBytes {
					yield(SSEEvent{}, fmt.Errorf("sse: event exceeds %d bytes", maxSSEEventBytes))
					return
				}
				data = append(data, value)
			}
		}
		if err := sc.Err(); err != nil {
			yield(SSEEvent{}, err)
			return
		}
		flush()
	}
}

// CheckSSEError inspects an SSE event for mid-stream error payloads and returns
// a formatted error with prefix if found, or nil if the event is not an error.
func CheckSSEError(sse SSEEvent, prefix string) error {
	if sse.Event != "error" && !strings.Contains(sse.Data, `"error"`) && !strings.Contains(sse.Data, `"errors"`) {
		return nil
	}
	var payload struct {
		Type   string          `json:"type"`
		Error  json.RawMessage `json:"error"`
		Errors []struct {
			Message string `json:"message"`
			Code    any    `json:"code"`
		} `json:"errors"`
		Response *struct {
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
			} `json:"error"`
		} `json:"response"`
	}
	if json.Unmarshal([]byte(sse.Data), &payload) == nil {
		if len(payload.Error) > 0 {
			var errStr string
			if json.Unmarshal(payload.Error, &errStr) == nil && errStr != "" {
				return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, errStr), 0, sse.Data)
			}
			var errObj struct {
				Message string `json:"message"`
				Type    string `json:"type"`
				Code    any    `json:"code"`
			}
			if json.Unmarshal(payload.Error, &errObj) == nil && errObj.Message != "" {
				if errObj.Type != "" {
					return WrapClassifiedError(fmt.Errorf("%s: %s (%s)", prefix, errObj.Message, errObj.Type), 0, sse.Data)
				}
				if errObj.Code != nil && errObj.Code != "" && errObj.Code != float64(0) {
					return WrapClassifiedError(fmt.Errorf("%s: %s (code %v)", prefix, errObj.Message, errObj.Code), 0, sse.Data)
				}
				return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, errObj.Message), 0, sse.Data)
			}
		}
		if len(payload.Errors) > 0 && payload.Errors[0].Message != "" {
			if c := payload.Errors[0].Code; c != nil && c != "" && c != float64(0) {
				return WrapClassifiedError(fmt.Errorf("%s: %s (code %v)", prefix, payload.Errors[0].Message, c), 0, sse.Data)
			}
			return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, payload.Errors[0].Message), 0, sse.Data)
		}
		if payload.Response != nil && payload.Response.Error != nil && payload.Response.Error.Message != "" {
			return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, payload.Response.Error.Message), 0, sse.Data)
		}
		if payload.Type == "error" {
			return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, sse.Data), 0, sse.Data)
		}
	}
	if sse.Event == "error" {
		return WrapClassifiedError(fmt.Errorf("%s: %s", prefix, sse.Data), 0, sse.Data)
	}
	return nil
}
