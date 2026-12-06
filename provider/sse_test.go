package provider

import (
	"errors"
	"strings"
	"testing"
)

func TestReadSSE(t *testing.T) {
	in := ": comment\nevent: a\ndata: one\ndata: two\n\ndata: {\"x\":1}\n\ndata: [DONE]\n"
	var got []SSEEvent
	for ev, err := range ReadSSE(strings.NewReader(in)) {
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, ev)
	}
	if len(got) != 3 || got[0].Event != "a" || got[0].Data != "one\ntwo" || got[1].Data != `{"x":1}` || got[2].Data != "[DONE]" {
		t.Fatalf("%+v", got)
	}
}

func TestCheckSSEErrorErrorsArray(t *testing.T) {
	sse := SSEEvent{
		Data: `{"errors":[{"message":"quota exceeded","code":"RESOURCE_EXHAUSTED"}]}`,
	}
	err := CheckSSEError(sse, "test")
	if err == nil {
		t.Fatal("expected CheckSSEError to detect errors array")
	}
	if !strings.Contains(err.Error(), "quota exceeded") || !strings.Contains(err.Error(), "RESOURCE_EXHAUSTED") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestReadSSEAndCheckSSEErrorEdgeCases(t *testing.T) {
	// Scanner read error
	var gotErr error
	for _, err := range ReadSSE(errReader{err: errors.New("stream broken")}) {
		gotErr = err
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "stream broken") {
		t.Fatalf("expected scanner error, got %v", gotErr)
	}

	// CheckSSEError: errors[] without code
	if err := CheckSSEError(SSEEvent{Data: `{"errors":[{"message":"plain array err"}]}`}, "p"); err == nil || !strings.Contains(err.Error(), "plain array err") {
		t.Fatalf("unexpected errors[] error: %v", err)
	}
	// CheckSSEError: response.error.message
	if err := CheckSSEError(SSEEvent{Data: `{"response":{"error":{"message":"nested resp err"}}}`}, "p"); err == nil || !strings.Contains(err.Error(), "nested resp err") {
		t.Fatalf("unexpected response.error: %v", err)
	}
	// CheckSSEError: type == "error" without error object
	if err := CheckSSEError(SSEEvent{Event: "error", Data: `{"type":"error","detail":"oops"}`}, "p"); err == nil || !strings.Contains(err.Error(), "oops") {
		t.Fatalf("unexpected type=error: %v", err)
	}
	// CheckSSEError: numeric code in errors[] and string-valued error
	if err := CheckSSEError(SSEEvent{Data: `{"errors":[{"code":429,"message":"rate limited"}]}`}, "p"); err == nil || !strings.Contains(err.Error(), "rate limited") || !strings.Contains(err.Error(), "429") {
		t.Fatalf("expected numeric errors[].code detection, got %v", err)
	}
	if err := CheckSSEError(SSEEvent{Data: `{"error":"string failure"}`}, "p"); err == nil || !strings.Contains(err.Error(), "string failure") {
		t.Fatalf("expected string error detection, got %v", err)
	}
}
