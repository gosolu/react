package mock

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gosolu/react"
)

func TestMockProviderFullCoverage(t *testing.T) {
	// Call variants: string, json.RawMessage, struct, panic on unmarshalable
	cStr := Call("a", `{"x":1}`)
	cRaw := Call("b", json.RawMessage(`{"y":2}`))
	cStruct := Call("c", map[string]int{"z": 3})
	if cStr.Name != "a" || string(cRaw.Arguments) != `{"y":2}` || string(cStruct.Arguments) != `{"z":3}` {
		t.Fatalf("unexpected calls: %+v %+v %+v", cStr, cRaw, cStruct)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("expected Call to panic on unmarshalable value")
			}
		}()
		Call("bad", make(chan int))
	}()

	// Scripted Generate, Requests, Error, ErrExhausted, Name
	wantErr := errors.New("boom")
	p := New(
		ToolCalls("thinking", cStr),
		Text("hello world"),
		Error(wantErr),
	)
	if p.Name() != "mock" {
		t.Fatalf("Name() = %q", p.Name())
	}

	req := &react.Request{Messages: []react.Message{react.UserText("hi")}}
	r1, err := p.Generate(context.Background(), req)
	if err != nil || len(r1.Message.ToolCalls) != 1 {
		t.Fatalf("step 1: %+v %v", r1, err)
	}
	r2, err := p.Generate(context.Background(), req)
	if err != nil || r2.Message.Text() != "hello world" {
		t.Fatalf("step 2: %+v %v", r2, err)
	}
	if _, err := p.Generate(context.Background(), req); !errors.Is(err, wantErr) {
		t.Fatalf("step 3: expected wantErr, got %v", err)
	}
	if _, err := p.Generate(context.Background(), req); !errors.Is(err, ErrExhausted) {
		t.Fatalf("step 4: expected ErrExhausted, got %v", err)
	}
	if len(p.Requests()) != 4 {
		t.Fatalf("expected 4 recorded requests, got %d", len(p.Requests()))
	}

	// Context cancellation before Generate
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := p.Generate(cctx, req); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	// Stream: normal, custom ChunkSize, early break, mid-stream cancellation, error step, NewFunc
	pStream := New(Text("abcdefgh"), Error(wantErr))
	pStream.ChunkSize = 3
	var acc react.Accumulator
	for ev, err := range pStream.Stream(context.Background(), req) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}
	if acc.Response().Message.Text() != "abcdefgh" {
		t.Fatalf("streamed text = %q", acc.Response().Message.Text())
	}
	var gotSErr error
	for _, err := range pStream.Stream(context.Background(), req) {
		gotSErr = err
	}
	if !errors.Is(gotSErr, wantErr) {
		t.Fatalf("expected stream error wantErr, got %v", gotSErr)
	}

	// Mid-stream context cancel & early break
	pFunc := NewFunc(func(_ context.Context, _ *react.Request) (*react.Response, error) {
		return &react.Response{Message: react.AssistantText("1234567890"), StopReason: react.StopEnd}, nil
	})
	pFunc.ChunkSize = 2
	// Early break
	for range pFunc.Stream(context.Background(), req) {
		break
	}
	// Cancel during iteration
	sctx, scancel := context.WithCancel(context.Background())
	defer scancel()
	var cancelErr error
	for _, err := range pFunc.Stream(sctx, req) {
		if err != nil {
			cancelErr = err
			break
		}
		scancel()
	}
	if !errors.Is(cancelErr, context.Canceled) {
		t.Fatalf("expected context.Canceled mid-stream, got %v", cancelErr)
	}
}
