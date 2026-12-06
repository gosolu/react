package react

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type nested struct {
	Tags []string `json:"tags,omitempty"`
}

type sample struct {
	Name   string            `json:"name" desc:"the name"`
	Count  int               `json:"count,omitempty"`
	Ratio  *float64          `json:"ratio"`
	Mode   string            `json:"mode" enum:"fast,slow"`
	Level  int               `json:"level" enum:"1,2"`
	Meta   map[string]string `json:"meta" required:"false"`
	Nested nested            `json:"nested"`
	Self   *sample           `json:"self,omitempty"`
	Skip   string            `json:"-"`
}

func TestSchema(t *testing.T) {
	var s map[string]any
	if err := json.Unmarshal(SchemaFor[sample](), &s); err != nil {
		t.Fatal(err)
	}
	props := s["properties"].(map[string]any)
	if len(props) != 8 {
		t.Fatalf("props = %v", props)
	}
	if props["name"].(map[string]any)["description"] != "the name" {
		t.Fatal("desc missing")
	}
	if props["level"].(map[string]any)["enum"].([]any)[0] != float64(1) {
		t.Fatal("int enum")
	}
	if props["ratio"].(map[string]any)["type"] != "number" {
		t.Fatal("ratio")
	}
	req := s["required"].([]any)
	got := map[string]bool{}
	for _, r := range req {
		got[r.(string)] = true
	}
	for _, want := range []string{"name", "mode", "level", "nested"} {
		if !got[want] {
			t.Fatalf("missing required %s in %v", want, req)
		}
	}
	for _, not := range []string{"count", "ratio", "meta", "self"} {
		if got[not] {
			t.Fatalf("%s should be optional", not)
		}
	}
}

type addIn struct{ A, B int }

func TestTypedTool(t *testing.T) {
	add := NewTool("add", "add", func(_ context.Context, in addIn) (int, error) { return in.A + in.B, nil })
	r, err := add.Call(context.Background(), json.RawMessage(`{"A":2,"B":3}`))
	if err != nil || r.Text() != "5" {
		t.Fatalf("%v %v", r, err)
	}
	r, _ = add.Call(context.Background(), json.RawMessage(`{"A":"x"}`))
	if !r.IsError {
		t.Fatal("expected invalid-arg error result")
	}
}

func TestRegistry(t *testing.T) {
	r := NewToolRegistry()
	tl := NewRawTool(ToolSpec{Name: "a"}, nil)
	if err := r.Register(tl); err != nil {
		t.Fatal(err)
	}
	if r.Register(tl) == nil {
		t.Fatal("dup allowed")
	}
	if r.Register(NewRawTool(ToolSpec{Name: "bad name"}, nil)) == nil {
		t.Fatal("bad name allowed")
	}
}

func TestExecutorParallelOrderAndErrors(t *testing.T) {
	var running, peak atomic.Int32
	h := func(ctx context.Context, c ToolCall) (ToolResult, error) {
		n := running.Add(1)
		defer running.Add(-1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		switch c.Name {
		case "panic":
			panic("boom")
		case "fail":
			return ToolResult{}, errors.New("nope")
		case "slow":
			select {
			case <-time.After(time.Second):
			case <-ctx.Done():
				return ToolResult{}, ctx.Err()
			}
		case "seq":
			if running.Load() != 1 {
				return ErrorResult("not alone"), nil
			}
		}
		time.Sleep(50 * time.Millisecond)
		return TextResult(c.ID), nil
	}
	calls := []ToolCall{{ID: "1", Name: "ok"}, {ID: "2", Name: "ok"}, {ID: "3", Name: "panic"}, {ID: "4", Name: "fail"}, {ID: "5", Name: "seq"}, {ID: "6", Name: "slow"}}
	ex := ToolExecutor{MaxParallel: 4, Timeout: 200 * time.Millisecond}
	var done atomic.Int32
	start := time.Now()
	res := ex.Run(context.Background(), calls, func(n string) bool { return n == "seq" }, h, func(int, *ToolCallResult) { done.Add(1) })
	if time.Since(start) > 600*time.Millisecond {
		t.Fatalf("too slow: %v", time.Since(start))
	}
	if done.Load() != 6 || peak.Load() < 2 {
		t.Fatalf("done=%d peak=%d", done.Load(), peak.Load())
	}
	if res[0].Result.Text() != "1" || res[1].Result.Text() != "2" {
		t.Fatal("order")
	}
	if !res[2].Result.IsError || !strings.Contains(res[2].Result.Text(), "panicked") {
		t.Fatal("panic not converted")
	}
	if !res[3].Result.IsError || res[3].Err == nil {
		t.Fatal("error not converted")
	}
	if res[4].Result.IsError {
		t.Fatal("sequential tool ran concurrently")
	}
	if !res[5].Result.IsError || !strings.Contains(res[5].Result.Text(), "timed out") {
		t.Fatalf("timeout: %v", res[5].Result.Text())
	}
}

func TestToolExecutorOnDoneMutatesStoredResult(t *testing.T) {
	h := func(context.Context, ToolCall) (ToolResult, error) {
		return TextResult("original"), nil
	}
	var calls int
	res := (ToolExecutor{}).Run(
		context.Background(),
		[]ToolCall{{ID: "1", Name: "x"}},
		nil,
		h,
		func(_ int, cr *ToolCallResult) {
			calls++
			cr.Result.Content = []Part{TextPart("changed")}
			cr.Result.Truncated = true
		},
	)
	if calls != 1 {
		t.Fatalf("onDone calls = %d, want 1", calls)
	}
	if got := res[0].Result.Text(); got != "changed" {
		t.Fatalf("stored result = %q, want changed", got)
	}
	if !res[0].Result.Truncated {
		t.Fatal("stored Truncated flag was not mutated")
	}
}

type embedA struct {
	*embedB
	FieldA string `json:"field_a"`
}

type embedB struct {
	*embedA
	FieldB int `json:"field_b"`
}

func TestSchemaMutuallyRecursiveEmbeddedStructs(t *testing.T) {
	raw := SchemaFor[embedA]()
	var s map[string]any
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatalf("invalid schema JSON: %v", err)
	}
	props, ok := s["properties"].(map[string]any)
	if !ok {
		t.Fatalf("missing properties: %v", s)
	}
	if props["field_a"] == nil || props["field_b"] == nil {
		t.Fatalf("expected both field_a and field_b in flattened schema, got: %v", props)
	}
}

func TestExecutorSemaphoreCancellationAndUncooperativeTool(t *testing.T) {
	t.Run("cancelled context aborts waiting semaphore callers", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		var executed atomic.Int32
		started := make(chan struct{})
		release := make(chan struct{})
		defer close(release)

		h := func(ctx context.Context, c ToolCall) (ToolResult, error) {
			n := executed.Add(1)
			if n == 1 {
				close(started)
				select {
				case <-release:
				case <-ctx.Done():
					return ToolResult{}, ctx.Err()
				}
			}
			return TextResult("ok"), nil
		}

		go func() {
			<-started
			// Cancel while call 1 holds the only semaphore slot and calls 2..4 are waiting.
			time.Sleep(15 * time.Millisecond)
			cancel()
		}()

		calls := []ToolCall{
			{ID: "1", Name: "t"},
			{ID: "2", Name: "t"},
			{ID: "3", Name: "t"},
			{ID: "4", Name: "t"},
		}
		ex := ToolExecutor{MaxParallel: 1}
		res := ex.Run(ctx, calls, nil, h, nil)
		if got := executed.Load(); got != 1 {
			t.Fatalf("expected only 1 tool call to execute before cancellation, got %d", got)
		}
		for i, r := range res {
			if !r.Result.IsError || r.Err == nil {
				t.Fatalf("call %d expected canceled error result, got %+v", i, r)
			}
		}
	})

	t.Run("uncooperative tool does not deadlock executor", func(t *testing.T) {
		blockForever := make(chan struct{})
		defer close(blockForever)

		h := func(_ context.Context, c ToolCall) (ToolResult, error) {
			<-blockForever // completely ignores ctx.Done()
			return TextResult("unreachable"), nil
		}

		ex := ToolExecutor{MaxParallel: 1, Timeout: 30 * time.Millisecond}
		start := time.Now()
		res := ex.Run(context.Background(), []ToolCall{{ID: "1", Name: "hung"}}, nil, h, nil)
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("executor blocked too long on uncooperative tool: %v", elapsed)
		}
		if !res[0].Result.IsError || !strings.Contains(res[0].Result.Text(), "timed out") {
			t.Fatalf("expected timeout error result, got: %+v", res[0])
		}
	})
}

func TestSchemaEmbeddedShadowingPointerAndBoolEnum(t *testing.T) {
	type Base struct {
		ID   string `json:"id"`
		From string `json:"from"`
	}
	type OptBase struct {
		Extra string `json:"extra"`
	}
	type Outer struct {
		Base
		*OptBase
		ID   int  `json:"id"` // shadows Base.ID
		Flag bool `json:"flag" enum:"true,false"`
	}

	if string(Schema(nil)) != "{}" {
		t.Fatalf("Schema(nil) = %s, want {}", string(Schema(nil)))
	}

	var s map[string]any
	if err := json.Unmarshal(SchemaFor[Outer](), &s); err != nil {
		t.Fatal(err)
	}
	props := s["properties"].(map[string]any)
	if props["id"].(map[string]any)["type"] != "integer" {
		t.Fatalf("outer ID should shadow Base.ID, got %+v", props["id"])
	}
	flagEnum := props["flag"].(map[string]any)["enum"].([]any)
	if len(flagEnum) != 2 || flagEnum[0] != true || flagEnum[1] != false {
		t.Fatalf("expected boolean enum [true false], got %+v", flagEnum)
	}

	req := s["required"].([]any)
	seen := map[string]int{}
	for _, r := range req {
		seen[r.(string)]++
	}
	if seen["id"] != 1 {
		t.Fatalf("expected unique 'id' in required, got %v", req)
	}
	if seen["from"] != 1 || seen["flag"] != 1 {
		t.Fatalf("expected 'from' and 'flag' required, got %v", req)
	}
	if seen["extra"] != 0 {
		t.Fatalf("pointer-embedded field 'extra' should be optional, got required=%v", req)
	}
}

func TestTimeoutAndTruncateMiddlewareEdgeCases(t *testing.T) {
	// TimeoutMiddleware must unblock uncooperative tool
	block := make(chan struct{})
	defer close(block)
	hung := TimeoutMiddleware(30 * time.Millisecond)(func(context.Context, ToolCall) (ToolResult, error) {
		<-block
		return TextResult("never"), nil
	})
	start := time.Now()
	_, err := hung(context.Background(), ToolCall{ID: "1", Name: "hung"})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded, got %v", err)
	}
	if time.Since(start) > 500*time.Millisecond {
		t.Fatalf("TimeoutMiddleware blocked too long: %v", time.Since(start))
	}

	// TruncateMiddleware(0) is a no-op; positive limit sets Truncated without mutating input
	origParts := []Part{TextPart("abcdefghij")}
	noopRes, err := TruncateMiddleware(0)(func(context.Context, ToolCall) (ToolResult, error) {
		return ToolResult{Content: origParts}, nil
	})(context.Background(), ToolCall{})
	if err != nil || noopRes.Text() != "abcdefghij" || noopRes.Truncated {
		t.Fatalf("TruncateMiddleware(0) = %+v, err=%v", noopRes, err)
	}

	truncRes, err := TruncateMiddleware(4)(func(context.Context, ToolCall) (ToolResult, error) {
		return ToolResult{Content: origParts}, nil
	})(context.Background(), ToolCall{})
	if err != nil || !truncRes.Truncated || origParts[0].Text != "abcdefghij" {
		t.Fatalf("TruncateMiddleware(4) mutated original or missed Truncated: res=%+v orig=%q", truncRes, origParts[0].Text)
	}

	// Nil tool / nil handler safety
	if err := NewToolRegistry().Register(nil); err == nil {
		t.Fatal("expected error registering nil tool")
	}
	if _, err := NewRawTool(ToolSpec{Name: "nilfn"}, nil).Call(context.Background(), nil); err == nil {
		t.Fatal("expected error calling nil raw tool handler")
	}
	if _, err := NewTool[struct{}, string]("nilfn", "d", nil).Call(context.Background(), nil); err == nil {
		t.Fatal("expected error calling nil typed tool handler")
	}
}

func TestToolHelpersRegistryMiddlewareExecutorAndSchemaEdgeCases(t *testing.T) {
	t.Run("Tool options and toResult variants", func(t *testing.T) {
		customSchema := json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`)
		tl := NewTool("opt_tool", "desc",
			func(context.Context, struct{}) ([]Part, error) { return []Part{TextPart("part")}, nil },
			WithToolAnnotations(ToolAnnotations{ReadOnly: true}),
			Sequential(),
			WithToolSchema(customSchema),
		)
		spec := tl.Spec()
		if !spec.Annotations.ReadOnly || !spec.Annotations.Sequential || string(spec.InputSchema) != string(customSchema) {
			t.Fatalf("unexpected spec: %+v", spec)
		}
		res, err := tl.Call(context.Background(), json.RawMessage(`{}`))
		if err != nil || res.Text() != "part" {
			t.Fatalf("[]Part result mismatch: %+v %v", res, err)
		}

		// *ToolResult (nil and non-nil), nil interface, unmarshalable output
		var nilPtr *ToolResult
		if r, err := toResult(nilPtr); err != nil || len(r.Content) != 0 {
			t.Fatalf("nil *ToolResult: %+v %v", r, err)
		}
		tr := TextResult("ptr")
		if r, err := toResult(&tr); err != nil || r.Text() != "ptr" {
			t.Fatalf("*ToolResult: %+v %v", r, err)
		}
		if r, err := toResult(nil); err != nil || len(r.Content) != 0 {
			t.Fatalf("nil: %+v %v", r, err)
		}
		if _, err := toResult(make(chan int)); err == nil {
			t.Fatal("expected marshal error for chan int")
		}
	})

	t.Run("ToolRegistry NewToolRegistry, Len, zero-value Register, duplicate panic", func(t *testing.T) {
		t1 := NewTool("a", "a", func(context.Context, struct{}) (string, error) { return "", nil })
		reg := NewToolRegistry(t1)
		if reg.Len() != 1 {
			t.Fatalf("Len() = %d", reg.Len())
		}
		var zero ToolRegistry
		if err := zero.Register(t1); err != nil || zero.Len() != 1 {
			t.Fatalf("zero Register failed: %v %d", err, zero.Len())
		}
		defer func() {
			if recover() == nil {
				t.Fatal("expected NewToolRegistry to panic on duplicate tool")
			}
		}()
		NewToolRegistry(t1, t1)
	})

	t.Run("TimeoutMiddleware and TruncateMiddleware edge cases", func(t *testing.T) {
		// TimeoutMiddleware(<=0) is a no-op
		noop := TimeoutMiddleware(0)(func(context.Context, ToolCall) (ToolResult, error) {
			return TextResult("ok"), nil
		})
		if r, err := noop(context.Background(), ToolCall{}); err != nil || r.Text() != "ok" {
			t.Fatalf("noop timeout: %+v %v", r, err)
		}

		// TimeoutMiddleware propagates panic from inner goroutine
		panicker := TimeoutMiddleware(time.Second)(func(context.Context, ToolCall) (ToolResult, error) {
			panic("inner boom")
		})
		func() {
			defer func() {
				if r := recover(); r != "inner boom" {
					t.Fatalf("expected re-panicked 'inner boom', got %v", r)
				}
			}()
			_, _ = panicker(context.Background(), ToolCall{})
		}()

		// TruncateMiddleware empty content passthrough
		empty := TruncateMiddleware(10)(func(context.Context, ToolCall) (ToolResult, error) {
			return ToolResult{}, nil
		})
		if r, err := empty(context.Background(), ToolCall{}); err != nil || len(r.Content) != 0 {
			t.Fatalf("empty truncate: %+v %v", r, err)
		}
	})

	t.Run("ToolExecutor canceled context before parallel and sequential calls with onDone", func(t *testing.T) {
		cctx, cancel := context.WithCancel(context.Background())
		cancel()
		var doneCount int
		ex := ToolExecutor{MaxParallel: 2}
		results := ex.Run(
			cctx,
			[]ToolCall{{ID: "1", Name: "p"}, {ID: "2", Name: "seq"}},
			func(name string) bool { return name == "seq" },
			func(context.Context, ToolCall) (ToolResult, error) { return TextResult("ok"), nil },
			func(int, *ToolCallResult) { doneCount++ },
		)
		if doneCount != 2 || !results[0].Result.IsError || !results[1].Result.IsError {
			t.Fatalf("unexpected canceled executor results: done=%d results=%+v", doneCount, results)
		}

		// Canceled while waiting for previous parallel call before sequential call
		cctx2, cancel2 := context.WithCancel(context.Background())
		results2 := ex.Run(
			cctx2,
			[]ToolCall{{ID: "1", Name: "p"}, {ID: "2", Name: "seq"}},
			func(name string) bool { return name == "seq" },
			func(_ context.Context, c ToolCall) (ToolResult, error) {
				cancel2()
				return TextResult("ok"), nil
			},
			nil,
		)
		if !results2[1].Result.IsError {
			t.Fatalf("expected sequential call canceled after parallel canceled ctx: %+v", results2)
		}
	})

	t.Run("Schema edge cases: nil, time.Time, json.RawMessage, []byte, unexported, required:true, float/bool enums", func(t *testing.T) {
		if got := string(Schema(nil)); got != "{}" {
			t.Fatalf("Schema(nil) = %q", got)
		}
		if got := string(Schema(reflect.TypeFor[json.RawMessage]())); !strings.Contains(got, `"type":"object"`) {
			t.Fatalf("Schema(RawMessage) = %q", got)
		}
		type extraSchema struct {
			hidden string          // unexported
			When   time.Time       `json:"when"`
			Raw    json.RawMessage `json:"raw"`
			Blob   []byte          `json:"blob"`
			Rate   float64         `json:"rate,omitempty" enum:"0.5,1.5" required:"true"`
			Flag   bool            `json:"flag" enum:"true,false"`
		}
		_ = extraSchema{hidden: "x"}
		var s map[string]any
		if err := json.Unmarshal(SchemaFor[extraSchema](), &s); err != nil {
			t.Fatal(err)
		}
		props := s["properties"].(map[string]any)
		if _, hasHidden := props["hidden"]; hasHidden {
			t.Fatal("unexported field should not be in schema")
		}
		if props["when"].(map[string]any)["format"] != "date-time" {
			t.Fatalf("when schema = %+v", props["when"])
		}
		if props["blob"].(map[string]any)["contentEncoding"] != "base64" {
			t.Fatalf("blob schema = %+v", props["blob"])
		}
		if rateEnum := props["rate"].(map[string]any)["enum"].([]any); len(rateEnum) != 2 || rateEnum[0] != 0.5 {
			t.Fatalf("rate enum = %+v", rateEnum)
		}
		if flagEnum := props["flag"].(map[string]any)["enum"].([]any); len(flagEnum) != 2 || flagEnum[0] != true {
			t.Fatalf("flag enum = %+v", flagEnum)
		}
	})
}

func TestSchemaRecursiveSliceAndMapTypes(t *testing.T) {
	type RecursiveMap map[string]RecursiveMap
	type RecursiveSlice []RecursiveSlice
	type Container struct {
		Tree  RecursiveMap   `json:"tree"`
		Nodes RecursiveSlice `json:"nodes"`
		Fixed [4]byte        `json:"fixed"`
	}

	raw := SchemaFor[Container]()
	var s map[string]any
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatalf("invalid schema JSON: %v", err)
	}
	props := s["properties"].(map[string]any)
	if props["tree"].(map[string]any)["type"] != "object" {
		t.Fatalf("expected object schema for recursive map, got %+v", props["tree"])
	}
	if props["nodes"].(map[string]any)["type"] != "array" {
		t.Fatalf("expected array schema for recursive slice, got %+v", props["nodes"])
	}
	if props["fixed"].(map[string]any)["type"] != "array" {
		t.Fatalf("expected array schema for [4]byte fixed array, got %+v", props["fixed"])
	}
}
