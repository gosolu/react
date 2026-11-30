package react

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"
)

func TestAgentValidateNil(t *testing.T) {
	var a *Agent
	if err := a.Validate(); err == nil || !strings.Contains(err.Error(), "nil") {
		t.Fatalf("expected nil agent error, got %v", err)
	}
}

func TestAgentValidateConfigBounds(t *testing.T) {
	nan := math.NaN()
	posInf := math.Inf(1)
	negInf := math.Inf(-1)

	tests := []struct {
		name    string
		opt     Option
		wantSub string
	}{
		{"maxTurns zero", WithMaxTurns(0), "max turns"},
		{"maxParallel negative", WithMaxParallelTools(-1), "max parallel"},
		{"maxDepth negative", WithMaxDepth(-1), "max depth"},
		{"maxTokens negative", WithMaxTokens(-5), "max tokens"},
		{"maxToolOutput negative", WithMaxToolOutput(-1), "max tool output"},
		{"contextBudget negative", WithContextManager(ContextWindow{}, -10), "context budget"},
		{"toolTimeout negative", WithToolTimeout(-time.Second), "tool timeout"},
		{"modelTimeout negative", WithModelTimeout(-time.Second), "model timeout"},
		{"temperature NaN", WithTemperature(nan), "temperature"},
		{"temperature +Inf", WithTemperature(posInf), "temperature"},
		{"temperature -Inf", WithTemperature(negInf), "temperature"},
		{"responseFormat unsupported", WithResponseFormat(ResponseFormat{Type: "xml"}), "unsupported response format"},
		{"responseFormat missing schema", WithResponseFormat(ResponseFormat{Type: "json_schema"}), "requires a schema"},
		{"responseFormat invalid schema", WithResponseFormat(ResponseFormat{Type: "json_schema", Schema: json.RawMessage("{bad")}), "invalid JSON schema"},
		{"summarizer nil provider", WithContextManager(&ContextSummarizer{}, 100), "summarizer provider"},
		{"budget negative model calls", WithBudget(BudgetLimits{MaxModelCalls: -1}), "max model calls"},
		{"budget negative tool calls", WithBudget(BudgetLimits{MaxToolCalls: -1}), "max tool calls"},
		{"budget negative request tokens", WithBudget(BudgetLimits{MaxRequestTokens: -1}), "max request tokens"},
		{"budget negative total tokens", WithBudget(BudgetLimits{MaxTotalTokens: -1}), "max total tokens"},
		{"budget negative wall time", WithBudget(BudgetLimits{MaxWallTime: -time.Second}), "max wall time"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(WithProvider(newStubProvider()), tc.opt)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %v", tc.wantSub, err)
			}
		})
	}
}

func TestValidateToolSpec(t *testing.T) {
	tests := []struct {
		name    string
		spec    ToolSpec
		wantSub string
	}{
		{
			name:    "empty name",
			spec:    ToolSpec{InputSchema: json.RawMessage(`{"type":"object"}`)},
			wantSub: "empty name",
		},
		{
			name: "destructive and readonly",
			spec: ToolSpec{
				Name:        "bad",
				InputSchema: json.RawMessage(`{"type":"object"}`),
				Annotations: ToolAnnotations{Destructive: true, ReadOnly: true},
			},
			wantSub: "both Destructive and ReadOnly",
		},
		{
			name:    "missing schema",
			spec:    ToolSpec{Name: "noschema"},
			wantSub: "no input schema",
		},
		{
			name:    "invalid JSON schema",
			spec:    ToolSpec{Name: "badschema", InputSchema: json.RawMessage(`{invalid`)},
			wantSub: "invalid JSON input schema",
		},
		{
			name:    "negative max output",
			spec:    ToolSpec{Name: "negmax", InputSchema: json.RawMessage(`{"type":"object"}`), MaxOutput: -1},
			wantSub: "negative max output",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateToolSpec(tc.spec)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %v", tc.wantSub, err)
			}
		})
	}

	// Ensure New rejects invalid tool specs via Validate()
	badTool := NewTool("bad_max", "desc", func(context.Context, struct{}) (string, error) { return "", nil }, WithToolMaxOutput(-10))
	if _, err := New(WithProvider(newStubProvider()), WithTools(badTool)); err == nil {
		t.Fatal("expected New to fail validation on negative tool max output")
	}
}
