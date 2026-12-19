package react

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"
)

// Validate checks the agent's in-memory configuration. It does not inspect
// prompts, files, or provider responses.
//
// New calls Validate, so invalid limits or tool schemas fail before any model
// call. Validate is idempotent and safe for concurrent use.
func (a *Agent) Validate() error {
	if a == nil {
		return errors.New("agent: nil")
	}
	var errs []error

	if a.cfg.maxTurns <= 0 {
		errs = append(errs, fmt.Errorf("agent: max turns must be > 0, got %d", a.cfg.maxTurns))
	}
	if a.cfg.maxParallel < 0 {
		errs = append(errs, fmt.Errorf("agent: max parallel tools must be >= 0, got %d", a.cfg.maxParallel))
	}
	if a.cfg.maxDepth < 0 {
		errs = append(errs, fmt.Errorf("agent: max depth must be >= 0, got %d", a.cfg.maxDepth))
	}
	if a.cfg.maxTokens < 0 {
		errs = append(errs, fmt.Errorf("agent: max tokens must be >= 0, got %d", a.cfg.maxTokens))
	}
	if a.cfg.maxToolOutput < 0 {
		errs = append(errs, fmt.Errorf("agent: max tool output must be >= 0, got %d", a.cfg.maxToolOutput))
	}
	if a.cfg.contextBudget < 0 {
		errs = append(errs, fmt.Errorf("agent: context budget must be >= 0, got %d", a.cfg.contextBudget))
	}
	if a.cfg.maxLengthContinuations < 0 {
		errs = append(errs, fmt.Errorf("agent: auto continue on length must be >= 0, got %d", a.cfg.maxLengthContinuations))
	}
	if err := validateOverflowRecovery(a.cfg.overflowRecovery); err != nil {
		errs = append(errs, err)
	}
	if err := validateLoopDetector(a.cfg.loopDetector); err != nil {
		errs = append(errs, err)
	}
	if err := validateDuration("tool timeout", a.cfg.toolTimeout); err != nil {
		errs = append(errs, err)
	}
	if err := validateDuration("model timeout", a.cfg.modelTimeout); err != nil {
		errs = append(errs, err)
	}
	if err := validateBudget(a.cfg.budget); err != nil {
		errs = append(errs, err)
	}
	if a.cfg.temperature != nil && (math.IsNaN(*a.cfg.temperature) || math.IsInf(*a.cfg.temperature, 0)) {
		errs = append(errs, fmt.Errorf("agent: temperature must be finite, got %v", *a.cfg.temperature))
	}
	if err := validateResponseFormat(a.cfg.responseFormat); err != nil {
		errs = append(errs, err)
	}
	if err := validateContextManager(a.cfg.ctxManager); err != nil {
		errs = append(errs, err)
	}
	if a.skills != nil {
		if err := a.skills.Validate(); err != nil {
			errs = append(errs, err)
		}
	}

	var specs []ToolSpec
	if a.registry != nil {
		specs = a.registry.Specs()
	}
	for _, spec := range specs {
		if err := validateToolSpec(spec); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func validateResponseFormat(rf *ResponseFormat) error {
	if rf == nil {
		return nil
	}
	switch rf.Type {
	case "", "json_object", "json_schema":
	default:
		return fmt.Errorf("agent: unsupported response format type %q", rf.Type)
	}
	if rf.Type == "json_schema" && len(rf.Schema) == 0 {
		return errors.New("agent: response format of type json_schema requires a schema")
	}
	if len(rf.Schema) > 0 && !json.Valid(rf.Schema) {
		return errors.New("agent: response format has an invalid JSON schema")
	}
	return nil
}

func validateToolSpec(spec ToolSpec) error {
	var errs []error
	if spec.Name == "" {
		return errors.New("agent: tool with empty name")
	}
	if spec.Annotations.Destructive && spec.Annotations.ReadOnly {
		errs = append(errs, fmt.Errorf("agent: tool %q cannot be both Destructive and ReadOnly", spec.Name))
	}
	if len(spec.InputSchema) == 0 {
		errs = append(errs, fmt.Errorf("agent: tool %q has no input schema", spec.Name))
	} else if !json.Valid(spec.InputSchema) {
		errs = append(errs, fmt.Errorf("agent: tool %q has an invalid JSON input schema", spec.Name))
	}
	if spec.MaxOutput < 0 {
		errs = append(errs, fmt.Errorf("agent: tool %q has a negative max output", spec.Name))
	}
	return errors.Join(errs...)
}

func validateContextManager(cm ContextManager) error {
	switch m := cm.(type) {
	case *ContextSummarizer:
		if m != nil && m.Provider == nil {
			return errors.New("agent: context summarizer provider is required")
		}
	case ToolResultPruner:
		return validateContextManager(m.Fallback)
	case *ToolResultPruner:
		if m != nil {
			return validateContextManager(m.Fallback)
		}
	}
	return nil
}

func validateDuration(name string, d time.Duration) error {
	if d < 0 {
		return fmt.Errorf("agent: %s must be >= 0, got %s", name, d)
	}
	return nil
}

func validateOverflowRecovery(cfg *OverflowRecoveryConfig) error {
	if cfg == nil {
		return nil
	}
	var errs []error
	if cfg.MaxRetries < 0 {
		errs = append(errs, fmt.Errorf("agent: overflow recovery max retries must be >= 0, got %d", cfg.MaxRetries))
	}
	if cfg.ShrinkFactor != 0 {
		if math.IsNaN(cfg.ShrinkFactor) || math.IsInf(cfg.ShrinkFactor, 0) || cfg.ShrinkFactor <= 0 || cfg.ShrinkFactor >= 1 {
			errs = append(errs, fmt.Errorf("agent: overflow recovery shrink factor must be in (0, 1), got %v", cfg.ShrinkFactor))
		}
	}
	if err := validateContextManager(cfg.Compactor); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func validateLoopDetector(cfg *LoopDetectorConfig) error {
	if cfg == nil {
		return nil
	}
	var errs []error
	if cfg.MaxIdenticalCalls < 0 {
		errs = append(errs, fmt.Errorf("agent: loop detector max identical calls must be >= 0, got %d", cfg.MaxIdenticalCalls))
	}
	if cfg.MaxCycleRepeats < 0 {
		errs = append(errs, fmt.Errorf("agent: loop detector max cycle repeats must be >= 0, got %d", cfg.MaxCycleRepeats))
	}
	switch cfg.Action {
	case LoopActionWarn, LoopActionStop:
	default:
		errs = append(errs, fmt.Errorf("agent: invalid loop detector action %d", cfg.Action))
	}
	return errors.Join(errs...)
}

func validateBudget(b BudgetLimits) error {
	var errs []error
	if b.MaxModelCalls < 0 {
		errs = append(errs, fmt.Errorf("agent: budget max model calls must be >= 0, got %d", b.MaxModelCalls))
	}
	if b.MaxToolCalls < 0 {
		errs = append(errs, fmt.Errorf("agent: budget max tool calls must be >= 0, got %d", b.MaxToolCalls))
	}
	if b.MaxRequestTokens < 0 {
		errs = append(errs, fmt.Errorf("agent: budget max request tokens must be >= 0, got %d", b.MaxRequestTokens))
	}
	if b.MaxTotalTokens < 0 {
		errs = append(errs, fmt.Errorf("agent: budget max total tokens must be >= 0, got %d", b.MaxTotalTokens))
	}
	if b.MaxWallTime < 0 {
		errs = append(errs, fmt.Errorf("agent: budget max wall time must be >= 0, got %s", b.MaxWallTime))
	}
	return errors.Join(errs...)
}
