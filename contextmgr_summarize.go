package react

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/gosolu/react/pkg/utf8util"
)

// DefaultSummaryPrompt instructs the model how to compact history.
const DefaultSummaryPrompt = `You compress conversation history for an AI agent.
Write a concise but complete summary of the conversation below, preserving:
user goals and constraints, decisions made, important facts and values,
tool calls performed and their key results, and any unfinished work.
Output only the summary.`

// ContextSummarizer replaces older history with an LLM-written summary when the
// conversation exceeds the budget. Recent history (up to RecentRatio of the
// budget, always including the latest user message) is kept verbatim.
// Summaries are cached by content hash so repeated calls with the same prefix
// do not re-invoke the model.
type ContextSummarizer struct {
	Provider    Provider
	Model       string
	Prompt      string         // defaults to DefaultSummaryPrompt
	RecentRatio float64        // fraction of budget reserved for recent messages (default 0.5)
	MaxTokens   int            // summary length limit (default 1024)
	Estimator   TokenEstimator // defaults to EstimateTokens

	mu    sync.Mutex
	cache map[string]string
	keys  []string
}

// Fit implements ContextManager.
func (s *ContextSummarizer) Fit(ctx context.Context, system string, msgs []Message, budget int) ([]Message, error) {
	est := estimator(s.Estimator)
	if budget <= 0 || len(msgs) == 0 {
		return msgs, nil
	}
	avail := budget - EstimateText(system)
	us := splitUnits(msgs, est)
	total := 0
	for _, u := range us {
		total += u.tokens
	}
	if total <= avail {
		return msgs, nil
	}
	if avail <= 0 {
		return window(system, msgs, budget, est), nil
	}

	ratio := s.RecentRatio
	if ratio <= 0 || ratio >= 1 {
		ratio = 0.5
	}
	// Choose the earliest user-starting unit whose suffix fits in the recent budget.
	keep := lastUserUnit(msgs, us)
	cut := keep
	suffix := 0
	for i := len(us) - 1; i >= keep; i-- {
		suffix += us[i].tokens
	}
	for i := keep - 1; i >= 0; i-- {
		suffix += us[i].tokens
		if float64(suffix) > ratio*float64(avail) {
			break
		}
		if msgs[us[i].start].Role == RoleUser {
			cut = i
		}
	}
	cutMsg := us[cut].start
	if cutMsg == 0 {
		// Single user prompt followed by multiple tool-calling units: preserve
		// the initial user prompt and summarize oldest intermediate units.
		if len(us) > 2 && msgs[us[0].start].Role == RoleUser {
			mid := len(us) - 1
			kept := us[0].tokens + us[mid].tokens
			for i := mid - 1; i >= 1; i-- {
				if float64(kept+us[i].tokens) > ratio*float64(avail) {
					break
				}
				kept += us[i].tokens
				mid = i
			}
			if mid > 1 {
				summary, err := s.summarize(ctx, msgs[us[0].end:us[mid].start])
				if err != nil {
					return nil, fmt.Errorf("contextmgr: summarize: %w", err)
				}
				prefix := make([]Message, 0, us[0].end-us[0].start+2)
				prefix = append(prefix, msgs[us[0].start:us[0].end]...)
				prefix = append(prefix,
					AssistantText("[Summary of the earlier steps]\n"+sanitizeSystemReminderTags(summary)),
					UserText("Continue from this summary."),
				)
				return trimSuffixPreservingPrefix(system, prefix, msgs[us[mid].start:], budget, est), nil
			}
		}
		return window(system, msgs, budget, est), nil
	}

	summary, err := s.summarize(ctx, msgs[:cutMsg])
	if err != nil {
		return nil, fmt.Errorf("contextmgr: summarize: %w", err)
	}
	prefix := []Message{
		UserText("[Summary of the earlier conversation]\n" + sanitizeSystemReminderTags(summary)),
		AssistantText("Understood. I'll continue from this summary."),
	}
	return trimSuffixPreservingPrefix(system, prefix, msgs[cutMsg:], budget, est), nil
}

// trimSuffixPreservingPrefix combines prefix and suffix, trimming older units
// from suffix if needed to fit within budget without ever discarding prefix.
func trimSuffixPreservingPrefix(system string, prefix, suffix []Message, budget int, est TokenEstimator) []Message {
	avail := budget - EstimateText(system)
	prefixTokens := 0
	for _, m := range prefix {
		prefixTokens += est(m)
	}
	remBudget := avail - prefixTokens
	if len(suffix) == 0 {
		return prefix
	}
	us := splitUnits(suffix, est)
	suffixTokens := 0
	for _, u := range us {
		suffixTokens += u.tokens
	}
	if suffixTokens <= remBudget {
		out := make([]Message, 0, len(prefix)+len(suffix))
		out = append(out, prefix...)
		out = append(out, suffix...)
		return out
	}

	keep := lastUserUnit(suffix, us)
	start := 0
	for suffixTokens > remBudget && start < keep {
		suffixTokens -= us[start].tokens
		start++
	}
	for start < keep && suffix[us[start].start].Role != RoleUser {
		suffixTokens -= us[start].tokens
		start++
	}
	if suffixTokens > remBudget && start == keep && keep+1 < len(us)-1 {
		midStart := keep + 1
		for suffixTokens > remBudget && midStart < len(us)-1 {
			suffixTokens -= us[midStart].tokens
			midStart++
		}
		if midStart > keep+1 {
			head := suffix[us[keep].start:us[keep].end]
			tail := suffix[us[midStart].start:]
			out := make([]Message, 0, len(prefix)+len(head)+len(tail))
			out = append(out, prefix...)
			out = append(out, head...)
			out = append(out, tail...)
			return out
		}
	}

	tail := suffix[us[start].start:]
	out := make([]Message, 0, len(prefix)+len(tail))
	out = append(out, prefix...)
	out = append(out, tail...)
	return out
}

func (s *ContextSummarizer) summarize(ctx context.Context, msgs []Message) (string, error) {
	if s.Provider == nil {
		return "", errors.New("summarizer provider is required")
	}
	transcript := Render(msgs, 2000)
	sum := sha256.Sum256([]byte(transcript))
	key := hex.EncodeToString(sum[:])

	s.mu.Lock()
	if v, ok := s.cache[key]; ok {
		s.mu.Unlock()
		return v, nil
	}
	s.mu.Unlock()

	prompt := s.Prompt
	if prompt == "" {
		prompt = DefaultSummaryPrompt
	}
	maxTok := s.MaxTokens
	if maxTok <= 0 {
		maxTok = 1024
	}
	req := &Request{
		Model:     s.Model,
		System:    prompt,
		Messages:  []Message{UserText(transcript)},
		MaxTokens: maxTok,
	}
	rb := runBudgetFrom(ctx)
	var modelRes *modelReservation
	if rb != nil {
		var limit BudgetLimit
		limit, modelRes = rb.reserveModelCall(estimateRequestTokens(req))
		if limit != "" {
			return "", budgetError(limit)
		}
		defer modelRes.Release()
	}
	resp, err := s.Provider.Generate(ctx, req)
	if err != nil {
		if rb != nil && rb.wallExpired() {
			return "", budgetError(BudgetWallTime)
		}
		return "", err
	}
	if modelRes != nil {
		modelRes.Commit(resp.Usage)
		if limit := rb.exceeded(); limit != "" {
			return "", budgetError(limit)
		}
	}
	text := strings.TrimSpace(resp.Message.Text())

	s.mu.Lock()
	if s.cache == nil {
		s.cache = map[string]string{}
	}
	if _, exists := s.cache[key]; !exists {
		if len(s.cache) >= 64 && len(s.keys) > 0 {
			oldest := s.keys[0]
			s.keys = s.keys[1:]
			delete(s.cache, oldest)
		}
		s.keys = append(s.keys, key)
	}
	s.cache[key] = text
	s.mu.Unlock()
	return text, nil
}

// Render formats messages as a plain-text transcript, truncating long tool
// results to maxResult bytes.
func Render(msgs []Message, maxResult int) string {
	var b strings.Builder
	for _, m := range msgs {
		switch m.Role {
		case RoleTool:
			t := m.Text()
			if maxResult > 0 && len(t) > maxResult {
				t = utf8util.TruncateString(t, maxResult) + "...[truncated]"
			}
			status := "result"
			if m.IsError {
				status = "error"
			}
			fmt.Fprintf(&b, "[tool %s %s]: %s\n", m.Name, status, t)
		default:
			if t := m.Text(); t != "" {
				fmt.Fprintf(&b, "%s: %s\n", m.Role, t)
			}
			for _, c := range m.ToolCalls {
				fmt.Fprintf(&b, "%s called tool %s(%s)\n", m.Role, c.Name, c.Arguments)
			}
		}
	}
	return b.String()
}
