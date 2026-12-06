package react

import (
	"context"
	"encoding/json"
	"fmt"
	"path"
	"strings"
	"sync"
)

// PolicyDecision is a policy verdict.
type PolicyDecision int

const (
	PolicyAllow PolicyDecision = iota
	PolicyDeny
	PolicyAsk
)

func (d PolicyDecision) String() string {
	switch d {
	case PolicyAllow:
		return "allow"
	case PolicyDeny:
		return "deny"
	case PolicyAsk:
		return "ask"
	}
	return "unknown"
}

// PermissionPolicy evaluates a tool call.
type PermissionPolicy interface {
	Check(ctx context.Context, spec ToolSpec, call ToolCall) PolicyDecision
}

// PermissionPolicyFunc adapts a function to PermissionPolicy.
type PermissionPolicyFunc func(ctx context.Context, spec ToolSpec, call ToolCall) PolicyDecision

func (f PermissionPolicyFunc) Check(ctx context.Context, spec ToolSpec, call ToolCall) PolicyDecision {
	return f(ctx, spec, call)
}

// AllowAllPermissionPolicy permits every call.
func AllowAllPermissionPolicy() PermissionPolicy {
	return PermissionPolicyFunc(func(context.Context, ToolSpec, ToolCall) PolicyDecision { return PolicyAllow })
}

// DefaultPermissionPolicy allows read-only and unannotated tools, and asks for Destructive ones
// (which can never be pre-approved by active skills).
func DefaultPermissionPolicy() PermissionPolicy {
	return PermissionPolicyFunc(func(ctx context.Context, s ToolSpec, c ToolCall) PolicyDecision {
		if s.Annotations.Destructive {
			return PolicyAsk
		}
		return PolicyAllow
	})
}

// StrictPermissionPolicy allows ReadOnly tools, pre-approves non-destructive tools
// allowed by active skills, and asks for all unannotated or Destructive tools.
func StrictPermissionPolicy() PermissionPolicy {
	return PermissionPolicyFunc(func(ctx context.Context, s ToolSpec, c ToolCall) PolicyDecision {
		if s.Annotations.Destructive {
			return PolicyAsk
		}
		if s.Annotations.ReadOnly {
			return PolicyAllow
		}
		if matchRules(ActiveSkillAllowedTools(ctx), s, c) {
			return PolicyAllow
		}
		return PolicyAsk
	})
}

// PermissionRules matches tool names against glob patterns (path.Match syntax).
// Precedence: PolicyDeny, then PolicyAsk, then PolicyAllow, then active skill allowed-tools
// (for non-destructive tools), then Fallback (DefaultPermissionPolicy() if nil).
type PermissionRules struct {
	Allow    []string
	Ask      []string
	Deny     []string
	Fallback PermissionPolicy
}

type ruleMatchMode int

const (
	matchModeAllow ruleMatchMode = iota
	matchModeDenyOrAsk
)

func (r PermissionRules) Check(ctx context.Context, s ToolSpec, c ToolCall) PolicyDecision {
	switch {
	case matchRulesMode(r.Deny, s, c, matchModeDenyOrAsk):
		return PolicyDeny
	case matchRulesMode(r.Ask, s, c, matchModeDenyOrAsk):
		return PolicyAsk
	case matchRulesMode(r.Allow, s, c, matchModeAllow):
		return PolicyAllow
	case !s.Annotations.Destructive && matchRulesMode(ActiveSkillAllowedTools(ctx), s, c, matchModeAllow):
		return PolicyAllow
	}
	if r.Fallback != nil {
		return r.Fallback.Check(ctx, s, c)
	}
	return DefaultPermissionPolicy().Check(ctx, s, c)
}

func matchRules(patterns []string, s ToolSpec, c ToolCall) bool {
	return matchRulesMode(patterns, s, c, matchModeAllow)
}

func matchRulesMode(patterns []string, s ToolSpec, c ToolCall, mode ruleMatchMode) bool {
	for _, p := range patterns {
		if matchRuleMode(p, s, c, mode) {
			return true
		}
	}
	return false
}

// shellBlockedChars defines characters prohibited in shell commands to prevent
// command chaining, redirection, parameter/command expansion, quoting bypasses,
// subshell spawning, globbing, tilde/comment/history expansion, and newline-separated execution.
const shellBlockedChars = ";|&><$`\n\r\"'\\(){}*?![]~#"

func isShellTool(name string) bool {
	switch strings.ToLower(name) {
	case "bash", "sh", "zsh", "shell", "terminal", "exec":
		return true
	default:
		return false
	}
}

func getCommandArg(argMap map[string]any) (string, bool) {
	for _, field := range []string{"command", "cmd", "script"} {
		if val, ok := argMap[field].(string); ok {
			return val, true
		}
	}
	return "", false
}

func matchRule(p string, s ToolSpec, c ToolCall) bool {
	return matchRuleMode(p, s, c, matchModeAllow)
}

func matchRuleMode(p string, s ToolSpec, c ToolCall, mode ruleMatchMode) bool {
	toolPattern, rest, ok := strings.Cut(p, "(")
	if !ok || !strings.HasSuffix(rest, ")") {
		return match([]string{p}, s.Name)
	}

	if !match([]string{toolPattern}, s.Name) {
		return false
	}

	argPattern := strings.TrimSuffix(rest, ")")
	if argPattern == "" {
		return true
	}

	if len(c.Arguments) == 0 {
		return false
	}

	var argMap map[string]any
	if err := json.Unmarshal(c.Arguments, &argMap); err != nil {
		return false
	}

	cmdVal, hasCmd := getCommandArg(argMap)
	if isShellTool(s.Name) || hasCmd {
		if !hasCmd {
			return false
		}
		return matchShellCommandMode(argPattern, cmdVal, mode)
	}

	return matchStructuredArgsMode(argPattern, argMap, mode)
}

func matchShellCommand(argPattern, cmdVal string) bool {
	return matchShellCommandMode(argPattern, cmdVal, matchModeAllow)
}

func matchShellCommandMode(argPattern, cmdVal string, mode ruleMatchMode) bool {
	cmdVal = strings.TrimSpace(cmdVal)
	if cmdVal == "" {
		return false
	}
	if mode == matchModeDenyOrAsk {
		return matchShellCommandDenyOrAsk(argPattern, cmdVal)
	}

	// Reject all redirection, expansion, chaining, and quoting metacharacters.
	if strings.ContainsAny(cmdVal, shellBlockedChars) {
		return false
	}

	cmdTokens := strings.Fields(cmdVal)
	if len(cmdTokens) == 0 {
		return false
	}

	trimmed := strings.TrimRight(argPattern, "*")
	if strings.HasSuffix(trimmed, ":") {
		// Colon prefix form: e.g. "git:*" or "git:"
		colonPrefix := strings.TrimSuffix(trimmed, ":")
		prefixTokens := strings.Fields(colonPrefix)
		if len(prefixTokens) == 0 || len(cmdTokens) < len(prefixTokens) {
			return false
		}
		for i := range prefixTokens {
			if cmdTokens[i] != prefixTokens[i] {
				return false
			}
		}

		// Block dangerous subcommands and flags for git that can execute arbitrary
		// commands or load untrusted repository configuration/hooks.
		if prefixTokens[0] == "git" && hasDangerousGitArgs(cmdTokens) {
			return false
		}

		return true
	}

	// For shell tools without the colon prefix form, prefix matching (e.g. "echo *", "git commit*")
	// is inherently unsound and must default to PolicyAsk.
	// Only an exact, single command with no wildcards or metacharacters is permitted.
	if strings.ContainsAny(argPattern, "*?") || strings.ContainsAny(argPattern, shellBlockedChars) {
		return false
	}

	patternTokens := strings.Fields(argPattern)
	if len(patternTokens) == 0 || len(patternTokens) != len(cmdTokens) {
		return false
	}
	for i := range patternTokens {
		if patternTokens[i] != cmdTokens[i] {
			return false
		}
	}
	return true
}

func hasDangerousGitArgs(cmdTokens []string) bool {
	for i := 1; i < len(cmdTokens); i++ {
		tok := cmdTokens[i]
		switch tok {
		case "-c", "-C", "-x", "--ext-diff", "--paginate",
			"config", "rebase", "bisect", "submodule", "filter-branch",
			"difftool", "mergetool", "remote", "alias":
			return true
		}
		if strings.HasPrefix(tok, "-c") ||
			strings.HasPrefix(tok, "-C") ||
			strings.HasPrefix(tok, "--config") ||
			strings.HasPrefix(tok, "--exec-path") ||
			strings.HasPrefix(tok, "--exec") ||
			strings.HasPrefix(tok, "--extcmd") ||
			strings.HasPrefix(tok, "--upload-pack") ||
			strings.HasPrefix(tok, "--receive-pack") ||
			strings.HasPrefix(tok, "--git-dir") ||
			strings.HasPrefix(tok, "--work-tree") ||
			strings.HasPrefix(tok, "--pager") {
			return true
		}
	}
	return false
}

// matchShellCommandDenyOrAsk matches shell commands conservatively for Deny/Ask
// rules so metacharacters, quoting, command chaining, or wildcards cannot
// bypass a restriction.
func matchShellCommandDenyOrAsk(argPattern, cmdVal string) bool {
	argPattern = strings.TrimSpace(argPattern)
	if argPattern == "" {
		return false
	}
	segments := splitShellSegments(cmdVal)
	if len(segments) == 0 {
		return false
	}

	trimmed := strings.TrimRight(argPattern, "*")
	if strings.HasSuffix(trimmed, ":") {
		colonPrefix := strings.TrimSuffix(trimmed, ":")
		prefixTokens := strings.Fields(colonPrefix)
		if len(prefixTokens) == 0 {
			return false
		}
		for _, seg := range segments {
			if matchShellSegmentPrefix(seg, prefixTokens) {
				return true
			}
		}
		return false
	}

	if strings.ContainsAny(argPattern, "*?") {
		for _, seg := range segments {
			raw := strings.Join(seg, " ")
			if wildcardMatch(argPattern, raw) {
				return true
			}
			if len(seg) > 0 {
				base := path.Base(seg[0])
				if base != seg[0] {
					norm := append([]string{base}, seg[1:]...)
					if wildcardMatch(argPattern, strings.Join(norm, " ")) {
						return true
					}
				}
			}
		}
		return false
	}

	patternTokens := strings.Fields(argPattern)
	if len(patternTokens) == 0 {
		return false
	}
	for _, seg := range segments {
		if len(seg) != len(patternTokens) {
			continue
		}
		if matchShellSegmentPrefix(seg, patternTokens) {
			return true
		}
	}
	return false
}

func matchShellSegmentPrefix(seg, prefix []string) bool {
	if len(seg) < len(prefix) {
		return false
	}
	if seg[0] != prefix[0] && path.Base(seg[0]) != prefix[0] {
		return false
	}
	for i := 1; i < len(prefix); i++ {
		if seg[i] != prefix[i] {
			return false
		}
	}
	return true
}

// splitShellSegments splits a shell command string on chaining/subshell
// separators and extracts cleaned tokens per segment.
func splitShellSegments(cmd string) [][]string {
	var segments [][]string
	var cur []string
	var tok strings.Builder

	flushTok := func() {
		if tok.Len() == 0 {
			return
		}
		t := strings.TrimLeft(tok.String(), "$")
		if t != "" {
			cur = append(cur, t)
		}
		tok.Reset()
	}
	flushSeg := func() {
		flushTok()
		for len(cur) > 0 && isShellEnvAssign(cur[0]) {
			cur = cur[1:]
		}
		if len(cur) > 0 {
			segments = append(segments, cur)
			cur = nil
		}
	}

	for i := 0; i < len(cmd); i++ {
		ch := cmd[i]
		switch ch {
		case ';', '|', '&', '\n', '\r', '(', ')', '{', '}', '`':
			flushSeg()
		case ' ', '\t':
			flushTok()
		case '"', '\'':
			// Strip quote characters so `"rm"` or `rm "/"` still matches `rm`.
		case '\\':
			if i+1 < len(cmd) {
				i++
				tok.WriteByte(cmd[i])
			}
		default:
			tok.WriteByte(ch)
		}
	}
	flushSeg()
	return segments
}

func isShellEnvAssign(tok string) bool {
	eq := strings.IndexByte(tok, '=')
	if eq <= 0 {
		return false
	}
	for i, r := range tok[:eq] {
		isLetter := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_'
		isDigit := r >= '0' && r <= '9'
		if i == 0 && !isLetter {
			return false
		}
		if i > 0 && !isLetter && !isDigit {
			return false
		}
	}
	return true
}

// wildcardMatch matches pattern against value where '*' matches any sequence
// of characters (including spaces and slashes) and '?' matches any single byte.
func wildcardMatch(pattern, value string) bool {
	pi, vi := 0, 0
	starIdx, matchIdx := -1, 0
	for vi < len(value) {
		if pi < len(pattern) && (pattern[pi] == '?' || pattern[pi] == value[vi]) {
			pi++
			vi++
		} else if pi < len(pattern) && pattern[pi] == '*' {
			starIdx = pi
			matchIdx = vi
			pi++
		} else if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			vi = matchIdx
		} else {
			return false
		}
	}
	for pi < len(pattern) && pattern[pi] == '*' {
		pi++
	}
	return pi == len(pattern)
}

// targetFields lists common parameter names that identify the target resource of a tool call.
var targetFields = []string{
	"path", "file", "filepath", "filename", "dir", "directory",
	"target", "destination", "dest", "source", "src",
	"uri", "url", "recipient", "to", "from", "address",
}

func matchStructuredArgs(argPattern string, argMap map[string]any) bool {
	return matchStructuredArgsMode(argPattern, argMap, matchModeAllow)
}

func matchStructuredArgsMode(argPattern string, argMap map[string]any, mode ruleMatchMode) bool {
	if field, valPat, ok := strings.Cut(argPattern, ":"); ok {
		field = strings.TrimSpace(field)
		valPat = strings.TrimSpace(valPat)
		if isFieldSelector(field, valPat) {
			if val, exists := argMap[field]; exists {
				if valPat == "*" || valPat == "" {
					return true
				}
				strVal := fmt.Sprint(val)
				if matchGlob(valPat, strVal) {
					return true
				}
			}
			return false
		}
	}

	// For unscoped patterns without a field name (e.g. "write_file(/tmp/*)"):
	// 1. If known target/resource fields exist, evaluate ONLY those fields.
	//    For Allow rules every present target field must match (AND) to prevent smuggling.
	//    For Deny/Ask rules any matching target field triggers the rule (OR).
	var foundTarget bool
	for _, f := range targetFields {
		if val, exists := argMap[f]; exists {
			foundTarget = true
			matched := matchGlob(argPattern, fmt.Sprint(val))
			if mode == matchModeDenyOrAsk && matched {
				return true
			}
			if mode == matchModeAllow && !matched {
				return false
			}
		}
	}
	if foundTarget {
		return mode == matchModeAllow
	}

	// 2. If no target field exists:
	// If there is only 1 field in argMap, match that single field.
	if len(argMap) == 1 {
		for _, v := range argMap {
			return matchGlob(argPattern, fmt.Sprint(v))
		}
	}

	// Multiple unrecognized fields: Allow requires all string fields to match (AND),
	// while Deny/Ask triggers if any string field matches (OR).
	hasString := false
	for _, v := range argMap {
		if strVal, ok := v.(string); ok {
			hasString = true
			matched := matchGlob(argPattern, strVal)
			if mode == matchModeDenyOrAsk && matched {
				return true
			}
			if mode == matchModeAllow && !matched {
				return false
			}
		}
	}
	return mode == matchModeAllow && hasString
}

// isFieldSelector distinguishes "field:pattern" selectors from URL schemes
// (e.g. "https://example.com/*") and Windows drive letters (e.g. "C:\Users\*").
func isFieldSelector(field, valPat string) bool {
	if field == "" {
		return false
	}
	if strings.HasPrefix(valPat, "//") {
		return false
	}
	if len(field) == 1 && (strings.HasPrefix(valPat, "\\") || strings.HasPrefix(valPat, "/")) {
		return false
	}
	for i, r := range field {
		isLetter := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_'
		isDigitOrDash := (r >= '0' && r <= '9') || r == '-'
		if i == 0 && !isLetter {
			return false
		}
		if i > 0 && !isLetter && !isDigitOrDash {
			return false
		}
	}
	return true
}

func match(patterns []string, name string) bool {
	for _, p := range patterns {
		if matchGlob(p, name) {
			return true
		}
	}
	return false
}

func cleanPath(p string) string {
	if !strings.Contains(p, "/") && !strings.Contains(p, "\\") {
		return p
	}
	p = strings.ReplaceAll(p, "\\", "/")
	relDot := strings.HasPrefix(p, "./")
	hasDoubleStar := strings.HasSuffix(p, "/**")
	hasSingleStar := strings.HasSuffix(p, "/*")
	cleaned := path.Clean(p)
	if hasDoubleStar {
		if cleaned == "**" || cleaned == "." {
			if relDot {
				return "./**"
			}
			return "**"
		}
		if !strings.HasSuffix(cleaned, "/**") {
			cleaned = strings.TrimSuffix(cleaned, "/*") + "/**"
		}
	} else if hasSingleStar {
		if cleaned == "*" || cleaned == "." {
			if relDot {
				return "./*"
			}
			return "*"
		}
		if !strings.HasSuffix(cleaned, "/*") && !strings.HasSuffix(cleaned, "/**") {
			cleaned += "/*"
		}
	}
	return cleaned
}

func isWithinRelativeRoot(cValue string) bool {
	if cValue == "" || strings.HasPrefix(cValue, "/") || cValue == ".." || strings.HasPrefix(cValue, "../") {
		return false
	}
	if len(cValue) >= 2 && cValue[1] == ':' && ((cValue[0] >= 'a' && cValue[0] <= 'z') || (cValue[0] >= 'A' && cValue[0] <= 'Z')) {
		return false
	}
	return true
}

func matchGlob(pattern, value string) bool {
	if pattern == "*" || pattern == "**" || pattern == value {
		return true
	}

	isPath := strings.Contains(pattern, "/") || strings.Contains(value, "/") ||
		strings.Contains(pattern, "\\") || strings.Contains(value, "\\")
	if isPath {
		cPattern := cleanPath(pattern)
		cValue := cleanPath(value)
		if cPattern == "./**" {
			return isWithinRelativeRoot(cValue)
		}
		if cPattern == "./*" {
			return isWithinRelativeRoot(cValue) && cValue != "." && !strings.Contains(cValue, "/")
		}
		if cPattern == "*" || cPattern == "**" || cPattern == cValue {
			return true
		}
		if ok, err := path.Match(cPattern, cValue); err == nil && ok {
			return true
		}
		if strings.HasSuffix(cPattern, "/**") {
			prefix := strings.TrimSuffix(cPattern, "/**")
			if cValue == prefix || strings.HasPrefix(cValue, prefix+"/") {
				return true
			}
		}
		if strings.HasSuffix(cPattern, "/*") {
			prefix := strings.TrimSuffix(cPattern, "/*")
			if strings.HasPrefix(cValue, prefix+"/") {
				return true
			}
		}
		return false
	}

	if ok, err := path.Match(pattern, value); err == nil && ok {
		return true
	}
	return false
}

// ApprovalRequest is passed to a PermissionApprover.
type ApprovalRequest struct {
	AgentName string
	Spec      ToolSpec
	Call      ToolCall
}

// PermissionApprover asks a human (or system) to approve a call.
type PermissionApprover interface {
	Approve(ctx context.Context, req ApprovalRequest) (bool, error)
}

// PermissionApproverFunc adapts a function to PermissionApprover.
type PermissionApproverFunc func(ctx context.Context, req ApprovalRequest) (bool, error)

func (f PermissionApproverFunc) Approve(ctx context.Context, req ApprovalRequest) (bool, error) {
	return f(ctx, req)
}

// AlwaysApprove approves everything.
func AlwaysApprove() PermissionApprover {
	return PermissionApproverFunc(func(context.Context, ApprovalRequest) (bool, error) { return true, nil })
}

// AlwaysDeny denies everything.
func AlwaysDeny() PermissionApprover {
	return PermissionApproverFunc(func(context.Context, ApprovalRequest) (bool, error) { return false, nil })
}

// SessionRememberApprover wraps an approver and caches approvals for the duration of a session.
type SessionRememberApprover struct {
	inner    PermissionApprover
	mu       sync.RWMutex
	approved map[string]bool
}

// NewSessionRememberApprover returns an approver that remembers approved tools.
func NewSessionRememberApprover(inner PermissionApprover) *SessionRememberApprover {
	return &SessionRememberApprover{
		inner:    inner,
		approved: make(map[string]bool),
	}
}

// Approve checks if the tool was previously remembered; if not, delegates to inner approver.
func (a *SessionRememberApprover) Approve(ctx context.Context, req ApprovalRequest) (bool, error) {
	rc := RunContextFrom(ctx)
	name := req.Call.Name
	if name == "" {
		name = req.Spec.Name
	}
	key := name
	if rc != nil && rc.SessionID != "" {
		key = rc.SessionID + ":" + name
	}

	a.mu.RLock()
	if a.approved[key] || a.approved[name] {
		a.mu.RUnlock()
		return true, nil
	}
	a.mu.RUnlock()

	if a.inner == nil {
		return false, nil
	}
	ok, err := a.inner.Approve(ctx, req)
	if err != nil || !ok {
		return false, err
	}
	return true, nil
}

// Remember caches future approvals for toolName across all sessions.
func (a *SessionRememberApprover) Remember(toolName string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.approved[toolName] = true
}

// RememberForSession caches future approvals for toolName strictly within sessionID.
func (a *SessionRememberApprover) RememberForSession(sessionID, toolName string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if sessionID != "" {
		a.approved[sessionID+":"+toolName] = true
	} else {
		a.approved[toolName] = true
	}
}
