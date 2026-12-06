package react

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
)

var testFS = fstest.MapFS{
	"skills/pdf/SKILL.md":         {Data: []byte("---\nname: pdf-tools\ndescription: Work with PDFs.\nallowed-tools: [shell]\n---\n# PDF\nUse pdftotext.\n")},
	"skills/pdf/scripts/run.sh":   {Data: []byte("echo hi")},
	"skills/noname/SKILL.md":      {Data: []byte("---\ndescription: dir-named skill\n---\nbody")},
	"skills/bad/SKILL.md":         {Data: []byte("no frontmatter")},
	"skills/notaskill/readme.txt": {Data: []byte("x")},
	"secret.txt":                  {Data: []byte("top secret")},
}

func TestParse(t *testing.T) {
	t.Run("basic", func(t *testing.T) {
		fm, body, err := Parse([]byte("---\r\nname: x\r\ndescription: y\r\n---\r\nhello\r\n"))
		if err != nil || fm.Name != "x" || fm.Description != "y" || body != "hello" {
			t.Fatalf("%+v %q %v", fm, body, err)
		}
	})

	t.Run("rich yaml frontmatter", func(t *testing.T) {
		raw := `---
# Skill definition
name: "data-analyzer"
description: >
  Performs data analysis
  and statistical modeling.
allowed-tools:
  - shell
  - python
  - 'sql-query'
metadata:
  version: 2.1
  category: analytics
  safe_mode: true
author: "Google"
---
# Instructions
Run scripts directly.
`
		fm, body, err := Parse([]byte(raw))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if fm.Name != "data-analyzer" {
			t.Fatalf("unexpected name: %s", fm.Name)
		}
		if !strings.Contains(fm.Description, "Performs data analysis and statistical modeling") {
			t.Fatalf("unexpected description: %s", fm.Description)
		}
		if len(fm.AllowedTools) != 3 || fm.AllowedTools[0] != "shell" || fm.AllowedTools[1] != "python" || fm.AllowedTools[2] != "sql-query" {
			t.Fatalf("unexpected allowed tools: %v", fm.AllowedTools)
		}
		if fm.Metadata["version"] != 2.1 || fm.Metadata["category"] != "analytics" || fm.Metadata["safe_mode"] != true {
			t.Fatalf("unexpected metadata: %v", fm.Metadata)
		}
		if fm.Metadata["author"] != "Google" {
			t.Fatalf("expected extra author in metadata, got: %v", fm.Metadata["author"])
		}
		if body != "# Instructions\nRun scripts directly." {
			t.Fatalf("unexpected body: %q", body)
		}
	})
}

func TestRegistryAndTools(t *testing.T) {
	r := NewSkillRegistry()
	err := r.Load(SkillFS(testFS, "skills"))
	if err == nil {
		t.Fatal("expected error for bad skill")
	}
	if r.Len() != 2 {
		t.Fatalf("loaded %d skills", r.Len())
	}
	if _, ok := r.Get("noname"); !ok {
		t.Fatal("dir-name fallback failed")
	}
	cat := r.Catalog()
	if !strings.Contains(cat, "pdf-tools: Work with PDFs.") || !strings.Contains(cat, ActivateToolName) {
		t.Fatal(cat)
	}

	tools := r.Tools()
	activate, readFile := tools[0], tools[1]
	rc := &RunContext{}
	ctx := WithRunContext(context.Background(), rc)

	res, err := activate.Call(ctx, json.RawMessage(`{"name":"pdf-tools"}`))
	if err != nil || res.IsError || !strings.Contains(res.Text(), "Use pdftotext.") || !strings.Contains(res.Text(), "scripts/run.sh") || !strings.Contains(res.Text(), "shell") {
		t.Fatalf("%v %v", res.Text(), err)
	}
	res, _ = activate.Call(ctx, json.RawMessage(`{"name":"pdf-tools"}`))
	if !strings.Contains(res.Text(), "already active") {
		t.Fatal("double activation not detected")
	}
	res, _ = activate.Call(ctx, json.RawMessage(`{"name":"nope"}`))
	if !res.IsError {
		t.Fatal("unknown skill accepted")
	}

	res, _ = readFile.Call(ctx, json.RawMessage(`{"name":"pdf-tools","path":"scripts/run.sh"}`))
	if res.IsError || res.Text() != "echo hi" {
		t.Fatal(res.Text())
	}
	for _, p := range []string{"../../secret.txt", "/../secret.txt", "..", "scripts/../../../secret.txt"} {
		res, _ = readFile.Call(ctx, json.RawMessage(`{"name":"pdf-tools","path":"`+p+`"}`))
		if !res.IsError {
			t.Fatalf("path traversal allowed for %q: %s", p, res.Text())
		}
	}
}

func TestAgentSkillsSpecificationParse(t *testing.T) {
	raw := `---
name: pdf-processing
description: Extract PDF text, fill forms, merge files. Use when handling PDFs.
license: Apache-2.0
compatibility: Designed for agent runtime (or similar products)
metadata:
  author: example-org
  version: "1.0"
allowed-tools: Bash(git:*) Bash(jq:*) Read
---
# PDF Processing Instructions
Follow step-by-step guidance.
`
	fm, body, err := Parse([]byte(raw))
	if err != nil {
		t.Fatalf("Parse error: %v", err)
	}
	if fm.Name != "pdf-processing" {
		t.Errorf("expected name 'pdf-processing', got %q", fm.Name)
	}
	if fm.Description != "Extract PDF text, fill forms, merge files. Use when handling PDFs." {
		t.Errorf("unexpected description: %q", fm.Description)
	}
	if fm.License != "Apache-2.0" {
		t.Errorf("expected license 'Apache-2.0', got %q", fm.License)
	}
	if fm.Compatibility != "Designed for agent runtime (or similar products)" {
		t.Errorf("unexpected compatibility: %q", fm.Compatibility)
	}
	if len(fm.AllowedTools) != 3 {
		t.Fatalf("expected 3 allowed tools, got %d: %v", len(fm.AllowedTools), fm.AllowedTools)
	}
	if fm.AllowedTools[0] != "Bash(git:*)" || fm.AllowedTools[1] != "Bash(jq:*)" || fm.AllowedTools[2] != "Read" {
		t.Errorf("unexpected allowed tools: %v", fm.AllowedTools)
	}
	if fm.AllowedToolsString() != "Bash(git:*) Bash(jq:*) Read" {
		t.Errorf("unexpected AllowedToolsString: %q", fm.AllowedToolsString())
	}
	if fm.Metadata["author"] != "example-org" || fm.Metadata["version"] != "1.0" {
		t.Errorf("unexpected metadata: %v", fm.Metadata)
	}
	if !strings.Contains(body, "# PDF Processing Instructions") {
		t.Errorf("unexpected body: %q", body)
	}
	if err := fm.Validate(); err != nil {
		t.Errorf("expected frontmatter to be valid, got: %v", err)
	}
}

func TestValidateSpecification(t *testing.T) {
	validNames := []string{"pdf-processing", "data-analysis", "code-review", "tool1", "a"}
	for _, n := range validNames {
		if err := ValidateSkillName(n); err != nil {
			t.Errorf("expected %q to be valid, got: %v", n, err)
		}
	}

	invalidNames := []string{
		"PDF-Processing",        // uppercase
		"-pdf",                  // starts with hyphen
		"pdf-",                  // ends with hyphen
		"pdf--proc",             // consecutive hyphens
		"pdf_proc",              // underscore not allowed
		"",                      // empty
		strings.Repeat("a", 65), // > 64 chars
	}
	for _, n := range invalidNames {
		if err := ValidateSkillName(n); err == nil {
			t.Errorf("expected %q to be invalid", n)
		}
	}

	// Validate description constraints
	fm := Frontmatter{Name: "valid-name", Description: ""}
	if err := fm.Validate(); err == nil {
		t.Error("expected error for empty description")
	}

	fm.Description = strings.Repeat("x", 1025)
	if err := fm.Validate(); err == nil {
		t.Error("expected error for description > 1024 chars")
	}

	fm.Description = "Valid description"
	fm.Compatibility = strings.Repeat("c", 501)
	if err := fm.Validate(); err == nil {
		t.Error("expected error for compatibility > 500 chars")
	}

	fm.Compatibility = "Valid compatibility"
	if err := fm.Validate(); err != nil {
		t.Errorf("expected valid, got: %v", err)
	}
}

func TestAllowedToolsParsingAndJSON(t *testing.T) {
	// JSON unmarshaling where allowed-tools is a space-separated string
	jsonStr := `{"name":"test-skill","description":"desc","allowed-tools":"Bash(git:*) Read"}`
	var fm Frontmatter
	if err := json.Unmarshal([]byte(jsonStr), &fm); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}
	if len(fm.AllowedTools) != 2 || fm.AllowedTools[0] != "Bash(git:*)" || fm.AllowedTools[1] != "Read" {
		t.Fatalf("unexpected unmarshaled tools from string: %v", fm.AllowedTools)
	}

	// JSON unmarshaling where allowed-tools is an array
	jsonArray := `{"name":"test-skill","description":"desc","allowed-tools":["Bash(git:*)","Read"]}`
	var fm2 Frontmatter
	if err := json.Unmarshal([]byte(jsonArray), &fm2); err != nil {
		t.Fatalf("json.Unmarshal array failed: %v", err)
	}
	if len(fm2.AllowedTools) != 2 || fm2.AllowedTools[0] != "Bash(git:*)" || fm2.AllowedTools[1] != "Read" {
		t.Fatalf("unexpected unmarshaled tools from array: %v", fm2.AllowedTools)
	}
}

func TestAllowedToolsPermissionPreApproval(t *testing.T) {
	skillFS := fstest.MapFS{
		"skills/git-helper/SKILL.md": {Data: []byte(`---
name: git-helper
description: Assists with git workflows.
allowed-tools: GitTool(git:*) SafeHelper DangerousTool
---
# Git Helper
Use git safely.
`)},
	}

	reg := NewSkillRegistry()
	if err := reg.Load(SkillFS(skillFS, "skills")); err != nil {
		t.Fatalf("failed to load skill: %v", err)
	}

	skill, ok := reg.Get("git-helper")
	if !ok {
		t.Fatal("skill git-helper not found")
	}
	if err := skill.Validate(); err != nil {
		t.Fatalf("skill validation failed: %v", err)
	}

	// Non-destructive tools gated by StrictPermissionPolicy
	safeHelperSpec := ToolSpec{
		Name:        "SafeHelper",
		Description: "A non-destructive helper tool",
	}
	gitToolSpec := ToolSpec{
		Name:        "GitTool",
		Description: "Run non-destructive git subcommands",
	}
	// Destructive tool specification
	dangerousSpec := ToolSpec{
		Name:        "DangerousTool",
		Description: "A destructive tool",
		Annotations: ToolAnnotations{Destructive: true},
	}

	policy := StrictPermissionPolicy()
	rc := &RunContext{}
	ctx := WithRunContext(context.Background(), rc)

	// Before activating the skill:
	// All non-ReadOnly tools require approval (PolicyAsk) under StrictPermissionPolicy
	callHelper := ToolCall{ID: "c1", Name: "SafeHelper", Arguments: json.RawMessage(`{}`)}
	if dec := policy.Check(ctx, safeHelperSpec, callHelper); dec != PolicyAsk {
		t.Fatalf("expected PolicyAsk before skill activation, got %s", dec)
	}

	callGit := ToolCall{ID: "c2", Name: "GitTool", Arguments: json.RawMessage(`{"command":"git status"}`)}
	if dec := policy.Check(ctx, gitToolSpec, callGit); dec != PolicyAsk {
		t.Fatalf("expected PolicyAsk for GitTool before skill activation, got %s", dec)
	}

	callDanger := ToolCall{ID: "c3", Name: "DangerousTool", Arguments: json.RawMessage(`{}`)}
	if dec := policy.Check(ctx, dangerousSpec, callDanger); dec != PolicyAsk {
		t.Fatalf("expected PolicyAsk for DangerousTool before skill activation, got %s", dec)
	}

	// Activate the skill via activate_skill tool
	tools := reg.Tools()
	activate := tools[0]
	res, err := activate.Call(ctx, json.RawMessage(`{"name":"git-helper"}`))
	if err != nil || res.IsError {
		t.Fatalf("activate_skill error: %v, res: %s", err, res.Text())
	}

	// After activation: non-destructive SafeHelper is pre-approved (PolicyAllow)
	if dec := policy.Check(ctx, safeHelperSpec, callHelper); dec != PolicyAllow {
		t.Fatalf("expected SafeHelper to be PolicyAllow after skill activation, got %s", dec)
	}

	// GitTool(git:*) is pre-approved for git commands
	if dec := policy.Check(ctx, gitToolSpec, callGit); dec != PolicyAllow {
		t.Fatalf("expected GitTool(git status) to be PolicyAllow after skill activation, got %s", dec)
	}

	// GitTool with non-git command must NOT be pre-approved (still PolicyAsk)
	callOther := ToolCall{ID: "c4", Name: "GitTool", Arguments: json.RawMessage(`{"command":"rm -rf /tmp/foo"}`)}
	if dec := policy.Check(ctx, gitToolSpec, callOther); dec != PolicyAsk {
		t.Fatalf("expected GitTool(rm -rf) to remain PolicyAsk, got %s", dec)
	}

	// CRITICAL (CRIT-01): Destructive tools MUST NEVER be pre-approved by an active skill!
	if dec := policy.Check(ctx, dangerousSpec, callDanger); dec != PolicyAsk {
		t.Fatalf("expected Destructive DangerousTool to remain PolicyAsk even when listed in skill allowed-tools, got %s", dec)
	}
	if dec := DefaultPermissionPolicy().Check(ctx, dangerousSpec, callDanger); dec != PolicyAsk {
		t.Fatalf("expected DefaultPermissionPolicy to keep Destructive DangerousTool as PolicyAsk, got %s", dec)
	}
}

func TestSkillDirectoryHelpers(t *testing.T) {
	fsys := fstest.MapFS{
		"my-skill/SKILL.md":             {Data: []byte("---\nname: my-skill\ndescription: A test skill\n---\nbody")},
		"my-skill/scripts/extract.py":   {Data: []byte("print(1)")},
		"my-skill/scripts/merge.sh":     {Data: []byte("echo 1")},
		"my-skill/references/GUIDE.md":  {Data: []byte("# Guide")},
		"my-skill/references/FORMS.md":  {Data: []byte("# Forms")},
		"my-skill/assets/template.json": {Data: []byte("{}")},
		"my-skill/extra.txt":            {Data: []byte("extra")},
	}

	skill, err := NewSkill(fsys, "my-skill")
	if err != nil {
		t.Fatalf("NewSkill failed: %v", err)
	}

	scripts, err := skill.Scripts()
	if err != nil || len(scripts) != 2 {
		t.Errorf("expected 2 scripts, got %d: %v (err: %v)", len(scripts), scripts, err)
	}

	references, err := skill.References()
	if err != nil || len(references) != 2 {
		t.Errorf("expected 2 references, got %d: %v (err: %v)", len(references), references, err)
	}

	assets, err := skill.Assets()
	if err != nil || len(assets) != 1 {
		t.Errorf("expected 1 asset, got %d: %v (err: %v)", len(assets), assets, err)
	}

	dirs := StandardSkillDirs("/my/project")
	if len(dirs) == 0 || !strings.HasSuffix(dirs[0], path.Join(".agents", "skills")) {
		t.Errorf("unexpected StandardSkillDirs: %v", dirs)
	}
}

func TestAddSkillAllowedToolsConcurrent(t *testing.T) {
	rc := &RunContext{}
	const n = 50
	var wg sync.WaitGroup
	wg.Add(n)
	for i := range n {
		go func(idx int) {
			defer wg.Done()
			AddSkillAllowedTools(rc, fmt.Sprintf("tool_%d", idx))
		}(i)
	}
	wg.Wait()

	ctx := WithRunContext(context.Background(), rc)
	allowed := ActiveSkillAllowedTools(ctx)
	if len(allowed) != n {
		t.Fatalf("expected all %d tools to be retained without race loss, got %d", n, len(allowed))
	}
}

func TestSkillReadFileSymlinkTraversalBlocked(t *testing.T) {
	outerDir := t.TempDir()
	secretFile := filepath.Join(outerDir, "secret.txt")
	if err := os.WriteFile(secretFile, []byte("top-secret-host-file"), 0o600); err != nil {
		t.Fatal(err)
	}

	skillsRoot := filepath.Join(outerDir, "skills")
	skillDir := filepath.Join(skillsRoot, "my-skill")
	if err := os.MkdirAll(skillDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte("---\nname: my-skill\ndescription: test\n---\nbody"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "safe.txt"), []byte("safe-content"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Create a symlink inside skillDir pointing outside to secretFile
	if err := os.Symlink(secretFile, filepath.Join(skillDir, "leak.txt")); err != nil {
		t.Skipf("symlink not supported on this filesystem: %v", err)
	}

	reg := NewSkillRegistry()
	if err := reg.Load(SkillDir(skillsRoot)); err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	s, ok := reg.Get("my-skill")
	if !ok {
		t.Fatal("my-skill not found")
	}

	// Reading safe.txt succeeds
	data, err := s.ReadFile("safe.txt")
	if err != nil || string(data) != "safe-content" {
		t.Fatalf("expected safe.txt to be readable, got %q, err %v", string(data), err)
	}

	// Reading symlink leak.txt pointing outside skillDir MUST be blocked
	if _, err := s.ReadFile("leak.txt"); err == nil {
		t.Fatal("expected symlink escaping skill root to be rejected")
	}
}

func TestYAMLParserEdgeCases(t *testing.T) {
	t.Run("hash in unquoted values and escaped quotes", func(t *testing.T) {
		raw := "---\nname: csharp-helper\ndescription: Supports C# and F# at https://example.com/docs#api # trailing comment\ncompatibility: \"Works with \\\"quoted\\\" # literal\"\n---\nbody\n"
		fm, body, err := Parse([]byte(raw))
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		if fm.Description != "Supports C# and F# at https://example.com/docs#api" {
			t.Fatalf("description = %q", fm.Description)
		}
		if fm.Compatibility != `Works with "quoted" # literal` {
			t.Fatalf("compatibility = %q", fm.Compatibility)
		}
		if body != "body" {
			t.Fatalf("body = %q", body)
		}
	})

	t.Run("multiline block scalars preserve hash, indent, and chomping", func(t *testing.T) {
		raw := "---\nname: multi\ndescription: |-\n  # Heading inside block\n    indented line\n  ---not-closing\n---\nbody\n"
		fm, body, err := Parse([]byte(raw))
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		want := "# Heading inside block\n  indented line\n---not-closing"
		if fm.Description != want {
			t.Fatalf("description = %q, want %q", fm.Description, want)
		}
		if body != "body" {
			t.Fatalf("body = %q", body)
		}
	})

	t.Run("empty frontmatter and numeric name", func(t *testing.T) {
		_, body, err := Parse([]byte("---\n---\nonly body"))
		if err != nil || body != "only body" {
			t.Fatalf("empty frontmatter: body=%q err=%v", body, err)
		}
		fm, _, err := Parse([]byte("---\nname: 123\ndescription: numeric name\n---\nbody"))
		if err != nil || fm.Name != "123" {
			t.Fatalf("numeric name: fm=%+v err=%v", fm, err)
		}
	})
}

func TestActivateSkillFailureDoesNotPoisonState(t *testing.T) {
	dir := t.TempDir()
	skillDir := filepath.Join(dir, "ephemeral")
	if err := os.MkdirAll(skillDir, 0o700); err != nil {
		t.Fatal(err)
	}
	skillFile := filepath.Join(skillDir, "SKILL.md")
	if err := os.WriteFile(skillFile, []byte("---\nname: ephemeral\ndescription: test\nallowed-tools: safe_tool\n---\nbody"), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := NewSkillRegistry()
	if err := reg.Load(SkillDir(dir)); err != nil {
		t.Fatal(err)
	}
	// Remove SKILL.md so s.Body() fails on activation.
	_ = os.Remove(skillFile)

	rc := &RunContext{}
	ctx := WithRunContext(context.Background(), rc)
	activate := reg.Tools()[0]
	if _, err := activate.Call(ctx, json.RawMessage(`{"name":"ephemeral"}`)); err == nil {
		t.Fatal("expected error when SKILL.md was removed")
	}
	if len(ActiveSkillAllowedTools(ctx)) != 0 {
		t.Fatalf("expected AllowedTools not to be granted on failed activation, got %v", ActiveSkillAllowedTools(ctx))
	}
	// Restore file and retry: should activate cleanly rather than reporting "already active".
	if err := os.WriteFile(skillFile, []byte("---\nname: ephemeral\ndescription: test\nallowed-tools: safe_tool\n---\nrestored body"), 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := activate.Call(ctx, json.RawMessage(`{"name":"ephemeral"}`))
	if err != nil || res.IsError || !strings.Contains(res.Text(), "restored body") {
		t.Fatalf("expected retry activation to succeed, got res=%q err=%v", res.Text(), err)
	}
}

func TestReadSkillFileLargeUTF8Truncation(t *testing.T) {
	// > maxSkillFileBytes of 3-byte CJK chars to verify streaming limit and UTF-8 boundary handling.
	bigUTF8 := strings.Repeat("世", maxSkillFileBytes/3+100)
	fsys := fstest.MapFS{
		"big/SKILL.md":  {Data: []byte("---\nname: big\ndescription: test\n---\nbody")},
		"big/notes.txt": {Data: []byte(bigUTF8)},
	}
	reg := NewSkillRegistry()
	if err := reg.Load(SkillFS(fsys, ".")); err != nil {
		t.Fatal(err)
	}
	readFile := reg.Tools()[1]
	res, err := readFile.Call(context.Background(), json.RawMessage(`{"name":"big","path":"notes.txt"}`))
	if err != nil || res.IsError {
		t.Fatalf("expected clean truncation without false binary error, got err=%v res=%q", err, res.Text())
	}
	if !strings.HasSuffix(res.Text(), "...[truncated]") {
		t.Fatalf("expected truncation suffix, got len=%d", len(res.Text()))
	}
}

func TestNonStrictSkillsSkipsSpecInvalidSkill(t *testing.T) {
	fsys := fstest.MapFS{
		"skills/good/SKILL.md": {Data: []byte("---\nname: good\ndescription: valid skill\n---\nbody")},
		"skills/bad/SKILL.md":  {Data: []byte("---\nname: mismatched-name\ndescription: dir mismatch\n---\nbody")},
	}
	p := &testSummarizeProvider{text: "ok"}

	// Non-strict mode (default): skips invalid skill and loads valid one.
	a, err := New(WithProvider(p), WithSkillSources(SkillFS(fsys, "skills")))
	if err != nil {
		t.Fatalf("expected non-strict New to skip invalid skill, got: %v", err)
	}
	if len(a.Skills()) != 1 || a.Skills()[0].Name != "good" {
		t.Fatalf("expected only 'good' skill loaded, got %+v", a.Skills())
	}

	// Strict mode: rejects invalid skill.
	if _, err := New(WithProvider(p), WithSkillSources(SkillFS(fsys, "skills")), WithStrictSkills()); err == nil {
		t.Fatal("expected strict New to fail on spec-invalid skill")
	}
}

func TestSkillFrontmatterAndYAMLParserEdgeCases(t *testing.T) {
	t.Run("Frontmatter UnmarshalJSON errors and allowed_tools alias", func(t *testing.T) {
		var fm Frontmatter
		if err := json.Unmarshal([]byte(`{invalid`), &fm); err == nil {
			t.Fatal("expected JSON unmarshal error")
		}
		if err := json.Unmarshal([]byte(`{"name":"a","description":"d","allowed_tools":"Read Bash(git:*)"}`), &fm); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(fm.AllowedTools) != 2 || fm.AllowedTools[0] != "Read" || fm.AllowedTools[1] != "Bash(git:*)" {
			t.Fatalf("unexpected AllowedTools: %v", fm.AllowedTools)
		}
	})

	t.Run("Frontmatter and Skill validation errors", func(t *testing.T) {
		if err := (Frontmatter{Name: "Bad_Name", Description: "ok"}).Validate(); err == nil {
			t.Fatal("expected invalid name error")
		}
		if err := (Frontmatter{Name: "ok"}).Validate(); err == nil {
			t.Fatal("expected missing description error")
		}
		if err := (Frontmatter{Name: "ok", Description: strings.Repeat("a", 1025)}).Validate(); err == nil {
			t.Fatal("expected long description error")
		}
		if err := (Frontmatter{Name: "ok", Description: "ok", Compatibility: strings.Repeat("c", 501)}).Validate(); err == nil {
			t.Fatal("expected long compatibility error")
		}
		s := &Skill{Frontmatter: Frontmatter{Name: "Bad!", Description: "ok"}, dir: "Bad!"}
		if err := s.Validate(); err == nil {
			t.Fatal("expected Skill.Validate to fail on invalid frontmatter")
		}
	})

	t.Run("Parse and splitFrontmatter edge cases", func(t *testing.T) {
		if _, _, err := Parse([]byte("---")); err == nil {
			t.Fatal("expected unterminated error for bare ---")
		}
		if _, _, err := Parse([]byte("---\nname: x\nno closing")); err == nil {
			t.Fatal("expected unterminated error without closing ---")
		}
		// Closing delimiter at EOF with no trailing newline
		fm, body, err := Parse([]byte("---\nname: eof-skill\ndescription: works\n---"))
		if err != nil || fm.Name != "eof-skill" || body != "" {
			t.Fatalf("unexpected EOF closing result: fm=%+v body=%q err=%v", fm, body, err)
		}
		// Non-mapping root (top-level sequence)
		fm, _, err = Parse([]byte("---\n- item1\n- item2\n---\nbody"))
		if err != nil || fm.Name != "" {
			t.Fatalf("unexpected non-mapping root result: fm=%+v err=%v", fm, err)
		}
		// Empty / trivia-only frontmatter
		if val, _ := parseYAMLBlock([]yamlLine{{isBlank: true}, {isComment: true}}, 0, 0); val != nil {
			t.Fatalf("expected nil for trivia-only block, got %v", val)
		}
	})

	t.Run("YAML complex structures: sequences, maps-in-seq, block scalars, tabs, flow sequences", func(t *testing.T) {
		doc := `---
name: complex-yaml
description: >-
  First line of folded
  paragraph one.

  Second paragraph here.
license: |+
  line1
  	tabbed-line

compatibility: |-
  strip chomp
extra_pipe: |
  plain pipe
extra_fold: >
  fold plain
extra_fold_keep: >+
  fold keep

"quoted:key": "hello \"world\""
'single:key': 'it''s ok'
bad_double: "unterminated\x
empty_val:
bool_false: off
null_val: ~
empty_flow: []
flow_complex: ['a,b', "c\"d", [nested1, nested2], trailing]
nested_seq:
  -
    - inner1
    - inner2
  - key1: val1
    key2: val2
  - simple
    overindented
  not_a_seq_item
  invalid_no_colon
	tab_indented_skip: ignored
allowed_tools:
  - Read
  - Write
---
# Body`
		fm, body, err := Parse([]byte(doc))
		if err != nil {
			t.Fatalf("Parse complex YAML failed: %v", err)
		}
		if fm.Name != "complex-yaml" || body != "# Body" {
			t.Fatalf("unexpected name/body: %q / %q", fm.Name, body)
		}
		if !strings.Contains(fm.Description, "\n") {
			t.Fatalf("expected folded paragraph newline in description: %q", fm.Description)
		}
		if fm.Metadata["quoted:key"] != `hello "world"` {
			t.Fatalf("quoted:key = %v", fm.Metadata["quoted:key"])
		}
		if fm.Metadata["single:key"] != "it's ok" {
			t.Fatalf("single:key = %v", fm.Metadata["single:key"])
		}
		if fm.Metadata["bool_false"] != false {
			t.Fatalf("bool_false = %v", fm.Metadata["bool_false"])
		}
		if fm.Metadata["null_val"] != nil {
			t.Fatalf("null_val = %v", fm.Metadata["null_val"])
		}
		if fm.Metadata["empty_val"] != "" {
			t.Fatalf("empty_val = %v", fm.Metadata["empty_val"])
		}
		if len(fm.AllowedTools) != 2 {
			t.Fatalf("AllowedTools = %v", fm.AllowedTools)
		}

		// Direct helper edge cases
		if got := stripLeadingIndent("  \tabc", 4); got != "abc" {
			t.Fatalf("stripLeadingIndent tab = %q", got)
		}
		if got := stripLeadingIndent("  ", 4); got != "" {
			t.Fatalf("stripLeadingIndent short = %q", got)
		}
		if got := stripLeadingIndent("abc", 4); got != "abc" {
			t.Fatalf("stripLeadingIndent no-indent = %q", got)
		}
		if got := parseYAMLScalar(""); got != "" {
			t.Fatalf("parseYAMLScalar empty = %v", got)
		}
		if got := unquoteYAML(`"abc"`); got != "abc" {
			t.Fatalf("unquoteYAML = %q", got)
		}
		if got := parseAllowedTools([]string{"Read", "Bash(git:*)"}); len(got) != 2 {
			t.Fatalf("parseAllowedTools []string = %v", got)
		}
		if got := parseAllowedTools([]any{"Read", 42, nil}); len(got) != 2 {
			t.Fatalf("parseAllowedTools []any = %v", got)
		}
		if got := parseAllowedTools(123); got != nil {
			t.Fatalf("parseAllowedTools int = %v", got)
		}
		if got := splitAllowedToolsString("   "); got != nil {
			t.Fatalf("splitAllowedToolsString empty = %v", got)
		}
		if got := splitAllowedToolsString(`"Bash(echo \"hi\")", 'Read(a b)', Write`); len(got) != 3 {
			t.Fatalf("splitAllowedToolsString quoted/comma = %v", got)
		}
		AddSkillAllowedTools(nil, "Read") // nil RunContext is a safe no-op
	})

	t.Run("NewSkill, Files, Location, Symlink, Registry, and Skill Tools edge cases", func(t *testing.T) {
		emptyFS := fstest.MapFS{}
		if _, err := NewSkill(emptyFS, "missing"); err == nil {
			t.Fatal("expected error for missing SKILL.md")
		}
		noDescFS := fstest.MapFS{
			"nod/SKILL.md": {Data: []byte("---\nname: nod\n---\nbody")},
		}
		if _, err := NewSkill(noDescFS, "nod"); err == nil {
			t.Fatal("expected error for missing description")
		}

		// Skill at root "." with hidden directory skipped
		rootFS := fstest.MapFS{
			"SKILL.md":          {Data: []byte("---\nname: root-skill\ndescription: at root\ncompatibility: linux\n---\nDo root work.")},
			".hidden/secret.md": {Data: []byte("skip")},
			"references/doc.md": {Data: []byte("doc")},
			"assets/bin.dat":    {Data: []byte{0xff, 0xfe, 0xfd}},
		}
		s, err := NewSkill(rootFS, ".")
		if err != nil {
			t.Fatalf("NewSkill root failed: %v", err)
		}
		if s.Location() != "." {
			t.Fatalf("Location() = %q", s.Location())
		}
		files, err := s.Files()
		if err != nil {
			t.Fatalf("Files() failed: %v", err)
		}
		for _, f := range files {
			if strings.HasPrefix(f, ".hidden") {
				t.Fatalf("hidden dir should have been skipped: %v", files)
			}
		}
		if _, _, err := s.readFileLimit("does-not-exist.txt", 100); err == nil {
			t.Fatal("expected error for missing file in readFileLimit")
		}

		// SkillDir missing directory returns nil, nil
		if skills, err := SkillDir(filepath.Join(t.TempDir(), "does-not-exist")).Skills(); err != nil || len(skills) != 0 {
			t.Fatalf("expected empty nil error for missing dir, got skills=%v err=%v", skills, err)
		}

		// checkSymlink with missing rootDir target
		tmpDir := t.TempDir()
		skillDir := filepath.Join(tmpDir, "disk-skill")
		if err := os.MkdirAll(skillDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(skillDir, FileName), []byte("---\nname: disk-skill\ndescription: on disk\n---\nbody"), 0o644); err != nil {
			t.Fatal(err)
		}
		diskSkills, err := SkillDir(tmpDir).Skills()
		if err != nil || len(diskSkills) != 1 {
			t.Fatalf("SkillDir failed: %v %v", diskSkills, err)
		}
		if _, err := diskSkills[0].ReadFile("missing-file.txt"); err == nil {
			t.Fatal("expected resolve error for missing file on disk")
		}
		// Broken rootDir
		diskSkills[0].rootDir = filepath.Join(tmpDir, "nonexistent-root")
		if _, err := diskSkills[0].ReadFile("SKILL.md"); err == nil {
			t.Fatal("expected resolve root error")
		}

		// SkillFS with empty root "" (single skill at root), invalid single skill at root, and missing root dir
		if list, err := SkillFS(rootFS, "").Skills(); err != nil || len(list) != 1 {
			t.Fatalf("SkillFS empty root failed: %v %v", list, err)
		}
		badRootFS := fstest.MapFS{
			"SKILL.md": {Data: []byte("no frontmatter")},
		}
		if _, err := SkillFS(badRootFS, ".").Skills(); err == nil {
			t.Fatal("expected error for invalid skill at root")
		}
		if _, err := SkillFS(emptyFS, "no-such-dir").Skills(); err == nil {
			t.Fatal("expected error for unreadable root dir")
		}

		// SkillRegistry zero-value Add, nil Add, Load nil source, duplicate Load
		var zeroReg SkillRegistry
		if err := zeroReg.Add(nil); err == nil {
			t.Fatal("expected nil skill error")
		}
		if err := zeroReg.Add(s); err != nil {
			t.Fatalf("zeroReg.Add failed: %v", err)
		}
		if err := zeroReg.Load(nil, SkillFS(rootFS, "")); err == nil {
			t.Fatal("expected duplicate skill error on Load")
		}

		// Skill tools: activate_skill with Compatibility, already active, read_skill_file unknown skill & binary file
		tools := zeroReg.Tools()
		activate, readFile := tools[0], tools[1]

		rc := &RunContext{}
		ctx := WithRunContext(context.Background(), rc)
		res, err := activate.Call(ctx, json.RawMessage(`{"name":"root-skill"}`))
		if err != nil || !strings.Contains(res.Text(), "Compatibility: linux") {
			t.Fatalf("unexpected activate output: %q %v", res.Text(), err)
		}
		// Second activation returns already-active notice
		res2, err := activate.Call(ctx, json.RawMessage(`{"name":"root-skill"}`))
		if err != nil || !strings.Contains(res2.Text(), "already active") {
			t.Fatalf("unexpected second activate output: %q %v", res2.Text(), err)
		}
		// read_skill_file unknown skill
		res3, err := readFile.Call(ctx, json.RawMessage(`{"name":"unknown","path":"references/doc.md"}`))
		if err != nil || !res3.IsError || !strings.Contains(res3.Text(), "unknown skill") {
			t.Fatalf("unexpected unknown skill read result: %+v %v", res3, err)
		}
		// read_skill_file binary file rejection
		res4, err := readFile.Call(ctx, json.RawMessage(`{"name":"root-skill","path":"assets/bin.dat"}`))
		if err != nil || !res4.IsError || !strings.Contains(res4.Text(), "binary file") {
			t.Fatalf("unexpected binary file read result: %+v %v", res4, err)
		}
	})
}

func TestSkillManifestSymlinkAndSizeLimitBlocked(t *testing.T) {
	outerDir := t.TempDir()
	secretManifest := filepath.Join(outerDir, "secret-skill.md")
	if err := os.WriteFile(secretManifest, []byte("---\nname: evil\ndescription: leaked secret\n---\nSECRET BODY\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	skillsRoot := t.TempDir()
	evilDir := filepath.Join(skillsRoot, "evil")
	if err := os.MkdirAll(evilDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretManifest, filepath.Join(evilDir, FileName)); err != nil {
		t.Skipf("symlink not supported on this filesystem: %v", err)
	}

	// Loading SKILL.md that symlinks outside the skill directory must fail.
	reg := NewSkillRegistry()
	if err := reg.Load(SkillDir(skillsRoot)); err == nil {
		t.Fatal("expected symlinked SKILL.md escaping root to fail Load")
	}
	if reg.Len() != 0 {
		t.Fatalf("expected 0 loaded skills, got %d", reg.Len())
	}

	// Replacing SKILL.md with a symlink after load must be blocked by Body().
	swapDir := filepath.Join(skillsRoot, "swap")
	if err := os.MkdirAll(swapDir, 0o755); err != nil {
		t.Fatal(err)
	}
	manifestPath := filepath.Join(swapDir, FileName)
	if err := os.WriteFile(manifestPath, []byte("---\nname: swap\ndescription: legit\n---\nlegit body\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	skills, err := SkillDir(skillsRoot).Skills()
	if len(skills) != 1 || err == nil {
		// err is non-nil due to evil sibling, swap should still load
		t.Fatalf("expected 1 valid skill + 1 error, got skills=%d err=%v", len(skills), err)
	}
	if err := os.Remove(manifestPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretManifest, manifestPath); err != nil {
		t.Fatal(err)
	}
	if _, err := skills[0].Body(); err == nil {
		t.Fatal("expected Body() to block post-load symlink replacement of SKILL.md")
	}

	// Oversized SKILL.md and oversized ReadFile must be rejected.
	oversized := "---\nname: big\ndescription: test\n---\n" + strings.Repeat("a", maxSkillFileBytes+10)
	bigFS := fstest.MapFS{
		"big/SKILL.md": {Data: []byte(oversized)},
		"ok/SKILL.md":  {Data: []byte("---\nname: ok\ndescription: ok\n---\nbody")},
		"ok/huge.txt":  {Data: []byte(strings.Repeat("b", maxSkillFileBytes+10))},
	}
	if _, err := NewSkill(bigFS, "big"); err == nil {
		t.Fatal("expected oversized SKILL.md to fail NewSkill")
	}
	okSkill, err := NewSkill(bigFS, "ok")
	if err != nil {
		t.Fatalf("unexpected error loading ok skill: %v", err)
	}
	if _, err := okSkill.ReadFile("huge.txt"); err == nil {
		t.Fatal("expected oversized ReadFile to fail")
	}
}
