// Skill implements SKILL.md-based skills: folders containing a
// SKILL.md file (YAML frontmatter + markdown instructions) and optional
// resources. Only the name/description catalog is advertised to the model up
// front; the full instructions are loaded on demand via the activate_skill
// tool (progressive disclosure).
package react

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
)

// FileName is the required skill manifest name.
const FileName = "SKILL.md"

const maxSkillFileBytes = 256 * 1024

// Frontmatter is the YAML header of a SKILL.md file.
type Frontmatter struct {
	Name          string         `json:"name" yaml:"name"`
	Description   string         `json:"description" yaml:"description"`
	License       string         `json:"license,omitempty" yaml:"license,omitempty"`
	Compatibility string         `json:"compatibility,omitempty" yaml:"compatibility,omitempty"`
	AllowedTools  []string       `json:"allowed-tools,omitempty" yaml:"allowed-tools,omitempty"`
	Metadata      map[string]any `json:"metadata,omitempty" yaml:"metadata,omitempty"`
}

// AllowedToolsString returns allowed tools as a space-separated string per the specification.
func (fm Frontmatter) AllowedToolsString() string {
	return strings.Join(fm.AllowedTools, " ")
}

// UnmarshalJSON unmarshals Frontmatter supporting allowed-tools as either a string or string array.
func (fm *Frontmatter) UnmarshalJSON(data []byte) error {
	type rawFrontmatter Frontmatter
	var raw struct {
		rawFrontmatter
		RawAllowedTools any `json:"allowed-tools"`
		AltAllowedTools any `json:"allowed_tools"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*fm = Frontmatter(raw.rawFrontmatter)
	if raw.RawAllowedTools != nil {
		fm.AllowedTools = parseAllowedTools(raw.RawAllowedTools)
	} else if raw.AltAllowedTools != nil {
		fm.AllowedTools = parseAllowedTools(raw.AltAllowedTools)
	}
	return nil
}

// Validate checks if the frontmatter satisfies the Agent Skills specification.
func (fm Frontmatter) Validate() error {
	if err := ValidateSkillName(fm.Name); err != nil {
		return err
	}
	if len(fm.Description) == 0 {
		return errors.New("description is required")
	}
	if len(fm.Description) > 1024 {
		return fmt.Errorf("description exceeds 1024 characters (%d)", len(fm.Description))
	}
	if len(fm.Compatibility) > 500 {
		return fmt.Errorf("compatibility exceeds 500 characters (%d)", len(fm.Compatibility))
	}
	return nil
}

// ValidateSkillName checks if name satisfies the Agent Skills specification constraints:
// 1-64 characters, lowercase alphanumeric and hyphens, no leading/trailing hyphens, no consecutive hyphens.
func ValidateSkillName(name string) error {
	if len(name) < 1 || len(name) > 64 {
		return fmt.Errorf("skill name must be 1-64 characters, got %d", len(name))
	}
	if strings.HasPrefix(name, "-") || strings.HasSuffix(name, "-") {
		return errors.New("skill name must not start or end with a hyphen")
	}
	if strings.Contains(name, "--") {
		return errors.New("skill name must not contain consecutive hyphens")
	}
	for _, r := range name {
		if (r < 'a' || r > 'z') && (r < '0' || r > '9') && r != '-' {
			return fmt.Errorf("skill name must only contain lowercase alphanumeric characters and hyphens, invalid character: %c", r)
		}
	}
	return nil
}

// Skill is a discovered skill. Its body is read lazily.
type Skill struct {
	Frontmatter
	fsys    fs.FS
	dir     string // directory within fsys ("." for root)
	rootDir string // host OS directory when loaded from SkillDir
}

// NewSkill constructs a skill rooted at dir within fsys, parsing its SKILL.md.
// Callers loading skills from an OS directory should prefer SkillDir so symlink
// confinement is enforced on SKILL.md and bundled files.
func NewSkill(fsys fs.FS, dir string) (*Skill, error) {
	return newSkillWithRoot(fsys, dir, "")
}

func newSkillWithRoot(fsys fs.FS, dir, rootDir string) (*Skill, error) {
	s := &Skill{fsys: fsys, dir: dir, rootDir: rootDir}
	data, truncated, err := s.readFileLimit(FileName, maxSkillFileBytes)
	if err != nil {
		return nil, err
	}
	if truncated {
		return nil, fmt.Errorf("skill %s: %s exceeds %d bytes", dir, FileName, maxSkillFileBytes)
	}
	fm, _, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("skill %s: %w", dir, err)
	}
	if fm.Name == "" {
		fm.Name = path.Base(dir)
	}
	if fm.Description == "" {
		return nil, fmt.Errorf("skill %s: description is required", fm.Name)
	}
	s.Frontmatter = fm
	return s, nil
}

// Parse splits a SKILL.md document into frontmatter and body.
func Parse(data []byte) (Frontmatter, string, error) {
	var fm Frontmatter
	data = bytes.TrimPrefix(data, []byte("\ufeff"))
	s := strings.ReplaceAll(string(data), "\r\n", "\n")
	if !strings.HasPrefix(s, "---\n") && s != "---" {
		return fm, strings.TrimSpace(s), errors.New("missing YAML frontmatter")
	}
	if s == "---" {
		return fm, "", errors.New("unterminated YAML frontmatter")
	}
	rest := s[4:]
	header, body, ok := splitFrontmatter(rest)
	if !ok {
		return fm, "", errors.New("unterminated YAML frontmatter")
	}
	parsed, err := parseYAMLHeader(header)
	if err != nil {
		return fm, "", fmt.Errorf("invalid frontmatter: %w", err)
	}
	return parsed, strings.TrimSpace(body), nil
}

func splitFrontmatter(rest string) (header, body string, ok bool) {
	offset := 0
	for {
		nl := strings.IndexByte(rest[offset:], '\n')
		var line string
		var nextOffset int
		if nl < 0 {
			line = rest[offset:]
			nextOffset = len(rest)
		} else {
			line = rest[offset : offset+nl]
			nextOffset = offset + nl + 1
		}
		if strings.TrimRight(line, " \t") == "---" {
			header = strings.TrimSuffix(rest[:offset], "\n")
			body = rest[nextOffset:]
			return header, body, true
		}
		if nl < 0 {
			return "", "", false
		}
		offset = nextOffset
	}
}

// Body returns the instructions (SKILL.md without frontmatter).
func (s *Skill) Body() (string, error) {
	data, truncated, err := s.readFileLimit(FileName, maxSkillFileBytes)
	if err != nil {
		return "", err
	}
	if truncated {
		return "", fmt.Errorf("skill %s: %s exceeds %d bytes", s.Name, FileName, maxSkillFileBytes)
	}
	_, body, err := Parse(data)
	return body, err
}

// Files lists bundled resource files (relative paths, excluding SKILL.md).
func (s *Skill) Files() ([]string, error) {
	var out []string
	root := s.dir
	err := fs.WalkDir(s.fsys, root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if p != root && strings.HasPrefix(d.Name(), ".") {
				return fs.SkipDir
			}
			return nil
		}
		rel := strings.TrimPrefix(strings.TrimPrefix(p, root), "/")
		if root == "." {
			rel = p
		}
		if rel != FileName {
			if s.rootDir == "" {
				out = append(out, rel)
			} else if _, rerr := s.resolveSafeOSPath(rel); rerr == nil {
				out = append(out, rel)
			}
		}
		return nil
	})
	return out, err
}

// ReadFile reads a resource relative to the skill directory. Paths that
// escape the skill directory (including via symlinks when loaded via SkillDir)
// or exceed the maximum skill file size are rejected.
func (s *Skill) ReadFile(rel string) ([]byte, error) {
	data, truncated, err := s.readFileLimit(rel, maxSkillFileBytes)
	if err != nil {
		return nil, err
	}
	if truncated {
		return nil, fmt.Errorf("skill: file %q exceeds %d bytes", rel, maxSkillFileBytes)
	}
	return data, nil
}

func (s *Skill) readFileLimit(rel string, maxBytes int64) ([]byte, bool, error) {
	f, err := s.openFile(rel)
	if err != nil {
		return nil, false, err
	}
	defer func() { _ = f.Close() }()
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, false, err
	}
	if int64(len(data)) > maxBytes {
		return data, true, nil
	}
	return data, false, nil
}

func (s *Skill) openFile(rel string) (fs.File, error) {
	clean, err := s.validateFilePath(rel)
	if err != nil {
		return nil, err
	}
	if s.rootDir != "" {
		resolved, err := s.resolveSafeOSPath(clean)
		if err != nil {
			return nil, err
		}
		return os.Open(resolved)
	}
	return s.fsys.Open(path.Join(s.dir, clean))
}

func (s *Skill) validateFilePath(rel string) (string, error) {
	clean := path.Clean(strings.TrimPrefix(rel, "/"))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, "../") || !fs.ValidPath(clean) {
		return "", fmt.Errorf("invalid path %q", rel)
	}
	return clean, nil
}

func (s *Skill) resolveSafeOSPath(clean string) (string, error) {
	base := filepath.Join(s.rootDir, filepath.FromSlash(s.dir))
	resolvedBase, err := filepath.EvalSymlinks(base)
	if err != nil {
		return "", fmt.Errorf("skill: resolve root: %w", err)
	}
	resolvedTarget, err := filepath.EvalSymlinks(filepath.Join(base, filepath.FromSlash(clean)))
	if err != nil {
		return "", fmt.Errorf("skill: resolve path %q: %w", clean, err)
	}
	cleanBase := filepath.Clean(resolvedBase)
	prefix := cleanBase + string(filepath.Separator)
	if resolvedTarget != cleanBase && !strings.HasPrefix(resolvedTarget, prefix) {
		return "", fmt.Errorf("skill: path %q traverses symlink outside root", clean)
	}
	return resolvedTarget, nil
}

// Location returns a human-readable location for diagnostics.
func (s *Skill) Location() string { return s.dir }

// Validate checks if the skill satisfies the Agent Skills specification.
func (s *Skill) Validate() error {
	if err := s.Frontmatter.Validate(); err != nil {
		return err
	}
	if s.dir != "" && s.dir != "." {
		expected := path.Base(s.dir)
		if s.Name != expected {
			return fmt.Errorf("skill name %q does not match parent directory name %q", s.Name, expected)
		}
	}
	return nil
}

// Scripts lists bundled executable scripts (files under scripts/).
func (s *Skill) Scripts() ([]string, error) {
	return s.filesUnder("scripts")
}

// References lists bundled reference documentation (files under references/).
func (s *Skill) References() ([]string, error) {
	return s.filesUnder("references")
}

// Assets lists bundled assets or templates (files under assets/).
func (s *Skill) Assets() ([]string, error) {
	return s.filesUnder("assets")
}

func (s *Skill) filesUnder(prefix string) ([]string, error) {
	files, err := s.Files()
	if err != nil {
		return nil, err
	}
	var out []string
	prefixWithSlash := prefix + "/"
	for _, f := range files {
		if strings.HasPrefix(f, prefixWithSlash) {
			out = append(out, f)
		}
	}
	return out, nil
}

// --- Zero-dependency YAML Frontmatter Parser ---

type yamlLine struct {
	indent    int
	text      string
	raw       string
	isBlank   bool
	isComment bool
}

func skipYAMLTrivia(lines []yamlLine, i int) int {
	for i < len(lines) && (lines[i].isBlank || lines[i].isComment) {
		i++
	}
	return i
}

func parseYAMLHeader(header string) (Frontmatter, error) {
	rawLines := strings.Split(header, "\n")
	lines := make([]yamlLine, 0, len(rawLines))
	for _, raw := range rawLines {
		// Count leading spaces (tabs count as 2 spaces)
		indent := 0
	countIndent:
		for _, ch := range raw {
			switch ch {
			case ' ':
				indent++
			case '\t':
				indent += 2
			default:
				break countIndent
			}
		}
		if strings.TrimSpace(raw) == "" {
			lines = append(lines, yamlLine{indent: indent, raw: raw, isBlank: true})
			continue
		}
		stripped := stripYAMLComment(raw)
		trimmed := strings.TrimSpace(stripped)
		if trimmed == "" {
			lines = append(lines, yamlLine{indent: indent, raw: raw, isComment: true})
			continue
		}
		lines = append(lines, yamlLine{indent: indent, text: trimmed, raw: raw})
	}

	first := skipYAMLTrivia(lines, 0)
	if first >= len(lines) {
		return Frontmatter{}, nil
	}

	parsed, _ := parseYAMLBlock(lines, first, lines[first].indent)
	m, ok := parsed.(map[string]any)
	if !ok {
		return Frontmatter{}, nil
	}
	return mapToFrontmatter(m), nil
}

func parseYAMLBlock(lines []yamlLine, start int, baseIndent int) (any, int) {
	start = skipYAMLTrivia(lines, start)
	if start >= len(lines) {
		return nil, start
	}
	if strings.HasPrefix(lines[start].text, "- ") || lines[start].text == "-" {
		return parseYAMLSequence(lines, start, baseIndent)
	}
	return parseYAMLMapping(lines, start, baseIndent)
}

func parseYAMLSequence(lines []yamlLine, start int, baseIndent int) ([]any, int) {
	var list []any
	i := start
	for i < len(lines) {
		i = skipYAMLTrivia(lines, i)
		if i >= len(lines) {
			break
		}
		if lines[i].indent < baseIndent {
			break
		}
		if lines[i].indent > baseIndent {
			i++
			continue
		}
		if !strings.HasPrefix(lines[i].text, "- ") && lines[i].text != "-" {
			break
		}
		itemText := strings.TrimSpace(strings.TrimPrefix(lines[i].text, "-"))
		nextIdx := skipYAMLTrivia(lines, i+1)

		if nextIdx >= len(lines) || lines[nextIdx].indent <= lines[i].indent {
			list = append(list, parseYAMLScalar(itemText))
			i++
			continue
		}

		if itemText == "" {
			child, nextI := parseYAMLBlock(lines, nextIdx, lines[nextIdx].indent)
			list = append(list, child)
			i = nextI
			continue
		}

		if k, v, ok := splitYAMLKeyVal(itemText); ok {
			childMap := make(map[string]any)
			if v != "" {
				childMap[k] = parseYAMLScalar(v)
			}
			sub, nextI := parseYAMLBlock(lines, nextIdx, lines[nextIdx].indent)
			if sm, ok := sub.(map[string]any); ok {
				maps.Copy(childMap, sm)
			}
			list = append(list, childMap)
			i = nextI
			continue
		}

		list = append(list, parseYAMLScalar(itemText))
		i++
	}
	return list, i
}

func isBlockScalar(v string) (isFolded bool, chomp byte, ok bool) {
	switch v {
	case "|":
		return false, 0, true
	case "|-":
		return false, '-', true
	case "|+":
		return false, '+', true
	case ">":
		return true, 0, true
	case ">-":
		return true, '-', true
	case ">+":
		return true, '+', true
	default:
		return false, 0, false
	}
}

func stripLeadingIndent(raw string, cols int) string {
	removed := 0
	for i, ch := range raw {
		if removed >= cols {
			return raw[i:]
		}
		switch ch {
		case ' ':
			removed++
		case '\t':
			removed += 2
		default:
			return raw[i:]
		}
	}
	return ""
}

func parseYAMLMapping(lines []yamlLine, start int, baseIndent int) (map[string]any, int) {
	mapping := make(map[string]any)
	i := start
	for i < len(lines) {
		i = skipYAMLTrivia(lines, i)
		if i >= len(lines) {
			break
		}
		if lines[i].indent < baseIndent {
			break
		}
		if lines[i].indent > baseIndent {
			i++
			continue
		}
		k, v, ok := splitYAMLKeyVal(lines[i].text)
		if !ok {
			i++
			continue
		}
		k = unquoteYAML(k)

		// Multiline folded (> / >- / >+) or literal (| / |- / |+)
		if isFolded, chomp, isBlock := isBlockScalar(v); isBlock {
			keyIndent := lines[i].indent
			nextIdx := i + 1
			var blockLines []yamlLine
			blockIndent := -1
			for nextIdx < len(lines) {
				ln := lines[nextIdx]
				if ln.isBlank {
					blockLines = append(blockLines, ln)
					nextIdx++
					continue
				}
				if ln.indent <= keyIndent {
					break
				}
				if blockIndent < 0 {
					blockIndent = ln.indent
				}
				blockLines = append(blockLines, ln)
				nextIdx++
			}
			// Trim trailing blank lines unless chomp is '+'
			if chomp != '+' {
				for len(blockLines) > 0 && blockLines[len(blockLines)-1].isBlank {
					blockLines = blockLines[:len(blockLines)-1]
				}
			}
			var parts []string
			for _, ln := range blockLines {
				if ln.isBlank {
					parts = append(parts, "")
				} else {
					parts = append(parts, stripLeadingIndent(ln.raw, blockIndent))
				}
			}
			if isFolded {
				mapping[k] = foldYAMLBlock(parts)
			} else {
				mapping[k] = strings.Join(parts, "\n")
			}
			i = nextIdx
			continue
		}

		if v != "" {
			mapping[k] = parseYAMLScalar(v)
			i++
			continue
		}

		// Empty v: check if subsequent non-trivia lines are an indented child block
		nextIdx := skipYAMLTrivia(lines, i+1)
		if nextIdx < len(lines) && lines[nextIdx].indent > lines[i].indent {
			child, nextI := parseYAMLBlock(lines, nextIdx, lines[nextIdx].indent)
			mapping[k] = child
			i = nextI
			continue
		}

		mapping[k] = ""
		i++
	}
	return mapping, i
}

func foldYAMLBlock(lines []string) string {
	var b strings.Builder
	for idx, ln := range lines {
		if idx > 0 {
			prev := lines[idx-1]
			if ln == "" || prev == "" {
				b.WriteByte('\n')
			} else {
				b.WriteByte(' ')
			}
		}
		b.WriteString(ln)
	}
	return b.String()
}

func splitYAMLKeyVal(s string) (string, string, bool) {
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			if inDouble && i+1 < len(s) {
				i++
			}
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case ':':
			if !inSingle && !inDouble {
				if i+1 == len(s) || s[i+1] == ' ' || s[i+1] == '\t' {
					return strings.TrimSpace(s[:i]), strings.TrimSpace(s[i+1:]), true
				}
			}
		}
	}
	return "", "", false
}

func stripYAMLComment(s string) string {
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			if inDouble && i+1 < len(s) {
				i++
			}
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble && (i == 0 || s[i-1] == ' ' || s[i-1] == '\t') {
				return s[:i]
			}
		}
	}
	return s
}

func parseYAMLScalar(s string) any {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	// Double quoted string
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		var unquoted string
		if err := json.Unmarshal([]byte(s), &unquoted); err == nil {
			return unquoted
		}
		return s[1 : len(s)-1]
	}
	// Single quoted string
	if len(s) >= 2 && s[0] == '\'' && s[len(s)-1] == '\'' {
		return strings.ReplaceAll(s[1:len(s)-1], "''", "'")
	}
	// Flow sequence: [a, b, c]
	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		inner := strings.TrimSpace(s[1 : len(s)-1])
		if inner == "" {
			return []any{}
		}
		items := parseFlowSequence(inner)
		res := make([]any, len(items))
		for i, it := range items {
			res[i] = parseYAMLScalar(it)
		}
		return res
	}
	// Booleans
	lower := strings.ToLower(s)
	if lower == "true" || lower == "yes" || lower == "on" {
		return true
	}
	if lower == "false" || lower == "no" || lower == "off" {
		return false
	}
	if lower == "null" || lower == "~" {
		return nil
	}
	// Integers
	if n, err := strconv.ParseInt(s, 10, 64); err == nil {
		return int(n)
	}
	// Floats
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return f
	}
	return s
}

func parseFlowSequence(s string) []string {
	var items []string
	var cur strings.Builder
	inSingle := false
	inDouble := false
	bracketDepth := 0
	for i := 0; i < len(s); i++ {
		ch := s[i]
		switch ch {
		case '\\':
			cur.WriteByte(ch)
			if inDouble && i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
			}
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
			cur.WriteByte(ch)
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
			cur.WriteByte(ch)
		case '[':
			if !inSingle && !inDouble {
				bracketDepth++
			}
			cur.WriteByte(ch)
		case ']':
			if !inSingle && !inDouble && bracketDepth > 0 {
				bracketDepth--
			}
			cur.WriteByte(ch)
		case ',':
			if !inSingle && !inDouble && bracketDepth == 0 {
				item := strings.TrimSpace(cur.String())
				if item != "" {
					items = append(items, item)
				}
				cur.Reset()
				continue
			}
			cur.WriteByte(ch)
		default:
			cur.WriteByte(ch)
		}
	}
	if cur.Len() > 0 {
		item := strings.TrimSpace(cur.String())
		if item != "" {
			items = append(items, item)
		}
	}
	return items
}

func unquoteYAML(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && ((s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'')) {
		return s[1 : len(s)-1]
	}
	return s
}

func yamlString(v any) (string, bool) {
	if v == nil {
		return "", false
	}
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s), true
	}
	return strings.TrimSpace(fmt.Sprint(v)), true
}

func mapToFrontmatter(m map[string]any) Frontmatter {
	var fm Frontmatter
	if v, ok := yamlString(m["name"]); ok {
		fm.Name = v
	}
	if v, ok := yamlString(m["description"]); ok {
		fm.Description = v
	}
	if v, ok := yamlString(m["license"]); ok {
		fm.License = v
	}
	if v, ok := yamlString(m["compatibility"]); ok {
		fm.Compatibility = v
	}
	if v, ok := m["allowed-tools"]; ok {
		fm.AllowedTools = parseAllowedTools(v)
	} else if v, ok := m["allowed_tools"]; ok {
		fm.AllowedTools = parseAllowedTools(v)
	}
	if v, ok := m["metadata"].(map[string]any); ok {
		fm.Metadata = v
	}

	for k, v := range m {
		if k == "name" || k == "description" || k == "license" || k == "compatibility" ||
			k == "allowed-tools" || k == "allowed_tools" || k == "metadata" {
			continue
		}
		if fm.Metadata == nil {
			fm.Metadata = make(map[string]any)
		}
		fm.Metadata[k] = v
	}
	return fm
}

// parseAllowedTools converts an allowed-tools value into a string slice.
// Per Agent Skills spec, allowed-tools is a space-separated string, but YAML/JSON sequences
// are also supported for compatibility.
func parseAllowedTools(val any) []string {
	switch v := val.(type) {
	case []string:
		var out []string
		for _, item := range v {
			out = append(out, splitAllowedToolsString(item)...)
		}
		return out
	case []any:
		var out []string
		for _, item := range v {
			if s, ok := item.(string); ok {
				out = append(out, splitAllowedToolsString(s)...)
			} else if item != nil {
				out = append(out, splitAllowedToolsString(fmt.Sprint(item))...)
			}
		}
		return out
	case string:
		return splitAllowedToolsString(v)
	default:
		return nil
	}
}

// splitAllowedToolsString splits a space-separated string of tool patterns (e.g. "Bash(git:*) Bash(jq:*) Read")
// while respecting parentheses and quotes.
func splitAllowedToolsString(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	var tokens []string
	var cur strings.Builder
	parenDepth := 0
	inSingle := false
	inDouble := false

	flush := func() {
		tok := strings.TrimSpace(cur.String())
		tok = strings.Trim(tok, ",")
		tok = unquoteYAML(tok)
		if tok != "" {
			tokens = append(tokens, tok)
		}
		cur.Reset()
	}

	for i := 0; i < len(s); i++ {
		ch := s[i]
		switch ch {
		case '\\':
			cur.WriteByte(ch)
			if inDouble && i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
			}
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
			cur.WriteByte(ch)
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
			cur.WriteByte(ch)
		case '(':
			if !inSingle && !inDouble {
				parenDepth++
			}
			cur.WriteByte(ch)
		case ')':
			if !inSingle && !inDouble && parenDepth > 0 {
				parenDepth--
			}
			cur.WriteByte(ch)
		case ' ', '\t', '\r', '\n':
			if !inSingle && !inDouble && parenDepth == 0 {
				flush()
				continue
			}
			cur.WriteByte(ch)
		case ',':
			if !inSingle && !inDouble && parenDepth == 0 {
				flush()
				continue
			}
			cur.WriteByte(ch)
		default:
			cur.WriteByte(ch)
		}
	}
	flush()
	return tokens
}

// SkillAllowedToolsKey is the RunContext key used to store tools pre-approved by active skills.
const SkillAllowedToolsKey = "skill.active_allowed_tools"

// AddSkillAllowedTools registers pre-approved tool patterns in rc for the active run.
func AddSkillAllowedTools(rc *RunContext, tools ...string) {
	if rc == nil || len(tools) == 0 {
		return
	}
	rc.Update(SkillAllowedToolsKey, func(old any) any {
		var existing []string
		if list, ok := old.([]string); ok {
			existing = append([]string(nil), list...)
		}
		seen := make(map[string]bool, len(existing)+len(tools))
		for _, t := range existing {
			seen[t] = true
		}
		for _, t := range tools {
			t = strings.TrimSpace(t)
			if t != "" && !seen[t] {
				seen[t] = true
				existing = append(existing, t)
			}
		}
		return existing
	})
}

// ActiveSkillAllowedTools returns the tool patterns pre-approved by currently active skills.
func ActiveSkillAllowedTools(ctx context.Context) []string {
	if rc := RunContextFrom(ctx); rc != nil {
		if v, ok := rc.Get(SkillAllowedToolsKey); ok {
			if list, ok := v.([]string); ok {
				return list
			}
		}
	}
	return nil
}
