package react

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
)

// Standard static-first order tiers for system prompt sections.
// Lower values appear earlier in the assembled system prompt so globally
// identical instructions sit at the front of the KV prefix cache, while
// workspace- or deployment-local facts sit at the end.
const (
	PromptOrderIdentity  = -1000
	PromptOrderBase      = 0
	PromptOrderPolicy    = 500
	PromptOrderTools     = 1000
	PromptOrderPlugins   = 2000
	PromptOrderSkills    = 5000
	PromptOrderWorkspace = 10000
)

// PromptSection is a named, ranked fragment of the agent's system prompt.
// Sections are assembled in ascending Order, with ties broken by byte-order
// Name comparison so prompt layout is independent of registration order.
type PromptSection struct {
	// Name uniquely identifies the section. When multiple sections share a
	// non-empty Name, the later registration overrides earlier ones. Named
	// sections can also be updated or retired mid-session via RunContext.
	Name string
	// Order controls placement in the system prompt (lower appears earlier).
	Order int
	// Content is the section text. Leading and trailing whitespace is trimmed;
	// empty content omits (or clears a previously registered) section.
	Content string
}

// PromptSectionRegistrar is an optional extension of Registrar implemented by
// the agent's plugin registrar. Plugins can type-assert Registrar to register
// ranked system prompt sections and diff-gated dynamic context sources.
type PromptSectionRegistrar interface {
	AddPromptSection(section PromptSection)
	AddContextSource(src ContextSource)
}

// PrefixStabilityCallback is invoked when consecutive turns within a run break
// prompt prefix continuity without an intervening compaction.
type PrefixStabilityCallback func(ctx context.Context, rc *RunContext, reason string)

type promptSectionSnapshot struct {
	name   string
	order  int
	text   string
	digest string
}

type systemSectionDelta struct {
	name    string
	content string
	retire  bool
}

// assemblePromptSections orders and joins static system prompt sections into a
// single canonical string and returns the committed named-section digests.
func assemblePromptSections(sections []PromptSection) (string, map[string]promptSectionSnapshot) {
	type entry struct {
		origName string
		sortKey  string
		order    int
		text     string
	}
	byName := make(map[string]int)
	entries := make([]entry, 0, len(sections))
	anonIdx := 0

	for _, sec := range sections {
		text := strings.TrimSpace(sec.Content)
		name := strings.TrimSpace(sec.Name)
		if name != "" {
			if idx, exists := byName[name]; exists {
				if text == "" {
					entries[idx].text = ""
				} else {
					entries[idx].order = sec.Order
					entries[idx].text = text
				}
				continue
			}
			if text == "" {
				continue
			}
			byName[name] = len(entries)
			entries = append(entries, entry{
				origName: name,
				sortKey:  name,
				order:    sec.Order,
				text:     text,
			})
			continue
		}
		if text == "" {
			continue
		}
		anonIdx++
		entries = append(entries, entry{
			sortKey: fmt.Sprintf("\x00anon:%06d", anonIdx),
			order:   sec.Order,
			text:    text,
		})
	}

	active := make([]entry, 0, len(entries))
	for _, e := range entries {
		if e.text != "" {
			active = append(active, e)
		}
	}

	slices.SortFunc(active, func(a, b entry) int {
		if c := cmp.Compare(a.order, b.order); c != 0 {
			return c
		}
		return cmp.Compare(a.sortKey, b.sortKey)
	})

	parts := make([]string, 0, len(active))
	committed := make(map[string]promptSectionSnapshot, len(active))
	for _, e := range active {
		parts = append(parts, e.text)
		if e.origName != "" {
			committed[e.origName] = promptSectionSnapshot{
				name:   e.origName,
				order:  e.order,
				text:   e.text,
				digest: sha256Hex(e.text),
			}
		}
	}
	return strings.Join(parts, "\n\n"), committed
}

func sha256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

type contextSourceState struct {
	digest    string
	emittedAt time.Time
}

// sessionPromptState tracks committed dynamic context digests and mid-session
// system section digests for a single session so unchanged state emits zero bytes.
type sessionPromptState struct {
	baseSections map[string]string
	sections     map[string]string
	sources      map[string]contextSourceState
	hydrated     bool
}

func newSessionPromptState(base map[string]promptSectionSnapshot) *sessionPromptState {
	baseDigests := make(map[string]string, len(base))
	for k, v := range base {
		baseDigests[k] = v.digest
	}
	return &sessionPromptState{
		baseSections: baseDigests,
		sections:     maps.Clone(baseDigests),
		sources:      make(map[string]contextSourceState),
	}
}

// resetAfterCompaction clears dynamic context source digests and restores
// section baselines so active dynamic context can be cleanly re-emitted after
// compaction shadows earlier tail reminders.
func (s *sessionPromptState) resetAfterCompaction() {
	if s == nil {
		return
	}
	s.sections = maps.Clone(s.baseSections)
	clear(s.sources)
}

var (
	contextBlockRegex      = regexp.MustCompile(`(?s)<context name="([^"]+)">\n(.*?)\n</context>`)
	systemUpdateBlockRegex = regexp.MustCompile(`(?s)<system-update section="([^"]+)"(?: action="([^"]+)")?>\n?(.*?)\n?</system-update>`)
)

// hydrateFromHistory reconstructs previously emitted dynamic context and system
// delta digests from persisted history so resuming a session across process
// restarts avoids redundant re-emission.
func (s *sessionPromptState) hydrateFromHistory(msgs []Message) {
	if s == nil || s.hydrated {
		return
	}
	s.hydrated = true
	for _, m := range msgs {
		if m.Role != RoleUser {
			continue
		}
		text := m.Text()
		if !strings.Contains(text, "<system-reminder>") {
			continue
		}
		for _, match := range contextBlockRegex.FindAllStringSubmatch(text, -1) {
			name := match[1]
			body := strings.TrimSpace(match[2])
			if name != "" && body != "" {
				s.sources[name] = contextSourceState{digest: sha256Hex(body)}
			}
		}
		for _, match := range systemUpdateBlockRegex.FindAllStringSubmatch(text, -1) {
			name := match[1]
			action := match[2]
			body := strings.TrimSpace(match[3])
			if name == "" {
				continue
			}
			if action == "retire" {
				delete(s.sections, name)
			} else if body != "" {
				s.sections[name] = sha256Hex(body)
			}
		}
	}
}

const maxTrackedPromptSessions = 1024

// promptStateStore maintains bounded per-session prompt states on an Agent.
type promptStateStore struct {
	mu     sync.Mutex
	states map[string]*sessionPromptState
	order  []string
}

func (p *promptStateStore) getOrCreate(sessionID string, base map[string]promptSectionSnapshot, priorHistory []Message) *sessionPromptState {
	if sessionID == "" {
		st := newSessionPromptState(base)
		st.hydrateFromHistory(priorHistory)
		return st
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.states == nil {
		p.states = make(map[string]*sessionPromptState)
	}
	// If the session store has no prior messages (new or reset session), start fresh.
	if len(priorHistory) == 0 {
		st := newSessionPromptState(base)
		st.hydrated = true
		p.putLocked(sessionID, st)
		return st
	}
	if st, ok := p.states[sessionID]; ok {
		return st
	}
	st := newSessionPromptState(base)
	st.hydrateFromHistory(priorHistory)
	p.putLocked(sessionID, st)
	return st
}

func (p *promptStateStore) putLocked(sessionID string, st *sessionPromptState) {
	if _, exists := p.states[sessionID]; !exists {
		if len(p.states) >= maxTrackedPromptSessions && len(p.order) > 0 {
			oldest := p.order[0]
			p.order = p.order[1:]
			delete(p.states, oldest)
		}
		p.order = append(p.order, sessionID)
	}
	p.states[sessionID] = st
}

// prefixTracker verifies that consecutive model requests within a run are
// strict append-extensions of their predecessors whenever compaction did not run.
type prefixTracker struct {
	hasPrev       bool
	prevModel     string
	prevSystem    string
	prevTools     string
	prevMsgHashes []string
}

func (t *prefixTracker) check(ctx context.Context, rc *RunContext, req *Request, compacted bool, cb PrefixStabilityCallback) {
	sysHash := sha256Hex(req.System)
	toolsHash := hashToolSpecs(req.Tools)
	msgHashes := make([]string, len(req.Messages))
	for i, m := range req.Messages {
		msgHashes[i] = hashMessage(m)
	}

	if t.hasPrev && !compacted {
		var reason string
		switch {
		case req.Model != t.prevModel:
			reason = fmt.Sprintf("model changed mid-run from %q to %q", t.prevModel, req.Model)
		case sysHash != t.prevSystem:
			reason = "system prompt mutated mid-run"
		case toolsHash != t.prevTools:
			reason = "tool catalog mutated mid-run"
		case len(msgHashes) < len(t.prevMsgHashes):
			reason = fmt.Sprintf("message prefix shrunk without compaction (%d -> %d)", len(t.prevMsgHashes), len(msgHashes))
		default:
			for i, prev := range t.prevMsgHashes {
				if msgHashes[i] != prev {
					reason = fmt.Sprintf("message prefix mutated at index %d", i)
					break
				}
			}
		}
		if reason != "" {
			slog.WarnContext(ctx, "prompt prefix stability broken",
				"session_id", rc.SessionID,
				"run_id", rc.RunID,
				"turn", rc.Turn,
				"reason", reason,
			)
			if cb != nil {
				cb(ctx, rc, reason)
			}
		}
	}

	t.hasPrev = true
	t.prevModel = req.Model
	t.prevSystem = sysHash
	t.prevTools = toolsHash
	t.prevMsgHashes = msgHashes
}

func hashToolSpecs(specs []ToolSpec) string {
	h := sha256.New()
	for _, s := range specs {
		_, _ = fmt.Fprintf(h, "%d:%s|%d:%s|%d:", len(s.Name), s.Name, len(s.Description), s.Description, len(s.InputSchema))
		_, _ = h.Write(s.InputSchema)
		_, _ = h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashMessage(m Message) string {
	b, err := json.Marshal(m)
	if err != nil {
		return sha256Hex(string(m.Role) + ":" + m.Text())
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
