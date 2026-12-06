package react

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// FileStore persists conversation history to disk as JSON files,
// using atomic write-and-rename for crash resistance.
type FileStore struct {
	dir string
	mu  sync.RWMutex
}

type fileSessionRecord struct {
	SessionID string    `json:"session_id"`
	Messages  []Message `json:"messages"`
	UpdatedAt time.Time `json:"updated_at"`
}

// NewFileStore creates or opens a directory-backed session store.
func NewFileStore(dir string) (*FileStore, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("react: failed to create store directory: %w", err)
	}
	return &FileStore{dir: dir}, nil
}

const (
	// maxHexSessionIDBytes keeps hex filenames well below the 255-byte filesystem NAME_MAX
	// limit even with ".tmp.<8-hex>" suffixes. Longer IDs fall back to SHA-256 filenames.
	maxHexSessionIDBytes = 96
	hashedSessionPrefix  = "sha256_"
)

func (s *FileStore) fileKey(id string) string {
	if len(id) <= maxHexSessionIDBytes {
		return hex.EncodeToString([]byte(id))
	}
	sum := sha256.Sum256([]byte(id))
	return hashedSessionPrefix + hex.EncodeToString(sum[:])
}

func (s *FileStore) filePath(id string) string {
	return filepath.Join(s.dir, s.fileKey(id)+".json")
}

// Load loads messages for sessionID. If the session does not exist,
// an empty slice and nil error are returned.
func (s *FileStore) Load(_ context.Context, sessionID string) ([]Message, error) {
	if sessionID == "" {
		return nil, errors.New("react: empty session ID")
	}
	s.mu.RLock()
	defer s.mu.RUnlock()

	p := s.filePath(sessionID)
	data, err := os.ReadFile(p)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("react: failed to read session file: %w", err)
	}

	var rec fileSessionRecord
	if err := json.Unmarshal(data, &rec); err != nil {
		return nil, fmt.Errorf("react: failed to parse session file: %w", err)
	}
	return CloneMessages(rec.Messages), nil
}

// Append appends messages to sessionID.
func (s *FileStore) Append(ctx context.Context, sessionID string, msgs ...Message) error {
	if sessionID == "" {
		return errors.New("react: empty session ID")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	var existing []Message
	p := s.filePath(sessionID)
	if data, err := os.ReadFile(p); err == nil {
		var rec fileSessionRecord
		if err := json.Unmarshal(data, &rec); err == nil {
			existing = rec.Messages
		} else {
			return fmt.Errorf("react: failed to parse session file: %w", err)
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("react: failed to read session file: %w", err)
	}

	existing = append(existing, CloneMessages(msgs)...)
	return s.atomicWrite(sessionID, existing)
}

// Replace overwrites the message history of sessionID.
func (s *FileStore) Replace(_ context.Context, sessionID string, msgs []Message) error {
	if sessionID == "" {
		return errors.New("react: empty session ID")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	return s.atomicWrite(sessionID, CloneMessages(msgs))
}

// Delete deletes the session history file.
func (s *FileStore) Delete(_ context.Context, sessionID string) error {
	if sessionID == "" {
		return errors.New("react: empty session ID")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	p := s.filePath(sessionID)
	if err := os.Remove(p); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("react: failed to delete session file: %w", err)
	}
	return nil
}

// Sessions returns all stored session IDs.
func (s *FileStore) Sessions() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return nil
	}

	var out []string
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") || strings.Contains(entry.Name(), ".tmp") {
			continue
		}
		stem := strings.TrimSuffix(entry.Name(), ".json")
		if strings.HasPrefix(stem, hashedSessionPrefix) {
			data, err := os.ReadFile(filepath.Join(s.dir, entry.Name()))
			if err != nil {
				continue
			}
			var rec fileSessionRecord
			if json.Unmarshal(data, &rec) == nil && rec.SessionID != "" {
				out = append(out, rec.SessionID)
			}
			continue
		}
		if raw, err := hex.DecodeString(stem); err == nil && len(raw) > 0 {
			out = append(out, string(raw))
		}
	}
	return out
}

func (s *FileStore) atomicWrite(sessionID string, msgs []Message) error {
	rec := fileSessionRecord{
		SessionID: sessionID,
		Messages:  msgs,
		UpdatedAt: time.Now(),
	}
	data, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("react: failed to marshal session: %w", err)
	}

	f, err := os.CreateTemp(s.dir, s.fileKey(sessionID)+".tmp.*")
	if err != nil {
		return fmt.Errorf("react: failed to create temp file: %w", err)
	}
	tmpPath := f.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if err := f.Chmod(0o600); err != nil {
		_ = f.Close()
		return fmt.Errorf("react: failed to set temp file permissions: %w", err)
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return fmt.Errorf("react: failed to write temp file: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("react: failed to sync temp file: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("react: failed to close temp file: %w", err)
	}

	targetPath := s.filePath(sessionID)
	if err := os.Rename(tmpPath, targetPath); err != nil {
		return fmt.Errorf("react: failed to commit session file: %w", err)
	}
	cleanup = false

	if dirFile, err := os.Open(s.dir); err == nil {
		_ = dirFile.Sync()
		_ = dirFile.Close()
	}
	return nil
}
