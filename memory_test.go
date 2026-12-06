package react

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestInMemory(t *testing.T) {
	runStoreTest(t, func() Store { return NewInMemory() })
}

func TestFileStore(t *testing.T) {
	runStoreTest(t, func() Store {
		fs, err := NewFileStore(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		return fs
	})

	dir := t.TempDir()
	fs, err := NewFileStore(dir)
	if err != nil {
		t.Fatal(err)
	}

	// Verify persistence across new FileStore instance pointing to same dir
	ctx := context.Background()
	_ = fs.Append(ctx, "persisted-session", UserText("remember me"))
	fs2, err := NewFileStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	msgs, err := fs2.Load(ctx, "persisted-session")
	if err != nil || len(msgs) != 1 || msgs[0].Text() != "remember me" {
		t.Fatalf("persistence failed: got %v, err %v", msgs, err)
	}
	sessions := fs2.Sessions()
	if len(sessions) == 0 {
		t.Fatal("expected at least one session in Sessions()")
	}

	// Long session ID (>150 bytes) must not fail with ENAMETOOLONG and must round-trip Sessions().
	longID := "tenant-" + strings.Repeat("abcdefghij", 18) // 187 bytes
	if err := fs2.Append(ctx, longID, UserText("long session msg")); err != nil {
		t.Fatalf("Append long session ID failed: %v", err)
	}
	gotLong, err := fs2.Load(ctx, longID)
	if err != nil || len(gotLong) != 1 || gotLong[0].Text() != "long session msg" {
		t.Fatalf("Load long session ID = %+v, err=%v", gotLong, err)
	}
	if !slices.Contains(fs2.Sessions(), longID) {
		t.Fatalf("Sessions() did not return long session ID: %v", fs2.Sessions())
	}
	if err := fs2.Delete(ctx, longID); err != nil {
		t.Fatalf("Delete long session ID failed: %v", err)
	}

	// Empty session ID must return error.
	if err := fs2.Append(ctx, "", UserText("x")); err == nil {
		t.Fatal("expected error on empty session ID")
	}
}

// runStoreTest exercises a Store implementation for conformance.
func runStoreTest(t *testing.T, newStore func() Store) {
	ctx := context.Background()

	t.Run("EmptyLoad", func(t *testing.T) {
		s := newStore()
		msgs, err := s.Load(ctx, "missing")
		if err != nil || len(msgs) != 0 {
			t.Fatalf("Load(missing) = %v, %v", msgs, err)
		}
	})

	t.Run("AppendLoadRoundTrip", func(t *testing.T) {
		s := newStore()
		in := []Message{
			UserText("hi"),
			{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "c1", Name: "t", Arguments: []byte(`{"x":1}`)}}},
			ToolResultMessage("c1", "t", []Part{TextPart("ok")}, true),
		}
		if err := s.Append(ctx, "a", in[0]); err != nil {
			t.Fatal(err)
		}
		if err := s.Append(ctx, "a", in[1:]...); err != nil {
			t.Fatal(err)
		}
		got, err := s.Load(ctx, "a")
		if err != nil || len(got) != 3 {
			t.Fatalf("Load = %d msgs, %v", len(got), err)
		}
		if got[0].Text() != "hi" || got[1].ToolCalls[0].Name != "t" || string(got[1].ToolCalls[0].Arguments) != `{"x":1}` ||
			got[2].ToolCallID != "c1" || !got[2].IsError || got[2].Text() != "ok" {
			t.Fatalf("round trip mismatch: %+v", got)
		}
		if other, _ := s.Load(ctx, "b"); len(other) != 0 {
			t.Fatal("sessions not isolated")
		}
	})

	t.Run("NoAliasing", func(t *testing.T) {
		s := newStore()
		m := UserText("orig")
		_ = s.Append(ctx, "a", m)
		m.Content[0].Text = "mutated"
		got, _ := s.Load(ctx, "a")
		got[0].Content[0].Text = "mutated2"
		again, _ := s.Load(ctx, "a")
		if again[0].Text() != "orig" {
			t.Fatalf("store aliased caller memory: %q", again[0].Text())
		}
	})

	t.Run("ReplaceDelete", func(t *testing.T) {
		s := newStore()
		_ = s.Append(ctx, "a", UserText("1"), UserText("2"))
		if err := s.Replace(ctx, "a", []Message{UserText("summary")}); err != nil {
			t.Fatal(err)
		}
		got, _ := s.Load(ctx, "a")
		if len(got) != 1 || got[0].Text() != "summary" {
			t.Fatalf("Replace: %+v", got)
		}
		if err := s.Delete(ctx, "a"); err != nil {
			t.Fatal(err)
		}
		got, _ = s.Load(ctx, "a")
		if len(got) != 0 {
			t.Fatal("Delete did not clear")
		}
	})

	t.Run("Concurrent", func(t *testing.T) {
		s := newStore()
		var wg sync.WaitGroup
		for i := range 20 {
			wg.Add(1)
			go func(val int) {
				defer wg.Done()
				_ = s.Append(ctx, "c", UserText(fmt.Sprint(val)))
				_, _ = s.Load(ctx, "c")
			}(i)
		}
		wg.Wait()
		got, _ := s.Load(ctx, "c")
		if len(got) != 20 {
			t.Fatalf("got %d messages", len(got))
		}
	})
}

func TestMemoryAndFileStoreEdgeCases(t *testing.T) {
	ctx := context.Background()

	// InMemory.Sessions
	mem := NewInMemory()
	_ = mem.Append(ctx, "s1", UserText("hi"))
	_ = mem.Append(ctx, "s2", UserText("yo"))
	if ss := mem.Sessions(); len(ss) != 2 || !slices.Contains(ss, "s1") || !slices.Contains(ss, "s2") {
		t.Fatalf("InMemory.Sessions() = %v", ss)
	}

	// NewFileStore failure when path is an existing regular file
	tmpFile := filepath.Join(t.TempDir(), "notadir")
	if err := os.WriteFile(tmpFile, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := NewFileStore(filepath.Join(tmpFile, "sub")); err == nil {
		t.Fatal("expected NewFileStore to fail under regular file")
	}

	dir := t.TempDir()
	fs, err := NewFileStore(dir)
	if err != nil {
		t.Fatal(err)
	}

	// Empty session ID errors on Load, Replace, Delete
	if _, err := fs.Load(ctx, ""); err == nil {
		t.Fatal("expected Load error on empty session ID")
	}
	if err := fs.Replace(ctx, "", nil); err == nil {
		t.Fatal("expected Replace error on empty session ID")
	}
	if err := fs.Delete(ctx, ""); err == nil {
		t.Fatal("expected Delete error on empty session ID")
	}

	// Corrupt JSON file triggers parse errors on Load and Append
	badPath := fs.filePath("corrupt")
	if err := os.WriteFile(badPath, []byte("{not-json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := fs.Load(ctx, "corrupt"); err == nil {
		t.Fatal("expected parse error on Load of corrupt JSON")
	}
	if err := fs.Append(ctx, "corrupt", UserText("x")); err == nil {
		t.Fatal("expected parse error on Append to corrupt JSON")
	}

	// Directory at target filePath triggers read error on Load and Append, delete error on Delete
	dirID := "dircollision"
	dirCollisionPath := fs.filePath(dirID)
	if err := os.MkdirAll(filepath.Join(dirCollisionPath, "nested"), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := fs.Load(ctx, dirID); err == nil {
		t.Fatal("expected read error on directory at session path")
	}
	if err := fs.Append(ctx, dirID, UserText("x")); err == nil {
		t.Fatal("expected read error on Append to directory path")
	}
	if err := fs.Delete(ctx, dirID); err == nil {
		t.Fatal("expected delete error on non-empty directory")
	}

	// Sessions() ignores directories, .tmp files, non-json files, and unreadable/corrupt hashed files
	_ = os.WriteFile(filepath.Join(dir, "ignore.txt"), []byte("x"), 0o600)
	_ = os.WriteFile(filepath.Join(dir, "foo.tmp.1234.json"), []byte("{}"), 0o600)
	_ = os.WriteFile(filepath.Join(dir, hashedSessionPrefix+"bad.json"), []byte("{invalid"), 0o600)
	_ = fs.Append(ctx, "valid-s", UserText("ok"))
	if ss := fs.Sessions(); !slices.Contains(ss, "valid-s") {
		t.Fatalf("expected valid-s in Sessions(), got %v", ss)
	}

	// Sessions() on removed directory returns nil
	missingFS := &FileStore{dir: filepath.Join(t.TempDir(), "gone")}
	if ss := missingFS.Sessions(); ss != nil {
		t.Fatalf("expected nil Sessions on missing dir, got %v", ss)
	}
	if err := missingFS.Replace(ctx, "x", []Message{UserText("a")}); err == nil {
		t.Fatal("expected atomicWrite error on missing dir")
	}

	// Verify no temp files remain after successful atomicWrite and rename failure cleans up temp file
	cleanDir := t.TempDir()
	cleanStore, err := NewFileStore(cleanDir)
	if err != nil {
		t.Fatal(err)
	}
	if err := cleanStore.Append(ctx, "s1", UserText("hello")); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(cleanDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp.") {
			t.Fatalf("unexpected leftover temp file: %s", e.Name())
		}
	}
}
