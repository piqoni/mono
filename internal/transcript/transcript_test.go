package transcript

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"mono/internal/api"
)

func TestOpenSaveAndModelEdit(t *testing.T) {
	dir := t.TempDir()
	store, msgs, err := Open(dir, "test-session")
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	if len(msgs) != 0 {
		t.Fatalf("expected empty messages, got %d", len(msgs))
	}

	initial := []api.Message{
		{Role: "user", Content: "first"},
		{Role: "assistant", Content: "noisy output"},
		{Role: "user", Content: "second"},
		{
			Role: "assistant",
			ToolCalls: []api.ToolCall{{
				ID:       "call_1",
				Type:     "function",
				Function: api.FunctionCall{Name: "bash", Arguments: `{"command":"echo hi"}`},
			}},
		},
	}
	if err := store.Save(initial); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	// Unchanged file returns edited=false.
	got, edited, warn := store.SyncAfterTool(initial)
	if edited || warn != "" || len(got) != 4 {
		t.Fatalf("expected unchanged sync, got edited=%v warn=%q len=%d", edited, warn, len(got))
	}

	// Simulate model pruning the first two messages during a bash call.
	pruned := []api.Message{
		{Role: "user", Content: "summary: first done; now second"},
		initial[3],
	}
	raw, _ := json.MarshalIndent(pruned, "", "  ")
	if err := os.WriteFile(store.Path, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	got, edited, warn = store.SyncAfterTool(initial)
	if !edited || warn != "" {
		t.Fatalf("expected valid edit, got edited=%v warn=%q", edited, warn)
	}
	if len(got) != 2 || got[0].Content != "summary: first done; now second" {
		t.Fatalf("unexpected reloaded messages: %+v", got)
	}
	if !HasPendingToolCall(got, "call_1") {
		t.Fatalf("expected call_1 to still be pending")
	}
}

func TestInvalidModelEditRollsBack(t *testing.T) {
	dir := t.TempDir()
	store, _, err := Open(dir, "rollback-test")
	if err != nil {
		t.Fatal(err)
	}
	orig := []api.Message{{Role: "user", Content: "hello"}}
	if err := store.Save(orig); err != nil {
		t.Fatal(err)
	}

	// Corrupt JSON
	if err := os.WriteFile(store.Path, []byte(`{"not":"an array"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	got, edited, warn := store.SyncAfterTool(orig)
	if edited || warn == "" {
		t.Fatalf("expected rollback warning, got edited=%v warn=%q", edited, warn)
	}
	if len(got) != 1 || got[0].Content != "hello" {
		t.Fatalf("expected original messages restored, got %+v", got)
	}

	// Verify file on disk was restored too
	disk, err := os.ReadFile(store.Path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(disk), `"hello"`) {
		t.Fatalf("expected restored transcript on disk, got %s", string(disk))
	}

	// Orphan tool message should also be rejected
	orphan := `[{"role":"tool","tool_call_id":"missing_id","content":"x"}]`
	if err := os.WriteFile(store.Path, []byte(orphan), 0o600); err != nil {
		t.Fatal(err)
	}
	_, edited, warn = store.SyncAfterTool(orig)
	if edited || !strings.Contains(warn, "missing_id") {
		t.Fatalf("expected orphan tool_call_id rejection, got edited=%v warn=%q", edited, warn)
	}
}
