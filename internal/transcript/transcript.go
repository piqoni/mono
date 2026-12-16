package transcript

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"mono/internal/api"
)

// Store manages the model-editable transcript.json file for a single session.
type Store struct {
	SessionID  string
	SessionDir string
	Path       string

	lastHash  [32]byte
	lastValid []api.Message
}

// NewSessionID creates a readable, sortable, collision-free session identifier.
func NewSessionID() string {
	var b [3]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%s-%s", time.Now().Format("20060102-150405"), hex.EncodeToString(b[:]))
}

// Open creates or resumes a session store under sessionsDir/<sessionID>/transcript.json.
func Open(sessionsDir, sessionID string) (*Store, []api.Message, error) {
	if sessionID == "" {
		sessionID = NewSessionID()
	}
	if strings.ContainsAny(sessionID, `/\`) || sessionID == "." || sessionID == ".." {
		return nil, nil, fmt.Errorf("invalid session id %q", sessionID)
	}
	dir := filepath.Join(sessionsDir, sessionID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, nil, fmt.Errorf("create session dir: %w", err)
	}
	path := filepath.Join(dir, "transcript.json")
	s := &Store{
		SessionID:  sessionID,
		SessionDir: dir,
		Path:       path,
	}

	data, err := os.ReadFile(path)
	if err == nil {
		msgs, vErr := parseAndValidate(data)
		if vErr != nil {
			return nil, nil, fmt.Errorf("existing transcript %s is invalid: %w", path, vErr)
		}
		s.lastHash = sha256.Sum256(data)
		s.lastValid = cloneMessages(msgs)
		return s, msgs, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, nil, fmt.Errorf("read transcript %s: %w", path, err)
	}

	if err := s.Save([]api.Message{}); err != nil {
		return nil, nil, err
	}
	return s, []api.Message{}, nil
}

// SessionSummary describes a saved session on disk for --resume and /sessions.
type SessionSummary struct {
	ID           string
	ModTime      time.Time
	MessageCount int
	Preview      string
}

// ListSessions returns saved sessions inside sessionsDir sorted newest-first.
// If limit > 0, at most limit entries are returned.
func ListSessions(sessionsDir string, limit int) ([]SessionSummary, error) {
	entries, err := os.ReadDir(sessionsDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var out []SessionSummary
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		tp := filepath.Join(sessionsDir, e.Name(), "transcript.json")
		info, err := os.Stat(tp)
		if err != nil {
			continue
		}
		sum := SessionSummary{
			ID:      e.Name(),
			ModTime: info.ModTime(),
		}
		if data, rErr := os.ReadFile(tp); rErr == nil {
			if msgs, pErr := parseAndValidate(data); pErr == nil {
				sum.MessageCount = len(msgs)
				for i := len(msgs) - 1; i >= 0; i-- {
					if msgs[i].Role == "user" && strings.TrimSpace(msgs[i].Content) != "" {
						sum.Preview = oneLinePreview(msgs[i].Content, 64)
						break
					}
				}
			}
		}
		out = append(out, sum)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].ModTime.After(out[j].ModTime)
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

// ResolveSessionID resolves an empty query to the latest session, or matches an exact
// session ID or unique prefix/suffix inside sessionsDir.
func ResolveSessionID(sessionsDir, query string) (string, error) {
	q := strings.TrimSpace(query)
	if q == "" {
		id, err := LatestSessionID(sessionsDir)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return "", fmt.Errorf("no saved sessions found in %s", sessionsDir)
			}
			return "", err
		}
		return id, nil
	}
	if strings.ContainsAny(q, `/\`) || q == "." || q == ".." {
		return "", fmt.Errorf("invalid session id %q", q)
	}
	exactPath := filepath.Join(sessionsDir, q, "transcript.json")
	if _, err := os.Stat(exactPath); err == nil {
		return q, nil
	}

	sessions, err := ListSessions(sessionsDir, 0)
	if err != nil {
		return "", err
	}
	var matches []string
	for _, s := range sessions {
		if strings.HasPrefix(s.ID, q) || strings.HasSuffix(s.ID, q) {
			matches = append(matches, s.ID)
		}
	}
	switch len(matches) {
	case 1:
		return matches[0], nil
	case 0:
		return "", fmt.Errorf("session %q not found in %s (run --sessions or /sessions to list saved sessions)", q, sessionsDir)
	default:
		return "", fmt.Errorf("session %q is ambiguous; matches: %s", q, strings.Join(matches, ", "))
	}
}

func oneLinePreview(s string, maxRunes int) string {
	s = strings.Join(strings.Fields(s), " ")
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	if maxRunes <= 3 {
		return string(runes[:maxRunes])
	}
	return string(runes[:maxRunes-1]) + "…"
}

// LatestSessionID returns the most recently modified session directory inside sessionsDir.
func LatestSessionID(sessionsDir string) (string, error) {
	entries, err := os.ReadDir(sessionsDir)
	if err != nil {
		return "", err
	}
	type candidate struct {
		id      string
		modTime time.Time
	}
	var cands []candidate
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		tp := filepath.Join(sessionsDir, e.Name(), "transcript.json")
		info, err := os.Stat(tp)
		if err != nil {
			continue
		}
		cands = append(cands, candidate{id: e.Name(), modTime: info.ModTime()})
	}
	if len(cands) == 0 {
		return "", os.ErrNotExist
	}
	sort.Slice(cands, func(i, j int) bool {
		return cands[i].modTime.After(cands[j].modTime)
	})
	return cands[0].id, nil
}

// Save atomically writes messages to transcript.json and updates the validated snapshot.
func (s *Store) Save(msgs []api.Message) error {
	if msgs == nil {
		msgs = []api.Message{}
	}
	data, err := json.MarshalIndent(msgs, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal transcript: %w", err)
	}
	data = append(data, '\n')

	if err := atomicWriteFile(s.Path, data, 0o600); err != nil {
		return fmt.Errorf("write transcript: %w", err)
	}
	s.lastHash = sha256.Sum256(data)
	s.lastValid = cloneMessages(msgs)
	return nil
}

// SyncAfterTool checks whether the model edited transcript.json during a tool call.
// If edited and valid, returns the new messages and edited=true.
// If edited and invalid (or deleted), restores the previous valid snapshot and returns a warning.
func (s *Store) SyncAfterTool(current []api.Message) (msgs []api.Message, edited bool, warning string) {
	data, err := os.ReadFile(s.Path)
	if err != nil {
		_ = s.Save(s.lastValid)
		return cloneMessages(s.lastValid), false, fmt.Sprintf("transcript.json could not be read (%v); restored previous valid snapshot", err)
	}
	sum := sha256.Sum256(data)
	if sum == s.lastHash {
		return current, false, ""
	}

	parsed, vErr := parseAndValidate(data)
	if vErr != nil {
		_ = s.Save(s.lastValid)
		return cloneMessages(s.lastValid), false, fmt.Sprintf("transcript.json edit reverted (%v); restored previous valid snapshot", vErr)
	}

	s.lastHash = sum
	s.lastValid = cloneMessages(parsed)
	return parsed, true, ""
}

// HasPendingToolCall checks if msgs ends with an assistant message (followed optionally by
// already-answered tool messages) whose tool_calls includes toolCallID.
func HasPendingToolCall(msgs []api.Message, toolCallID string) bool {
	for i := len(msgs) - 1; i >= 0; i-- {
		m := msgs[i]
		if m.Role == "tool" {
			continue
		}
		if m.Role == "assistant" {
			for _, tc := range m.ToolCalls {
				if tc.ID == toolCallID {
					return true
				}
			}
		}
		return false
	}
	return false
}

// EstimateTokens returns a rough token estimate (~4 bytes/token) for the transcript.
func EstimateTokens(msgs []api.Message) int {
	data, err := json.Marshal(msgs)
	if err != nil {
		return 0
	}
	return (len(data) + 3) / 4
}

func parseAndValidate(data []byte) ([]api.Message, error) {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" || !strings.HasPrefix(trimmed, "[") {
		return nil, errors.New("must be a JSON array of messages")
	}

	var msgs []api.Message
	if err := json.Unmarshal(data, &msgs); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	if msgs == nil {
		return nil, errors.New("transcript cannot be null")
	}

	knownToolIDs := make(map[string]bool)
	for i, m := range msgs {
		switch m.Role {
		case "user":
			// valid
		case "assistant":
			for j, tc := range m.ToolCalls {
				if strings.TrimSpace(tc.ID) == "" {
					return nil, fmt.Errorf("message[%d].tool_calls[%d] missing id", i, j)
				}
				if strings.TrimSpace(tc.Function.Name) == "" {
					return nil, fmt.Errorf("message[%d].tool_calls[%d] missing function.name", i, j)
				}
				if tc.Type == "" {
					msgs[i].ToolCalls[j].Type = "function"
				}
				knownToolIDs[tc.ID] = true
			}
		case "tool":
			if strings.TrimSpace(m.ToolCallID) == "" {
				return nil, fmt.Errorf("message[%d] with role 'tool' missing tool_call_id", i)
			}
			if !knownToolIDs[m.ToolCallID] {
				return nil, fmt.Errorf("message[%d] references unknown tool_call_id %q (no preceding assistant tool_call)", i, m.ToolCallID)
			}
		default:
			return nil, fmt.Errorf("message[%d] has invalid role %q (allowed: user, assistant, tool)", i, m.Role)
		}
	}
	return msgs, nil
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".transcript-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func cloneMessages(in []api.Message) []api.Message {
	out := make([]api.Message, len(in))
	for i, m := range in {
		cp := m
		if len(m.ToolCalls) > 0 {
			cp.ToolCalls = append([]api.ToolCall(nil), m.ToolCalls...)
		}
		out[i] = cp
	}
	return out
}
