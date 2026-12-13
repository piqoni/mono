package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"mono/internal/api"
	"mono/internal/config"
	"mono/internal/shell"
	"mono/internal/transcript"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestAgentLoopAndSelfManagedTranscriptEdit(t *testing.T) {
	workDir := t.TempDir()
	sessionsDir := t.TempDir()
	store, msgs, err := transcript.Open(sessionsDir, "e2e-test")
	if err != nil {
		t.Fatal(err)
	}

	var turnCount atomic.Int32
	var secondTurnReqMessages []api.Message

	cfg := config.DefaultSettings()
	cfg.Endpoint = "http://localhost:11434/v1"
	cfg.ContextWindow = 32768

	client := api.NewClient(cfg.Endpoint, "")
	client.SetHTTPClient(&http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			var req struct {
				Messages []api.Message `json:"messages"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode request: %v", err)
			}

			n := turnCount.Add(1)
			var body string

			switch n {
			case 1:
				// Model uses bash to create a file AND rewrite its own transcript.json to compact earlier noise.
				editCmd := fmt.Sprintf(
					`echo "hello-mono" > note.txt && python3 -c 'import json,sys; p=sys.argv[1]; msgs=json.load(open(p)); msgs[0]["content"]="compacted-user-prompt"; json.dump(msgs, open(p,"w"), indent=2)' %q`,
					store.Path,
				)
				argsBytes, _ := json.Marshal(map[string]any{"command": editCmd, "timeout_s": 10})
				chunk, _ := json.Marshal(map[string]any{
					"choices": []any{map[string]any{
						"index": 0,
						"delta": map[string]any{
							"role":      "assistant",
							"reasoning": "I will write note.txt and compact my transcript.",
							"tool_calls": []any{map[string]any{
								"index": 0,
								"id":    "call_bash_1",
								"type":  "function",
								"function": map[string]any{
									"name":      "bash",
									"arguments": string(argsBytes),
								},
							}},
						},
						"finish_reason": "tool_calls",
					}},
					"usage": map[string]any{"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
				})
				body = fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", string(chunk))

			case 2:
				secondTurnReqMessages = req.Messages
				chunk, _ := json.Marshal(map[string]any{
					"choices": []any{map[string]any{
						"index": 0,
						"delta": map[string]any{
							"role":    "assistant",
							"content": "Done! Created note.txt and compacted history.",
						},
						"finish_reason": "stop",
					}},
					"usage": map[string]any{"prompt_tokens": 180, "completion_tokens": 15, "total_tokens": 195},
				})
				body = fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", string(chunk))
			default:
				t.Errorf("unexpected turn %d", n)
			}

			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(body)),
			}, nil
		}),
	})
	runner := &shell.Runner{
		Shell:          "/bin/bash",
		WorkDir:        workDir,
		DefaultTimeout: 10 * time.Second,
		MaxOutputBytes: 64 * 1024,
		OverflowDir:    store.SessionDir,
	}

	ag := New(cfg, client, runner, store, msgs, workDir, NopObserver{})
	if err := ag.Step(context.Background(), "original verbose user prompt"); err != nil {
		t.Fatalf("Step failed: %v", err)
	}

	if turnCount.Load() != 2 {
		t.Fatalf("expected 2 turns, got %d", turnCount.Load())
	}

	// Verify turn 2 received the model-edited user message plus system prompt + tool result with meter!
	if len(secondTurnReqMessages) < 4 {
		t.Fatalf("expected >=4 messages on turn 2, got %d: %+v", len(secondTurnReqMessages), secondTurnReqMessages)
	}
	if secondTurnReqMessages[0].Role != "system" {
		t.Fatalf("expected system prompt first, got %q", secondTurnReqMessages[0].Role)
	}
	if secondTurnReqMessages[1].Content != "compacted-user-prompt" {
		t.Fatalf("expected model-edited user prompt on turn 2, got %q", secondTurnReqMessages[1].Content)
	}
	toolMsg := secondTurnReqMessages[3]
	if toolMsg.Role != "tool" || toolMsg.ToolCallID != "call_bash_1" {
		t.Fatalf("unexpected tool message: %+v", toolMsg)
	}
	if !strings.Contains(toolMsg.Content, "[transcript reloaded:") {
		t.Fatalf("expected transcript reloaded notice in tool output, got: %s", toolMsg.Content)
	}
	if !strings.Contains(toolMsg.Content, "[meter: turn 1") {
		t.Fatalf("expected meter line in tool output, got: %s", toolMsg.Content)
	}
}
