package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestNormalizeChatCompletionsURL(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"http://localhost:11434", "http://localhost:11434/v1/chat/completions"},
		{"http://localhost:11434/", "http://localhost:11434/v1/chat/completions"},
		{"http://localhost:11434/v1", "http://localhost:11434/v1/chat/completions"},
		{"http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"},
		{"http://localhost:11434/v1/chat/completions", "http://localhost:11434/v1/chat/completions"},
	}
	for _, tc := range cases {
		if got := normalizeChatCompletionsURL(tc.in); got != tc.want {
			t.Errorf("normalize(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestNormalizeReasoningEffort(t *testing.T) {
	if got := NormalizeReasoningEffort("off"); got != "none" {
		t.Fatalf("expected none, got %q", got)
	}
	if got := NormalizeReasoningEffort("xhigh"); got != "xhigh" {
		t.Fatalf("expected xhigh, got %q", got)
	}
	if got := NormalizeReasoningEffort(""); got != "" {
		t.Fatalf("expected empty, got %q", got)
	}
}

func TestStreamingReasoningToolCallsAndUsage(t *testing.T) {
	var capturedBody map[string]any
	client := NewClient("http://localhost:11434/v1", "")
	client.SetHTTPClient(&http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path != "/v1/chat/completions" {
				t.Errorf("unexpected path: %s", r.URL.Path)
			}
			if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
				t.Errorf("decode request body: %v", err)
			}

			pr, pw := io.Pipe()
			go func() {
				defer pw.Close()
				chunks := []string{
					`{"choices":[{"index":0,"delta":{"role":"assistant","reasoning":"Let me check "}}]}`,
					`{"choices":[{"index":0,"delta":{"reasoning_content":"the files."}}]}`,
					`{"choices":[{"index":0,"delta":{"content":"Running ls."}}]}`,
					`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":"}}]}}]}`,
					`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"ls -la\"}"}}]},"finish_reason":"tool_calls"}]}`,
					`{"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":35,"total_tokens":155}}`,
				}
				for _, c := range chunks {
					fmt.Fprintf(pw, "data: %s\n\n", c)
				}
				fmt.Fprint(pw, "data: [DONE]\n\n")
			}()

			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       pr,
			}, nil
		}),
	})
	var streamedThink, streamedContent strings.Builder

	resp, err := client.ChatCompletion(context.Background(), ChatRequest{
		Model:           "qwen4:35b-a3b-mlx-bf16",
		Messages:        []Message{{Role: "user", Content: "list files"}},
		ReasoningEffort: "high",
		ExtraBody:       map[string]any{"keep_alive": "10m"},
	}, StreamCallbacks{
		OnThinking: func(s string) { streamedThink.WriteString(s) },
		OnContent:  func(s string) { streamedContent.WriteString(s) },
	})
	if err != nil {
		t.Fatalf("ChatCompletion failed: %v", err)
	}

	if capturedBody["reasoning_effort"] != "high" {
		t.Fatalf("expected reasoning_effort=high, got %#v", capturedBody["reasoning_effort"])
	}
	if capturedBody["keep_alive"] != "10m" {
		t.Fatalf("expected extra_body keep_alive, got %#v", capturedBody["keep_alive"])
	}
	if resp.Thinking != "Let me check the files." || streamedThink.String() != resp.Thinking {
		t.Fatalf("unexpected thinking: resp=%q streamed=%q", resp.Thinking, streamedThink.String())
	}
	if resp.Message.Content != "Running ls." || streamedContent.String() != resp.Message.Content {
		t.Fatalf("unexpected content: resp=%q streamed=%q", resp.Message.Content, streamedContent.String())
	}
	if len(resp.Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.Message.ToolCalls))
	}
	tc := resp.Message.ToolCalls[0]
	if tc.ID != "call_1" || tc.Function.Name != "bash" || tc.Function.Arguments != `{"command":"ls -la"}` {
		t.Fatalf("unexpected tool call: %+v", tc)
	}
	if resp.Usage == nil || resp.Usage.PromptTokens != 120 || resp.Usage.CompletionTokens != 35 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
}

func TestInlineThinkTagSplittingAcrossChunks(t *testing.T) {
	var think, content strings.Builder
	s := newThinkSplitter(
		func(d string) { think.WriteString(d) },
		func(d string) { content.WriteString(d) },
	)
	for _, piece := range []string{"<thi", "nk>step 1 ", "step 2</th", "ink>Final ", "answer."} {
		s.Write(piece)
	}
	s.Flush()

	if think.String() != "step 1 step 2" {
		t.Fatalf("unexpected thinking: %q", think.String())
	}
	if content.String() != "Final answer." {
		t.Fatalf("unexpected content: %q", content.String())
	}
}
