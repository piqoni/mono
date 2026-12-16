package mlxengine

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
	"unicode/utf8"

	"mono/internal/api"
)

func testBashTools() []api.ToolDefinition {
	return []api.ToolDefinition{
		{
			Type: "function",
			Function: api.FunctionDefinition{
				Name:        "bash",
				Description: "Execute a bash command.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{
							"type":        "string",
							"description": "The bash command to run.",
						},
						"timeout_s": map[string]any{
							"type":        "integer",
							"description": "Timeout in seconds.",
						},
					},
					"required": []string{"command"},
				},
			},
		},
	}
}

func TestRenderQwen4ChatPromptMultiTurnTools(t *testing.T) {
	tools := testBashTools()
	msgs := []api.Message{
		{Role: "system", Content: "You are mono."},
		{Role: "user", Content: "Check markdown.go"},
		{
			Role:     "assistant",
			Thinking: "Let me list files and inspect markdown.go.",
			Content:  "",
			ToolCalls: []api.ToolCall{
				{
					ID:   "call_1",
					Type: "function",
					Function: api.FunctionCall{
						Name:      "bash",
						Arguments: `{"command":"ls -la","timeout_s":30}`,
					},
				},
				{
					ID:   "call_2",
					Type: "function",
					Function: api.FunctionCall{
						Name:      "bash",
						Arguments: `{"command":"cat internal/ui/markdown.go"}`,
					},
				},
			},
		},
		// Intentionally out-of-order tool results to verify stable reordering by tool_call_id.
		{Role: "tool", ToolCallID: "call_2", Content: "package ui"},
		{Role: "tool", ToolCallID: "call_1", Content: "total 16"},
	}

	got, err := renderQwen4ChatPrompt(msgs, tools, "")
	if err != nil {
		t.Fatalf("renderQwen4ChatPrompt: %v", err)
	}

	// Leading Qwen4 system turn with effort and XML tool format.
	if !strings.HasPrefix(got, "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n") {
		t.Fatalf("missing Qwen4 system preamble:\n%s", got)
	}
	if !strings.Contains(got, "<function={function-name}>") {
		t.Fatalf("missing Qwen4 XML tool instructions:\n%s", got)
	}
	// Caller system turn follows as its own turn.
	if !strings.Contains(got, "<|im_start|>system\nYou are mono.<|im_end|>\n") {
		t.Fatalf("missing caller system turn:\n%s", got)
	}
	// Assistant turn preserves thinking + XML tool calls.
	wantCall1 := "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout_s>\n30\n</parameter>\n</function>\n</tool_call>"
	if !strings.Contains(got, "<think>Let me list files and inspect markdown.go.</think>"+wantCall1) {
		t.Fatalf("assistant XML tool call mismatch:\n%s", got)
	}
	// Tool turns use native <|im_start|>tool\n...\n<|im_end|>\n and are reordered call_1 before call_2.
	idx1 := strings.Index(got, "<|im_start|>tool\ntotal 16\n<|im_end|>\n")
	idx2 := strings.Index(got, "<|im_start|>tool\npackage ui\n<|im_end|>\n")
	if idx1 < 0 || idx2 < 0 || idx1 >= idx2 {
		t.Fatalf("expected call_1 tool turn before call_2 tool turn (idx1=%d idx2=%d):\n%s", idx1, idx2, got)
	}
	// Generation prompt opens <think> with no trailing newline.
	if !strings.HasSuffix(got, "<|im_start|>assistant\n<think>") {
		t.Fatalf("unexpected generation prompt suffix: %q", got[len(got)-40:])
	}

	// Effort "off" / "none" closes <think></think> immediately.
	gotOff, err := renderQwen4ChatPrompt([]api.Message{{Role: "user", Content: "hi"}}, tools, "off")
	if err != nil {
		t.Fatalf("renderQwen4ChatPrompt(off): %v", err)
	}
	if !strings.Contains(gotOff, "Reasoning effort is set to off.") {
		t.Fatalf("expected off effort header: %q", gotOff)
	}
	if !strings.HasSuffix(gotOff, "<|im_start|>assistant\n<think></think>") {
		t.Fatalf("expected closed think block when effort=off, got suffix %q", gotOff[len(gotOff)-40:])
	}
}

func TestStreamOutputParserQwen4EverySplit(t *testing.T) {
	const raw = "Need to inspect markdown.go and git log." +
		"</think>" +
		"Checking both now." +
		"<tool_call>\n<function=bash>\n<parameter=command>\nls -la && git log -1 2>/dev/null\n</parameter>\n<parameter=timeout_s>\n45\n</parameter>\n</function>\n</tool_call>" +
		"<tool_call>\n<function=bash>\n<parameter=command>\ngrep -n '</parameter>' internal/ui/markdown.go\n</parameter>\n</function>\n</tool_call>"

	tools := testBashTools()
	check := func(t *testing.T, chunks []string) {
		t.Helper()
		p := newStreamOutputParser(true, tools)
		var think, content strings.Builder
		for _, ch := range chunks {
			td, cd := p.Feed(ch)
			think.WriteString(td)
			content.WriteString(cd)
		}
		td, cd := p.Flush()
		think.WriteString(td)
		content.WriteString(cd)

		if got, want := think.String(), "Need to inspect markdown.go and git log."; got != want {
			t.Fatalf("thinking = %q, want %q", got, want)
		}
		if got, want := content.String(), "Checking both now."; got != want {
			t.Fatalf("content = %q, want %q", got, want)
		}
		calls := p.Calls()
		if len(calls) != 2 {
			t.Fatalf("calls = %d, want 2 (%+v)", len(calls), calls)
		}
		var args0, args1 map[string]any
		if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args0); err != nil {
			t.Fatalf("call 0 invalid JSON: %v", err)
		}
		if args0["command"] != "ls -la && git log -1 2>/dev/null" {
			t.Fatalf("call 0 command = %q", args0["command"])
		}
		if args0["timeout_s"] != float64(45) {
			t.Fatalf("call 0 timeout_s = %#v, want 45", args0["timeout_s"])
		}
		if err := json.Unmarshal([]byte(calls[1].Function.Arguments), &args1); err != nil {
			t.Fatalf("call 1 invalid JSON: %v", err)
		}
		if args1["command"] != "grep -n '</parameter>' internal/ui/markdown.go" {
			t.Fatalf("call 1 command = %q", args1["command"])
		}
	}

	t.Run("whole", func(t *testing.T) {
		check(t, []string{raw})
	})
	t.Run("one_rune_per_chunk", func(t *testing.T) {
		var chunks []string
		for _, r := range raw {
			chunks = append(chunks, string(r))
		}
		check(t, chunks)
	})
	for split := 0; split <= len(raw); split++ {
		if !utf8.ValidString(raw[:split]) || !utf8.ValidString(raw[split:]) {
			continue
		}
		check(t, []string{raw[:split], raw[split:]})
	}
}

func TestStreamOutputParserEdgeCases(t *testing.T) {
	tools := testBashTools()

	t.Run("missing_think_close_before_tool_call", func(t *testing.T) {
		p := newStreamOutputParser(true, tools)
		td, cd := p.Feed("Let me run ls.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>")
		ft, fc := p.Flush()
		if got := td + ft; got != "Let me run ls." {
			t.Fatalf("thinking = %q, want %q", got, "Let me run ls.")
		}
		if got := cd + fc; got != "" {
			t.Fatalf("content = %q, want empty", got)
		}
		if len(p.Calls()) != 1 || p.Calls()[0].Function.Name != "bash" {
			t.Fatalf("expected 1 bash call, got %+v", p.Calls())
		}
	})

	t.Run("missing_tool_call_close_at_eof_recovers_complete_function", func(t *testing.T) {
		p := newStreamOutputParser(true, tools)
		p.Feed("Plan</think><tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>")
		_, fc := p.Flush()
		if fc != "" {
			t.Fatalf("unexpected flushed content: %q", fc)
		}
		if len(p.Calls()) != 1 || p.Calls()[0].Function.Arguments != `{"command":"pwd"}` {
			t.Fatalf("expected recovered call, got %+v", p.Calls())
		}
	})

	t.Run("truncated_tool_call_at_eof_never_executes_and_never_swallows", func(t *testing.T) {
		p := newStreamOutputParser(true, tools)
		_, c1 := p.Feed("Plan</think>Before<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /tmp/partial")
		_, c2 := p.Flush()
		if len(p.Calls()) != 0 {
			t.Fatalf("must not execute truncated tool call, got %+v", p.Calls())
		}
		if got := c1 + c2; !strings.Contains(got, "Before") || !strings.Contains(got, "<tool_call>") {
			t.Fatalf("expected visible fallback content, got %q", got)
		}
	})

	t.Run("json_tool_call_and_stringified_args", func(t *testing.T) {
		p := newStreamOutputParser(false, tools)
		p.Feed(`<tool_call>{"name":"bash","arguments":"{\"command\":\"whoami\"}"}</tool_call>`)
		p.Flush()
		if len(p.Calls()) != 1 || p.Calls()[0].Function.Arguments != `{"command":"whoami"}` {
			t.Fatalf("expected unwrapped JSON args, got %+v", p.Calls())
		}
	})

	t.Run("unparseable_tool_call_never_silently_dropped", func(t *testing.T) {
		p := newStreamOutputParser(true, tools)
		_, c1 := p.Feed("Plan</think><tool_call>not valid xml or json</tool_call>")
		_, c2 := p.Flush()
		if len(p.Calls()) != 0 {
			t.Fatalf("expected 0 calls, got %+v", p.Calls())
		}
		if got := c1 + c2; got != "<tool_call>not valid xml or json</tool_call>" {
			t.Fatalf("unparseable block was swallowed: got %q", got)
		}
	})

	t.Run("prose_with_angle_brackets_streams_immediately", func(t *testing.T) {
		p := newStreamOutputParser(false, tools)
		_, c1 := p.Feed("if a < b && c > d ")
		if !strings.Contains(c1, "if a < b && c > d") {
			t.Fatalf("prose with '<' stalled instead of streaming: got %q", c1)
		}
	})
}

func TestPrefixLenAndChatConfig(t *testing.T) {
	if got := commonPrefixLen([]int32{1, 2, 3, 4}, []int32{1, 2, 9}); got != 2 {
		t.Fatalf("expected LCP 2, got %d", got)
	}
	cfg := buildChatTemplateConfig([]api.ToolDefinition{{Type: "function", Function: api.FunctionDefinition{Name: "bash"}}}, "off")
	if cfg.EnableThinking == nil || *cfg.EnableThinking {
		t.Fatalf("expected EnableThinking=false for effort=off")
	}
	if len(cfg.Tools) != 1 {
		t.Fatalf("expected 1 tool in chat template config, got %d", len(cfg.Tools))
	}
}

func TestShortlistAcceptAndResidualSampling(t *testing.T) {
	// Target row 0: token 10 has ~0.9999 mass; row 1 (bonus): token 42 has ~0.9999 mass.
	// Draft proposed token 10 with q=0.5 -> must always accept and draw bonus token 42!
	topIdx := []int32{
		11, 10, 12, // unsorted as returned by Argpartition
		41, 43, 42,
	}
	topLogits := []float32{
		0.0, 20.0, -5.0,
		-1.0, -2.0, 20.0,
	}
	tLSE := []float32{20.0, 20.0}
	draftIDs := []int32{10}
	qAtDraft := []float32{0.5}
	qAtTop := []float32{0.2, 0.5, 0.3}

	acc, nextTok := acceptOrSampleShortlist(1, 3, draftIDs, topIdx, topLogits, tLSE, qAtDraft, qAtTop, 0.95, false)
	if acc != 1 || nextTok != 42 {
		t.Fatalf("expected accept=1 bonus=42, got accept=%d nextTok=%d", acc, nextTok)
	}

	// Draft proposed token 99 (outside shortlist => pDraft=0): must reject and sample
	// from residual max(0, p - q) which puts all mass on token 10!
	acc, nextTok = acceptOrSampleShortlist(1, 3, []int32{99}, topIdx, topLogits, tLSE, []float32{0.9}, []float32{0.0, 0.0, 0.0}, 0.95, false)
	if acc != 0 || nextTok != 10 {
		t.Fatalf("expected reject (0) replacement=10, got accept=%d nextTok=%d", acc, nextTok)
	}

	// Top-P truncation check: probs [0.7, 0.25, 0.05] with topP=0.9 should keep top 2 and renormalize to 1.0.
	cands := make([]shortlistCand, 3)
	probs := make([]float64, 3)
	logits := []float32{float32(math.Log(0.25)), float32(math.Log(0.05)), float32(math.Log(0.70))}
	keep := buildShortlistProbs([]int32{2, 3, 1}, logits, 0.0, 0.9, false, cands, probs)
	if keep != 2 {
		t.Fatalf("expected topP=0.9 to keep 2 tokens, got %d", keep)
	}
	if cands[0].id != 1 || cands[1].id != 2 {
		t.Fatalf("expected sorted ids [1, 2], got [%d, %d]", cands[0].id, cands[1].id)
	}
	if math.Abs(probs[0]+probs[1]-1.0) > 1e-6 {
		t.Fatalf("expected normalized probs sum=1, got %v", probs[:keep])
	}
}
