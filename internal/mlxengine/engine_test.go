package mlxengine

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/mlx-go-lm/mlxlm/toolgrammar"

	"mono/internal/api"
)

func TestParseQwenXMLToolCalls(t *testing.T) {
	raw := "Checking files now.\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout_s>30</parameter>\n</function>\n</tool_call>"
	calls, stripped := parseQwenXMLToolCalls(raw)
	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(calls))
	}
	if calls[0].Function.Name != "bash" {
		t.Fatalf("expected bash, got %q", calls[0].Function.Name)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("invalid arguments JSON: %v (%s)", err, calls[0].Function.Arguments)
	}
	if args["command"] != "ls -la" || args["timeout_s"] != "30" {
		t.Fatalf("unexpected args: %#v", args)
	}
	if strings.TrimSpace(stripped) != "Checking files now." {
		t.Fatalf("unexpected stripped text: %q", stripped)
	}
}

func TestConvertToolCallsAndPrefixLen(t *testing.T) {
	calls := convertToolCalls([]*toolgrammar.Call{
		{Name: "bash", Arguments: map[string]any{"command": "echo hi"}},
	})
	if len(calls) != 1 || calls[0].ID != "call_1" || calls[0].Function.Name != "bash" {
		t.Fatalf("unexpected converted calls: %+v", calls)
	}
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
