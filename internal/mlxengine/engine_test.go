package mlxengine

import (
	"encoding/json"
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
