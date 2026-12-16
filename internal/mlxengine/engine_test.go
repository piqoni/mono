package mlxengine

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"

	"mono/internal/api"
)

func TestQwen4RendererAndParserRoundTrip(t *testing.T) {
	tools := toOllamaTools([]api.ToolDefinition{{
		Type: "function",
		Function: api.FunctionDefinition{
			Name:        "bash",
			Description: "Run a bash command.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string"},
				},
				"required": []string{"command"},
			},
		},
	}})
	if len(tools) != 1 || tools[0].Function.Name != "bash" {
		t.Fatalf("unexpected converted tools: %+v", tools)
	}

	msgs := toOllamaMessages([]api.Message{
		{Role: "system", Content: "You are mono."},
		{Role: "user", Content: "list files"},
	})
	think := toOllamaThinkValue("xhigh")

	p := parsers.ParserForName("qwen4")
	if p == nil {
		t.Fatal("expected qwen4 parser to be registered in Ollama")
	}
	tools = p.Init(tools, nil, think)

	rendered, err := renderers.RenderWithRenderer("qwen4", msgs, tools, think)
	if err != nil {
		t.Fatalf("RenderWithRenderer(qwen4) failed: %v", err)
	}
	if !strings.Contains(rendered, "bash") || !strings.Contains(rendered, "list files") {
		t.Fatalf("rendered prompt missing expected content: %s", rendered)
	}

	// Simulate Qwen4 streaming output: thinking -> </think> -> XML tool call.
	chunks := []string{
		"Need to inspect directory.\n",
		"</think>\n",
		"<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
	}
	var thinkOut, contentOut strings.Builder
	var parsedCalls []api.ToolCall
	for _, ch := range chunks {
		c, th, calls, err := p.Add(ch, false)
		if err != nil {
			t.Fatalf("parser.Add failed: %v", err)
		}
		thinkOut.WriteString(th)
		contentOut.WriteString(c)
		parsedCalls = append(parsedCalls, fromOllamaToolCalls(calls)...)
	}
	c, th, calls, err := p.Add("", true)
	if err != nil {
		t.Fatalf("parser.Add(done) failed: %v", err)
	}
	thinkOut.WriteString(th)
	contentOut.WriteString(c)
	parsedCalls = append(parsedCalls, fromOllamaToolCalls(calls)...)

	if !strings.Contains(thinkOut.String(), "Need to inspect directory.") {
		t.Fatalf("expected thinking trace, got %q", thinkOut.String())
	}
	if len(parsedCalls) != 1 || parsedCalls[0].Function.Name != "bash" {
		t.Fatalf("expected 1 bash tool call, got %+v", parsedCalls)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(parsedCalls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("invalid arguments JSON: %v (%s)", err, parsedCalls[0].Function.Arguments)
	}
	if args["command"] != "ls -la" {
		t.Fatalf("expected command 'ls -la', got %#v", args)
	}
}

func TestToOllamaThinkValue(t *testing.T) {
	if got := toOllamaThinkValue(""); got != nil {
		t.Fatalf("expected nil for empty effort, got %#v", got)
	}
	if got := toOllamaThinkValue("off"); got == nil || got.Value != "off" {
		t.Fatalf("expected off, got %#v", got)
	}
	if got := toOllamaThinkValue("none"); got == nil || got.Value != "off" {
		t.Fatalf("expected off for none, got %#v", got)
	}
	if got := toOllamaThinkValue("xhigh"); got == nil || got.Value != "xhigh" {
		t.Fatalf("expected xhigh, got %#v", got)
	}
}
