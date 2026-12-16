package mlxengine

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"unicode"

	"github.com/tmc/mlx-go-lm/mlxlm"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"

	"mono/internal/api"
	"mono/internal/ollamastore"
	"mono/internal/qwen4moe"
)

const (
	qwen4IMStart        = "<|im_start|>"
	qwen4IMEnd          = "<|im_end|>"
	qwen4ThinkOpen      = "<think>"
	qwen4ThinkClose     = "</think>"
	qwen4ToolPreamble   = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
	qwen4ToolPostamble  = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
	qwen4DefaultEffort  = "high"
)

func isQwen4Model(m models.LanguageModel, resolved *ollamastore.ResolvedModel) bool {
	if _, ok := any(m).(*qwen4moe.Model); ok {
		return true
	}
	if resolved != nil && strings.Contains(strings.ToLower(resolved.Ref), "qwen4") {
		return true
	}
	return false
}

func qwen4ReasoningEffort(effort string) string {
	switch api.NormalizeReasoningEffort(effort) {
	case "none":
		return "off"
	case "low":
		return "low"
	case "xhigh":
		return "xhigh"
	default:
		return qwen4DefaultEffort
	}
}

// renderQwen4ChatPrompt renders the exact official Qwen4 chat template
// (matching Qwen4's chat_template.jinja and Ollama's qwen4 renderer):
//   - Leading system turn with "Reasoning effort is set to <effort>." and XML tool registry
//   - Plain system/user turns
//   - Assistant turns with tight <think>...</think> and XML <tool_call><function=...> blocks
//   - Bare <|im_start|>tool\n...\n<|im_end|>\n turns (with stable tool_call_id ordering)
//   - Generation prompt <|im_start|>assistant\n<think> (closed immediately when effort=off)
func renderQwen4ChatPrompt(msgs []api.Message, tools []api.ToolDefinition, effort string) (string, error) {
	eff := qwen4ReasoningEffort(effort)

	var sb strings.Builder
	sb.WriteString(qwen4IMStart + "system\nReasoning effort is set to " + eff + ".")
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		sb.WriteString(qwen4ToolPreamble)
		for _, td := range tools {
			pyJSON, err := formatPythonJSON(td)
			if err != nil {
				return "", fmt.Errorf("render qwen4 tool %q: %w", td.Function.Name, err)
			}
			sb.WriteString(pyJSON)
			sb.WriteByte('\n')
		}
		sb.WriteString(qwen4ToolPostamble)
	}
	sb.WriteString(qwen4IMEnd + "\n")

	ordered := qwen4ReorderToolResults(msgs)
	for _, m := range ordered {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		switch role {
		case "system", "user":
			sb.WriteString(qwen4IMStart + role + "\n")
			sb.WriteString(m.Content)
			sb.WriteString(qwen4IMEnd + "\n")
		case "assistant":
			sb.WriteString(qwen4IMStart + "assistant\n")
			sb.WriteString(qwen4ThinkOpen)
			sb.WriteString(qwen4Strip(m.Thinking))
			sb.WriteString(qwen4ThinkClose)
			sb.WriteString(qwen4Strip(m.Content))
			for _, tc := range m.ToolCalls {
				if err := writeQwen4ToolCall(&sb, tc); err != nil {
					return "", err
				}
			}
			sb.WriteString(qwen4IMEnd + "\n")
		case "tool":
			sb.WriteString(qwen4IMStart + "tool\n")
			sb.WriteString(m.Content)
			sb.WriteString("\n" + qwen4IMEnd + "\n")
		default:
			sb.WriteString(qwen4IMStart + role + "\n")
			sb.WriteString(m.Content)
			sb.WriteString(qwen4IMEnd + "\n")
		}
	}

	sb.WriteString(qwen4IMStart + "assistant\n" + qwen4ThinkOpen)
	if eff == "off" {
		sb.WriteString(qwen4ThinkClose)
	}
	return sb.String(), nil
}

func writeQwen4ToolCall(sb *strings.Builder, tc api.ToolCall) error {
	sb.WriteString("<tool_call>\n<function=")
	sb.WriteString(tc.Function.Name)
	sb.WriteString(">\n")

	raw := strings.TrimSpace(tc.Function.Arguments)
	if raw != "" && raw != "{}" {
		var args map[string]any
		if err := json.Unmarshal([]byte(raw), &args); err == nil && len(args) > 0 {
			keys := make([]string, 0, len(args))
			for k := range args {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				v := args[k]
				var text string
				if s, ok := v.(string); ok {
					text = s
				} else {
					var err error
					text, err = formatPythonJSON(v)
					if err != nil {
						return fmt.Errorf("render qwen4 tool call %q arg %q: %w", tc.Function.Name, k, err)
					}
				}
				sb.WriteString("<parameter=")
				sb.WriteString(k)
				sb.WriteString(">\n")
				sb.WriteString(text)
				sb.WriteString("\n</parameter>\n")
			}
		}
	}

	sb.WriteString("</function>\n</tool_call>")
	return nil
}

// qwen4ReorderToolResults stably sorts each run of consecutive tool results into
// the order the preceding assistant called them, matching tool_call_id.
func qwen4ReorderToolResults(messages []api.Message) []api.Message {
	out := make([]api.Message, 0, len(messages))
	var byID map[string]int
	for i := 0; i < len(messages); {
		m := messages[i]
		switch m.Role {
		case "assistant":
			byID = make(map[string]int, len(m.ToolCalls))
			for pos, tc := range m.ToolCalls {
				if tc.ID == "" {
					continue
				}
				if _, exists := byID[tc.ID]; !exists {
					byID[tc.ID] = pos
				}
			}
			out = append(out, m)
			i++
		case "tool":
			start := i
			for i < len(messages) && messages[i].Role == "tool" {
				i++
			}
			out = append(out, qwen4SortToolRun(messages[start:i], byID)...)
		default:
			out = append(out, m)
			i++
		}
	}
	return out
}

func qwen4SortToolRun(run []api.Message, byID map[string]int) []api.Message {
	if len(run) <= 1 || len(byID) == 0 {
		return run
	}
	type entry struct {
		pos int
		msg api.Message
	}
	entries := make([]entry, len(run))
	for i, m := range run {
		pos, ok := byID[m.ToolCallID]
		if !ok {
			return run
		}
		entries[i] = entry{pos: pos, msg: m}
	}
	sort.SliceStable(entries, func(a, b int) bool {
		return entries[a].pos < entries[b].pos
	})
	sorted := make([]api.Message, len(entries))
	for i, e := range entries {
		sorted[i] = e.msg
	}
	return sorted
}

// qwen4Strip matches Python's str.strip() used by Jinja's trim filter.
func qwen4Strip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
	})
}

// formatPythonJSON formats v like Python's json.dumps (unescaped HTML, ", " and ": " separators).
func formatPythonJSON(v any) (string, error) {
	var rawBuf bytes.Buffer
	enc := json.NewEncoder(&rawBuf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	compact := bytes.TrimRight(rawBuf.Bytes(), "\n")

	var out strings.Builder
	out.Grow(len(compact) + len(compact)/8)
	inString := false
	escaped := false
	for _, c := range compact {
		out.WriteByte(c)
		switch {
		case escaped:
			escaped = false
		case inString && c == '\\':
			escaped = true
		case c == '"':
			inString = !inString
		case !inString && (c == ',' || c == ':'):
			out.WriteByte(' ')
		}
	}
	return out.String(), nil
}

func encodePromptTokens(tok mlxlm.Tokenizer, text string) ([]int32, error) {
	if raw, ok := tok.(interface {
		EncodeRaw(string) ([]int32, error)
	}); ok {
		return raw.EncodeRaw(text)
	}
	return tok.Encode(text)
}
