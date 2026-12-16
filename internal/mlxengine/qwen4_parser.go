package mlxengine

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"mono/internal/api"
)

const (
	tagThinkOpen  = "<think>"
	tagThinkClose = "</think>"
	tagToolOpen   = "<tool_call>"
	tagToolClose  = "</tool_call>"
)

type thinkState int

const (
	thinkStateCollecting thinkState = iota
	thinkStateEatingWS
	thinkStateDone
)

type toolParseState int

const (
	toolStateLooking toolParseState = iota
	toolStateCollecting
)

// streamOutputParser incrementally separates <think>...</think> reasoning,
// visible assistant content, and <tool_call>...</tool_call> invocations (both
// Qwen4 XML and JSON formats). Unlike toolgrammar.StreamParser, it:
//   - only holds back genuine tag-prefix overlaps (never stalls on prose `<`),
//   - auto-closes thinking if a model emits <tool_call> without </think>,
//   - supports both Qwen4 XML and JSON tool-call payloads,
//   - recovers complete tool calls at EOF if </tool_call> was omitted, and
//   - NEVER silently drops unparseable content on Flush().
type streamOutputParser struct {
	tools      []api.ToolDefinition
	parseTools bool

	tState             thinkState
	allowLeadingThink  bool
	allowMidThinkOpen  bool
	trimLeadingThinkWS bool
	thinkBuf           strings.Builder

	cState    toolParseState
	toolBuf   strings.Builder
	calls     []api.ToolCall
	callIndex int
}

func newStreamOutputParser(startsInThinking bool, tools []api.ToolDefinition) *streamOutputParser {
	p := &streamOutputParser{
		tools:      tools,
		parseTools: len(tools) > 0,
	}
	if startsInThinking {
		p.tState = thinkStateCollecting
		p.allowLeadingThink = true
	} else {
		p.tState = thinkStateDone
		p.allowMidThinkOpen = true
	}
	return p
}

// Feed consumes a newly decoded text chunk and returns incremental thinking
// and visible content deltas to stream to callbacks.
func (p *streamOutputParser) Feed(chunk string) (thinkingOut, contentOut string) {
	if chunk == "" {
		return "", ""
	}
	p.thinkBuf.WriteString(chunk)
	return p.drainThink(false)
}

// Flush finalizes all buffered text at end of generation and returns any
// remaining thinking/content deltas.
func (p *streamOutputParser) Flush() (thinkingOut, contentOut string) {
	tOut, cOut := p.drainThink(true)
	remContent := p.flushTools()
	return tOut, cOut + remContent
}

// Calls returns all parsed tool calls accumulated so far.
func (p *streamOutputParser) Calls() []api.ToolCall {
	return p.calls
}

func (p *streamOutputParser) drainThink(eof bool) (string, string) {
	var thinkOut, contentOut strings.Builder

	for {
		switch p.tState {
		case thinkStateCollecting:
			acc := p.thinkBuf.String()
			if acc == "" {
				return thinkOut.String(), contentOut.String()
			}

			// Optional repeated leading <think> right after the prompt's open <think>.
			if p.allowLeadingThink {
				trimmed := strings.TrimLeftFunc(acc, unicode.IsSpace)
				if strings.HasPrefix(trimmed, tagThinkOpen) {
					after := strings.TrimPrefix(trimmed, tagThinkOpen)
					after = strings.TrimLeftFunc(after, unicode.IsSpace)
					p.thinkBuf.Reset()
					p.thinkBuf.WriteString(after)
					p.allowLeadingThink = false
					p.trimLeadingThinkWS = after == ""
					continue
				}
				if !eof && trimmed != "" && strings.HasPrefix(tagThinkOpen, trimmed) {
					return thinkOut.String(), contentOut.String()
				}
				if !eof && trimmed == "" {
					return thinkOut.String(), contentOut.String()
				}
				p.allowLeadingThink = false
			}

			if p.trimLeadingThinkWS {
				acc = strings.TrimLeftFunc(acc, unicode.IsSpace)
				p.thinkBuf.Reset()
				p.thinkBuf.WriteString(acc)
				if acc == "" {
					return thinkOut.String(), contentOut.String()
				}
				p.trimLeadingThinkWS = false
			}

			// Normal close: </think>.
			if idx := strings.Index(acc, tagThinkClose); idx >= 0 {
				before := acc[:idx]
				after := acc[idx+len(tagThinkClose):]
				if before != "" {
					thinkOut.WriteString(before)
				}
				p.thinkBuf.Reset()
				p.thinkBuf.WriteString(after)
				if after == "" {
					p.tState = thinkStateEatingWS
				} else {
					trimmedAfter := strings.TrimLeftFunc(after, unicode.IsSpace)
					p.thinkBuf.Reset()
					p.thinkBuf.WriteString(trimmedAfter)
					if trimmedAfter == "" {
						p.tState = thinkStateEatingWS
					} else {
						p.tState = thinkStateDone
					}
				}
				continue
			}

			// Safeguard: model emitted <tool_call> directly without closing </think>.
			if p.parseTools {
				if idx := strings.Index(acc, tagToolOpen); idx >= 0 {
					before := strings.TrimRightFunc(acc[:idx], unicode.IsSpace)
					after := acc[idx:]
					if before != "" {
						thinkOut.WriteString(before)
					}
					p.thinkBuf.Reset()
					p.thinkBuf.WriteString(after)
					p.tState = thinkStateDone
					continue
				}
			}

			if eof {
				thinkOut.WriteString(acc)
				p.thinkBuf.Reset()
				return thinkOut.String(), contentOut.String()
			}

			// Hold back only a genuine partial suffix of </think> (or <tool_call>).
			ov := tagOverlap(acc, tagThinkClose)
			if p.parseTools {
				if tov := tagOverlap(acc, tagToolOpen); tov > ov {
					ov = tov
				}
			}
			safeLen := len(acc) - ov
			if safeLen > 0 {
				thinkOut.WriteString(acc[:safeLen])
				rem := acc[safeLen:]
				p.thinkBuf.Reset()
				p.thinkBuf.WriteString(rem)
			}
			return thinkOut.String(), contentOut.String()

		case thinkStateEatingWS:
			trimmed := strings.TrimLeftFunc(p.thinkBuf.String(), unicode.IsSpace)
			p.thinkBuf.Reset()
			if trimmed == "" {
				return thinkOut.String(), contentOut.String()
			}
			p.thinkBuf.WriteString(trimmed)
			p.tState = thinkStateDone
			continue

		case thinkStateDone:
			acc := p.thinkBuf.String()
			if acc == "" {
				return thinkOut.String(), contentOut.String()
			}

			// If prompt did NOT pre-open <think>, still support models that emit <think>...</think>.
			if p.allowMidThinkOpen {
				if idx := strings.Index(acc, tagThinkOpen); idx >= 0 {
					before := acc[:idx]
					after := acc[idx+len(tagThinkOpen):]
					if before != "" {
						contentOut.WriteString(p.feedTools(before))
					}
					p.thinkBuf.Reset()
					p.thinkBuf.WriteString(after)
					p.tState = thinkStateCollecting
					p.allowLeadingThink = false
					p.allowMidThinkOpen = false
					continue
				}
				if !eof {
					if ov := tagOverlap(acc, tagThinkOpen); ov > 0 {
						safeLen := len(acc) - ov
						if safeLen > 0 {
							contentOut.WriteString(p.feedTools(acc[:safeLen]))
							rem := acc[safeLen:]
							p.thinkBuf.Reset()
							p.thinkBuf.WriteString(rem)
						}
						return thinkOut.String(), contentOut.String()
					}
				}
				// Once non-whitespace content has been emitted, don't treat later literal
				// "<think>" strings in code/prose as a thinking block.
				if strings.TrimSpace(acc) != "" {
					p.allowMidThinkOpen = false
				}
			}

			p.thinkBuf.Reset()
			contentOut.WriteString(p.feedTools(acc))
			return thinkOut.String(), contentOut.String()
		}
	}
}

func (p *streamOutputParser) feedTools(text string) string {
	if text == "" {
		return ""
	}
	if !p.parseTools {
		return text
	}

	p.toolBuf.WriteString(text)
	var out strings.Builder

	for {
		acc := p.toolBuf.String()
		if acc == "" {
			break
		}

		switch p.cState {
		case toolStateLooking:
			if idx := strings.Index(acc, tagToolOpen); idx >= 0 {
				before := strings.TrimRightFunc(acc[:idx], unicode.IsSpace)
				if before != "" {
					out.WriteString(before)
				}
				after := acc[idx+len(tagToolOpen):]
				p.toolBuf.Reset()
				p.toolBuf.WriteString(after)
				p.cState = toolStateCollecting
				continue
			}

			// Hold back only a trailing prefix of "<tool_call>" (plus any whitespace
			// right before it so we can trim whitespace before an upcoming tag).
			ov := tagOverlap(acc, tagToolOpen)
			if ov > 0 {
				beforePartial := acc[:len(acc)-ov]
				wsLen := trailingWSLen(beforePartial)
				cut := len(beforePartial) - wsLen
				if cut > 0 {
					out.WriteString(acc[:cut])
					rem := acc[cut:]
					p.toolBuf.Reset()
					p.toolBuf.WriteString(rem)
				}
				return out.String()
			}

			// No tag prefix: flush everything except trailing whitespace (in case the
			// next token starts "<tool_call>").
			wsLen := trailingWSLen(acc)
			cut := len(acc) - wsLen
			if cut > 0 {
				out.WriteString(acc[:cut])
				rem := acc[cut:]
				p.toolBuf.Reset()
				p.toolBuf.WriteString(rem)
			}
			return out.String()

		case toolStateCollecting:
			if idx := strings.Index(acc, tagToolClose); idx >= 0 {
				raw := acc[:idx]
				after := strings.TrimLeftFunc(acc[idx+len(tagToolClose):], unicode.IsSpace)
				p.toolBuf.Reset()
				p.toolBuf.WriteString(after)
				p.cState = toolStateLooking

				if tc, ok := p.parseSingleToolCall(raw, false); ok {
					p.calls = append(p.calls, tc)
				} else {
					// Never silently drop an unparseable block: surface it as visible content.
					out.WriteString(tagToolOpen)
					out.WriteString(raw)
					out.WriteString(tagToolClose)
				}
				continue
			}
			return out.String()
		}
	}

	return out.String()
}

func (p *streamOutputParser) flushTools() string {
	if !p.parseTools || p.toolBuf.Len() == 0 {
		return ""
	}
	acc := p.toolBuf.String()
	p.toolBuf.Reset()

	if p.cState == toolStateCollecting {
		p.cState = toolStateLooking
		// Model stopped before emitting </tool_call> (e.g. emitted </function><|im_end|>).
		// Only recover if the call is demonstrably complete (explicit </function> or valid
		// closed JSON) so we NEVER execute a truncated bash command.
		if tc, ok := p.parseSingleToolCall(acc, true); ok {
			p.calls = append(p.calls, tc)
			return ""
		}
		// Otherwise surface the raw text so nothing is silently lost.
		return tagToolOpen + acc
	}

	return acc
}

func (p *streamOutputParser) parseSingleToolCall(raw string, requireClosed bool) (api.ToolCall, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return api.ToolCall{}, false
	}

	// 1. Native Qwen4 / Qwen3-Coder XML format:
	//    <function=name><parameter=k>v</parameter></function>
	if strings.Contains(trimmed, "<function=") {
		if tc, ok := p.parseQwenXMLCall(trimmed, requireClosed); ok {
			return tc, true
		}
	}

	// 2. JSON format fallback:
	//    {"name": "...", "arguments": {...}} or {"function": {"name": "...", "arguments": ...}}
	if tc, ok := p.parseJSONCall(trimmed); ok {
		return tc, true
	}

	return api.ToolCall{}, false
}

var (
	qwenFuncOpenRe  = regexp.MustCompile(`^<function=([^\s>\r\n]+)>`)
	qwenParamOpenRe = regexp.MustCompile(`<parameter=([^\s>\r\n]+)>`)
)

func (p *streamOutputParser) parseQwenXMLCall(raw string, requireClosed bool) (api.ToolCall, bool) {
	startIdx := strings.Index(raw, "<function=")
	if startIdx < 0 {
		return api.ToolCall{}, false
	}
	s := raw[startIdx:]
	m := qwenFuncOpenRe.FindStringSubmatchIndex(s)
	if m == nil {
		return api.ToolCall{}, false
	}
	fnName := strings.TrimSpace(s[m[2]:m[3]])
	if fnName == "" {
		return api.ToolCall{}, false
	}

	body := s[m[1]:]
	closeIdx := strings.LastIndex(body, "</function>")
	if closeIdx >= 0 {
		body = body[:closeIdx]
	} else if requireClosed {
		return api.ToolCall{}, false
	}

	propTypes := p.toolParamTypes(fnName)
	args := make(map[string]any)

	pos := 0
	for pos < len(body) {
		loc := qwenParamOpenRe.FindStringSubmatchIndex(body[pos:])
		if loc == nil {
			break
		}
		paramName := strings.TrimSpace(body[pos+loc[2] : pos+loc[3]])
		valStart := pos + loc[1]

		endRel := findParamClose(body[valStart:])
		if endRel < 0 {
			// Unclosed parameter tag -> truncated call; reject.
			return api.ToolCall{}, false
		}
		rawVal := body[valStart : valStart+endRel]
		rawVal = strings.TrimPrefix(rawVal, "\n")
		rawVal = strings.TrimSuffix(rawVal, "\n")
		if paramName != "" {
			args[paramName] = coerceQwenParamValue(rawVal, propTypes[paramName])
		}
		pos = valStart + endRel + len("</parameter>")
	}

	argsJSON, err := json.Marshal(args)
	if err != nil {
		return api.ToolCall{}, false
	}
	p.callIndex++
	return api.ToolCall{
		ID:   fmt.Sprintf("call_%d", p.callIndex),
		Type: "function",
		Function: api.FunctionCall{
			Name:      fnName,
			Arguments: string(argsJSON),
		},
	}, true
}

// findParamClose finds the closing </parameter> tag for a parameter value, skipping
// any literal "</parameter>" embedded inside a bash command string when another
// boundary-aligned </parameter> appears later.
func findParamClose(s string) int {
	const closeTag = "</parameter>"
	first := -1
	search := 0
	for {
		idx := strings.Index(s[search:], closeTag)
		if idx < 0 {
			return first
		}
		abs := search + idx
		if first < 0 {
			first = abs
		}
		after := strings.TrimLeftFunc(s[abs+len(closeTag):], unicode.IsSpace)
		if after == "" || strings.HasPrefix(after, "<parameter=") {
			return abs
		}
		search = abs + len(closeTag)
	}
}

func (p *streamOutputParser) parseJSONCall(raw string) (api.ToolCall, bool) {
	// Direct: {"id": ..., "name": "bash", "arguments": {...} or "{...}"}
	var direct struct {
		ID        string          `json:"id"`
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(raw), &direct); err == nil && strings.TrimSpace(direct.Name) != "" {
		return p.buildJSONToolCall(direct.ID, direct.Name, direct.Arguments), true
	}

	// OpenAI wrapper: {"id": ..., "function": {"name": "bash", "arguments": ...}}
	var wrapped struct {
		ID       string `json:"id"`
		Function struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal([]byte(raw), &wrapped); err == nil && strings.TrimSpace(wrapped.Function.Name) != "" {
		return p.buildJSONToolCall(wrapped.ID, wrapped.Function.Name, wrapped.Function.Arguments), true
	}

	return api.ToolCall{}, false
}

func (p *streamOutputParser) buildJSONToolCall(id, name string, rawArgs json.RawMessage) api.ToolCall {
	p.callIndex++
	if strings.TrimSpace(id) == "" {
		id = fmt.Sprintf("call_%d", p.callIndex)
	}
	argsStr := normalizeJSONArgs(rawArgs)
	return api.ToolCall{
		ID:   id,
		Type: "function",
		Function: api.FunctionCall{
			Name:      strings.TrimSpace(name),
			Arguments: argsStr,
		},
	}
}

func normalizeJSONArgs(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "{}"
	}
	// If the model double-encoded arguments as a JSON string ("{\"command\":\"ls\"}"), unwrap it.
	if len(trimmed) >= 2 && trimmed[0] == '"' {
		var inner string
		if err := json.Unmarshal([]byte(trimmed), &inner); err == nil {
			inner = strings.TrimSpace(inner)
			if json.Valid([]byte(inner)) {
				return inner
			}
		}
	}
	if json.Valid([]byte(trimmed)) {
		return trimmed
	}
	return "{}"
}

func (p *streamOutputParser) toolParamTypes(toolName string) map[string]string {
	for _, td := range p.tools {
		if td.Function.Name != toolName || td.Function.Parameters == nil {
			continue
		}
		propsRaw, ok := td.Function.Parameters["properties"].(map[string]any)
		if !ok {
			return nil
		}
		out := make(map[string]string, len(propsRaw))
		for k, v := range propsRaw {
			if m, ok := v.(map[string]any); ok {
				if t, ok := m["type"].(string); ok {
					out[k] = t
				}
			}
		}
		return out
	}
	return nil
}

func coerceQwenParamValue(raw, typ string) any {
	if strings.EqualFold(raw, "null") && typ != "string" {
		return nil
	}
	switch typ {
	case "boolean":
		if strings.EqualFold(raw, "true") {
			return true
		}
		if strings.EqualFold(raw, "false") {
			return false
		}
		return raw
	case "integer":
		if i, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64); err == nil {
			return i
		}
		return raw
	case "number":
		if f, err := strconv.ParseFloat(strings.TrimSpace(raw), 64); err == nil {
			if f == math.Trunc(f) && f >= math.MinInt64 && f <= math.MaxInt64 {
				return int64(f)
			}
			return f
		}
		return raw
	case "array":
		var arr []any
		if err := json.Unmarshal([]byte(raw), &arr); err == nil {
			return arr
		}
		return raw
	case "object":
		var obj map[string]any
		if err := json.Unmarshal([]byte(raw), &obj); err == nil {
			return obj
		}
		return raw
	default:
		return raw
	}
}

// tagOverlap returns the length of the longest suffix of s that is a proper prefix of tag.
func tagOverlap(s, tag string) int {
	maxLen := len(tag) - 1
	if len(s) < maxLen {
		maxLen = len(s)
	}
	for n := maxLen; n > 0; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}

func trailingWSLen(s string) int {
	i := len(s)
	for i > 0 {
		r := rune(s[i-1])
		if r < 128 && unicode.IsSpace(r) {
			i--
			continue
		}
		break
	}
	return len(s) - i
}
