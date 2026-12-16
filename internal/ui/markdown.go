package ui

import (
	"fmt"
	"io"
	"strings"
	"unicode"
)

const (
	ansiItalic    = "\x1b[3m"
	ansiUnderline = "\x1b[4m"
	ansiStrike    = "\x1b[9m"
	ansiBlue      = "\x1b[34m"
	ansiMagenta   = "\x1b[35m"
	ansiBrightCyn = "\x1b[96m"
	ansiCodeBg    = "\x1b[38;5;222m" // warm soft gold for inline & block code
)

// MarkdownStream renders streaming Markdown into clean ANSI-styled terminal output
// one completed line at a time (zero flicker, works cleanly with scrollback/tmux).
type MarkdownStream struct {
	w          io.Writer
	buf        strings.Builder
	inCode     bool
	fenceChar  byte
	fenceLen   int
	inTable    bool
	sawAny     bool
	endedWithN bool
}

// NewMarkdownStream creates a streaming ANSI Markdown renderer writing to w.
func NewMarkdownStream(w io.Writer) *MarkdownStream {
	return &MarkdownStream{w: w}
}

// Reset clears state at the beginning of a new assistant turn.
func (m *MarkdownStream) Reset() {
	m.buf.Reset()
	m.inCode = false
	m.fenceChar = 0
	m.fenceLen = 0
	m.inTable = false
	m.sawAny = false
	m.endedWithN = false
}

// Write consumes a streamed text delta and renders every complete line immediately.
func (m *MarkdownStream) Write(delta string) {
	if delta == "" {
		return
	}
	m.sawAny = true
	m.buf.WriteString(delta)

	for {
		s := m.buf.String()
		idx := strings.IndexByte(s, '\n')
		if idx < 0 {
			break
		}
		line := strings.TrimSuffix(s[:idx], "\r")
		rest := s[idx+1:]
		m.buf.Reset()
		m.buf.WriteString(rest)

		rendered := m.renderLine(line)
		fmt.Fprintln(m.w, rendered)
		m.endedWithN = true
	}
}

// Flush renders any remaining partial line buffered at the end of a turn or interrupt.
func (m *MarkdownStream) Flush() {
	rem := strings.TrimSuffix(m.buf.String(), "\r")
	m.buf.Reset()
	if rem != "" {
		rendered := m.renderLine(rem)
		fmt.Fprintln(m.w, rendered)
		m.endedWithN = true
	} else if m.sawAny && !m.endedWithN {
		fmt.Fprintln(m.w)
		m.endedWithN = true
	}
	if m.inCode {
		fmt.Fprintln(m.w, ansiDim+"╰──────────────────────────────"+ansiReset)
		m.inCode = false
	}
	m.inTable = false
}

func (m *MarkdownStream) renderLine(line string) string {
	trimmed := strings.TrimSpace(line)

	// 1. Fenced code block open/close (``` or ~~~).
	if ch, n, info, ok := parseCodeFence(trimmed); ok {
		if !m.inCode {
			m.inCode = true
			m.fenceChar = ch
			m.fenceLen = n
			m.inTable = false
			if info != "" {
				return ansiDim + "╭─ " + ansiCyan + info + ansiReset + ansiDim + " ────────────────────────" + ansiReset
			}
			return ansiDim + "╭──────────────────────────────" + ansiReset
		}
		if ch == m.fenceChar && n >= m.fenceLen && info == "" {
			m.inCode = false
			m.fenceChar = 0
			m.fenceLen = 0
			return ansiDim + "╰──────────────────────────────" + ansiReset
		}
	}

	if m.inCode {
		return ansiDim + "│ " + ansiReset + ansiCodeBg + line + ansiReset
	}

	// 2. Blank line resets table state.
	if trimmed == "" {
		m.inTable = false
		return ""
	}

	// 3. Markdown table row (| col1 | col2 |).
	if isTableRow(trimmed) {
		if isTableSeparator(trimmed) {
			m.inTable = true
			return renderTableSeparator(trimmed)
		}
		isHeader := !m.inTable
		m.inTable = true
		return renderTableRow(trimmed, isHeader)
	}
	m.inTable = false

	// 4. Horizontal rule (---, ***, ___).
	if isHorizontalRule(trimmed) {
		return ansiDim + "────────────────────────────────────────" + ansiReset
	}

	// 5. ATX headings (# .. ######).
	if level, text, ok := parseHeading(trimmed); ok {
		styled := renderInline(text)
		switch level {
		case 1:
			return ansiBold + ansiBrightCyn + ansiUnderline + styled + ansiReset
		case 2:
			return ansiBold + ansiCyan + styled + ansiReset
		case 3:
			return ansiBold + ansiBlue + styled + ansiReset
		default:
			return ansiBold + styled + ansiReset
		}
	}

	// 6. Blockquote (> text).
	if strings.HasPrefix(trimmed, ">") {
		depth := 0
		rest := trimmed
		for strings.HasPrefix(rest, ">") {
			depth++
			rest = strings.TrimPrefix(rest, ">")
			rest = strings.TrimPrefix(rest, " ")
		}
		bars := strings.Repeat("▎ ", depth)
		return ansiDim + bars + ansiItalic + renderInline(rest) + ansiReset
	}

	// 7. Unordered list (- , * , + ) with optional task checkbox.
	if indent, body, ok := parseUnorderedList(line); ok {
		if strings.HasPrefix(body, "[ ] ") {
			return indent + ansiCyan + "☐ " + ansiReset + renderInline(body[4:])
		}
		if strings.HasPrefix(body, "[x] ") || strings.HasPrefix(body, "[X] ") {
			return indent + ansiGreen + "☑ " + ansiReset + renderInline(body[4:])
		}
		return indent + ansiCyan + "• " + ansiReset + renderInline(body)
	}

	// 8. Ordered list (1. , 2) ).
	if indent, num, body, ok := parseOrderedList(line); ok {
		return indent + ansiCyan + ansiBold + num + " " + ansiReset + renderInline(body)
	}

	// 9. Normal paragraph line.
	return renderInline(line)
}

func parseCodeFence(trimmed string) (ch byte, count int, info string, ok bool) {
	if len(trimmed) < 3 {
		return 0, 0, "", false
	}
	c := trimmed[0]
	if c != '`' && c != '~' {
		return 0, 0, "", false
	}
	n := 0
	for n < len(trimmed) && trimmed[n] == c {
		n++
	}
	if n < 3 {
		return 0, 0, "", false
	}
	rest := strings.TrimSpace(trimmed[n:])
	// Backtick info strings cannot contain backticks (CommonMark rule for inline code).
	if c == '`' && strings.ContainsRune(rest, '`') {
		return 0, 0, "", false
	}
	return c, n, rest, true
}

func isHorizontalRule(trimmed string) bool {
	if len(trimmed) < 3 {
		return false
	}
	var marker rune
	count := 0
	for _, r := range trimmed {
		if r == ' ' || r == '\t' {
			continue
		}
		if r != '-' && r != '*' && r != '_' {
			return false
		}
		if marker == 0 {
			marker = r
		} else if r != marker {
			return false
		}
		count++
	}
	return count >= 3
}

func parseHeading(trimmed string) (int, string, bool) {
	level := 0
	for level < len(trimmed) && level < 6 && trimmed[level] == '#' {
		level++
	}
	if level == 0 || level >= len(trimmed) || trimmed[level] != ' ' {
		return 0, "", false
	}
	text := strings.TrimSpace(trimmed[level+1:])
	// Strip optional trailing closing hashes ("## Title ##").
	text = strings.TrimRight(text, " #")
	return level, text, true
}

func parseUnorderedList(line string) (indent, body string, ok bool) {
	i := 0
	for i < len(line) && (line[i] == ' ' || line[i] == '\t') {
		i++
	}
	if i+2 > len(line) {
		return "", "", false
	}
	if (line[i] == '-' || line[i] == '*' || line[i] == '+') && line[i+1] == ' ' {
		return line[:i], line[i+2:], true
	}
	return "", "", false
}

func parseOrderedList(line string) (indent, marker, body string, ok bool) {
	i := 0
	for i < len(line) && (line[i] == ' ' || line[i] == '\t') {
		i++
	}
	start := i
	for i < len(line) && line[i] >= '0' && line[i] <= '9' {
		i++
	}
	if i == start || i+2 > len(line) {
		return "", "", "", false
	}
	if (line[i] == '.' || line[i] == ')') && line[i+1] == ' ' {
		return line[:start], line[start : i+1], line[i+2:], true
	}
	return "", "", "", false
}

func isTableRow(trimmed string) bool {
	return strings.HasPrefix(trimmed, "|") && strings.HasSuffix(trimmed, "|") && strings.Count(trimmed, "|") >= 2
}

func isTableSeparator(trimmed string) bool {
	inner := strings.Trim(trimmed, "|")
	parts := strings.Split(inner, "|")
	if len(parts) == 0 {
		return false
	}
	for _, p := range parts {
		cell := strings.TrimSpace(p)
		if len(cell) == 0 {
			return false
		}
		dashes := 0
		for _, r := range cell {
			switch r {
			case '-':
				dashes++
			case ':':
			default:
				return false
			}
		}
		if dashes == 0 {
			return false
		}
	}
	return true
}

func renderTableSeparator(trimmed string) string {
	inner := strings.Trim(trimmed, "|")
	parts := strings.Split(inner, "|")
	var b strings.Builder
	b.WriteString(ansiDim)
	b.WriteString("├")
	for i, p := range parts {
		w := len(strings.TrimSpace(p)) + 2
		if w < 5 {
			w = 5
		}
		b.WriteString(strings.Repeat("─", w))
		if i < len(parts)-1 {
			b.WriteString("┼")
		}
	}
	b.WriteString("┤")
	b.WriteString(ansiReset)
	return b.String()
}

func renderTableRow(trimmed string, header bool) string {
	inner := strings.Trim(trimmed, "|")
	parts := strings.Split(inner, "|")
	var b strings.Builder
	b.WriteString(ansiDim + "│" + ansiReset)
	for _, p := range parts {
		cell := strings.TrimSpace(p)
		if header {
			b.WriteString(" " + ansiBold + renderInline(cell) + ansiReset + " ")
		} else {
			b.WriteString(" " + renderInline(cell) + " ")
		}
		b.WriteString(ansiDim + "│" + ansiReset)
	}
	return b.String()
}

// renderInline applies ANSI styling for inline code, bold, italic, strikethrough, and links.
func renderInline(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 16)
	n := len(s)
	i := 0
	for i < n {
		// Backslash escape for punctuation.
		if s[i] == '\\' && i+1 < n && isEscapablePunct(s[i+1]) {
			b.WriteByte(s[i+1])
			i += 2
			continue
		}

		// Inline code (`...` or ``...``).
		if s[i] == '`' {
			ticks := 0
			for i+ticks < n && s[i+ticks] == '`' {
				ticks++
			}
			delim := s[i : i+ticks]
			if end := strings.Index(s[i+ticks:], delim); end >= 0 {
				code := s[i+ticks : i+ticks+end]
				if ticks > 1 && len(code) >= 2 && code[0] == ' ' && code[len(code)-1] == ' ' {
					code = code[1 : len(code)-1]
				}
				b.WriteString(ansiCodeBg)
				b.WriteString(code)
				b.WriteString(ansiReset)
				i += ticks + end + ticks
				continue
			}
			b.WriteString(delim)
			i += ticks
			continue
		}

		// Markdown link [label](url).
		if s[i] == '[' {
			if closeBracket := strings.IndexByte(s[i+1:], ']'); closeBracket >= 0 {
				afterBracket := i + 1 + closeBracket + 1
				if afterBracket < n && s[afterBracket] == '(' {
					if closeParen := strings.IndexByte(s[afterBracket+1:], ')'); closeParen >= 0 {
						label := s[i+1 : i+1+closeBracket]
						url := s[afterBracket+1 : afterBracket+1+closeParen]
						b.WriteString(ansiUnderline + ansiCyan)
						b.WriteString(renderInline(label))
						b.WriteString(ansiReset)
						if url != "" && url != label {
							b.WriteString(ansiDim + " (" + url + ")" + ansiReset)
						}
						i = afterBracket + 1 + closeParen + 1
						continue
					}
				}
			}
		}

		// Bold+Italic (***...***).
		if i+2 < n && s[i] == '*' && s[i+1] == '*' && s[i+2] == '*' {
			if end := strings.Index(s[i+3:], "***"); end > 0 {
				b.WriteString(ansiBold + ansiItalic)
				b.WriteString(renderInline(s[i+3 : i+3+end]))
				b.WriteString(ansiReset)
				i += 3 + end + 3
				continue
			}
		}

		// Bold (**...** or __...__).
		if i+1 < n && ((s[i] == '*' && s[i+1] == '*') || (s[i] == '_' && s[i+1] == '_' && isWordBoundaryBefore(s, i))) {
			delim := s[i : i+2]
			if end := strings.Index(s[i+2:], delim); end > 0 {
				inner := s[i+2 : i+2+end]
				if delim == "**" || isWordBoundaryAfter(s, i+2+end+2) {
					b.WriteString(ansiBold)
					b.WriteString(renderInline(inner))
					b.WriteString(ansiReset)
					i += 2 + end + 2
					continue
				}
			}
		}

		// Strikethrough (~~...~~).
		if i+1 < n && s[i] == '~' && s[i+1] == '~' {
			if end := strings.Index(s[i+2:], "~~"); end > 0 {
				b.WriteString(ansiStrike + ansiDim)
				b.WriteString(renderInline(s[i+2 : i+2+end]))
				b.WriteString(ansiReset)
				i += 2 + end + 2
				continue
			}
		}

		// Italic (*...* or _..._ with word-boundary protection for snake_case).
		if s[i] == '*' || (s[i] == '_' && isWordBoundaryBefore(s, i)) {
			ch := s[i]
			if i+1 < n && s[i+1] != ' ' && s[i+1] != ch {
				if end := findClosingEmphasis(s, i+1, ch); end > i+1 {
					if ch == '*' || isWordBoundaryAfter(s, end+1) {
						b.WriteString(ansiItalic)
						b.WriteString(renderInline(s[i+1 : end]))
						b.WriteString(ansiReset)
						i = end + 1
						continue
					}
				}
			}
		}

		b.WriteByte(s[i])
		i++
	}
	return b.String()
}

func findClosingEmphasis(s string, start int, ch byte) int {
	for j := start; j < len(s); j++ {
		if s[j] == '\\' && j+1 < len(s) {
			j++
			continue
		}
		if s[j] == '`' {
			// Don't match closing emphasis inside inline code.
			if next := strings.IndexByte(s[j+1:], '`'); next >= 0 {
				j += 1 + next
				continue
			}
		}
		if s[j] == ch && (j+1 >= len(s) || s[j+1] != ch) && s[j-1] != ' ' {
			return j
		}
	}
	return -1
}

func isEscapablePunct(c byte) bool {
	switch c {
	case '\\', '`', '*', '_', '{', '}', '[', ']', '(', ')', '#', '+', '-', '.', '!', '~', '|':
		return true
	}
	return false
}

func isWordBoundaryBefore(s string, idx int) bool {
	if idx == 0 {
		return true
	}
	r := rune(s[idx-1])
	return !unicode.IsLetter(r) && !unicode.IsDigit(r)
}

func isWordBoundaryAfter(s string, idx int) bool {
	if idx >= len(s) {
		return true
	}
	r := rune(s[idx])
	return !unicode.IsLetter(r) && !unicode.IsDigit(r)
}
