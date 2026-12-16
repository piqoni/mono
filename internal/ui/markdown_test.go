package ui

import (
	"bytes"
	"strings"
	"testing"
)

func TestMarkdownStreamBlocksAndInline(t *testing.T) {
	input := strings.Join([]string{
		"# Main Title",
		"",
		"Hello **bold**, *italic*, ~~old~~, `code_with_*stars*`, and snake_case_var.",
		"See [Go Docs](https://go.dev).",
		"",
		"- first item",
		"  - [x] done task",
		"  - [ ] todo task",
		"1. numbered item",
		"",
		"> quoted wisdom",
		"",
		"---",
		"",
		"| Name | Value |",
		"| --- | --- |",
		"| foo | `bar` |",
		"",
		"```go",
		"func main() { x := **not_bold** }",
		"```",
	}, "\n") + "\n"

	// Render in one chunk and byte-by-byte; outputs must be identical!
	var wholeBuf, charBuf bytes.Buffer
	msWhole := NewMarkdownStream(&wholeBuf)
	msWhole.Write(input)
	msWhole.Flush()

	msChar := NewMarkdownStream(&charBuf)
	for i := 0; i < len(input); i++ {
		msChar.Write(input[i : i+1])
	}
	msChar.Flush()

	if wholeBuf.String() != charBuf.String() {
		t.Fatalf("streaming byte-by-byte mismatch:\nwhole:\n%q\nchar:\n%q", wholeBuf.String(), charBuf.String())
	}

	out := wholeBuf.String()
	// Verify key formatting properties.
	if !strings.Contains(out, ansiBold+ansiBrightCyn+ansiUnderline+"Main Title"+ansiReset) {
		t.Errorf("heading not styled: %q", out)
	}
	if !strings.Contains(out, ansiBold+"bold"+ansiReset) {
		t.Errorf("bold not styled")
	}
	if !strings.Contains(out, ansiItalic+"italic"+ansiReset) {
		t.Errorf("italic not styled")
	}
	if !strings.Contains(out, ansiInlineCode+"code_with_*stars*"+ansiReset) {
		t.Errorf("inline code mangled stars")
	}
	if !strings.Contains(out, "snake_case_var") {
		t.Errorf("snake_case was corrupted by italic parser: %q", out)
	}
	if !strings.Contains(out, "• ") || !strings.Contains(out, "☑ ") || !strings.Contains(out, "☐ ") {
		t.Errorf("list markers missing")
	}
	if !strings.Contains(out, "╭─ "+ansiCyan+"go") || !strings.Contains(out, "func main() { x := **not_bold** }") {
		t.Errorf("code block missing or mangled")
	}
	if !strings.Contains(out, "├─────┼─────┤") {
		t.Errorf("table separator not rendered: %q", out)
	}
}

func TestMarkdownStreamFlushUnclosedCodeBlock(t *testing.T) {
	var buf bytes.Buffer
	ms := NewMarkdownStream(&buf)
	ms.Write("```python\nprint(1)")
	ms.Flush()
	out := buf.String()
	if !strings.Contains(out, "print(1)") || !strings.Contains(out, "╰───") {
		t.Fatalf("expected flushed code line and closing border, got %q", out)
	}
}
