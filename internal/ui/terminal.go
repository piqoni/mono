package ui

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"mono/internal/shell"
)

const (
	ansiReset  = "\x1b[0m"
	ansiDim    = "\x1b[2m"
	ansiBold   = "\x1b[1m"
	ansiCyan   = "\x1b[36m"
	ansiGreen  = "\x1b[32m"
	ansiYellow = "\x1b[33m"
	ansiRed    = "\x1b[31m"
)

// Terminal renders agent events cleanly to stdout/stderr, respecting NO_COLOR and TTY detection.
type Terminal struct {
	Out          io.Writer
	Err          io.Writer
	In           *bufio.Reader
	ShowThinking bool
	Color        bool
	Markdown     bool

	inThinking   bool
	printedText  bool
	thinkingOpen bool
	md           *MarkdownStream
	escWatcher   *EscapeWatcher
}

// NewTerminal constructs a Terminal observer.
func NewTerminal(out, errOut io.Writer, in *bufio.Reader, showThinking bool) *Terminal {
	color := shouldUseColor(out)
	return &Terminal{
		Out:          out,
		Err:          errOut,
		In:           in,
		ShowThinking: showThinking,
		Color:        color,
		Markdown:     color,
		md:           NewMarkdownStream(out),
	}
}

// SetEscapeWatcher registers the active turn's EscapeWatcher so interactive
// prompts like ConfirmToolCall can pause raw-mode watching cleanly.
func (t *Terminal) SetEscapeWatcher(w *EscapeWatcher) {
	t.escWatcher = w
}

func shouldUseColor(w io.Writer) bool {
	if _, noColor := os.LookupEnv("NO_COLOR"); noColor {
		return false
	}
	if os.Getenv("TERM") == "dumb" {
		return false
	}
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}

func (t *Terminal) style(code, s string) string {
	if !t.Color {
		return s
	}
	return code + s + ansiReset
}

func (t *Terminal) OnTurnStart(_ int) {
	t.inThinking = false
	t.printedText = false
	t.thinkingOpen = false
	if t.md != nil {
		t.md.Reset()
	}
}

func (t *Terminal) OnThinking(delta string) {
	if !t.ShowThinking || delta == "" {
		return
	}
	if !t.thinkingOpen {
		fmt.Fprint(t.Err, t.style(ansiDim, "[thinking] "))
		t.thinkingOpen = true
	}
	t.inThinking = true
	fmt.Fprint(t.Err, t.style(ansiDim, delta))
}

func (t *Terminal) OnContent(delta string) {
	if delta == "" {
		return
	}
	if t.inThinking {
		fmt.Fprintln(t.Err)
		t.inThinking = false
	}
	t.printedText = true
	if t.Markdown && t.md != nil {
		t.md.Write(delta)
		return
	}
	fmt.Fprint(t.Out, delta)
}

func (t *Terminal) OnAssistantDone(thinking, content string) {
	if t.inThinking {
		fmt.Fprintln(t.Err)
		t.inThinking = false
	}
	if t.Markdown && t.md != nil {
		t.md.Flush()
		return
	}
	if t.printedText && !strings.HasSuffix(content, "\n") {
		fmt.Fprintln(t.Out)
	}
}

// OnInterrupted cleanly flushes any open thinking or buffered markdown line
// when the user interrupts a turn via Escape or Ctrl-C.
func (t *Terminal) OnInterrupted() {
	if t.inThinking {
		fmt.Fprintln(t.Err)
		t.inThinking = false
	}
	if t.Markdown && t.md != nil {
		t.md.Flush()
		return
	}
	if t.printedText {
		fmt.Fprintln(t.Out)
	}
}

func (t *Terminal) OnToolCall(command string, timeoutS int) {
	header := fmt.Sprintf("$ %s", strings.TrimSpace(command))
	meta := fmt.Sprintf(" (timeout %ds)", timeoutS)
	fmt.Fprintf(t.Err, "%s%s\n", t.style(ansiCyan+ansiBold, header), t.style(ansiDim, meta))
}

func (t *Terminal) ConfirmToolCall(command string) bool {
	if t.In == nil {
		return false
	}
	if t.escWatcher != nil {
		t.escWatcher.Pause()
		defer t.escWatcher.Resume()
	}
	fmt.Fprintf(t.Err, "%s ", t.style(ansiYellow, "Run command? [y/N]:"))
	line, err := t.In.ReadString('\n')
	if err != nil {
		return false
	}
	ans := strings.ToLower(strings.TrimSpace(line))
	return ans == "y" || ans == "yes"
}

func (t *Terminal) OnToolResult(res shell.Result) {
	combined := strings.TrimRight(res.Stdout, "\n")
	if res.Stderr != "" {
		if combined != "" {
			combined += "\n"
		}
		combined += "[stderr]\n" + strings.TrimRight(res.Stderr, "\n")
	}

	if combined != "" {
		safe := shell.StripANSI(combined)
		lines := strings.Split(safe, "\n")
		const maxPreviewLines = 25
		if len(lines) > maxPreviewLines {
			for _, l := range lines[:12] {
				fmt.Fprintln(t.Err, t.style(ansiDim, "  "+l))
			}
			fmt.Fprintln(t.Err, t.style(ansiDim, fmt.Sprintf("  ... (%d lines omitted from terminal preview; model sees full output) ...", len(lines)-20)))
			for _, l := range lines[len(lines)-8:] {
				fmt.Fprintln(t.Err, t.style(ansiDim, "  "+l))
			}
		} else {
			for _, l := range lines {
				fmt.Fprintln(t.Err, t.style(ansiDim, "  "+l))
			}
		}
	}

	statusColor := ansiGreen
	if res.ExitCode != 0 {
		statusColor = ansiRed
	}
	status := fmt.Sprintf("  exit %d (%s)", res.ExitCode, res.Duration.Round(10*time.Millisecond))
	if res.TimedOut {
		status += " [timed out]"
	} else if res.Canceled {
		status += " [canceled]"
	}
	fmt.Fprintln(t.Err, t.style(statusColor, status))
}

func (t *Terminal) OnTranscriptEvent(msg string) {
	fmt.Fprintln(t.Err, t.style(ansiYellow, "  "+msg))
}

func (t *Terminal) OnMeter(line string) {
	fmt.Fprintln(t.Err, t.style(ansiDim, line))
}

// PrintInfo writes a muted informational line to stderr.
func (t *Terminal) PrintInfo(format string, args ...any) {
	fmt.Fprintln(t.Err, t.style(ansiDim, fmt.Sprintf(format, args...)))
}

// PrintError writes an error line to stderr.
func (t *Terminal) PrintError(format string, args ...any) {
	fmt.Fprintln(t.Err, t.style(ansiRed, fmt.Sprintf(format, args...)))
}
