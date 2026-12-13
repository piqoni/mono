package shell

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

func TestRunnerNormalAndStderr(t *testing.T) {
	r := &Runner{
		Shell:          "/bin/bash",
		WorkDir:        t.TempDir(),
		DefaultTimeout: 5 * time.Second,
		MaxOutputBytes: 64 * 1024,
	}

	res := r.Run(context.Background(), "echo hello && echo oops >&2 && exit 7", 0)
	if res.ExitCode != 7 {
		t.Fatalf("expected exit 7, got %d", res.ExitCode)
	}
	if strings.TrimSpace(res.Stdout) != "hello" {
		t.Fatalf("unexpected stdout: %q", res.Stdout)
	}
	if strings.TrimSpace(res.Stderr) != "oops" {
		t.Fatalf("unexpected stderr: %q", res.Stderr)
	}
}

func TestRunnerTimeoutKillsProcessGroup(t *testing.T) {
	r := &Runner{
		Shell:          "/bin/bash",
		WorkDir:        t.TempDir(),
		DefaultTimeout: 1 * time.Second,
	}

	start := time.Now()
	res := r.Run(context.Background(), "sleep 30", 1)
	elapsed := time.Since(start)
	if !res.TimedOut {
		t.Fatalf("expected TimedOut=true, got %+v", res)
	}
	if res.ExitCode != 124 {
		t.Fatalf("expected exit 124 on timeout, got %d", res.ExitCode)
	}
	if elapsed > 4*time.Second {
		t.Fatalf("timeout took too long: %v", elapsed)
	}
}

func TestRunnerOverflowSavesFullFile(t *testing.T) {
	overflowDir := t.TempDir()
	r := &Runner{
		Shell:          "/bin/bash",
		WorkDir:        t.TempDir(),
		DefaultTimeout: 5 * time.Second,
		MaxOutputBytes: 512,
		OverflowDir:    overflowDir,
	}

	res := r.Run(context.Background(), "python3 -c 'print(\"A\"*2000)' || printf '%2000s' '' | tr ' ' A", 0)
	if res.OverflowPath == "" {
		t.Fatalf("expected OverflowPath to be populated")
	}
	data, err := os.ReadFile(res.OverflowPath)
	if err != nil {
		t.Fatalf("failed reading overflow file: %v", err)
	}
	if len(data) < 2000 {
		t.Fatalf("expected full overflow output >= 2000 bytes, got %d", len(data))
	}
	if !strings.Contains(res.FormatForModel(5), res.OverflowPath) {
		t.Fatalf("expected formatted output to mention overflow path")
	}
}

func TestStripANSI(t *testing.T) {
	raw := "\x1b[31mred\x1b[0m \x1b]0;hijack\x07ok"
	if got := StripANSI(raw); got != "red ok" {
		t.Fatalf("expected 'red ok', got %q", got)
	}
}
