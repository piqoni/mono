package shell

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"time"
)

const hardCaptureCapBytes = 16 * 1024 * 1024 // 16 MiB safety cap against runaway commands

// Runner executes bash commands for the agent's single tool.
type Runner struct {
	Shell          string
	WorkDir        string
	DefaultTimeout time.Duration
	MaxOutputBytes int
	OverflowDir    string

	overflowSeq atomic.Int64
}

// Result describes the outcome of a bash tool execution.
type Result struct {
	Stdout       string
	Stderr       string
	ExitCode     int
	Duration     time.Duration
	TimedOut     bool
	Canceled     bool
	OverflowPath string
	TotalBytes   int
}

// Run executes command via "<shell> -c <command>" with process-group timeout and cancellation.
func (r *Runner) Run(ctx context.Context, command string, timeoutS int) Result {
	start := time.Now()

	timeout := r.DefaultTimeout
	if timeoutS > 0 {
		timeout = time.Duration(timeoutS) * time.Second
	}
	if timeout <= 0 {
		timeout = 120 * time.Second
	}

	shellPath := r.Shell
	if shellPath == "" {
		shellPath = "/bin/bash"
	}

	cmd := exec.Command(shellPath, "-c", command)
	if r.WorkDir != "" {
		cmd.Dir = r.WorkDir
	}
	configureProcAttr(cmd)

	stdoutBuf := &cappedBuffer{max: hardCaptureCapBytes}
	stderrBuf := &cappedBuffer{max: hardCaptureCapBytes}
	cmd.Stdout = stdoutBuf
	cmd.Stderr = stderrBuf

	if err := cmd.Start(); err != nil {
		return Result{
			Stderr:   fmt.Sprintf("failed to start %s: %v", shellPath, err),
			ExitCode: 127,
			Duration: time.Since(start),
		}
	}

	doneCh := make(chan error, 1)
	go func() {
		doneCh <- cmd.Wait()
	}()

	timer := time.NewTimer(timeout)
	defer timer.Stop()

	var (
		waitErr  error
		timedOut bool
		canceled bool
	)

	select {
	case waitErr = <-doneCh:
	case <-timer.C:
		timedOut = true
		killProcessGroup(cmd)
		waitErr = <-doneCh
	case <-ctx.Done():
		canceled = true
		killProcessGroup(cmd)
		waitErr = <-doneCh
	}

	exitCode := 0
	if waitErr != nil {
		var exitErr *exec.ExitError
		if errors.As(waitErr, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			exitCode = 1
		}
	}
	if timedOut {
		exitCode = 124
	} else if canceled {
		exitCode = 130
	}

	res := Result{
		Stdout:     stdoutBuf.String(),
		Stderr:     stderrBuf.String(),
		ExitCode:   exitCode,
		Duration:   time.Since(start),
		TimedOut:   timedOut,
		Canceled:   canceled,
		TotalBytes: stdoutBuf.total + stderrBuf.total,
	}

	if r.MaxOutputBytes > 0 && len(res.Stdout)+len(res.Stderr) > r.MaxOutputBytes {
		res.OverflowPath = r.spillOverflow(res.Stdout, res.Stderr)
		res.Stdout, res.Stderr = trimToBudget(res.Stdout, res.Stderr, r.MaxOutputBytes)
	}

	return res
}

func (r *Runner) spillOverflow(stdout, stderr string) string {
	if r.OverflowDir == "" {
		return ""
	}
	if err := os.MkdirAll(r.OverflowDir, 0o700); err != nil {
		return ""
	}
	seq := r.overflowSeq.Add(1)
	path := filepath.Join(r.OverflowDir, fmt.Sprintf("output-%d.log", seq))
	var b strings.Builder
	if stdout != "" {
		b.WriteString(stdout)
		if !strings.HasSuffix(stdout, "\n") {
			b.WriteByte('\n')
		}
	}
	if stderr != "" {
		b.WriteString("[stderr]\n")
		b.WriteString(stderr)
	}
	if err := os.WriteFile(path, []byte(b.String()), 0o600); err != nil {
		return ""
	}
	return path
}

func trimToBudget(stdout, stderr string, budget int) (string, string) {
	if budget < 256 {
		budget = 256
	}
	if stderr == "" {
		return headTail(stdout, budget), ""
	}
	if stdout == "" {
		return "", headTail(stderr, budget)
	}
	stderrBudget := budget / 3
	stdoutBudget := budget - stderrBudget
	return headTail(stdout, stdoutBudget), headTail(stderr, stderrBudget)
}

func headTail(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	headLen := maxBytes / 2
	tailLen := maxBytes - headLen
	omitted := len(s) - headLen - tailLen
	return fmt.Sprintf("%s\n... [%d bytes omitted] ...\n%s", s[:headLen], omitted, s[len(s)-tailLen:])
}

// FormatForModel formats the command result as a concise tool message payload.
func (res Result) FormatForModel(timeoutS int) string {
	var b strings.Builder
	if res.Stdout != "" {
		b.WriteString(res.Stdout)
		if !strings.HasSuffix(res.Stdout, "\n") {
			b.WriteByte('\n')
		}
	}
	if res.Stderr != "" {
		if b.Len() > 0 {
			b.WriteString("[stderr]\n")
		} else {
			b.WriteString("[stderr]\n")
		}
		b.WriteString(res.Stderr)
		if !strings.HasSuffix(res.Stderr, "\n") {
			b.WriteByte('\n')
		}
	}
	if res.Stdout == "" && res.Stderr == "" {
		b.WriteString("(no output)\n")
	}
	if res.OverflowPath != "" {
		fmt.Fprintf(&b, "[output truncated to fit budget; full %d bytes saved to %s]\n", res.TotalBytes, res.OverflowPath)
	}
	if res.TimedOut {
		fmt.Fprintf(&b, "[command timed out after %ds and process group was killed]\n", timeoutS)
	} else if res.Canceled {
		b.WriteString("[command canceled by user]\n")
	}
	fmt.Fprintf(&b, "exit_code: %d", res.ExitCode)
	return b.String()
}

type cappedBuffer struct {
	buf   bytes.Buffer
	max   int
	total int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	c.total += len(p)
	remaining := c.max - c.buf.Len()
	if remaining > 0 {
		if len(p) <= remaining {
			_, _ = c.buf.Write(p)
		} else {
			_, _ = c.buf.Write(p[:remaining])
		}
	}
	return len(p), nil
}

func (c *cappedBuffer) String() string {
	return c.buf.String()
}

var ansiPattern = regexp.MustCompile(`\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])`)

// StripANSI removes terminal control sequences (CSI/OSC/ESC) from untrusted command output
// before printing it to the user's terminal.
func StripANSI(s string) string {
	return ansiPattern.ReplaceAllString(s, "")
}
