//go:build unix

package shell

import (
	"os/exec"
	"syscall"
)

func configureProcAttr(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func killProcessGroup(cmd *exec.Cmd) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	// Negative PID signals the entire process group so background/child processes are cleaned up.
	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
}
