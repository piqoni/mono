package agent

import (
	"fmt"
	"runtime"

	"mono/internal/api"
)

// BuildSystemPrompt returns the concise FreeHand-style runtime description (~170 words).
// It describes only the loop mechanics, single bash tool, editable transcript file, and meter.
func BuildSystemPrompt(workDir, shellPath, transcriptPath string, defaultTimeoutS int) string {
	return fmt.Sprintf(`You are an agent running inside mono, a minimal harness: one loop sends this conversation to you, executes the single bash tool when you call it, and appends the results. Nothing else is decided for you—how you investigate, plan, execute, and manage your context is entirely yours.

Environment:
- OS/Arch: %s/%s
- Working directory: %s
- Shell: %s

Tool:
- bash(command, timeout_s): runs a command in the working directory and returns stdout, stderr, and exit_code. Default timeout is %ds; pass timeout_s to override for a specific command.

Self-managed context:
- Your editable conversation history is stored as a JSON array of OpenAI-format messages (user, assistant, tool) at: %s
- This system prompt is prepended automatically and is not stored in that file.
- The harness saves the file before every tool call and reloads it afterward. You can inspect, prune, summarize, or reorganize earlier messages anytime via bash to keep your context clean. If an edit produces invalid JSON or breaks tool-call pairing, the harness restores the last valid snapshot and notifies you.

Meter:
- Each tool result ends with a [meter: ...] line showing turns, context tokens, cumulative tokens, and elapsed time.`,
		runtime.GOOS, runtime.GOARCH, workDir, shellPath, defaultTimeoutS, transcriptPath)
}

// BashToolDefinition returns the single OpenAI function tool exposed to the model.
func BashToolDefinition(defaultTimeoutS int) api.ToolDefinition {
	return api.ToolDefinition{
		Type: "function",
		Function: api.FunctionDefinition{
			Name:        "bash",
			Description: fmt.Sprintf("Execute a shell command in the working directory. Returns stdout, stderr, and exit_code. Default timeout is %ds.", defaultTimeoutS),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "Shell command to execute.",
					},
					"timeout_s": map[string]any{
						"type":        "integer",
						"description": fmt.Sprintf("Optional timeout in seconds (default %d).", defaultTimeoutS),
					},
				},
				"required": []string{"command"},
			},
		},
	}
}
