package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"mono/internal/api"
	"mono/internal/config"
	"mono/internal/shell"
	"mono/internal/transcript"
)

// CompletionClient is the minimal interface required by the agent loop.
type CompletionClient interface {
	ChatCompletion(ctx context.Context, req api.ChatRequest, cb api.StreamCallbacks) (*api.ChatResponse, error)
}

// Observer receives live events during an agent turn for terminal rendering or logging.
type Observer interface {
	OnTurnStart(turn int)
	OnThinking(delta string)
	OnContent(delta string)
	OnAssistantDone(thinking, content string)
	OnToolCall(command string, timeoutS int)
	ConfirmToolCall(command string) bool
	OnToolResult(res shell.Result)
	OnTranscriptEvent(msg string)
	OnMeter(line string)
}

// Agent runs the minimal FreeHand loop: model <-> single bash tool <-> editable transcript.
type Agent struct {
	Config     config.Settings
	Client     CompletionClient
	Runner     *shell.Runner
	Store      *transcript.Store
	Meter      *Meter
	Observer   Observer
	WorkDir    string
	Messages   []api.Message
}

// New constructs an Agent bound to a session transcript store.
func New(cfg config.Settings, client CompletionClient, runner *shell.Runner, store *transcript.Store, initialMsgs []api.Message, workDir string, obs Observer) *Agent {
	if obs == nil {
		obs = NopObserver{}
	}
	return &Agent{
		Config:   cfg,
		Client:   client,
		Runner:   runner,
		Store:    store,
		Meter:    NewMeter(cfg.ContextWindow),
		Observer: obs,
		WorkDir:  workDir,
		Messages: initialMsgs,
	}
}

// Step handles one user prompt and loops until the model stops calling tools or ctx is canceled.
func (a *Agent) Step(ctx context.Context, userInput string) error {
	a.Messages = append(a.Messages, api.Message{
		Role:    "user",
		Content: userInput,
	})
	if err := a.Store.Save(a.Messages); err != nil {
		return err
	}

	tools := []api.ToolDefinition{BashToolDefinition(a.Config.DefaultTimeoutS)}

	for {
		if err := ctx.Err(); err != nil {
			return err
		}

		sysPrompt := BuildSystemPrompt(a.WorkDir, a.Config.Shell, a.Store.Path, a.Config.DefaultTimeoutS)
		payloadMsgs := make([]api.Message, 0, len(a.Messages)+1)
		payloadMsgs = append(payloadMsgs, api.Message{
			Role:    "system",
			Content: sysPrompt,
		})
		payloadMsgs = append(payloadMsgs, a.Messages...)

		a.Observer.OnTurnStart(a.Meter.Turns + 1)

		resp, err := a.Client.ChatCompletion(ctx, api.ChatRequest{
			Model:           a.Config.Model,
			Messages:        payloadMsgs,
			Tools:           tools,
			ReasoningEffort: a.Config.Effort,
			MaxTokens:       a.Config.MaxTokens,
			Temperature:     a.Config.Temperature,
			ExtraBody:       a.Config.ExtraBody,
		}, api.StreamCallbacks{
			OnThinking: a.Observer.OnThinking,
			OnContent:  a.Observer.OnContent,
		})
		if err != nil {
			return err
		}

		a.Observer.OnAssistantDone(resp.Thinking, resp.Message.Content)
		a.Meter.RecordTurn(resp.Usage)

		a.Messages = append(a.Messages, resp.Message)
		if err := a.Store.Save(a.Messages); err != nil {
			return err
		}

		if len(resp.Message.ToolCalls) == 0 {
			a.Observer.OnMeter(a.Meter.Format(a.Messages))
			return nil
		}

		for _, tc := range resp.Message.ToolCalls {
			toolContent, interrupted := a.executeToolCall(ctx, tc)

			var edited bool
			var warn string
			a.Messages, edited, warn = a.Store.SyncAfterTool(a.Messages)
			if edited {
				note := fmt.Sprintf("[transcript reloaded: %d messages]", len(a.Messages))
				a.Observer.OnTranscriptEvent(note)
				toolContent += "\n" + note
			}
			if warn != "" {
				note := fmt.Sprintf("[transcript warning: %s]", warn)
				a.Observer.OnTranscriptEvent(note)
				toolContent += "\n" + note
			}

			meterLine := a.Meter.Format(a.Messages)
			toolContent += "\n" + meterLine
			a.Observer.OnMeter(meterLine)

			if transcript.HasPendingToolCall(a.Messages, tc.ID) {
				a.Messages = append(a.Messages, api.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					Content:    toolContent,
				})
			} else {
				// Model intentionally pruned even the in-flight assistant tool-call message
				// while compacting transcript.json; avoid emitting an orphan role:"tool" message.
				a.Messages = append(a.Messages, api.Message{
					Role:    "user",
					Content: "[bash tool result after transcript rewrite]\n" + toolContent,
				})
			}

			if err := a.Store.Save(a.Messages); err != nil {
				return err
			}

			if interrupted {
				return context.Canceled
			}
		}
	}
}

func (a *Agent) executeToolCall(ctx context.Context, tc api.ToolCall) (string, bool) {
	if tc.Function.Name != "bash" {
		return fmt.Sprintf("error: unknown tool %q; the only available tool is bash(command, timeout_s)", tc.Function.Name), false
	}

	cmd, timeoutS, err := parseBashArgs(tc.Function.Arguments)
	if err != nil {
		return fmt.Sprintf("error: invalid bash arguments: %v", err), false
	}

	effectiveTimeout := timeoutS
	if effectiveTimeout <= 0 {
		effectiveTimeout = a.Config.DefaultTimeoutS
	}

	a.Observer.OnToolCall(cmd, effectiveTimeout)
	if a.Config.ConfirmBash && !a.Observer.ConfirmToolCall(cmd) {
		return "error: command execution denied by user\nexit_code: 126", false
	}

	res := a.Runner.Run(ctx, cmd, effectiveTimeout)
	a.Observer.OnToolResult(res)
	return res.FormatForModel(effectiveTimeout), res.Canceled || errors.Is(ctx.Err(), context.Canceled)
}

func parseBashArgs(raw string) (string, int, error) {
	var m map[string]any
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		return "", 0, fmt.Errorf("expected JSON object with 'command': %w", err)
	}
	cmdVal, ok := m["command"]
	if !ok {
		return "", 0, errors.New("missing required 'command' field")
	}
	cmd, ok := cmdVal.(string)
	if !ok || strings.TrimSpace(cmd) == "" {
		return "", 0, errors.New("'command' must be a non-empty string")
	}

	timeoutS := 0
	if tv, ok := m["timeout_s"]; ok && tv != nil {
		switch v := tv.(type) {
		case float64:
			timeoutS = int(v)
		case string:
			if parsed, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
				timeoutS = parsed
			}
		}
	}
	return cmd, timeoutS, nil
}

// NopObserver is a no-op Observer useful for tests and headless execution.
type NopObserver struct{}

func (NopObserver) OnTurnStart(int)                {}
func (NopObserver) OnThinking(string)              {}
func (NopObserver) OnContent(string)               {}
func (NopObserver) OnAssistantDone(string, string) {}
func (NopObserver) OnToolCall(string, int)         {}
func (NopObserver) ConfirmToolCall(string) bool    { return true }
func (NopObserver) OnToolResult(shell.Result)      {}
func (NopObserver) OnTranscriptEvent(string)       {}
func (NopObserver) OnMeter(string)                 {}
