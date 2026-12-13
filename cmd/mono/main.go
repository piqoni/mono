package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"mono/internal/agent"
	"mono/internal/api"
	"mono/internal/config"
	"mono/internal/shell"
	"mono/internal/transcript"
	"mono/internal/ui"
)

const version = "0.1.0"

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "mono: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	fs := flag.NewFlagSet("mono", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	var (
		settingsPath  string
		initConfig    bool
		printConfig   bool
		showVersion   bool
		promptFlag    string
		sessionFlag   string
		continueLast  bool
		endpointFlag  string
		modelFlag     string
		effortFlag    string
		apiKeyFlag    string
		ctxWindowFlag int
		timeoutFlag   int
		maxTokensFlag int
		tempFlag      string
		shellFlag     string
		thinkingFlag  string
		confirmFlag   bool
		sessionsDir   string
	)

	fs.StringVar(&settingsPath, "settings", "", "Path to settings.json (default ~/.mono/agent/settings.json)")
	fs.BoolVar(&initConfig, "init-config", false, "Write starter ~/.mono/agent/settings.json and exit")
	fs.BoolVar(&printConfig, "print-config", false, "Print effective configuration and exit")
	fs.BoolVar(&showVersion, "version", false, "Print version and exit")
	fs.StringVar(&promptFlag, "p", "", "Run a single prompt non-interactively and exit")
	fs.StringVar(&sessionFlag, "session", "", "Use or resume a specific session ID")
	fs.BoolVar(&continueLast, "continue", false, "Resume the most recent session")
	fs.StringVar(&endpointFlag, "endpoint", "", "OpenAI-compatible base URL (default http://localhost:11434/v1)")
	fs.StringVar(&modelFlag, "model", "", "Model ID (default qwen4:35b-a3b-mlx-bf16)")
	fs.StringVar(&effortFlag, "effort", "", "Reasoning effort (off|none|low|medium|high|xhigh)")
	fs.StringVar(&apiKeyFlag, "api-key", "", "Optional Bearer API key")
	fs.IntVar(&ctxWindowFlag, "context-window", 0, "Context window tokens for meter percentage")
	fs.IntVar(&timeoutFlag, "timeout", 0, "Default bash tool timeout in seconds")
	fs.IntVar(&maxTokensFlag, "max-tokens", 0, "Optional max_tokens per completion")
	fs.StringVar(&tempFlag, "temperature", "", "Optional sampling temperature")
	fs.StringVar(&shellFlag, "shell", "", "Shell binary for the bash tool")
	fs.StringVar(&thinkingFlag, "show-thinking", "", "Show thinking trace (true|false)")
	fs.BoolVar(&confirmFlag, "confirm", false, "Prompt for confirmation before executing each bash command")
	fs.StringVar(&sessionsDir, "sessions-dir", "", "Directory for session transcripts (default ~/.mono/sessions)")

	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "mono %s — minimal air-gapped local agent harness (FreeHand-style)\n\n", version)
		fmt.Fprintf(os.Stderr, "Usage:\n  mono [flags] [prompt]\n\nFlags:\n")
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}

	if showVersion {
		fmt.Printf("mono %s\n", version)
		return nil
	}

	if initConfig {
		target := settingsPath
		if target == "" {
			target = config.DefaultSettingsPath()
		}
		if _, err := os.Stat(target); err == nil {
			return fmt.Errorf("settings file already exists at %s", target)
		}
		if err := config.WriteExample(target); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote starter settings to %s\n", target)
		return nil
	}

	// Track which flags were explicitly set so CLI overrides only apply when passed.
	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		setFlags[f.Name] = true
	})

	var overrides config.Overrides
	if setFlags["endpoint"] {
		overrides.Endpoint = &endpointFlag
	}
	if setFlags["model"] {
		overrides.Model = &modelFlag
	}
	if setFlags["effort"] {
		overrides.Effort = &effortFlag
	}
	if setFlags["api-key"] {
		overrides.APIKey = &apiKeyFlag
	}
	if setFlags["context-window"] {
		overrides.ContextWindow = &ctxWindowFlag
	}
	if setFlags["timeout"] {
		overrides.DefaultTimeoutS = &timeoutFlag
	}
	if setFlags["max-tokens"] {
		overrides.MaxTokens = &maxTokensFlag
	}
	if setFlags["temperature"] {
		f, err := strconv.ParseFloat(strings.TrimSpace(tempFlag), 64)
		if err != nil {
			return fmt.Errorf("invalid --temperature %q: %w", tempFlag, err)
		}
		overrides.Temperature = &f
	}
	if setFlags["shell"] {
		overrides.Shell = &shellFlag
	}
	if setFlags["show-thinking"] {
		b, err := strconv.ParseBool(strings.TrimSpace(thinkingFlag))
		if err != nil {
			return fmt.Errorf("invalid --show-thinking %q: %w", thinkingFlag, err)
		}
		overrides.ShowThinking = &b
	}
	if setFlags["confirm"] {
		overrides.ConfirmBash = &confirmFlag
	}
	if setFlags["sessions-dir"] {
		overrides.SessionsDir = &sessionsDir
	}

	cfg, loadedFrom, err := config.Load(settingsPath, overrides)
	if err != nil {
		return err
	}

	if printConfig {
		display := cfg
		if display.APIKey != "" {
			display.APIKey = "***redacted***"
		}
		out := map[string]any{
			"loaded_from": loadedFrom,
			"settings":    display,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	workDir, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get working directory: %w", err)
	}

	sessionID := sessionFlag
	if continueLast && sessionID == "" {
		latest, err := transcript.LatestSessionID(cfg.SessionsDir)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("find latest session: %w", err)
			}
		} else {
			sessionID = latest
		}
	}

	store, initialMsgs, err := transcript.Open(cfg.SessionsDir, sessionID)
	if err != nil {
		return err
	}

	stdinReader := bufio.NewReader(os.Stdin)
	term := ui.NewTerminal(os.Stdout, os.Stderr, stdinReader, cfg.ThinkingEnabled())
	client := api.NewClient(cfg.Endpoint, cfg.APIKey)
	runner := &shell.Runner{
		Shell:          cfg.Shell,
		WorkDir:        workDir,
		DefaultTimeout: time.Duration(cfg.DefaultTimeoutS) * time.Second,
		MaxOutputBytes: cfg.MaxOutputBytes,
		OverflowDir:    store.SessionDir,
	}
	ag := agent.New(cfg, client, runner, store, initialMsgs, workDir, term)

	// Resolve one-shot prompt from -p, positional args, or piped stdin.
	oneShot := strings.TrimSpace(promptFlag)
	if oneShot == "" && fs.NArg() > 0 {
		oneShot = strings.TrimSpace(strings.Join(fs.Args(), " "))
	}
	if oneShot == "" && !isTerminal(os.Stdin) {
		piped, err := io.ReadAll(os.Stdin)
		if err != nil {
			return fmt.Errorf("read stdin: %w", err)
		}
		oneShot = strings.TrimSpace(string(piped))
	}

	if oneShot != "" {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		if err := ag.Step(ctx, oneShot); err != nil && !errors.Is(err, context.Canceled) {
			return err
		}
		return nil
	}

	return runREPL(ag, term, stdinReader, loadedFrom)
}

func runREPL(ag *agent.Agent, term *ui.Terminal, reader *bufio.Reader, loadedFrom string) error {
	effortLabel := ag.Config.Effort
	if effortLabel == "" {
		effortLabel = "default"
	}
	term.PrintInfo("mono %s | model: %s | effort: %s | endpoint: %s", version, ag.Config.Model, effortLabel, ag.Config.Endpoint)
	if loadedFrom != "" {
		term.PrintInfo("settings: %s", loadedFrom)
	}
	term.PrintInfo("session: %s | transcript: %s", ag.Store.SessionID, ag.Store.Path)
	if len(ag.Messages) > 0 {
		term.PrintInfo("resumed %d messages", len(ag.Messages))
	}
	term.PrintInfo("type /help for commands, Ctrl-C to interrupt a turn, Ctrl-D or /quit to exit")

	var (
		mu           sync.Mutex
		activeCancel context.CancelFunc
	)
	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	go func() {
		for sig := range sigCh {
			mu.Lock()
			cancel := activeCancel
			mu.Unlock()
			if cancel != nil {
				fmt.Fprintln(os.Stderr)
				term.PrintInfo("interrupting current turn...")
				cancel()
			} else if sig == syscall.SIGTERM {
				os.Exit(0)
			} else {
				fmt.Fprintln(os.Stderr)
				os.Exit(0)
			}
		}
	}()

	for {
		fmt.Fprint(os.Stderr, "\nmono> ")
		input, err := readUserInput(reader)
		if err != nil {
			if errors.Is(err, io.EOF) {
				fmt.Fprintln(os.Stderr)
				return nil
			}
			return err
		}
		input = strings.TrimSpace(input)
		if input == "" {
			continue
		}

		if strings.HasPrefix(input, "/") {
			quit, handled := handleSlashCommand(input, ag, term)
			if quit {
				return nil
			}
			if handled {
				continue
			}
		}

		ctx, cancel := context.WithCancel(context.Background())
		mu.Lock()
		activeCancel = cancel
		mu.Unlock()

		stepErr := ag.Step(ctx, input)

		mu.Lock()
		activeCancel = nil
		mu.Unlock()
		cancel()

		if stepErr != nil {
			if errors.Is(stepErr, context.Canceled) {
				term.PrintInfo("turn canceled")
			} else {
				term.PrintError("error: %v", stepErr)
			}
		}
	}
}

func readUserInput(r *bufio.Reader) (string, error) {
	var lines []string
	for {
		line, err := r.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return "", err
		}
		trimmedRight := strings.TrimRight(line, "\r\n")
		if strings.HasSuffix(trimmedRight, `\`) {
			lines = append(lines, strings.TrimSuffix(trimmedRight, `\`))
			fmt.Fprint(os.Stderr, "... > ")
			if errors.Is(err, io.EOF) {
				break
			}
			continue
		}
		lines = append(lines, trimmedRight)
		if errors.Is(err, io.EOF) && len(lines) == 1 && trimmedRight == "" {
			return "", io.EOF
		}
		break
	}
	return strings.Join(lines, "\n"), nil
}

func handleSlashCommand(input string, ag *agent.Agent, term *ui.Terminal) (quit bool, handled bool) {
	fields := strings.Fields(input)
	if len(fields) == 0 {
		return false, false
	}
	cmd := strings.ToLower(fields[0])
	arg := ""
	if len(fields) > 1 {
		arg = strings.TrimSpace(strings.TrimPrefix(input, fields[0]))
	}

	switch cmd {
	case "/quit", "/exit", "/q":
		return true, true
	case "/help", "/h":
		term.PrintInfo("commands:")
		term.PrintInfo("  /status                      show model, effort, endpoint, session, meter")
		term.PrintInfo("  /effort <level|default>      set reasoning effort (off|none|low|medium|high|xhigh|default)")
		term.PrintInfo("  /model <id>                  switch model ID")
		term.PrintInfo("  /thinking [on|off]           toggle displaying reasoning traces")
		term.PrintInfo("  /transcript                  show transcript.json path and message count")
		term.PrintInfo("  /new                         start a fresh session and empty transcript")
		term.PrintInfo("  /quit                        exit mono")
		return false, true
	case "/status":
		effort := ag.Config.Effort
		if effort == "" {
			effort = "default"
		}
		term.PrintInfo("model:      %s", ag.Config.Model)
		term.PrintInfo("effort:     %s", effort)
		term.PrintInfo("endpoint:   %s", ag.Config.Endpoint)
		term.PrintInfo("session:    %s", ag.Store.SessionID)
		term.PrintInfo("transcript: %s (%d messages)", ag.Store.Path, len(ag.Messages))
		term.PrintInfo("meter:      %s", ag.Meter.Format(ag.Messages))
		return false, true
	case "/effort":
		if arg == "" {
			effort := ag.Config.Effort
			if effort == "" {
				effort = "default"
			}
			term.PrintInfo("effort: %s", effort)
			return false, true
		}
		if strings.EqualFold(arg, "default") {
			ag.Config.Effort = ""
			term.PrintInfo("effort reset to model default")
			return false, true
		}
		ag.Config.Effort = arg
		term.PrintInfo("effort set to %s (sent as reasoning_effort=%s)", arg, api.NormalizeReasoningEffort(arg))
		return false, true
	case "/model":
		if arg == "" {
			term.PrintInfo("model: %s", ag.Config.Model)
			return false, true
		}
		ag.Config.Model = arg
		term.PrintInfo("model set to %s", arg)
		return false, true
	case "/thinking":
		if arg == "" {
			term.ShowThinking = !term.ShowThinking
		} else {
			switch strings.ToLower(arg) {
			case "on", "true", "1":
				term.ShowThinking = true
			case "off", "false", "0":
				term.ShowThinking = false
			default:
				term.PrintError("usage: /thinking [on|off]")
				return false, true
			}
		}
		state := "off"
		if term.ShowThinking {
			state = "on"
		}
		term.PrintInfo("show_thinking: %s", state)
		return false, true
	case "/transcript":
		term.PrintInfo("%s (%d messages, ~%d tok)", ag.Store.Path, len(ag.Messages), transcript.EstimateTokens(ag.Messages))
		return false, true
	case "/new", "/clear":
		store, msgs, err := transcript.Open(ag.Config.SessionsDir, "")
		if err != nil {
			term.PrintError("failed creating new session: %v", err)
			return false, true
		}
		ag.Store = store
		ag.Messages = msgs
		ag.Meter = agent.NewMeter(ag.Config.ContextWindow)
		ag.Runner.OverflowDir = store.SessionDir
		term.PrintInfo("new session: %s | transcript: %s", store.SessionID, store.Path)
		return false, true
	default:
		return false, false
	}
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}
