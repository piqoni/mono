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
	"runtime/pprof"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	_ "mono/internal/airgap"

	"mono/internal/agent"
	"mono/internal/api"
	"mono/internal/config"
	"mono/internal/mlxengine"
	"mono/internal/ollamastore"
	"mono/internal/shell"
	"mono/internal/transcript"
	"mono/internal/ui"
)

const version = "0.1.0-mlx"

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "mono: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	filteredArgs, resumeFlag, resumeTarget := parseResumeArg(args)

	fs := flag.NewFlagSet("mono", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	var (
		settingsPath    string
		initConfig      bool
		printConfig     bool
		listModels      bool
		listSessions    bool
		resolveModel    bool
		showVersion     bool
		promptFlag      string
		sessionFlag     string
		continueLast    bool
		modelFlag       string
		ollamaModelsDir string
		modelCacheDir   string
		effortFlag      string
		ctxWindowFlag   int
		timeoutFlag     int
		maxTokensFlag   int
		tempFlag        string
		shellFlag       string
		thinkingFlag    string
		markdownFlag    string
		confirmFlag     bool
		sessionsDir     string
	)

	fs.StringVar(&settingsPath, "settings", "", "Path to settings.json (default ~/.mono/agent/settings.json)")
	fs.BoolVar(&initConfig, "init-config", false, "Write starter ~/.mono/agent/settings.json and exit")
	fs.BoolVar(&printConfig, "print-config", false, "Print effective configuration and exit")
	fs.BoolVar(&listModels, "list-models", false, "List locally downloaded Ollama models and exit")
	fs.BoolVar(&listSessions, "sessions", false, "List saved sessions and exit")
	fs.BoolVar(&resolveModel, "resolve-model", false, "Resolve local model files without loading weights and exit")
	fs.BoolVar(&showVersion, "version", false, "Print version and exit")
	fs.StringVar(&promptFlag, "p", "", "Run a single prompt non-interactively and exit")
	fs.StringVar(&sessionFlag, "session", "", "Use or create a specific session ID")
	fs.BoolVar(&continueLast, "continue", false, "Resume the most recent session (alias for --resume)")
	fs.StringVar(&modelFlag, "model", "", "Ollama model tag or local directory/GGUF path (default qwen4:35b-a3b-nvfp4)")
	fs.StringVar(&ollamaModelsDir, "ollama-models", "", "Ollama models directory (default $OLLAMA_MODELS or ~/.ollama/models)")
	fs.StringVar(&modelCacheDir, "model-cache", "", "Directory for zero-copy symlink views of Ollama blobs (default ~/.mono/cache/models)")
	fs.StringVar(&effortFlag, "effort", "", "Reasoning effort (off|none|low|medium|high|xhigh)")
	fs.IntVar(&ctxWindowFlag, "context-window", 0, "Context window tokens for meter percentage")
	fs.IntVar(&timeoutFlag, "timeout", 0, "Default bash tool timeout in seconds")
	fs.IntVar(&maxTokensFlag, "max-tokens", 0, "Maximum tokens generated per turn (default 8192)")
	fs.StringVar(&tempFlag, "temperature", "", "Optional sampling temperature")
	fs.StringVar(&shellFlag, "shell", "", "Shell binary for the bash tool")
	fs.StringVar(&thinkingFlag, "show-thinking", "", "Show thinking trace (true|false)")
	fs.StringVar(&markdownFlag, "markdown", "", "Render terminal markdown on TTY (true|false, default auto)")
	fs.BoolVar(&confirmFlag, "confirm", false, "Prompt for confirmation before executing each bash command")
	fs.StringVar(&sessionsDir, "sessions-dir", "", "Directory for session transcripts (default ~/.mono/sessions)")

	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "mono %s — minimal air-gapped in-process Go MLX agent harness (FreeHand-style)\n\n", version)
		fmt.Fprintf(os.Stderr, "Usage:\n  mono [flags] [prompt]\n\nFlags:\n")
		fmt.Fprintf(os.Stderr, "  --resume [session_id]\n    \tResume the latest session, or a specific saved session ID (exact or unique prefix/suffix)\n")
		fs.PrintDefaults()
	}

	if err := fs.Parse(filteredArgs); err != nil {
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

	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		setFlags[f.Name] = true
	})

	var overrides config.Overrides
	if setFlags["model"] {
		overrides.Model = &modelFlag
	}
	if setFlags["ollama-models"] {
		overrides.OllamaModelsDir = &ollamaModelsDir
	}
	if setFlags["model-cache"] {
		overrides.ModelCacheDir = &modelCacheDir
	}
	if setFlags["effort"] {
		overrides.Effort = &effortFlag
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
		out := map[string]any{
			"loaded_from": loadedFrom,
			"backend":     "go-mlx (in-process, offline)",
			"settings":    cfg,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	if listModels {
		models, err := ollamastore.ListLocalModels(cfg.OllamaModelsDir)
		if err != nil {
			return err
		}
		if len(models) == 0 {
			fmt.Fprintf(os.Stderr, "no downloaded models found in %s\n", cfg.OllamaModelsDir)
			return nil
		}
		for _, m := range models {
			fmt.Println(m)
		}
		return nil
	}

	if listSessions {
		sessions, err := transcript.ListSessions(cfg.SessionsDir, 25)
		if err != nil {
			return err
		}
		if len(sessions) == 0 {
			fmt.Fprintf(os.Stderr, "no saved sessions found in %s\n", cfg.SessionsDir)
			return nil
		}
		for _, s := range sessions {
			preview := s.Preview
			if preview == "" {
				preview = "(empty)"
			}
			fmt.Printf("%s  %3d msgs  %s  %s\n", s.ID, s.MessageCount, s.ModTime.Format("2006-01-02 15:04"), preview)
		}
		return nil
	}

	if resolveModel {
		resolved, err := ollamastore.Resolve(cfg.Model, cfg.OllamaModelsDir, cfg.ModelCacheDir)
		if err != nil {
			return err
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(resolved)
	}

	workDir, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get working directory: %w", err)
	}

	sessionID := sessionFlag
	if resumeFlag {
		resolvedID, rErr := transcript.ResolveSessionID(cfg.SessionsDir, resumeTarget)
		if rErr != nil {
			return rErr
		}
		sessionID = resolvedID
	} else if continueLast && sessionID == "" {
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
	if setFlags["markdown"] {
		b, bErr := strconv.ParseBool(strings.TrimSpace(markdownFlag))
		if bErr != nil {
			return fmt.Errorf("invalid --markdown %q: %w", markdownFlag, bErr)
		}
		term.Markdown = b
	}

	term.PrintInfo("loading local model %s via Go MLX (offline)...", cfg.Model)
	loadStart := time.Now()
	engine, err := mlxengine.Open(context.Background(), mlxengine.Options{
		Model:           cfg.Model,
		OllamaModelsDir: cfg.OllamaModelsDir,
		CacheDir:        cfg.ModelCacheDir,
		DefaultMaxTok:   cfg.MaxTokens,
		CompilePrefill:  cfg.PrefillCompileEnabled(),
		CompileDecode:   cfg.DecodeCompileEnabled(),
	})
	if err != nil {
		return err
	}
	defer engine.Close()
	term.PrintInfo("loaded %s (%s) in %s", engine.Resolved().Ref, engine.Resolved().Format, time.Since(loadStart).Round(10*time.Millisecond))

	if profPath := os.Getenv("MONO_CPUPROF"); profPath != "" {
		pf, pfErr := os.Create(profPath)
		if pfErr != nil {
			term.PrintError("failed creating MONO_CPUPROF %s: %v", profPath, pfErr)
		} else if startErr := pprof.StartCPUProfile(pf); startErr != nil {
			_ = pf.Close()
			term.PrintError("failed starting CPU profile: %v", startErr)
		} else {
			defer func() {
				pprof.StopCPUProfile()
				_ = pf.Close()
				term.PrintInfo("wrote CPU profile to %s", profPath)
			}()
		}
	}

	runner := &shell.Runner{
		Shell:          cfg.Shell,
		WorkDir:        workDir,
		DefaultTimeout: time.Duration(cfg.DefaultTimeoutS) * time.Second,
		MaxOutputBytes: cfg.MaxOutputBytes,
		OverflowDir:    store.SessionDir,
	}
	ag := agent.New(cfg, engine, runner, store, initialMsgs, workDir, term)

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

	return runREPL(ag, &engine, term, stdinReader, loadedFrom)
}

func runREPL(ag *agent.Agent, enginePtr **mlxengine.Engine, term *ui.Terminal, reader *bufio.Reader, loadedFrom string) error {
	effortLabel := ag.Config.Effort
	if effortLabel == "" {
		effortLabel = "default"
	}
	resolved := (*enginePtr).Resolved()
	term.PrintInfo("mono %s | backend: go-mlx (offline) | model: %s (%s) | effort: %s", version, ag.Config.Model, resolved.Format, effortLabel)
	term.PrintInfo("weights: %s", resolved.Path)
	if loadedFrom != "" {
		term.PrintInfo("settings: %s", loadedFrom)
	}
	term.PrintInfo("session: %s | transcript: %s", ag.Store.SessionID, ag.Store.Path)
	if len(ag.Messages) > 0 {
		printResumedPreview(term, ag.Messages)
	}
	term.PrintInfo("type /help for commands, Esc or Ctrl-C to interrupt a turn, Ctrl-D or /quit to exit")

	printResumeHint := func() {
		if len(ag.Messages) > 0 {
			term.PrintInfo("session saved: %s — resume with: mono --resume %s (or mono --resume)", ag.Store.SessionID, ag.Store.SessionID)
		}
	}

	var (
		mu              sync.Mutex
		activeCancel    context.CancelFunc
		interruptReason atomic.Int32 // 1=ctrl-c, 2=esc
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
				interruptReason.CompareAndSwap(0, 1)
				cancel()
			} else if sig == syscall.SIGTERM {
				printResumeHint()
				os.Exit(0)
			} else {
				fmt.Fprintln(os.Stderr)
				printResumeHint()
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
				printResumeHint()
				return nil
			}
			return err
		}
		input = strings.TrimSpace(input)
		if input == "" {
			continue
		}

		if strings.HasPrefix(input, "/") {
			quit, handled := handleSlashCommand(input, ag, enginePtr, term)
			if quit {
				printResumeHint()
				return nil
			}
			if handled {
				continue
			}
		}

		ctx, cancel := context.WithCancel(context.Background())
		interruptReason.Store(0)
		mu.Lock()
		activeCancel = cancel
		mu.Unlock()

		escWatcher := ui.StartEscapeWatcher(os.Stdin, func() {
			interruptReason.CompareAndSwap(0, 2)
			cancel()
		})
		term.SetEscapeWatcher(escWatcher)

		stepErr := ag.Step(ctx, input)

		term.SetEscapeWatcher(nil)
		escWatcher.Stop()

		mu.Lock()
		activeCancel = nil
		mu.Unlock()
		cancel()

		if stepErr != nil {
			if errors.Is(stepErr, context.Canceled) {
				term.OnInterrupted()
				if interruptReason.Load() == 2 {
					term.PrintInfo("interrupted (Esc) — enter your next prompt")
				} else {
					term.PrintInfo("interrupted (Ctrl-C) — enter your next prompt")
				}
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

func handleSlashCommand(input string, ag *agent.Agent, enginePtr **mlxengine.Engine, term *ui.Terminal) (quit bool, handled bool) {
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
		term.PrintInfo("  /status                      show model, local weights, effort, session, meter")
		term.PrintInfo("  /models                      list locally downloaded Ollama models")
		term.PrintInfo("  /model <tag-or-path>         load a different local model into MLX")
		term.PrintInfo("  /effort <level|default>      set thinking effort (off|none|low|medium|high|xhigh|default)")
		term.PrintInfo("  /thinking [on|off]           toggle displaying reasoning traces")
		term.PrintInfo("  /markdown [on|off]           toggle terminal markdown rendering")
		term.PrintInfo("  /sessions                    list saved sessions")
		term.PrintInfo("  /resume [session_id]         switch to the latest or specified saved session")
		term.PrintInfo("  /transcript                  show transcript.json path and message count")
		term.PrintInfo("  /new                         start a fresh session and reset KV cache")
		term.PrintInfo("  /quit                        exit mono")
		return false, true
	case "/status":
		effort := ag.Config.Effort
		if effort == "" {
			effort = "default"
		}
		resolved := (*enginePtr).Resolved()
		term.PrintInfo("backend:    go-mlx (in-process, offline)")
		term.PrintInfo("model:      %s (%s)", ag.Config.Model, resolved.Format)
		term.PrintInfo("weights:    %s", resolved.Path)
		term.PrintInfo("effort:     %s", effort)
		term.PrintInfo("session:    %s", ag.Store.SessionID)
		term.PrintInfo("transcript: %s (%d messages)", ag.Store.Path, len(ag.Messages))
		term.PrintInfo("meter:      %s", ag.Meter.Format(ag.Messages))
		return false, true
	case "/models":
		models, err := ollamastore.ListLocalModels(ag.Config.OllamaModelsDir)
		if err != nil {
			term.PrintError("list models failed: %v", err)
			return false, true
		}
		if len(models) == 0 {
			term.PrintInfo("no downloaded models in %s", ag.Config.OllamaModelsDir)
			return false, true
		}
		for _, m := range models {
			term.PrintInfo("  %s", m)
		}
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
		term.PrintInfo("effort set to %s (normalized=%s)", arg, api.NormalizeReasoningEffort(arg))
		return false, true
	case "/model":
		if arg == "" {
			term.PrintInfo("model: %s (%s)", ag.Config.Model, (*enginePtr).Resolved().Path)
			return false, true
		}
		term.PrintInfo("loading local model %s...", arg)
		start := time.Now()
		nextEngine, err := mlxengine.Open(context.Background(), mlxengine.Options{
			Model:           arg,
			OllamaModelsDir: ag.Config.OllamaModelsDir,
			CacheDir:        ag.Config.ModelCacheDir,
			DefaultMaxTok:   ag.Config.MaxTokens,
			CompilePrefill:  ag.Config.PrefillCompileEnabled(),
			CompileDecode:   ag.Config.DecodeCompileEnabled(),
		})
		if err != nil {
			term.PrintError("failed loading %s: %v", arg, err)
			return false, true
		}
		_ = (*enginePtr).Close()
		*enginePtr = nextEngine
		ag.Client = nextEngine
		ag.Config.Model = arg
		term.PrintInfo("loaded %s (%s) in %s", nextEngine.Resolved().Ref, nextEngine.Resolved().Format, time.Since(start).Round(10*time.Millisecond))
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
	case "/markdown":
		if arg == "" {
			term.Markdown = !term.Markdown
		} else {
			switch strings.ToLower(arg) {
			case "on", "true", "1":
				term.Markdown = true
			case "off", "false", "0":
				term.Markdown = false
			default:
				term.PrintError("usage: /markdown [on|off]")
				return false, true
			}
		}
		state := "off"
		if term.Markdown {
			state = "on"
		}
		term.PrintInfo("markdown: %s", state)
		return false, true
	case "/sessions":
		sessions, err := transcript.ListSessions(ag.Config.SessionsDir, 15)
		if err != nil {
			term.PrintError("list sessions failed: %v", err)
			return false, true
		}
		if len(sessions) == 0 {
			term.PrintInfo("no saved sessions in %s", ag.Config.SessionsDir)
			return false, true
		}
		for _, s := range sessions {
			mark := "  "
			if s.ID == ag.Store.SessionID {
				mark = "* "
			}
			preview := s.Preview
			if preview == "" {
				preview = "(empty)"
			}
			term.PrintInfo("%s%s  (%d msgs, %s)  %s", mark, s.ID, s.MessageCount, s.ModTime.Format("2006-01-02 15:04"), preview)
		}
		return false, true
	case "/resume":
		targetID, err := transcript.ResolveSessionID(ag.Config.SessionsDir, arg)
		if err != nil {
			term.PrintError("resume failed: %v", err)
			return false, true
		}
		store, msgs, err := transcript.Open(ag.Config.SessionsDir, targetID)
		if err != nil {
			term.PrintError("open session %s failed: %v", targetID, err)
			return false, true
		}
		(*enginePtr).ResetCache()
		ag.Store = store
		ag.Messages = msgs
		ag.Meter = agent.NewMeter(ag.Config.ContextWindow)
		ag.Runner.OverflowDir = store.SessionDir
		term.PrintInfo("resumed session: %s | transcript: %s", store.SessionID, store.Path)
		if len(msgs) > 0 {
			printResumedPreview(term, msgs)
		}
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
		(*enginePtr).ResetCache()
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

// parseResumeArg extracts --resume [session_id] (or --resume=<session_id>) before
// Go's standard flag.FlagSet parses args, because flag.FlagSet does not natively
// support flags with optional values.
func parseResumeArg(args []string) (filtered []string, resume bool, target string) {
	filtered = make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			filtered = append(filtered, args[i:]...)
			break
		}
		if a == "--resume" || a == "-resume" {
			resume = true
			if i+1 < len(args) && looksLikeSessionArg(args[i+1]) {
				target = args[i+1]
				i++
			}
			continue
		}
		if strings.HasPrefix(a, "--resume=") {
			resume = true
			target = strings.TrimSpace(strings.TrimPrefix(a, "--resume="))
			continue
		}
		if strings.HasPrefix(a, "-resume=") {
			resume = true
			target = strings.TrimSpace(strings.TrimPrefix(a, "-resume="))
			continue
		}
		filtered = append(filtered, a)
	}
	return filtered, resume, target
}

func looksLikeSessionArg(s string) bool {
	if s == "" || strings.HasPrefix(s, "-") {
		return false
	}
	if strings.ContainsAny(s, " \t\r\n/\\") {
		return false
	}
	return true
}

func printResumedPreview(term *ui.Terminal, msgs []api.Message) {
	term.PrintInfo("resumed %d messages:", len(msgs))
	start := len(msgs) - 2
	if start < 0 {
		start = 0
	}
	for _, m := range msgs[start:] {
		text := strings.Join(strings.Fields(m.Content), " ")
		if text == "" && len(m.ToolCalls) > 0 {
			text = fmt.Sprintf("[%d tool call(s)]", len(m.ToolCalls))
		}
		runes := []rune(text)
		if len(runes) > 90 {
			text = string(runes[:89]) + "…"
		}
		term.PrintInfo("  %s: %s", m.Role, text)
	}
}
