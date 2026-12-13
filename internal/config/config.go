package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	DefaultEndpoint        = "http://localhost:11434/v1"
	DefaultModel           = "qwen4:35b-a3b-mlx-bf16"
	DefaultTimeoutSeconds  = 120
	DefaultMaxOutputBytes  = 256 * 1024
	DefaultSettingsRelPath = ".mono/agent/settings.json"
	DefaultSessionsRelDir  = ".mono/sessions"
)

// Settings holds runtime configuration for mono.
// Precedence: CLI overrides > environment variables > ~/.mono/agent/settings.json > defaults.
type Settings struct {
	Endpoint        string         `json:"endpoint"`
	Model           string         `json:"model"`
	Effort          string         `json:"effort,omitempty"`
	APIKey          string         `json:"api_key,omitempty"`
	ContextWindow   int            `json:"context_window,omitempty"`
	DefaultTimeoutS int            `json:"default_timeout_s,omitempty"`
	MaxTokens       int            `json:"max_tokens,omitempty"`
	MaxOutputBytes  int            `json:"max_output_bytes,omitempty"`
	Temperature     *float64       `json:"temperature,omitempty"`
	Shell           string         `json:"shell,omitempty"`
	ShowThinking    *bool          `json:"show_thinking,omitempty"`
	ConfirmBash     bool           `json:"confirm_bash,omitempty"`
	SessionsDir     string         `json:"sessions_dir,omitempty"`
	ExtraBody       map[string]any `json:"extra_body,omitempty"`
}

// Overrides represents explicit CLI flag overrides.
type Overrides struct {
	Endpoint        *string
	Model           *string
	Effort          *string
	APIKey          *string
	ContextWindow   *int
	DefaultTimeoutS *int
	MaxTokens       *int
	Temperature     *float64
	Shell           *string
	ShowThinking    *bool
	ConfirmBash     *bool
	SessionsDir     *string
}

func boolPtr(v bool) *bool { return &v }

// DefaultSettings returns the out-of-the-box local Ollama configuration.
func DefaultSettings() Settings {
	shellPath := os.Getenv("SHELL")
	if shellPath == "" {
		shellPath = "/bin/bash"
	}
	return Settings{
		Endpoint:        DefaultEndpoint,
		Model:           DefaultModel,
		Effort:          "",
		DefaultTimeoutS: DefaultTimeoutSeconds,
		MaxOutputBytes:  DefaultMaxOutputBytes,
		Shell:           shellPath,
		ShowThinking:    boolPtr(true),
		ConfirmBash:     false,
		SessionsDir:     DefaultSessionsDir(),
	}
}

// DefaultSettingsPath returns ~/.mono/agent/settings.json.
func DefaultSettingsPath() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return DefaultSettingsRelPath
	}
	return filepath.Join(home, DefaultSettingsRelPath)
}

// DefaultSessionsDir returns ~/.mono/sessions.
func DefaultSessionsDir() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return DefaultSessionsRelDir
	}
	return filepath.Join(home, DefaultSessionsRelDir)
}

// Load reads settings from disk (if present), applies environment variables, then CLI overrides.
// If settingsPath is empty, MONO_SETTINGS or ~/.mono/agent/settings.json is used.
func Load(settingsPath string, overrides Overrides) (Settings, string, error) {
	cfg := DefaultSettings()

	explicitPath := settingsPath != ""
	if settingsPath == "" {
		if envPath := strings.TrimSpace(os.Getenv("MONO_SETTINGS")); envPath != "" {
			settingsPath = envPath
			explicitPath = true
		} else {
			settingsPath = DefaultSettingsPath()
		}
	}
	settingsPath = expandHome(settingsPath)

	loadedFrom := ""
	data, err := os.ReadFile(settingsPath)
	if err == nil {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return cfg, settingsPath, fmt.Errorf("parse settings %s: %w", settingsPath, err)
		}
		loadedFrom = settingsPath
	} else if !errors.Is(err, os.ErrNotExist) || explicitPath {
		return cfg, settingsPath, fmt.Errorf("read settings %s: %w", settingsPath, err)
	}

	applyEnv(&cfg)
	applyOverrides(&cfg, overrides)
	normalize(&cfg)

	return cfg, loadedFrom, nil
}

func applyEnv(cfg *Settings) {
	if v := strings.TrimSpace(os.Getenv("MONO_ENDPOINT")); v != "" {
		cfg.Endpoint = v
	}
	if v := strings.TrimSpace(os.Getenv("MONO_MODEL")); v != "" {
		cfg.Model = v
	}
	if v, ok := os.LookupEnv("MONO_EFFORT"); ok {
		cfg.Effort = strings.TrimSpace(v)
	}
	if v, ok := os.LookupEnv("MONO_API_KEY"); ok {
		cfg.APIKey = strings.TrimSpace(v)
	}
	if v := strings.TrimSpace(os.Getenv("MONO_CONTEXT_WINDOW")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			cfg.ContextWindow = n
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_TIMEOUT_S")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.DefaultTimeoutS = n
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_MAX_TOKENS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			cfg.MaxTokens = n
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_TEMPERATURE")); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			cfg.Temperature = &f
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_SHELL")); v != "" {
		cfg.Shell = v
	}
	if v := strings.TrimSpace(os.Getenv("MONO_SHOW_THINKING")); v != "" {
		if b, err := strconv.ParseBool(v); err == nil {
			cfg.ShowThinking = boolPtr(b)
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_CONFIRM_BASH")); v != "" {
		if b, err := strconv.ParseBool(v); err == nil {
			cfg.ConfirmBash = b
		}
	}
	if v := strings.TrimSpace(os.Getenv("MONO_SESSIONS_DIR")); v != "" {
		cfg.SessionsDir = v
	}
}

func applyOverrides(cfg *Settings, o Overrides) {
	if o.Endpoint != nil {
		cfg.Endpoint = strings.TrimSpace(*o.Endpoint)
	}
	if o.Model != nil {
		cfg.Model = strings.TrimSpace(*o.Model)
	}
	if o.Effort != nil {
		cfg.Effort = strings.TrimSpace(*o.Effort)
	}
	if o.APIKey != nil {
		cfg.APIKey = strings.TrimSpace(*o.APIKey)
	}
	if o.ContextWindow != nil {
		cfg.ContextWindow = *o.ContextWindow
	}
	if o.DefaultTimeoutS != nil {
		cfg.DefaultTimeoutS = *o.DefaultTimeoutS
	}
	if o.MaxTokens != nil {
		cfg.MaxTokens = *o.MaxTokens
	}
	if o.Temperature != nil {
		v := *o.Temperature
		cfg.Temperature = &v
	}
	if o.Shell != nil {
		cfg.Shell = strings.TrimSpace(*o.Shell)
	}
	if o.ShowThinking != nil {
		cfg.ShowThinking = boolPtr(*o.ShowThinking)
	}
	if o.ConfirmBash != nil {
		cfg.ConfirmBash = *o.ConfirmBash
	}
	if o.SessionsDir != nil {
		cfg.SessionsDir = strings.TrimSpace(*o.SessionsDir)
	}
}

func normalize(cfg *Settings) {
	if cfg.Endpoint == "" {
		cfg.Endpoint = DefaultEndpoint
	}
	if cfg.Model == "" {
		cfg.Model = DefaultModel
	}
	if cfg.DefaultTimeoutS <= 0 {
		cfg.DefaultTimeoutS = DefaultTimeoutSeconds
	}
	if cfg.MaxOutputBytes < 0 {
		cfg.MaxOutputBytes = 0
	}
	if cfg.Shell == "" {
		cfg.Shell = "/bin/bash"
	}
	if cfg.ShowThinking == nil {
		cfg.ShowThinking = boolPtr(true)
	}
	if cfg.SessionsDir == "" {
		cfg.SessionsDir = DefaultSessionsDir()
	} else {
		cfg.SessionsDir = expandHome(cfg.SessionsDir)
	}
}

// ThinkingEnabled reports whether thinking traces should be rendered in the UI.
func (s Settings) ThinkingEnabled() bool {
	return s.ShowThinking == nil || *s.ShowThinking
}

// WriteExample writes a starter settings.json file to path (creating parent directories).
func WriteExample(path string) error {
	path = expandHome(path)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return fmt.Errorf("create settings dir: %w", err)
	}
	example := Settings{
		Endpoint:        DefaultEndpoint,
		Model:           DefaultModel,
		Effort:          "high",
		DefaultTimeoutS: DefaultTimeoutSeconds,
		MaxOutputBytes:  DefaultMaxOutputBytes,
		ShowThinking:    boolPtr(true),
		ConfirmBash:     false,
	}
	data, err := json.MarshalIndent(example, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o600)
}

func expandHome(p string) string {
	if p == "~" {
		if home, err := os.UserHomeDir(); err == nil {
			return home
		}
		return p
	}
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}
