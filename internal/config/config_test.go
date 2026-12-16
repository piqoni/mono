package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDefaultsWhenFileMissing(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("HOME", tmp)
	t.Setenv("MONO_SETTINGS", "")
	t.Setenv("MONO_MODEL", "")
	t.Setenv("MONO_EFFORT", "")
	t.Setenv("OLLAMA_MODELS", "")
	t.Setenv("MONO_OLLAMA_MODELS", "")

	cfg, loadedFrom, err := Load("", Overrides{})
	if err != nil {
		t.Fatalf("Load returned error: %v", err)
	}
	if loadedFrom != "" {
		t.Fatalf("expected empty loadedFrom, got %q", loadedFrom)
	}
	if cfg.Model != DefaultModel {
		t.Fatalf("expected default model %q, got %q", DefaultModel, cfg.Model)
	}
	if cfg.OllamaModelsDir != filepath.Join(tmp, ".ollama", "models") {
		t.Fatalf("unexpected default OllamaModelsDir: %q", cfg.OllamaModelsDir)
	}
	if cfg.DefaultTimeoutS != DefaultTimeoutSeconds {
		t.Fatalf("expected default timeout %d, got %d", DefaultTimeoutSeconds, cfg.DefaultTimeoutS)
	}
	if !cfg.ThinkingEnabled() {
		t.Fatalf("expected show_thinking default true")
	}
}

func TestLoadPrecedenceFileEnvCLI(t *testing.T) {
	tmp := t.TempDir()
	settingsPath := filepath.Join(tmp, "settings.json")
	content := `{
		"model": "qwen4:35b-a3b-nvfp4",
		"ollama_models_dir": "/opt/models/ollama",
		"effort": "low",
		"context_window": 65536,
		"show_thinking": false
	}`
	if err := os.WriteFile(settingsPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Setenv("MONO_MODEL", "qwen4:env-override")
	t.Setenv("MONO_EFFORT", "high")
	t.Setenv("OLLAMA_MODELS", "")
	t.Setenv("MONO_OLLAMA_MODELS", "")

	cliEffort := "xhigh"
	cfg, loadedFrom, err := Load(settingsPath, Overrides{
		Effort: &cliEffort,
	})
	if err != nil {
		t.Fatalf("Load returned error: %v", err)
	}
	if loadedFrom != settingsPath {
		t.Fatalf("expected loadedFrom %q, got %q", settingsPath, loadedFrom)
	}
	if cfg.OllamaModelsDir != "/opt/models/ollama" {
		t.Fatalf("unexpected ollama_models_dir: %q", cfg.OllamaModelsDir)
	}
	if cfg.Model != "qwen4:env-override" {
		t.Fatalf("expected env override model, got %q", cfg.Model)
	}
	if cfg.Effort != "xhigh" {
		t.Fatalf("expected CLI override effort xhigh, got %q", cfg.Effort)
	}
	if cfg.ContextWindow != 65536 {
		t.Fatalf("expected context_window 65536, got %d", cfg.ContextWindow)
	}
	if cfg.ThinkingEnabled() {
		t.Fatalf("expected show_thinking false from settings file")
	}
}

func TestLoadExplicitMissingPathErrors(t *testing.T) {
	_, _, err := Load(filepath.Join(t.TempDir(), "nope.json"), Overrides{})
	if err == nil {
		t.Fatal("expected error for explicitly missing settings path")
	}
}
