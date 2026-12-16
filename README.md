# mono (`go-mlx-2` branch — in-process Ollama Go MLX inference)

A minimal, air-gapped Go agent harness inspired by Microsoft Research's [FreeHand](https://microsoft.github.io/FreeHand/) that runs **Ollama's own Go MLX inference engine (`github.com/ollama/ollama/mlx` + `mlxrunner/model`) directly inside the `mono` binary** — **no `ollama serve` daemon, no listening TCP ports, no HTTP server, and native `qwen4:35b-a3b-nvfp4` support**.

> Branch comparison:
> - `main` — zero-dependency HTTP client (`http://localhost:11434/v1`)
> - `go-mlx` — in-process inference via `github.com/tmc/mlx-go-lm` (supports up through Qwen3.5 / Gemma4; no `qwen4_moe` yet)
> - `go-mlx-2` *(this branch)* — in-process inference via Ollama's native Go MLX engine (`qwen4_moe` + NVFP4 + native Qwen4 `off|low|high|xhigh` renderer & parser)

## Trade-offs: What You Gain vs. What You Lose

### What you gain
- **Zero network / daemon attack surface:** No `ollama serve` process, no port `11434`, no HTTP client in `cmd/mono`, and zero online auto-download code.
- **Native `qwen4:35b-a3b-nvfp4` support:** Uses Ollama `v0.40.22`'s `qwen4_exp` (`Qwen4MoeForConditionalGeneration`) with NVFP4 quantization, Qwen Sparse Attention (QSA), Gated DeltaNet, host-backed PLE N-gram tables, plus Ollama's exact `qwen4` prompt renderer (`off`/`low`/`high`/`xhigh`) and streaming XML tool-call parser.
- **Direct `~/.ollama/models` reading:** Reads manifests and blobs in place — zero disk duplication, zero format conversion.
- **All FreeHand features intact:** Single `bash(command, timeout_s)` tool, ~170-word prompt, editable `~/.mono/sessions/<id>/transcript.json` with validation/rollback, persistent prefix KV/state caching across turns, and live token meter.

### What you lose / trade off
- **Larger dependency tree & CGO at build time:** Unlike `main` (stdlib-only, `CGO_ENABLED=0`), importing `github.com/ollama/ollama` pulls Ollama's module graph and requires `CGO_ENABLED=1` (standard Xcode CLI tools `clang`) to compile its small `dlopen` C shim (`mlx/dynamic.c`). Binary is ~15 MB.
- **Depends on Ollama's `libmlxc.dylib` runtime library:** The Go binary dynamically loads Ollama's compiled `libmlxc.dylib` / `libmlx.dylib` / `mlx.metallib` (typically already present in `/Applications/Ollama.app/Contents/Resources/` — no daemon needed).
- **No built-in speculative draft decoding or multi-client batching yet:** `go-mlx-2` runs a clean single-user pipelined decoder (plenty fast for interactive CLI use, simpler to audit), whereas `ollama serve` also runs multi-request batching and optional draft-model speculation.
- **Model stays resident only while `mono` is running:** Exiting `mono` frees GPU memory immediately (no background keep-alive daemon; cold-load happens on each new `mono` launch).
- **Coupled to Ollama internal package APIs:** `mlxrunner/model` and `mlx` are Ollama's internal Go packages (not a semver-frozen SDK), so future `ollama` module bumps may require minor adapter updates in `internal/mlxengine/engine.go`.

## Build & Setup on Target Mac

### 1. Build `mono` (requires Go 1.26.11+ and Xcode Command Line Tools)

```bash
CGO_ENABLED=1 go build -ldflags="-s -w" -o mono-mlx ./cmd/mono
```

### 2. Provide Ollama's MLX Native Libraries (no daemon needed)

Ollama's Go `mlx` package searches for `libmlxc.dylib` (and `mlx_metal_v4` / `mlx_metal_v3` subdirs) in:
- `<dir-of-mono-mlx>/lib/ollama`
- `<dir-of-mono-mlx>/../lib/ollama`
- `<dir-of-mono-mlx>`

If Ollama.app is installed on the machine (you do **not** need to run it):

```bash
mkdir -p ./lib
ln -s /Applications/Ollama.app/Contents/Resources ./lib/ollama
```

Or for a completely standalone air-gapped bundle without Ollama.app, copy Ollama's `mlx_metal_v*` directory (or `libmlxc.dylib`, `libmlx.dylib`, `mlx.metallib`) into `./lib/ollama/`.

### 3. Verify & Run

```bash
# List locally downloaded Ollama models (reads ~/.ollama/models directly)
./mono-mlx --list-models

# Run interactive REPL with default model (qwen4:35b-a3b-nvfp4)
./mono-mlx

# Override reasoning effort (off | low | high | xhigh) or model
./mono-mlx --effort xhigh
./mono-mlx --model qwen4:35b-a3b-nvfp4 --effort low "run go test and fix failures"
```

## Configuration

Optionally create `~/.mono/agent/settings.json` (or run `mono-mlx --init-config`):

```json
{
  "model": "qwen4:35b-a3b-nvfp4",
  "ollama_models_dir": "~/.ollama/models",
  "effort": "high",
  "context_window": 0,
  "default_timeout_s": 120,
  "max_tokens": 8192,
  "max_output_bytes": 262144,
  "show_thinking": true,
  "confirm_bash": false
}
```

### Precedence

CLI flags > Environment variables > `~/.mono/agent/settings.json` > Built-in defaults.

| Setting | Env Var | CLI Flag | Notes |
|---|---|---|---|
| `model` | `MONO_MODEL` | `--model` | Default `qwen4:35b-a3b-nvfp4` |
| `ollama_models_dir` | `MONO_OLLAMA_MODELS` / `OLLAMA_MODELS` | `--ollama-models` | Default `~/.ollama/models` |
| `effort` | `MONO_EFFORT` | `--effort` | Qwen4 native: `off`, `low`, `high`, `xhigh` |
| `context_window` | `MONO_CONTEXT_WINDOW` | `--context-window` | Optional token limit for meter `%` |
| `default_timeout_s` | `MONO_TIMEOUT_S` | `--timeout` | Default `120` |
| `max_tokens` | `MONO_MAX_TOKENS` | `--max-tokens` | Default `8192` |
| `temperature` | `MONO_TEMPERATURE` | `--temperature` | Overrides model/Modelfile default |
| `shell` | `MONO_SHELL` | `--shell` | Default `$SHELL` or `/bin/bash` |
| `show_thinking` | `MONO_SHOW_THINKING` | `--show-thinking` | `true` or `false` |
| `confirm_bash` | `MONO_CONFIRM_BASH` | `--confirm` | Ask `[y/N]` before each bash command |
| `sessions_dir` | `MONO_SESSIONS_DIR` | `--sessions-dir` | Default `~/.mono/sessions` |
