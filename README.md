# mono (`go-mlx` branch — in-process Go MLX inference)

A minimal, air-gapped Go agent harness inspired by Microsoft Research's [FreeHand](https://microsoft.github.io/FreeHand/) that runs **in-process Apple Silicon MLX inference directly inside the `mono` binary** via [`github.com/tmc/mlx-go-lm`](https://github.com/tmc/mlx-go-lm) — **no Ollama daemon, no local HTTP server, and zero network attack surface**.

> Looking for the zero-dependency HTTP client (`http://localhost:11434/v1`) version? Switch to the `main` branch.

## How It Eliminates Surface Area

- **No daemon, no listening sockets:** `mono` never connects to `localhost:11434` and never imports an HTTP client in `cmd/mono`.
- **Reads downloaded model files directly:** Resolves Ollama model tags (default `qwen4:35b-a3b-nvfp4`) straight from `~/.ollama/models` (`$OLLAMA_MODELS`) using **zero-copy symlinks** into `~/.mono/cache/models/` (no weight duplication), or accepts a direct local directory / `.gguf` path.
- **Air-gapped native library guard:** `internal/airgap` disables `mlx-go` online auto-downloads (`MLX_NO_DOWNLOAD=1`) before MLX initializes and auto-discovers pre-staged native libraries in `<mono-binary-dir>/libs/` or `~/.mono/libs/`.
- **FreeHand design:** Single `bash(command, timeout_s)` tool, ~170-word runtime prompt, editable `~/.mono/sessions/<id>/transcript.json` with automatic rollback on invalid edits, hybrid-safe persistent KV cache across turns, and live token/context meter.

## Prerequisites & Air-Gapped Staging

Because `mlx-go` uses `purego` (no CGO required at compile time), the Go binary dynamically loads the pinned MLX native libraries (`libmlx.dylib`, `libmlxc.dylib`, `libmlxcext.dylib`, `mlx.metallib` for `v0.32.2-rev2`).

### 1. Build `mono`

Requires Go 1.26.2+ (Apple Silicon macOS):

```bash
go build -ldflags="-s -w" -o mono ./cmd/mono
```

### 2. Stage MLX Native Libraries (once, for air-gapped machines)

On a machine with internet access, fetch the pinned library bundle using `mlx-go`'s setup tool (or copy from `~/.cache/mlx-go/libs/v0.32.2-rev2/darwin-arm64/`):

```bash
go run github.com/tmc/mlx-go/cmd/mlx-lib-setup@v0.1.1
```

Copy the resulting directory (`libmlx.dylib`, `libmlxc.dylib`, `libmlxcext.dylib`, `libjaccl.dylib`, `mlx.metallib`) to the air-gapped machine into any of:
- `./libs/` right next to the `mono` binary *(auto-detected)*
- `~/.mono/libs/` *(auto-detected)*
- `~/.cache/mlx-go/libs/v0.32.2-rev2/darwin-arm64/`
- Any directory pointed to by `MLX_LIB_PATH`

*(If you are testing on an online machine and want `mlx-go` to auto-download the libraries once, run with `MLX_NO_DOWNLOAD=0 ./mono ...`.)*

### 3. Verify Downloaded Model Resolution (no GPU load)

```bash
# List locally downloaded Ollama models (no Ollama daemon needed)
./mono --list-models

# Verify manifest -> zero-copy symlink resolution for the default model
./mono --resolve-model
./mono --resolve-model --model qwen4:35b-a3b-nvfp4
```

## Configuration

`mono` defaults to:
- **Model:** `qwen4:35b-a3b-nvfp4`
- **Ollama store:** `$OLLAMA_MODELS` or `~/.ollama/models`

Optionally create `~/.mono/agent/settings.json` (or run `mono --init-config`):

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
| `model` | `MONO_MODEL` | `--model` | Ollama tag (default `qwen4:35b-a3b-nvfp4`) or local dir / `.gguf` path |
| `ollama_models_dir` | `MONO_OLLAMA_MODELS` / `OLLAMA_MODELS` | `--ollama-models` | Default `~/.ollama/models` |
| `model_cache_dir` | `MONO_MODEL_CACHE_DIR` | `--model-cache` | Zero-copy symlink view dir (default `~/.mono/cache/models`) |
| `effort` | `MONO_EFFORT` | `--effort` | `off`/`none` disables thinking; `low`/`medium`/`high`/`xhigh` enables thinking |
| `context_window` | `MONO_CONTEXT_WINDOW` | `--context-window` | Optional token limit for meter `%` |
| `default_timeout_s` | `MONO_TIMEOUT_S` | `--timeout` | Default `120` |
| `max_tokens` | `MONO_MAX_TOKENS` | `--max-tokens` | Default `8192` |
| `temperature` | `MONO_TEMPERATURE` | `--temperature` | Optional sampling temperature (falls back to Ollama params layer or `0.6`) |
| `shell` | `MONO_SHELL` | `--shell` | Default `$SHELL` or `/bin/bash` |
| `show_thinking` | `MONO_SHOW_THINKING` | `--show-thinking` | `true` or `false` |
| `confirm_bash` | `MONO_CONFIRM_BASH` | `--confirm` | Ask `[y/N]` before each bash command |
| `sessions_dir` | `MONO_SESSIONS_DIR` | `--sessions-dir` | Default `~/.mono/sessions` |

## Usage

Interactive REPL:
```bash
mono
mono --model qwen4:35b-a3b-nvfp4 --effort high
mono --model /path/to/local-mlx-model-dir
mono --continue
```

One-shot / non-interactive:
```bash
mono "run the test suite and fix any failures"
mono -p "summarize git log -n 10"
cat error.log | mono
```

Interactive commands:
- `/status` — show active model, resolved local weights path, effort, session, and meter
- `/models` — list locally downloaded Ollama models
- `/model <tag-or-path>` — unload current model and load another local model into MLX
- `/effort <off|none|low|medium|high|xhigh|default>` — toggle thinking mode
- `/thinking [on|off]` — toggle reasoning trace display
- `/transcript` — show editable `transcript.json` path and message count
- `/new` — start a fresh session and reset KV cache
- `/quit` — exit

## Qwen4-MoE / NVFP4 Support

- `internal/qwen4moe` implements the `qwen4_moe` (`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text`) architecture directly on top of `github.com/tmc/mlx-go` and registers it with `mlx-go-lm`'s model registry (`models.Register`):
  - Multi-stream hyper-connections (`hc_count=4`) with zero-centered stream RMSNorm
  - Hybrid layers: GatedDeltaNet linear attention (depthwise causal Conv1d + Metal recurrence kernel with FP32 state + sigmoid output gate) and full QSA attention (partial interleaved MRoPE + sparse block-compressed top-K indexer)
  - Packed Sparse MoE (`GatherQMM` / `GatherMM`) + gated shared expert
  - PLE (Engram) n-gram embedding shards with dilated causal Conv1d
  - NVFP4 / MXFP4 / Affine / BF16 quantization with raw checkpoint `global_scale` / `_scale_2` support
- `ollamastore.Resolve` handles Ollama OCI manifests (both GGUF blobs and per-tensor/multi-shard safetensors/NVFP4 layers, automatically adding `.safetensors` extensions and promoting `tokenizer-compat/tokenizer.json` when no root `tokenizer.json` is present) as well as direct local MLX directories.
