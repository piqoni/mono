# mono

A minimal, single-binary Go agent harness designed for **air-gapped / regulated environments** and local models (such as `qwen4:35b-a3b-mlx-bf16` on Ollama), inspired by Microsoft Research's [FreeHand](https://microsoft.github.io/FreeHand/).

## Design Principles

- **Air-gapped & zero dependencies:** Pure Go standard library (`go.mod` has no external modules). Zero telemetry, zero update checks, zero external network calls — the binary only talks to your configured local/internal OpenAI-compatible endpoint.
- **Single tool (`bash`):** Instead of a large suite of rigid tools, the model gets one tool: `bash(command, timeout_s)`. Process groups are isolated and killed cleanly on timeout or `Ctrl-C`.
- **Self-managed context (`transcript.json`):** Conversation history is stored as an editable JSON array at `~/.mono/sessions/<session-id>/transcript.json`. The harness writes it before each tool call and reloads it afterward so the model can inspect, prune, or summarize its own context directly. Invalid edits are automatically rolled back with a clear notice.
- **Minimal prompt & live meter:** A concise ~170-word runtime prompt with no prescriptive workflows, paired with a `[meter: ...]` status line tracking turns, context tokens, cumulative tokens, and elapsed time.

## Build

```bash
go build -o mono ./cmd/mono
```

For a fully static Linux binary (useful for air-gapped deployment):

```bash
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o mono ./cmd/mono
```

## Configuration

`mono` works out of the box with no config file, defaulting to:
- **Endpoint:** `http://localhost:11434/v1`
- **Model:** `qwen4:35b-a3b-mlx-bf16`

Optionally create `~/.mono/agent/settings.json` (or run `mono --init-config`):

```json
{
  "endpoint": "http://localhost:11434/v1",
  "model": "qwen4:35b-a3b-mlx-bf16",
  "effort": "high",
  "context_window": 0,
  "default_timeout_s": 120,
  "max_output_bytes": 262144,
  "show_thinking": true,
  "confirm_bash": false
}
```

### Precedence

CLI flags > Environment variables > `~/.mono/agent/settings.json` > Built-in defaults.

| Setting | Env Var | CLI Flag | Notes |
|---|---|---|---|
| `endpoint` | `MONO_ENDPOINT` | `--endpoint` | Accepts `http://host:11434`, `.../v1`, or `.../v1/chat/completions` |
| `model` | `MONO_MODEL` | `--model` | Default `qwen4:35b-a3b-mlx-bf16` |
| `effort` | `MONO_EFFORT` | `--effort` | `off`/`none`, `low`, `medium`, `high`, `xhigh` (empty = server default) |
| `api_key` | `MONO_API_KEY` | `--api-key` | Optional Bearer token |
| `context_window` | `MONO_CONTEXT_WINDOW` | `--context-window` | Optional token limit for meter `%` display |
| `default_timeout_s` | `MONO_TIMEOUT_S` | `--timeout` | Default `120` |
| `max_tokens` | `MONO_MAX_TOKENS` | `--max-tokens` | Optional completion cap |
| `temperature` | `MONO_TEMPERATURE` | `--temperature` | Optional sampling temperature |
| `shell` | `MONO_SHELL` | `--shell` | Default `$SHELL` or `/bin/bash` |
| `show_thinking` | `MONO_SHOW_THINKING` | `--show-thinking` | `true` or `false` |
| `confirm_bash` | `MONO_CONFIRM_BASH` | `--confirm` | Ask `[y/N]` before each bash command |
| `sessions_dir` | `MONO_SESSIONS_DIR` | `--sessions-dir` | Default `~/.mono/sessions` |
| `extra_body` | — | — | Optional JSON map merged into request body (e.g. `{"think": "xhigh"}`) |

## Usage

Interactive REPL:
```bash
mono
mono --model qwen4:35b-a3b --effort xhigh
mono --continue
```

One-shot / non-interactive:
```bash
mono "run the test suite and fix any failures"
mono -p "summarize git log -n 10"
cat error.log | mono
```

Interactive commands:
- `/status` — show active model, effort, endpoint, session, and meter
- `/effort <off|none|low|medium|high|xhigh|default>` — change reasoning effort mid-session
- `/model <id>` — switch model mid-session
- `/thinking [on|off]` — toggle reasoning trace display
- `/transcript` — show editable `transcript.json` path and message count
- `/new` — start a new session
- `/quit` — exit

## Notes for Ollama & Qwen4

- **Reasoning effort:** `--effort` sends OpenAI-compatible `reasoning_effort` (mapping `off` → `none`, preserving `low`, `medium`, `high`, `xhigh`). If a specific Ollama build expects a custom top-level field (such as `think` or `options`), you can pass it via `extra_body` in `~/.mono/agent/settings.json`.
- **Thinking streams:** `mono` parses `delta.reasoning` (Ollama), `delta.reasoning_content` (OpenAI/vLLM/llama.cpp), `delta.thinking`, and inline `<think>...</think>` blocks.
- **Large outputs:** If a command exceeds `max_output_bytes` (default 256 KiB, set `0` to disable), full output is saved to the session directory and its file path is returned to the model so nothing is lost.
