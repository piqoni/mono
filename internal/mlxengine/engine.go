package mlxengine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/tmc/mlx-go-lm/mlxlm"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/decode"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/offload"
	"github.com/tmc/mlx-go-lm/mlxlm/toolgrammar"
	"github.com/tmc/mlx-go/mlx"

	"mono/internal/api"
	"mono/internal/ollamastore"
	_ "mono/internal/qwen4moe"
)

const defaultMLXMaxTokens = 8192

// Options configures loading an in-process MLX model from local disk.
type Options struct {
	Model           string
	OllamaModelsDir string
	CacheDir        string
	DefaultMaxTok   int
	CompilePrefill  bool
	CompileDecode   bool
}

// Engine executes local MLX inference directly inside the mono binary (no HTTP daemon).
// It implements agent.CompletionClient.
type Engine struct {
	mu sync.Mutex

	resolved          *ollamastore.ResolvedModel
	model             models.LanguageModel
	tokenizer         mlxlm.Tokenizer
	cache             *models.MultiLayerCache
	mtpCache          models.Cache
	mtpFrontierHidden *mlx.Array
	cachedTokens      []int32
	defaultMaxTok     int
	compilePrefill    bool
	compileDecode     bool
}

// Open resolves the model strictly from local disk (direct path or ~/.ollama/models)
// and loads weights directly into Apple Silicon unified memory via mlx-go-lm.
func Open(ctx context.Context, opts Options) (*Engine, error) {
	if !mlx.Available() {
		return nil, fmt.Errorf(
			"MLX native libraries not found (%v)\n"+
				"Place libmlx.dylib, libmlxc.dylib, libmlxcext.dylib, and mlx.metallib in one of:\n"+
				"  - <dir-of-mono>/libs/\n"+
				"  - ~/.mono/libs/\n"+
				"  - $MLX_LIB_PATH\n"+
				"  - ~/.cache/mlx-go/libs/v0.32.2-rev2/darwin-arm64/\n"+
				"(Online auto-download is disabled by default for air-gapped safety; set MLX_NO_DOWNLOAD=0 to allow it.)",
			mlx.LoadError(),
		)
	}

	resolved, err := ollamastore.Resolve(opts.Model, opts.OllamaModelsDir, opts.CacheDir)
	if err != nil {
		return nil, err
	}

	lm, tok, err := mlxlm.Load(ctx, resolved.Path, mlxlm.WithLazy(true))
	if err != nil {
		return nil, fmt.Errorf("mlx load %s (%s): %w", resolved.Ref, resolved.Path, err)
	}
	if dirLoader, ok := any(lm).(interface {
		LoadWeightsFromDir(context.Context, string) error
	}); ok {
		if err := dirLoader.LoadWeightsFromDir(ctx, resolved.Path); err != nil {
			if closer, ok := any(lm).(io.Closer); ok {
				_ = closer.Close()
			}
			return nil, fmt.Errorf("mlx load weights %s (%s): %w", resolved.Ref, resolved.Path, err)
		}
	} else {
		// Built-in model without selective directory loader: load normally.
		lm, tok, err = mlxlm.Load(ctx, resolved.Path)
		if err != nil {
			return nil, fmt.Errorf("mlx load %s (%s): %w", resolved.Ref, resolved.Path, err)
		}
	}

	maxTok := opts.DefaultMaxTok
	if maxTok <= 0 {
		maxTok = defaultMLXMaxTokens
	}

	var mtpCache models.Cache
	if sm, ok := any(lm).(speculativeMTPModel); ok && sm.HasMTP() {
		mtpCache = sm.NewMTPCache()
	}

	return &Engine{
		resolved:       resolved,
		model:          lm,
		tokenizer:      tok,
		cache:          models.NewModelCache(lm),
		mtpCache:       mtpCache,
		defaultMaxTok:  maxTok,
		compilePrefill: opts.CompilePrefill,
		compileDecode:  opts.CompileDecode,
	}, nil
}

// Resolved returns metadata about the locally loaded model files.
func (e *Engine) Resolved() *ollamastore.ResolvedModel {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.resolved
}

// ResetCache clears the persistent KV/state cache (e.g. when starting /new session).
func (e *Engine) ResetCache() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cache != nil {
		e.cache.Reset()
	}
	if e.mtpCache != nil {
		e.mtpCache.Reset()
	}
	e.mtpFrontierHidden = nil
	e.cachedTokens = nil
}

// Close frees MLX caches and releases GPU memory.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cache != nil {
		_ = e.cache.Close()
		e.cache = nil
	}
	if e.mtpCache != nil {
		_ = e.mtpCache.Close()
		e.mtpCache = nil
	}
	e.mtpFrontierHidden = nil
	if closer, ok := any(e.model).(io.Closer); ok {
		_ = closer.Close()
	}
	e.model = nil
	e.cachedTokens = nil
	mlx.FlushFreeQueue()
	mlx.ClearCache()
	return nil
}

// ChatCompletion runs in-process MLX inference and streams thinking, content, and tool calls.
func (e *Engine) ChatCompletion(ctx context.Context, req api.ChatRequest, cb api.StreamCallbacks) (*api.ChatResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	// Pin the inference turn to a single OS thread so MLX's thread-local compile
	// cache never misses or retraces across Go scheduler thread migrations.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if e.model == nil || e.tokenizer == nil {
		return nil, errors.New("mlx engine is closed")
	}

	tokens, err := renderChatTokens(e.tokenizer, req.Messages, req.Tools, req.ReasoningEffort)
	if err != nil {
		return nil, fmt.Errorf("render chat template: %w", err)
	}
	if len(tokens) == 0 {
		return nil, errors.New("empty prompt after tokenization")
	}

	// Compute longest common prefix against cached tokens so normal multi-turn
	// agent loops only prefill newly appended tokens, while transcript.json edits
	// safely trim (for pure KV models) or reset (for hybrid/DeltaNet models).
	lcp := commonPrefixLen(e.cachedTokens, tokens)
	if lcp == len(tokens) && lcp > 0 {
		// Need at least 1 token to run forward pass.
		lcp--
	}

	if lcp < len(e.cachedTokens) {
		if lcp > 0 && allLayersTrimmable(e.cache) {
			e.cache.TrimToOffset(lcp)
			e.cachedTokens = e.cachedTokens[:lcp]
		} else {
			e.cache.Reset()
			if e.mtpCache != nil {
				e.mtpCache.Reset()
			}
			e.mtpFrontierHidden = nil
			e.cachedTokens = nil
			lcp = 0
		}
	}

	deltaTokens := tokens[lcp:]

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = e.defaultMaxTok
	}

	temp := 0.6
	if req.Temperature != nil {
		temp = *req.Temperature
	} else if e.resolved != nil && e.resolved.Params != nil {
		if t, ok := asFloat64(e.resolved.Params["temperature"]); ok {
			temp = t
		}
	}

	decodeOpts := decode.DefaultOptions()
	decodeOpts.Temperature = temp
	decodeOpts.TopP = 0.95
	decodeOpts.MaxTokens = maxTokens
	decodeOpts.EOSTokens = e.tokenizer.EOSTokenIDs()
	disableCompile := models.RoutesExpertsOnHost(e.model)
	if sc, ok := any(e.model).(interface{ SupportsCompile() bool }); ok && !sc.SupportsCompile() {
		disableCompile = true
	}
	decodeOpts.CompilePrefill = e.compilePrefill && !disableCompile
	decodeOpts.DisableIteratorCompile = !e.compileDecode || disableCompile

	if e.resolved != nil && e.resolved.Params != nil {
		if tp, ok := asFloat64(e.resolved.Params["top_p"]); ok && tp > 0 {
			decodeOpts.TopP = tp
		}
		if tk, ok := asInt(e.resolved.Params["top_k"]); ok && tk > 0 {
			decodeOpts.TopK = tk
		}
		if rp, ok := asFloat64(e.resolved.Params["repeat_penalty"]); ok && rp > 0 {
			decodeOpts.RepetitionPenalty = rp
		}
	}

	var modelPath string
	if pat, ok := e.tokenizer.(mlxlm.PathAwareTokenizer); ok {
		modelPath = pat.ModelPath()
	} else if e.resolved != nil {
		modelPath = e.resolved.Path
	}
	detok := mlxlm.NewStreamingDetokenizer(e.tokenizer, modelPath)

	// Detect if the chat template pre-opened <think> at the end of the prompt.
	startsInThinking := promptEndsWithOpenThink(e.tokenizer, tokens)
	thinkSplitter := decode.NewThinkingSplitter(startsInThinking)
	var toolStream *toolgrammar.StreamParser
	if len(req.Tools) > 0 {
		toolStream = toolgrammar.NewStreamParser()
	}

	var (
		thinkingBuf  strings.Builder
		contentBuf   strings.Builder
		rawNonThink  strings.Builder
		genTokens    []int32
		finishReason = "stop"
	)

	eosTokens := decodeOpts.EOSTokens
	emitToken := func(tokID int32) {
		chunk, _ := detok.Append(tokID)
		if chunk == "" {
			return
		}
		for _, seg := range thinkSplitter.Split(chunk) {
			if seg.Type == decode.ContentTypeThinking {
				thinkingBuf.WriteString(seg.Text)
				if cb.OnThinking != nil {
					cb.OnThinking(seg.Text)
				}
			} else {
				rawNonThink.WriteString(seg.Text)
				if toolStream != nil {
					_, outText := toolStream.Feed(seg.Text)
					if outText != "" {
						contentBuf.WriteString(outText)
						if cb.OnContent != nil {
							cb.OnContent(outText)
						}
					}
				} else {
					contentBuf.WriteString(seg.Text)
					if cb.OnContent != nil {
						cb.OnContent(seg.Text)
					}
				}
			}
		}
	}

	// Fast path: native 1-layer MTP speculative decoding when supported by the loaded model.
	useMTP := false
	var sm speculativeMTPModel
	if cand, ok := any(e.model).(speculativeMTPModel); ok && cand.HasMTP() && e.mtpCache != nil {
		// Verify MTP cache alignment with prefix offset.
		if lcp == 0 || (e.mtpCache.Offset() == lcp-1 && e.mtpFrontierHidden != nil) {
			sm = cand
			useMTP = true
		}
	}

	if useMTP {
		var specErr error
		genTokens, finishReason, specErr = e.runSpeculativeDecode(
			ctx, sm, deltaTokens,
			specDecodeParams{
				temp:      decodeOpts.Temperature,
				topP:      decodeOpts.TopP,
				topK:      decodeOpts.TopK,
				maxTokens: maxTokens,
				eosTokens: eosTokens,
			},
			func(tokID int32) bool {
				emitToken(tokID)
				return false
			},
		)
		if specErr != nil {
			e.cache.Reset()
			e.mtpCache.Reset()
			e.mtpFrontierHidden = nil
			e.cachedTokens = nil
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, fmt.Errorf("mlx speculative decode: %w", specErr)
		}
	} else {
		profile := os.Getenv("MONO_PROFILE") == "1"
		turnStart := time.Now()
		var firstTokAt time.Time

		inputArr, err := mlx.FromSlice(deltaTokens, []int{1, len(deltaTokens)}, mlx.Int32)
		if err != nil {
			return nil, fmt.Errorf("create input tensor: %w", err)
		}
		defer inputArr.Free()

		runCtx := offload.AttachContext(ctx, offload.DecodePlaneRuntime())
		forward := models.ForwardFunc(runCtx, e.model)

		it, err := decode.NewTokenIterator(runCtx, forward, inputArr, e.cache, decodeOpts)
		if err != nil {
			e.cache.Reset()
			e.cachedTokens = nil
			return nil, fmt.Errorf("start token iterator: %w", err)
		}

		for tokID, genErr := range it.Tokens() {
			if genErr != nil {
				e.cache.Reset()
				e.cachedTokens = nil
				return nil, fmt.Errorf("mlx decode: %w", genErr)
			}
			if firstTokAt.IsZero() {
				firstTokAt = time.Now()
			}
			genTokens = append(genTokens, tokID)
			if isEOSToken(tokID, eosTokens) {
				finishReason = "stop"
				break
			}
			emitToken(tokID)

			if len(genTokens) >= maxTokens {
				finishReason = "length"
				break
			}
		}
		if profile && !firstTokAt.IsZero() {
			e.logProfile(len(deltaTokens), firstTokAt.Sub(turnStart), len(genTokens), time.Since(firstTokAt), 0, 0, profilePhases{})
		}
	}

	if ctx.Err() != nil {
		// Interrupted mid-generation: reset cache to guarantee clean state on next turn.
		e.cache.Reset()
		if e.mtpCache != nil {
			e.mtpCache.Reset()
		}
		e.mtpFrontierHidden = nil
		e.cachedTokens = nil
		return nil, ctx.Err()
	}

	if toolStream != nil {
		_, remText := toolStream.Flush()
		if remText != "" {
			contentBuf.WriteString(remText)
			if cb.OnContent != nil {
				cb.OnContent(remText)
			}
		}
	}

	// Update cached token sequence to match the cache offset.
	nextCached := make([]int32, 0, len(tokens)+len(genTokens))
	nextCached = append(nextCached, tokens...)
	nextCached = append(nextCached, genTokens...)
	if offset := e.cache.Offset(); offset <= len(nextCached) {
		e.cachedTokens = nextCached[:offset]
	} else {
		e.cachedTokens = nextCached
	}

	// Assemble tool calls from toolgrammar stream parser, plus fallback parser for
	// Qwen XML-style <tool_call><function=name><parameter=k>v</parameter></function></tool_call>.
	var parsedCalls []api.ToolCall
	finalContent := strings.TrimSpace(contentBuf.String())
	if len(req.Tools) > 0 {
		var rawCalls []*toolgrammar.Call
		if toolStream != nil {
			rawCalls = toolStream.AllCalls()
		}
		parsedCalls = convertToolCalls(rawCalls)
		if len(parsedCalls) == 0 {
			xmlCalls, stripped := parseQwenXMLToolCalls(rawNonThink.String())
			if len(xmlCalls) > 0 {
				parsedCalls = xmlCalls
				finalContent = strings.TrimSpace(stripped)
			}
		}
	}
	if len(parsedCalls) > 0 {
		finishReason = "tool_calls"
	}

	promptTokCount := len(tokens)
	compTokCount := len(genTokens)
	return &api.ChatResponse{
		Message: api.Message{
			Role:      "assistant",
			Content:   finalContent,
			ToolCalls: parsedCalls,
		},
		Thinking:     thinkingBuf.String(),
		FinishReason: finishReason,
		Usage: &api.Usage{
			PromptTokens:     promptTokCount,
			CompletionTokens: compTokCount,
			TotalTokens:      promptTokCount + compTokCount,
		},
	}, nil
}

func renderChatTokens(tok mlxlm.Tokenizer, msgs []api.Message, tools []api.ToolDefinition, effort string) ([]int32, error) {
	chatCfg := buildChatTemplateConfig(tools, effort)

	// 1. Try native structured chat template first (Qwen native tool_call / tool_response).
	structured := make([]mlxlm.StructuredMessage, 0, len(msgs))
	for _, m := range msgs {
		sm := mlxlm.StructuredMessage{
			Role:    m.Role,
			Content: m.Content,
		}
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			for _, tc := range m.ToolCalls {
				argsRaw := json.RawMessage(strings.TrimSpace(tc.Function.Arguments))
				if len(argsRaw) == 0 || !json.Valid(argsRaw) {
					argsRaw = json.RawMessage("{}")
				}
				sm.ToolCalls = append(sm.ToolCalls, mlxlm.StructuredToolCall{
					ID:        tc.ID,
					Name:      tc.Function.Name,
					Arguments: argsRaw,
				})
			}
		}
		if m.Role == "tool" {
			sm.ToolResult = &mlxlm.StructuredToolResult{
				ToolCallID: m.ToolCallID,
				Content:    m.Content,
			}
		}
		structured = append(structured, sm)
	}

	if ids, err := mlxlm.ApplyStructuredChatTemplateConfig(tok, structured, true, chatCfg); err == nil {
		return ids, nil
	} else if !errors.Is(err, mlxlm.ErrStructuredChatUnsupported) {
		// Fall through to text chat template if structured template failed for non-Qwen models.
	}

	// 2. Fallback: inject tool definitions into system prompt and render tool blocks inline.
	plain := make([]mlxlm.Message, 0, len(msgs))
	for _, m := range msgs {
		plain = append(plain, mlxlm.Message{
			Role:    m.Role,
			Content: renderToolBlocksInline(m),
		})
	}
	if len(tools) > 0 {
		toolPrompt := formatToolsForSystemPrompt(tools)
		if toolPrompt != "" {
			injected := false
			for i := range plain {
				if plain[i].Role == "system" {
					plain[i].Content += "\n\n" + toolPrompt
					injected = true
					break
				}
			}
			if !injected {
				plain = append([]mlxlm.Message{{Role: "system", Content: toolPrompt}}, plain...)
			}
		}
	}

	return mlxlm.ApplyChatTemplateConfig(tok, plain, true, chatCfg)
}

func buildChatTemplateConfig(tools []api.ToolDefinition, effort string) mlxlm.ChatTemplateConfig {
	var cfg mlxlm.ChatTemplateConfig
	norm := api.NormalizeReasoningEffort(effort)
	switch norm {
	case "none":
		v := false
		cfg.EnableThinking = &v
	case "low", "medium", "high", "xhigh":
		v := true
		cfg.EnableThinking = &v
	}
	for _, td := range tools {
		if raw, err := json.Marshal(td); err == nil {
			cfg.Tools = append(cfg.Tools, json.RawMessage(raw))
		}
	}
	return cfg
}

func formatToolsForSystemPrompt(tools []api.ToolDefinition) string {
	tgTools := make([]toolgrammar.Tool, 0, len(tools))
	for _, td := range tools {
		t := toolgrammar.Tool{
			Name:        td.Function.Name,
			Description: td.Function.Description,
		}
		if td.Function.Parameters != nil {
			if raw, err := json.Marshal(td.Function.Parameters); err == nil {
				_ = json.Unmarshal(raw, &t.Parameters)
			}
		}
		tgTools = append(tgTools, t)
	}
	return toolgrammar.FormatToolsPrompt(tgTools)
}

func renderToolBlocksInline(m api.Message) string {
	switch m.Role {
	case "assistant":
		if len(m.ToolCalls) == 0 {
			return m.Content
		}
		var b strings.Builder
		b.WriteString(m.Content)
		for _, tc := range m.ToolCalls {
			callObj := map[string]any{
				"id":   tc.ID,
				"name": tc.Function.Name,
			}
			var args any
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err == nil {
				callObj["arguments"] = args
			} else {
				callObj["arguments"] = tc.Function.Arguments
			}
			if data, err := json.Marshal(callObj); err == nil {
				b.WriteString("\n<tool_call>\n")
				b.Write(data)
				b.WriteString("\n</tool_call>\n")
			}
		}
		return b.String()
	case "tool":
		var b strings.Builder
		b.WriteString("<tool_response>")
		b.WriteString(m.Content)
		b.WriteString("</tool_response>")
		return b.String()
	default:
		return m.Content
	}
}

func convertToolCalls(calls []*toolgrammar.Call) []api.ToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]api.ToolCall, 0, len(calls))
	for i, c := range calls {
		if c == nil || c.Name == "" {
			continue
		}
		id := c.ID
		if id == "" {
			id = fmt.Sprintf("call_%d", i+1)
		}
		var argsJSON string
		if c.Arguments != nil {
			if raw, err := json.Marshal(c.Arguments); err == nil {
				argsJSON = string(raw)
			}
		}
		if argsJSON == "" {
			argsJSON = strings.TrimSpace(c.RawArguments)
		}
		if argsJSON == "" {
			argsJSON = "{}"
		}
		out = append(out, api.ToolCall{
			ID:   id,
			Type: "function",
			Function: api.FunctionCall{
				Name:      c.Name,
				Arguments: argsJSON,
			},
		})
	}
	return out
}

var (
	qwenXMLBlockRe = regexp.MustCompile(`(?s)<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>`)
	qwenXMLParamRe = regexp.MustCompile(`(?s)<parameter=([^>\s]+)>(.*?)</parameter>`)
)

// parseQwenXMLToolCalls parses Qwen3-Coder / Qwen4 XML tool calls of the form:
// <tool_call><function=bash><parameter=command>ls -la</parameter></function></tool_call>
func parseQwenXMLToolCalls(text string) ([]api.ToolCall, string) {
	matches := qwenXMLBlockRe.FindAllStringSubmatch(text, -1)
	if len(matches) == 0 {
		return nil, text
	}
	var out []api.ToolCall
	for i, m := range matches {
		fnName := strings.TrimSpace(m[1])
		body := m[2]
		args := make(map[string]any)
		for _, pm := range qwenXMLParamRe.FindAllStringSubmatch(body, -1) {
			k := strings.TrimSpace(pm[1])
			v := strings.TrimPrefix(pm[2], "\n")
			v = strings.TrimSuffix(v, "\n")
			args[k] = v
		}
		rawArgs, _ := json.Marshal(args)
		out = append(out, api.ToolCall{
			ID:   fmt.Sprintf("call_%d", i+1),
			Type: "function",
			Function: api.FunctionCall{
				Name:      fnName,
				Arguments: string(rawArgs),
			},
		})
	}
	stripped := qwenXMLBlockRe.ReplaceAllString(text, "")
	return out, stripped
}

func promptEndsWithOpenThink(tok mlxlm.Tokenizer, tokens []int32) bool {
	if len(tokens) == 0 {
		return false
	}
	tail := tokens
	if len(tail) > 8 {
		tail = tail[len(tail)-8:]
	}
	decoded, err := tok.Decode(tail)
	if err != nil {
		return false
	}
	openIdx := strings.LastIndex(decoded, "<think>")
	closeIdx := strings.LastIndex(decoded, "</think>")
	return openIdx >= 0 && openIdx > closeIdx
}

func commonPrefixLen(a, b []int32) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

func allLayersTrimmable(c *models.MultiLayerCache) bool {
	if c == nil {
		return false
	}
	for _, layer := range c.Caches() {
		if _, ok := layer.(interface{ Trim(int) int }); !ok {
			return false
		}
	}
	return true
}

func isEOSToken(tok int32, eos []int32) bool {
	for _, e := range eos {
		if tok == e {
			return true
		}
	}
	return false
}

func asFloat64(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case float64:
		return int(n), true
	case json.Number:
		i, err := n.Int64()
		return int(i), err == nil
	default:
		return 0, false
	}
}
