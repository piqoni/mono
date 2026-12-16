package mlxengine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	ollamaapi "github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	ollamatemplate "github.com/ollama/ollama/template"
	modeltypes "github.com/ollama/ollama/types/model"

	"mono/internal/api"
	"mono/internal/ollamastore"
)

const (
	defaultMLXMaxTokens = 8192
	prefillChunkSize    = 2048
)

// Options configures loading an in-process Ollama Go MLX model from local disk.
type Options struct {
	Model           string
	OllamaModelsDir string
	DefaultMaxTok   int
}

// ModelMeta describes the loaded local model from ~/.ollama/models.
type ModelMeta struct {
	Ref           string
	Format        string
	Family        string
	Renderer      string
	Parser        string
	ContextLength int
	LibraryPath   string
	ManifestPath  string
}

// Engine executes Ollama's native Go MLX inference directly inside the mono binary
// (no HTTP server, no listening sockets, no ollama serve daemon).
// It implements agent.CompletionClient.
type Engine struct {
	mu sync.Mutex

	meta          ModelMeta
	worker        *mlxthread.Thread
	model         model.Model
	weights       *mlx.Scope
	tok           *tokenizer.Tokenizer
	sampler       *sample.Sampler
	caches        []cache.Cache
	cachedTokens  []int32
	rendererName  string
	parserName    string
	tmpl          *ollamatemplate.Template
	params        map[string]any
	genDefaults   modeltypes.GenerationDefaults
	stopStrings   []string
	defaultMaxTok int
	seqCounter    int
}

// Open loads a downloaded Ollama model directly from $OLLAMA_MODELS / ~/.ollama/models
// into Apple Silicon GPU memory via Ollama's native Go MLX packages.
func Open(ctx context.Context, opts Options) (*Engine, error) {
	if opts.OllamaModelsDir != "" {
		_ = os.Setenv("OLLAMA_MODELS", opts.OllamaModelsDir)
	}

	worker, err := mlxthread.Start("mono-mlx", func() error {
		if err := mlx.CheckInit(); err != nil {
			exeDir := "."
			if exe, e := os.Executable(); e == nil {
				exeDir = filepath.Dir(exe)
			}
			return fmt.Errorf(
				"Ollama MLX native library not found (%w)\n"+
					"Ollama's Go MLX engine looks for libmlxc.dylib + libmlx.dylib + mlx.metallib (or mlx_metal_v* subdirs) in:\n"+
					"  - %s/lib/ollama\n"+
					"  - %s/../lib/ollama\n"+
					"  - %s\n"+
					"On macOS with Ollama installed, you can symlink them once without running ollama serve:\n"+
					"  mkdir -p %s/lib && ln -s /Applications/Ollama.app/Contents/Resources %s/lib/ollama",
				err, exeDir, exeDir, exeDir, exeDir, exeDir,
			)
		}
		if mlx.GPUIsAvailable() {
			if mlx.CUDAIsAvailable() {
				if err := mlx.CheckCUDADeviceSupport(); err != nil {
					return fmt.Errorf("MLX CUDA initialization failed: %w", err)
				}
			}
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	maxTok := opts.DefaultMaxTok
	if maxTok <= 0 {
		maxTok = defaultMLXMaxTokens
	}

	e := &Engine{
		worker:        worker,
		defaultMaxTok: maxTok,
	}

	if err := worker.Do(ctx, func() error {
		return e.loadModelOnThread(opts.Model)
	}); err != nil {
		worker.Stop(context.Background(), func() {
			mlx.ClearStreams()
			mlx.ClearCache()
		})
		return nil, err
	}

	return e, nil
}

func (e *Engine) loadModelOnThread(modelName string) error {
	var loadErr error
	var loadedModel model.Model
	var loadedRoot *model.Root

	weights := mlx.ScopedArrays(func() []*mlx.Array {
		root, err := model.Open(modelName)
		if err != nil {
			loadErr = fmt.Errorf("open Ollama model %q: %w", modelName, err)
			return nil
		}
		loadedRoot = root

		m, err := model.New(root)
		if err != nil {
			loadErr = fmt.Errorf("create MLX model %q: %w", modelName, err)
			return nil
		}
		defer func() {
			if loadErr != nil {
				if closer, ok := m.(interface{ Close() error }); ok {
					_ = closer.Close()
				}
			}
		}()

		var skipped []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skipped = s.SkippedTensorNames()
		}

		tensors, err := loadTensorsFromManifest(root, skipped)
		if err != nil {
			loadErr = fmt.Errorf("load tensors for %q: %w", modelName, err)
			return nil
		}

		if mlx.MetalIsAvailable() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		if err := m.LoadWeights(tensors); err != nil {
			loadErr = fmt.Errorf("assign weights for %q: %w", modelName, err)
			return nil
		}

		w := mlx.Collect(m)
		loadedModel = m
		return w
	})
	if loadErr != nil {
		return loadErr
	}

	mlx.Eval(weights...)
	mlx.ClearCache()

	e.weights = mlx.NewScope()
	e.weights.Attach(weights...)
	e.model = loadedModel
	e.tok = loadedModel.Tokenizer()
	if e.tok == nil {
		return fmt.Errorf("model %q has no text tokenizer", modelName)
	}

	configureWiredMemory()
	mlx.EnableCompile()

	ctxLen := loadedModel.MaxContextLength()
	if ctxLen <= 0 {
		ctxLen = 32768
	}
	e.sampler = sample.New(ctxLen)
	e.caches = loadedModel.NewCaches()

	// Extract manifest metadata: ConfigV2 (renderer/parser/defaults), params, and template.
	var cfgV2 modeltypes.ConfigV2
	if parsed, ok := loadedRoot.Manifest.ParsedConfig(); ok {
		cfgV2 = parsed
	}
	e.rendererName = cfgV2.Renderer
	e.parserName = cfgV2.Parser
	e.genDefaults = cfgV2.GenerationDefaults

	e.params, e.stopStrings, e.tmpl = readManifestAuxLayers(loadedRoot.Manifest)

	// Infer qwen4 renderer/parser if model family is qwen4 and config didn't specify explicitly.
	if e.rendererName == "" && strings.Contains(strings.ToLower(cfgV2.ModelFamily), "qwen4") {
		e.rendererName = "qwen4"
	}
	if e.parserName == "" && e.rendererName != "" && parsers.ParserForName(e.rendererName) != nil {
		e.parserName = e.rendererName
	}

	libPath, _ := mlx.LoadedLibraryPath()
	format := cfgV2.ModelFormat
	if format == "" {
		format = "safetensors"
	}
	if cfgV2.FileType != "" {
		format = format + "/" + cfgV2.FileType
	}

	e.meta = ModelMeta{
		Ref:           modelName,
		Format:        format,
		Family:        cfgV2.ModelFamily,
		Renderer:      e.rendererName,
		Parser:        e.parserName,
		ContextLength: ctxLen,
		LibraryPath:   libPath,
	}
	if parsedRef, err := ollamastore.ParseModelRef(modelName); err == nil {
		e.meta.ManifestPath = parsedRef.ManifestPath(ollamastore.DefaultModelsDir())
	}

	return nil
}

// Meta returns metadata about the locally loaded Ollama MLX model.
func (e *Engine) Meta() ModelMeta {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.meta
}

// ResetCache frees and recreates the live KV/recurrent caches (e.g. on /new).
func (e *Engine) ResetCache() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.worker == nil || e.model == nil {
		return
	}
	_ = e.worker.Do(context.Background(), func() error {
		freeCaches(e.caches)
		e.caches = e.model.NewCaches()
		e.cachedTokens = nil
		mlx.ClearCache()
		return nil
	})
}

// Close releases all MLX tensors, caches, and stops the MLX worker thread cleanly.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.worker == nil {
		return nil
	}
	_ = e.worker.Do(context.Background(), func() error {
		freeCaches(e.caches)
		e.caches = nil
		e.cachedTokens = nil
		if e.sampler != nil {
			e.sampler.Free()
			e.sampler = nil
		}
		if closer, ok := e.model.(interface{ Close() error }); ok {
			_ = closer.Close()
		}
		e.model = nil
		if e.weights != nil {
			e.weights.Close()
			e.weights = nil
		}
		return nil
	})
	e.worker.Stop(context.Background(), func() {
		mlx.ClearStreams()
		mlx.ClearCache()
	})
	e.worker = nil
	return nil
}

// ChatCompletion renders the conversation with Ollama's native renderer (e.g. qwen4),
// executes chunked prefill + pipelined MLX GPU decode on the dedicated mlxthread,
// and streams parsed thinking, content, and tool calls back to the caller.
func (e *Engine) ChatCompletion(ctx context.Context, req api.ChatRequest, cb api.StreamCallbacks) (*api.ChatResponse, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.worker == nil || e.model == nil || e.tok == nil {
		return nil, errors.New("mlx engine is closed")
	}

	ollamaMsgs := toOllamaMessages(req.Messages)
	ollamaTools := toOllamaTools(req.Tools)
	thinkVal := toOllamaThinkValue(req.ReasoningEffort)

	// Initialize Ollama's native parser (e.g. qwen4 -> Qwen35Parser with closedThinkPrefill).
	var p parsers.Parser
	if e.parserName != "" {
		p = parsers.ParserForName(e.parserName)
	}
	if p != nil {
		ollamaTools = p.Init(ollamaTools, nil, thinkVal)
	}

	prompt, err := e.renderPrompt(ollamaMsgs, ollamaTools, thinkVal)
	if err != nil {
		return nil, fmt.Errorf("render prompt: %w", err)
	}

	tokens := e.tok.Encode(prompt, e.tok.AddBOS())
	if len(tokens) == 0 {
		return nil, errors.New("empty prompt after tokenization")
	}
	if validator, ok := e.model.(model.PromptTokenValidator); ok {
		for _, tokID := range tokens {
			if err := validator.ValidatePromptToken(tokID); err != nil {
				return nil, fmt.Errorf("invalid prompt token: %w", err)
			}
		}
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = e.defaultMaxTok
	}
	sampleOpts := e.buildSampleOptions(req)

	var (
		thinkingBuf  strings.Builder
		contentBuf   strings.Builder
		toolCalls    []ollamaapi.ToolCall
		genCount     int
		finishReason = "stop"
	)

	// Fallback inline <think> splitter when model has no named Ollama parser.
	var fallbackThink *inlineThinkSplitter
	if p == nil {
		fallbackThink = &inlineThinkSplitter{}
	}

	emitDecoded := func(text string, done bool) error {
		if text == "" && !done {
			return nil
		}
		if p != nil {
			c, th, calls, err := p.Add(text, done)
			if err != nil {
				return err
			}
			if th != "" {
				thinkingBuf.WriteString(th)
				if cb.OnThinking != nil {
					cb.OnThinking(th)
				}
			}
			if c != "" {
				contentBuf.WriteString(c)
				if cb.OnContent != nil {
					cb.OnContent(c)
				}
			}
			if len(calls) > 0 {
				toolCalls = append(toolCalls, calls...)
			}
			return nil
		}

		th, c := fallbackThink.Feed(text, done)
		if th != "" {
			thinkingBuf.WriteString(th)
			if cb.OnThinking != nil {
				cb.OnThinking(th)
			}
		}
		if c != "" {
			contentBuf.WriteString(c)
			if cb.OnContent != nil {
				cb.OnContent(c)
			}
		}
		return nil
	}

	runErr := e.worker.Do(ctx, func() error {
		return e.generateOnThread(ctx, tokens, maxTokens, sampleOpts, &genCount, &finishReason, emitDecoded)
	})
	if runErr != nil {
		return nil, runErr
	}

	convertedCalls := fromOllamaToolCalls(toolCalls)
	if len(convertedCalls) > 0 {
		finishReason = "tool_calls"
	}

	return &api.ChatResponse{
		Message: api.Message{
			Role:      "assistant",
			Content:   strings.TrimSpace(contentBuf.String()),
			ToolCalls: convertedCalls,
		},
		Thinking:     thinkingBuf.String(),
		FinishReason: finishReason,
		Usage: &api.Usage{
			PromptTokens:     len(tokens),
			CompletionTokens: genCount,
			TotalTokens:      len(tokens) + genCount,
		},
	}, nil
}

func (e *Engine) generateOnThread(
	ctx context.Context,
	tokens []int32,
	maxTokens int,
	sampleOpts sample.Options,
	genCount *int,
	finishReason *string,
	emit func(text string, done bool) error,
) error {
	// Reuse cached KV/recurrent state across turns whenever possible.
	lcp := commonPrefixLen(e.cachedTokens, tokens)
	if lcp == len(tokens) && lcp > 0 {
		lcp-- // Keep at least 1 seed token for forward pass.
	}

	if lcp < len(e.cachedTokens) {
		if lcp > 0 && restoreAllCaches(e.caches, lcp) {
			e.cachedTokens = e.cachedTokens[:lcp]
		} else {
			freeCaches(e.caches)
			e.caches = e.model.NewCaches()
			e.cachedTokens = nil
			lcp = 0
		}
	}

	remaining := tokens[lcp:]
	pos := lcp

	// Chunked prefill for all tokens except the final decode seed token.
	prefillEnd := len(remaining) - 1
	for processed := 0; processed < prefillEnd; {
		if err := ctx.Err(); err != nil {
			e.resetCachesOnThread()
			return err
		}
		n := min(prefillChunkSize, prefillEnd-processed)
		mlx.Scoped(func() {
			chunkIDs := mlx.FromValues(remaining[processed:processed+n], 1, n)
			b := &batch.Batch{
				InputIDs:     chunkIDs,
				SeqOffsets:   []int32{int32(pos)},
				SeqQueryLens: []int32{int32(n)},
			}
			e.model.Forward(b, cache.Layers(e.caches))
			var state []*mlx.Array
			for _, c := range e.caches {
				if c != nil {
					state = append(state, c.State()...)
				}
			}
			mlx.Eval(state...)
		})
		processed += n
		pos += n
		mlx.ClearCache()
	}

	if err := ctx.Err(); err != nil {
		e.resetCachesOnThread()
		return err
	}

	// Register sequence slot with sampler.
	e.seqCounter++
	seqID := e.seqCounter
	e.sampler.Add(seqID, sampleOpts, tokens)
	defer e.sampler.Remove(seqID)

	// Pipelined single-sequence decode: overlap GPU forward+sample with host detokenization.
	stepForwardAndSample := func(tokArr *mlx.Array, offset int) sample.Result {
		var logits *mlx.Array
		logits = mlx.ScopedArrays(func() []*mlx.Array {
			hidden, _ := e.model.Forward(&batch.Batch{
				InputIDs:     tokArr,
				SeqOffsets:   []int32{int32(offset)},
				SeqQueryLens: []int32{int32(tokArr.Dim(1))},
			}, cache.Layers(e.caches))
			out := e.model.Unembed(hidden)
			return []*mlx.Array{out.Slice(mlx.Slice(), mlx.Slice(out.Dim(1)-1), mlx.Slice())}
		})[0]
		res := e.sampler.Sample([]int{seqID}, logits.Squeeze(1))
		mlx.AsyncEval(res.Arrays()...)
		return res
	}

	pendingScope := mlx.NewScope()
	defer pendingScope.Close()

	seedTok := remaining[len(remaining)-1]
	var pending sample.Result
	mlx.Scoped(func() {
		seedArr := mlx.FromValues([]int32{seedTok}, 1, 1)
		pending = stepForwardAndSample(seedArr, pos)
		pendingScope.Attach(pending.Arrays()...)
	})
	pos++

	detok := &streamDetokenizer{
		tok:   e.tok,
		stops: e.stopStrings,
	}

	generated := make([]int32, 0, min(maxTokens, 512))
	for step := 0; step < maxTokens; step++ {
		if err := ctx.Err(); err != nil {
			e.resetCachesOnThread()
			return err
		}

		// Synchronize current pending token before deciding whether to dispatch next step.
		id := pending.Token.Int()
		if e.tok.IsEOS(id) {
			*finishReason = "stop"
			break
		}

		generated = append(generated, id)
		*genCount = len(generated)

		chunk, stopped := detok.push(id)
		if chunk != "" {
			if err := emit(chunk, false); err != nil {
				e.resetCachesOnThread()
				return err
			}
		}
		if stopped {
			*finishReason = "stop"
			break
		}
		if len(generated) >= maxTokens {
			*finishReason = "length"
			break
		}

		// Dispatch next forward+sample in a fresh scope while releasing previous pending arrays.
		nextScope := mlx.NewScope()
		var nextPending sample.Result
		mlx.Scoped(func() {
			nextIn := pending.Token.ExpandDims(-1)
			if nextIn.NumDims() == 1 {
				nextIn = nextIn.Reshape(1, 1)
			}
			nextPending = stepForwardAndSample(nextIn, pos)
			nextScope.Attach(nextPending.Arrays()...)
		})
		pendingScope.Close()
		pendingScope = nextScope
		pending = nextPending
		pos++
	}

	// Flush any remaining buffered UTF-8 / non-stop bytes and drain parser.
	if rem := detok.flush(); rem != "" {
		if err := emit(rem, false); err != nil {
			return err
		}
	}
	if err := emit("", true); err != nil {
		return err
	}

	// Record exact token sequence currently stored in the live caches (up to cache offset).
	allTokens := make([]int32, 0, len(tokens)+len(generated))
	allTokens = append(allTokens, tokens...)
	allTokens = append(allTokens, generated...)
	if offset := minCacheOffset(e.caches); offset >= 0 && offset <= len(allTokens) {
		e.cachedTokens = allTokens[:offset]
	} else {
		e.cachedTokens = nil
	}

	mlx.ClearCache()
	return nil
}

func (e *Engine) resetCachesOnThread() {
	freeCaches(e.caches)
	e.caches = e.model.NewCaches()
	e.cachedTokens = nil
	mlx.ClearCache()
}

func (e *Engine) renderPrompt(msgs []ollamaapi.Message, tools []ollamaapi.Tool, think *ollamaapi.ThinkValue) (string, error) {
	if e.rendererName != "" {
		return renderers.RenderWithRenderer(e.rendererName, msgs, tools, think)
	}
	if e.tmpl != nil {
		var buf bytes.Buffer
		v := ollamatemplate.Values{
			Messages: msgs,
			Tools:    tools,
		}
		if think != nil && think.Value != nil {
			v.IsThinkSet = true
			switch tv := think.Value.(type) {
			case bool:
				v.Think = tv
			case string:
				if tv == "off" || tv == "none" {
					v.Think = false
				} else {
					v.Think = true
					v.ThinkLevel = tv
				}
			}
		}
		if err := e.tmpl.Execute(&buf, v); err != nil {
			return "", err
		}
		return buf.String(), nil
	}
	// Minimal ChatML fallback if neither named renderer nor template layer exists.
	var b strings.Builder
	for _, m := range msgs {
		fmt.Fprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", m.Role, m.Content)
	}
	b.WriteString("<|im_start|>assistant\n")
	return b.String(), nil
}

func (e *Engine) buildSampleOptions(req api.ChatRequest) sample.Options {
	opts := sample.Options{
		Temperature:   0.6,
		TopP:          0.95,
		TopK:          40,
		RepeatLastN:   64,
		RepeatPenalty: 1.0,
		Seed:          -1,
	}

	// Apply model-authored generation defaults first, then Modelfile params, then explicit user override.
	applySampleParams(&opts, e.genDefaults)
	applySampleParams(&opts, e.params)

	if req.Temperature != nil {
		opts.Temperature = float32(*req.Temperature)
	}
	return opts
}

func applySampleParams(opts *sample.Options, m map[string]any) {
	if len(m) == 0 {
		return
	}
	if v, ok := paramFloat32(m["temperature"]); ok {
		opts.Temperature = v
	}
	if v, ok := paramFloat32(m["top_p"]); ok {
		opts.TopP = v
	}
	if v, ok := paramInt(m["top_k"]); ok {
		opts.TopK = v
	}
	if v, ok := paramFloat32(m["min_p"]); ok {
		opts.MinP = v
	}
	if v, ok := paramFloat32(m["repeat_penalty"]); ok {
		opts.RepeatPenalty = v
	}
	if v, ok := paramFloat32(m["presence_penalty"]); ok {
		opts.PresencePenalty = v
	}
	if v, ok := paramFloat32(m["frequency_penalty"]); ok {
		opts.FrequencyPenalty = v
	}
}

// loadTensorsFromManifest mirrors Ollama's 3-phase tensor loader so NVFP4 .scale
// and .bias/_qbias companions map identically to Ollama's native MLX runner.
func loadTensorsFromManifest(root *model.Root, skippedTensors []string) (map[string]*mlx.Array, error) {
	skip := make(map[string]bool, len(skippedTensors))
	for _, name := range skippedTensors {
		skip[name] = true
	}

	rawTensors := make(map[string]*mlx.Array)
	seen := make(map[string]bool)
	for _, layer := range root.Manifest.TensorLayers() {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, err
		}
		for name, arr := range mlx.Load(blobPath) {
			if skip[name] {
				continue
			}
			rawTensors[name] = arr
		}
	}

	scaleBaseNames := make(map[string]bool)
	allTensors := make(map[string]*mlx.Array, len(rawTensors))
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			baseName := strings.TrimSuffix(name, ".scale")
			allTensors[baseName+"_scale"] = arr
			scaleBaseNames[baseName] = true
		}
	}
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			continue
		}
		if strings.HasSuffix(name, ".bias") && !strings.HasSuffix(name, ".weight_qbias") {
			baseName := strings.TrimSuffix(name, ".bias")
			if scaleBaseNames[baseName] {
				allTensors[baseName+"_qbias"] = arr
			} else {
				allTensors[name] = arr
			}
		} else {
			allTensors[name] = arr
		}
	}
	return allTensors, nil
}

func readManifestAuxLayers(m *manifest.Manifest) (map[string]any, []string, *ollamatemplate.Template) {
	if m == nil {
		return nil, nil, nil
	}
	var (
		params map[string]any
		stops  []string
		tmpl   *ollamatemplate.Template
	)
	for _, layer := range m.Layers {
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			continue
		}
		switch layer.MediaType {
		case "application/vnd.ollama.image.params":
			if raw, err := os.ReadFile(blobPath); err == nil {
				var p map[string]any
				if json.Unmarshal(raw, &p) == nil {
					params = p
					stops = extractStopStrings(p["stop"])
				}
			}
		case "application/vnd.ollama.image.template":
			if raw, err := os.ReadFile(blobPath); err == nil {
				if parsed, err := ollamatemplate.Parse(string(raw)); err == nil {
					tmpl = parsed
				}
			}
		}
	}
	return params, stops, tmpl
}

func extractStopStrings(v any) []string {
	switch s := v.(type) {
	case string:
		if s != "" {
			return []string{s}
		}
	case []any:
		var out []string
		for _, item := range s {
			if str, ok := item.(string); ok && str != "" {
				out = append(out, str)
			}
		}
		return out
	}
	return nil
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}
	active := mlx.ActiveMemory()
	maxRec, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil || maxRec == 0 {
		return
	}
	limit := min(active, maxRec)
	_, _ = mlx.SetWiredLimit(limit)
}

func toOllamaMessages(msgs []api.Message) []ollamaapi.Message {
	out := make([]ollamaapi.Message, 0, len(msgs))
	for _, m := range msgs {
		om := ollamaapi.Message{
			Role:       m.Role,
			Content:    m.Content,
			ToolCallID: m.ToolCallID,
		}
		for i, tc := range m.ToolCalls {
			args := ollamaapi.NewToolCallFunctionArguments()
			if strings.TrimSpace(tc.Function.Arguments) != "" {
				_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			}
			om.ToolCalls = append(om.ToolCalls, ollamaapi.ToolCall{
				ID: tc.ID,
				Function: ollamaapi.ToolCallFunction{
					Index:     i,
					Name:      tc.Function.Name,
					Arguments: args,
				},
			})
		}
		out = append(out, om)
	}
	return out
}

func toOllamaTools(tools []api.ToolDefinition) []ollamaapi.Tool {
	if len(tools) == 0 {
		return nil
	}
	raw, err := json.Marshal(tools)
	if err != nil {
		return nil
	}
	var out []ollamaapi.Tool
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil
	}
	return out
}

func toOllamaThinkValue(effort string) *ollamaapi.ThinkValue {
	e := strings.TrimSpace(strings.ToLower(effort))
	switch e {
	case "":
		return nil
	case "off", "none", "false", "disabled", "0":
		return &ollamaapi.ThinkValue{Value: "off"}
	case "true", "on", "1":
		return &ollamaapi.ThinkValue{Value: true}
	case "low", "medium", "high", "xhigh":
		return &ollamaapi.ThinkValue{Value: e}
	default:
		return &ollamaapi.ThinkValue{Value: e}
	}
}

func fromOllamaToolCalls(calls []ollamaapi.ToolCall) []api.ToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]api.ToolCall, 0, len(calls))
	for i, tc := range calls {
		id := tc.ID
		if id == "" {
			id = fmt.Sprintf("call_%d", i+1)
		}
		argsRaw, err := json.Marshal(tc.Function.Arguments)
		if err != nil || len(argsRaw) == 0 || string(argsRaw) == "null" {
			argsRaw = []byte("{}")
		}
		out = append(out, api.ToolCall{
			ID:   id,
			Type: "function",
			Function: api.FunctionCall{
				Name:      tc.Function.Name,
				Arguments: string(argsRaw),
			},
		})
	}
	return out
}

func freeCaches(caches []cache.Cache) {
	for _, c := range caches {
		if c != nil {
			c.Free()
		}
	}
}

func restoreAllCaches(caches []cache.Cache, target int) bool {
	if len(caches) == 0 {
		return false
	}
	for _, c := range caches {
		if c == nil {
			continue
		}
		if !c.Restore(nil, target) {
			return false
		}
	}
	return true
}

func minCacheOffset(caches []cache.Cache) int {
	if len(caches) == 0 {
		return 0
	}
	best := -1
	for _, c := range caches {
		if c == nil {
			continue
		}
		off := c.Offset()
		if best < 0 || off < best {
			best = off
		}
	}
	return best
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

// streamDetokenizer buffers incomplete UTF-8 byte sequences and potential stop-string prefixes.
type streamDetokenizer struct {
	tok   *tokenizer.Tokenizer
	stops []string
	buf   []byte
}

func (d *streamDetokenizer) push(id int32) (string, bool) {
	d.buf = append(d.buf, d.tok.Decode([]int32{id})...)

	// Check for full stop string match.
	s := string(d.buf)
	stopIdx := -1
	for _, stop := range d.stops {
		if stop == "" {
			continue
		}
		if idx := strings.Index(s, stop); idx >= 0 && (stopIdx < 0 || idx < stopIdx) {
			stopIdx = idx
		}
	}
	if stopIdx >= 0 {
		emit := s[:stopIdx]
		d.buf = nil
		return emit, true
	}

	// Hold back any suffix that could be a prefix of a stop string.
	hold := 0
	for _, stop := range d.stops {
		if n := suffixPrefixLen(s, stop); n > hold {
			hold = n
		}
	}

	// Also hold back incomplete trailing UTF-8 bytes.
	safeEnd := len(d.buf) - hold
	for safeEnd > 0 && !utf8.Valid(d.buf[:safeEnd]) && len(d.buf)-safeEnd < utf8.UTFMax {
		safeEnd--
	}
	if safeEnd <= 0 {
		return "", false
	}
	emit := string(d.buf[:safeEnd])
	d.buf = append(d.buf[:0], d.buf[safeEnd:]...)
	return emit, false
}

func (d *streamDetokenizer) flush() string {
	if len(d.buf) == 0 {
		return ""
	}
	out := string(d.buf)
	d.buf = nil
	return out
}

func suffixPrefixLen(s, stop string) int {
	maxN := len(stop) - 1
	if len(s) < maxN {
		maxN = len(s)
	}
	for n := maxN; n > 0; n-- {
		if strings.HasSuffix(s, stop[:n]) {
			return n
		}
	}
	return 0
}

type inlineThinkSplitter struct {
	inThink bool
	buf     string
}

func (s *inlineThinkSplitter) Feed(chunk string, done bool) (thinking, content string) {
	s.buf += chunk
	var tb, cb strings.Builder
	for len(s.buf) > 0 {
		if !s.inThink {
			if idx := strings.Index(s.buf, "<think>"); idx >= 0 {
				cb.WriteString(s.buf[:idx])
				s.buf = s.buf[idx+len("<think>"):]
				s.inThink = true
				continue
			}
			keep := 0
			if !done {
				keep = suffixPrefixLen(s.buf, "<think>")
			}
			emit := len(s.buf) - keep
			if emit > 0 {
				cb.WriteString(s.buf[:emit])
				s.buf = s.buf[emit:]
			}
			break
		}
		if idx := strings.Index(s.buf, "</think>"); idx >= 0 {
			tb.WriteString(s.buf[:idx])
			s.buf = s.buf[idx+len("</think>"):]
			s.inThink = false
			continue
		}
		keep := 0
		if !done {
			keep = suffixPrefixLen(s.buf, "</think>")
		}
		emit := len(s.buf) - keep
		if emit > 0 {
			tb.WriteString(s.buf[:emit])
			s.buf = s.buf[emit:]
		}
		break
	}
	return tb.String(), cb.String()
}

func paramFloat32(v any) (float32, bool) {
	switch n := v.(type) {
	case float64:
		return float32(n), true
	case int:
		return float32(n), true
	case []any:
		if len(n) > 0 {
			return paramFloat32(n[0])
		}
	}
	return 0, false
}

func paramInt(v any) (int, bool) {
	switch n := v.(type) {
	case float64:
		return int(n), true
	case int:
		return n, true
	case []any:
		if len(n) > 0 {
			return paramInt(n[0])
		}
	}
	return 0, false
}
