package qwen4moe

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/weightsource"
	"github.com/tmc/mlx-go-lm/mlxlm/modelload"
	"github.com/tmc/mlx-go/mlx"
)

func init() {
	models.Register("qwen4_moe", New)
	models.Register("qwen4_moe_text", New)
	models.Register("qwen4_exp", New)
	models.Register("qwen4_exp_text", New)
}

// Layer is a single Qwen4-MoE transformer block with multi-stream hyper-connections,
// optional PLE n-gram injection, linear (GatedDeltaNet) or full (QSA) attention, and sparse MoE.
type Layer struct {
	AttnConn  *hyperConnection
	MLPConn   *hyperConnection
	Linear    *linearAttention
	Attention *fullAttention
	MoE       *sparseMoE
	PLE       *PLE
}

const (
	// prefillChunkSize caps how many prompt tokens are pushed through all layers
	// at once so peak MoE/attention activation memory stays bounded on unified memory.
	prefillChunkSize = 128
	// layerEvalChunk synchronizes every 4 layers during prefill when PLE is GPU-resident.
	layerEvalChunk = 4
	// decodeAsyncChunk dispatches every 8 layers during decode/verify using
	// AsyncEvalOneFast so Metal stays fed while minimizing graph-dispatch CPU overhead.
	decodeAsyncChunk = 8
)

// Model implements models.LanguageModel, models.CacheBuilder, and models.MapWeightLoader
// for the Qwen4-MoE family (including NVFP4 / MXFP4 / Affine / BF16 checkpoints).
// VerifyComponentTimings holds per-subsystem durations from the last VerifySpec call.
type VerifyComponentTimings struct {
	AsyncDur   time.Duration
	PLEWaitDur time.Duration
	PLECompDur time.Duration
	HCDur      time.Duration
	LinearDur  time.Duration
	AttnDur    time.Duration
	MoEDur     time.Duration
	LMHeadDur  time.Duration
}

type Model struct {
	cfg                *Config
	modelCfg           *models.ModelConfig
	ropeConst          *ropeConstants
	embed              *embeddingLayer
	layers             []*Layer
	outputMix          *hyperConnection
	lmHead             *linearLayer
	mtp                *MTPHead
	hostPLE            map[string]*hostPLETable
	lastVerify         VerifyComponentTimings
	lastActDtype       mlx.Dtype
	loaded             bool
}

var (
	runtimeFlagsOnce  sync.Once
	noSubgraphCompile bool
	noAsyncEval       bool
	profileEnabled    bool

	diagNormFallbacks   atomic.Uint64
	diagDWConvFallbacks atomic.Uint64
	diagGDNFallbacks    atomic.Uint64
)

func initRuntimeFlags() {
	runtimeFlagsOnce.Do(func() {
		noSubgraphCompile = os.Getenv("MONO_NO_COMPILE") == "1"
		noAsyncEval = os.Getenv("MONO_NO_ASYNC_EVAL") == "1"
		profileEnabled = os.Getenv("MONO_PROFILE") == "1"
	})
}

func useSubgraphCompile() bool {
	initRuntimeFlags()
	return !noSubgraphCompile
}

// LastVerifyComponentTimings returns detailed per-component timings from the
// most recent VerifySpec call when MONO_PROFILE=1 is enabled.
func (m *Model) LastVerifyComponentTimings() VerifyComponentTimings {
	if m == nil {
		return VerifyComponentTimings{}
	}
	return m.lastVerify
}

// DiagSummary returns a short diagnostic string showing activation dtype,
// quantization breakdown, and any custom Metal kernel fallbacks.
func (m *Model) DiagSummary() string {
	if m == nil {
		return ""
	}
	lmInfo := "none"
	if m.lmHead != nil {
		if m.lmHead.scales != nil {
			lmInfo = fmt.Sprintf("%db-%s", m.lmHead.bits, m.lmHead.mode)
		} else {
			lmInfo = m.lmHead.weight.Dtype().String()
		}
	}
	packedCount := 0
	for _, l := range m.layers {
		if l == nil {
			continue
		}
		if l.AttnConn != nil && l.AttnConn.packedInput != nil {
			packedCount++
		}
		if l.MLPConn != nil && l.MLPConn.packedInput != nil {
			packedCount++
		}
		if l.Linear != nil {
			if l.Linear.packedQKVZ != nil {
				packedCount++
			}
			if l.Linear.packedBA != nil {
				packedCount++
			}
		}
		if l.Attention != nil && l.Attention.packedQKV != nil {
			packedCount++
		}
		if l.MoE != nil && l.MoE.shared != nil && l.MoE.shared.packedGateUp != nil {
			packedCount++
		}
	}
	return fmt.Sprintf("act=%s lm=%s packed=%d fb=(norm:%d dw:%d gdn:%d)",
		m.lastActDtype, lmInfo, packedCount,
		diagNormFallbacks.Load(), diagDWConvFallbacks.Load(), diagGDNFallbacks.Load(),
	)
}

// Close releases any host-backed PLE mmap regions owned by the model.
func (m *Model) Close() error {
	if m == nil || m.hostPLE == nil {
		return nil
	}
	err := closeHostPLETables(m.hostPLE)
	m.hostPLE = nil
	return err
}

var (
	_ models.LanguageModel   = (*Model)(nil)
	_ models.CacheBuilder    = (*Model)(nil)
	_ models.MapWeightLoader = (*Model)(nil)
)

// New constructs an uninitialized Qwen4-MoE model from a modelload.LoadSpec.
func New(spec modelload.LoadSpec) (models.LanguageModel, error) {
	cfg, err := parseConfig(spec.ConfigData)
	if err != nil {
		return nil, err
	}
	return &Model{
		cfg:      &cfg,
		modelCfg: cfg.toModelConfig(),
		layers:   make([]*Layer, cfg.NumHiddenLayers),
	}, nil
}

func (m *Model) Config() *models.ModelConfig {
	return m.modelCfg
}

// SupportsCompile reports false because Qwen4-MoE uses dynamic sparse-attention
// budget switches, MoE token sorting thresholds, and custom Metal recurrence kernels.
func (m *Model) SupportsCompile() bool {
	return false
}

// PLEMode reports whether PLE n-gram tables are resident on GPU ("gpu"),
// memory-mapped on host ("host"), or absent ("none").
func (m *Model) PLEMode() string {
	if m == nil || len(m.cfg.PLELayerIDs) == 0 {
		return "none"
	}
	if len(m.hostPLE) > 0 {
		return "host"
	}
	return "gpu"
}

// Sanitize filters out unused vision tower and MTP speculative tensors for text-only inference.
func (m *Model) Sanitize(weights map[string]*mlx.Array) map[string]*mlx.Array {
	out := make(map[string]*mlx.Array, len(weights))
	for k, v := range weights {
		if shouldSkipTensor(k) {
			continue
		}
		out[k] = v
	}
	return out
}

func shouldSkipTensor(name string) bool {
	if strings.HasPrefix(name, "model.visual.") || strings.HasPrefix(name, "visual.") {
		return true
	}
	if os.Getenv("MONO_NO_MTP") == "1" && strings.HasPrefix(name, "mtp.") {
		return true
	}
	return false
}

func (m *Model) LoadWeights(weightFiles ...string) error {
	src, err := weightsource.OpenSafetensors(weightFiles...)
	if err != nil {
		return err
	}
	defer src.Close()
	return m.LoadWeightsFrom(src)
}

func (m *Model) LoadWeightsFrom(src weightsource.WeightSource) error {
	keys := src.Keys()
	weights := make(map[string]*mlx.Array, len(keys))
	for _, k := range keys {
		if shouldSkipTensor(k) {
			continue
		}
		t, err := src.Tensor(k)
		if err != nil {
			return fmt.Errorf("qwen4moe: read tensor %q: %w", k, err)
		}
		if t.Weight != nil {
			weights[k] = t.Weight
		}
	}
	return m.LoadWeightsFromMap(weights)
}

func (m *Model) LoadWeightsFromMap(weights map[string]*mlx.Array) error {
	weights = m.Sanitize(weights)
	prefixRoot := detectLanguagePrefix(weights)

	var err error
	m.embed, err = loadEmbedding(m.cfg, weights, prefixRoot+"embed_tokens", int(m.cfg.HiddenSize))
	if err != nil {
		return fmt.Errorf("qwen4moe: embed_tokens: %w", err)
	}
	if m.cfg.TieWordEmbeddings {
		m.lmHead, err = loadLinear(m.cfg, weights, prefixRoot+"embed_tokens", int(m.cfg.HiddenSize))
	} else {
		m.lmHead, err = loadLinear(m.cfg, weights, "lm_head", int(m.cfg.HiddenSize))
		if err != nil {
			m.lmHead, err = loadLinear(m.cfg, weights, prefixRoot+"lm_head", int(m.cfg.HiddenSize))
		}
	}
	if err != nil {
		return fmt.Errorf("qwen4moe: lm_head: %w", err)
	}

	m.outputMix, err = loadHyperConnection(m.cfg, weights, prefixRoot+"hyper_connection_mixer", false)
	if err != nil {
		return fmt.Errorf("qwen4moe: hyper_connection_mixer: %w", err)
	}

	pleSet := make(map[int]bool, len(m.cfg.PLELayerIDs))
	for _, id := range m.cfg.PLELayerIDs {
		// PLE layer IDs in config.json are 1-based.
		pleSet[int(id-1)] = true
	}

	for i := 0; i < int(m.cfg.NumHiddenLayers); i++ {
		layerPrefix := fmt.Sprintf("%slayers.%d", prefixRoot, i)
		l, err := m.loadLayer(weights, layerPrefix, m.cfg.LayerTypes[i], pleSet[i])
		if err != nil {
			return fmt.Errorf("qwen4moe: layer %d: %w", i, err)
		}
		m.layers[i] = l
	}
	m.ropeConst = newRopeConstants(m.cfg)
	if mtp, err := m.tryLoadMTP(weights); err == nil {
		m.mtp = mtp
	}
	m.loaded = true
	return nil
}

func detectLanguagePrefix(weights map[string]*mlx.Array) string {
	for _, p := range []string{"model.language_model.", "language_model.model.", "model."} {
		if weights[p+"embed_tokens.weight"] != nil || weights[p+"embed_tokens"] != nil {
			return p
		}
	}
	return "model.language_model."
}

func (m *Model) loadLayer(weights map[string]*mlx.Array, prefix, kind string, hasPLE bool) (*Layer, error) {
	l := &Layer{}
	var err error
	if l.AttnConn, err = loadHyperConnection(m.cfg, weights, prefix+".attn_hyper_connection", true); err != nil {
		return nil, err
	}
	if l.MLPConn, err = loadHyperConnection(m.cfg, weights, prefix+".mlp_hyper_connection", true); err != nil {
		return nil, err
	}
	if kind == "linear_attention" {
		if l.Linear, err = loadLinearAttention(m.cfg, weights, prefix+".linear_attn"); err != nil {
			return nil, err
		}
	} else {
		if l.Attention, err = loadFullAttention(m.cfg, weights, prefix+".self_attn"); err != nil {
			return nil, err
		}
	}
	if l.MoE, err = loadSparseMoE(m.cfg, weights, prefix+".mlp"); err != nil {
		return nil, err
	}
	if hasPLE {
		plePrefix := prefix + ".ple"
		if l.PLE, err = loadPLE(m.cfg, weights, plePrefix, m.hostPLE[plePrefix]); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// NewCaches implements models.CacheBuilder so models.NewModelCache constructs
// Qwen4-MoE's hybrid linear-attention + QSA-indexer + PLE per-layer caches.
func (m *Model) NewCaches() []models.Cache {
	caches := make([]models.Cache, len(m.layers))
	for i := range m.layers {
		caches[i] = m.NewCacheForLayer(i)
	}
	return caches
}

// NewCacheForLayer constructs the cache for a single physical layer index.
func (m *Model) NewCacheForLayer(physIdx int) models.Cache {
	if physIdx >= 0 && physIdx < len(m.layers) && m.layers[physIdx] != nil {
		return newLayerCache(m.layers[physIdx], m.cfg)
	}
	hasPLE := false
	for _, id := range m.cfg.PLELayerIDs {
		if int(id-1) == physIdx {
			hasPLE = true
			break
		}
	}
	isLinear := physIdx >= 0 && physIdx < len(m.cfg.LayerTypes) && m.cfg.LayerTypes[physIdx] == "linear_attention"
	c := &layerCache{
		isLinear: isLinear,
		isFull:   !isLinear,
		hasPLE:   hasPLE,
	}
	if hasPLE {
		c.pleTokenWidth = int(m.cfg.NGramSize - 1)
		c.pleConvWidth = int((m.cfg.PLEConvKernelSize - 1) * m.cfg.NGramSize)
		c.pleConvChannels = int(m.cfg.HCCount * m.cfg.HiddenSize)
		c.pleEOSTokenID = m.cfg.EOSTokenID
	}
	return c
}

type cacheListCarrier interface {
	Caches() []models.Cache
}

func (m *Model) extractLayerCaches(cache models.Cache) []*layerCache {
	carrier, ok := cache.(cacheListCarrier)
	if !ok {
		return nil
	}
	raw := carrier.Caches()
	if len(raw) != len(m.layers) {
		return nil
	}
	out := make([]*layerCache, len(raw))
	for i, rc := range raw {
		if lc, ok := rc.(*layerCache); ok {
			out[i] = lc
		}
	}
	return out
}

func (m *Model) extractInputIDsCPU(inputs *mlx.Array) []int32 {
	if len(m.hostPLE) == 0 {
		return nil
	}
	s := inputs.Shape()
	B, L := s[0], s[1]
	idSrc := inputs
	if idSrc.Dtype() != mlx.Int32 {
		idSrc = mlx.Astype(idSrc, mlx.Int32)
	}
	if err := mlx.Eval(idSrc); err == nil {
		if ids, err := mlx.ToSlice[int32](idSrc); err == nil && len(ids) == B*L {
			return ids
		}
	}
	return nil
}

func sliceInputIDsCPU(all []int32, B, L, start, end int) []int32 {
	if len(all) != B*L {
		return nil
	}
	if B == 1 {
		return all[start:end]
	}
	out := make([]int32, 0, B*(end-start))
	for b := 0; b < B; b++ {
		out = append(out, all[b*L+start:b*L+end]...)
	}
	return out
}

// Forward runs one prefill or decode step and returns logits for the next token.
// Long prefills (L > prefillChunkSize) are processed in chunks with periodic
// per-layer-group Eval so Metal command buffer memory stays bounded, matching
// Ollama's Qwen4 runner behavior.
func (m *Model) Forward(ctx context.Context, inputs *mlx.Array, cache models.Cache) (*mlx.Array, models.Cache) {
	if !m.loaded {
		panic("qwen4moe: Forward called before LoadWeights")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	layerCaches := m.extractLayerCaches(cache)
	s := inputs.Shape()
	B, L := s[0], s[1]
	inputIDsCPU := m.extractInputIDsCPU(inputs)

	if L <= prefillChunkSize {
		logits, _ := m.forwardChunkFull(ctx, inputs, inputIDsCPU, layerCaches, true, false, false)
		return logits, cache
	}

	var logits *mlx.Array
	for start := 0; start < L; start += prefillChunkSize {
		end := start + prefillChunkSize
		if end > L {
			end = L
		}
		chunk := mlx.Slice(inputs, []int{0, start}, []int{B, end}, []int{1, 1})
		chunkCPU := sliceInputIDsCPU(inputIDsCPU, B, L, start, end)
		isLast := end == L
		logits, _ = m.forwardChunkFull(ctx, chunk, chunkCPU, layerCaches, isLast, false, false)
		if !isLast {
			mlx.ClearCache()
		}
	}
	return logits, cache
}

// forwardChunkFull runs one chunk through all layers.
//   - computeLogits: run outputMix + lmHead
//   - allLogits: project all L tokens (used by VerifySpec); otherwise only the last token
//   - captureSpec: capture interior conv/SSM/PLE states for O(1) speculative rollback
//
// Returns (logits, multiStreamHidden).
func (m *Model) forwardChunkFull(ctx context.Context, inputs *mlx.Array, inputIDsCPU []int32, layerCaches []*layerCache, computeLogits, allLogits, captureSpec bool) (*mlx.Array, *mlx.Array) {
	offset := 0
	if len(layerCaches) > 0 && layerCaches[0] != nil {
		offset = layerCaches[0].offset
	}

	s := inputs.Shape()
	B, L := s[0], s[1]
	// Only treat large non-speculative prefills as sync-chunked prefill; small verify
	// batches (L <= 8) dispatch ahead with AsyncEval like decode!
	isLargePrefill := L > 8 && !captureSpec
	initRuntimeFlags()
	profComp := profileEnabled && captureSpec
	var comp VerifyComponentTimings
	comp.PLEWaitDur = m.lastVerify.PLEWaitDur

	// Kick off host-backed PLE mmap gathers for ALL PLE layers concurrently BEFORE
	// Layer 0 starts so Layer 14's I/O overlaps completely with Layers 0..13!
	var plePrefetches map[int]<-chan plePrefetchResult
	if len(m.hostPLE) > 0 && len(inputIDsCPU) == B*L {
		for i, layer := range m.layers {
			if layer != nil && layer.PLE != nil {
				var lc *layerCache
				if layerCaches != nil {
					lc = layerCaches[i]
				}
				if ch := layer.PLE.startHostPrefetch(inputIDsCPU, B, L, lc, m.cfg, captureSpec); ch != nil {
					if plePrefetches == nil {
						plePrefetches = make(map[int]<-chan plePrefetchResult, len(m.hostPLE))
					}
					plePrefetches[i] = ch
				}
			}
		}
		if len(plePrefetches) > 0 {
			defer func() {
				for _, ch := range plePrefetches {
					if ch != nil {
						<-ch
					}
				}
			}()
		}
	}

	emb := m.embed.Forward(inputs)
	m.lastActDtype = emb.Dtype()
	rope := newRopeTables(m.ropeConst, m.cfg, B, L, offset, emb.Dtype())
	hidden := expandStreams(emb, m.cfg)

	var evalBuf []*mlx.Array
	for i, layer := range m.layers {
		var lc *layerCache
		if layerCaches != nil {
			lc = layerCaches[i]
		}
		if layer.PLE != nil {
			var t0 time.Time
			if profComp {
				t0 = time.Now()
			}
			var pf <-chan plePrefetchResult
			if plePrefetches != nil {
				pf = plePrefetches[i]
				delete(plePrefetches, i)
			}
			hidden = mlx.Add(hidden, layer.PLE.Forward(ctx, hidden, inputs, inputIDsCPU, pf, lc, m.cfg, captureSpec))
			if profComp {
				comp.PLECompDur += time.Since(t0)
			}
		}

		var t0 time.Time
		if profComp {
			t0 = time.Now()
		}
		branchIn, attnState := layer.AttnConn.Prepare(ctx, hidden, m.cfg)
		if profComp {
			comp.HCDur += time.Since(t0)
			t0 = time.Now()
		}
		var branchOut *mlx.Array
		if layer.Linear != nil {
			branchOut = layer.Linear.Forward(ctx, branchIn, lc, m.cfg, captureSpec)
			if profComp {
				comp.LinearDur += time.Since(t0)
				t0 = time.Now()
			}
		} else {
			branchOut = layer.Attention.Forward(ctx, branchIn, lc, rope, offset, m.cfg)
			if profComp {
				comp.AttnDur += time.Since(t0)
				t0 = time.Now()
			}
		}
		hidden = layer.AttnConn.Inject(ctx, attnState, branchOut, m.cfg)
		mlpIn, mlpState := layer.MLPConn.Prepare(ctx, hidden, m.cfg)
		if profComp {
			comp.HCDur += time.Since(t0)
			t0 = time.Now()
		}
		mlpOut := layer.MoE.Forward(ctx, mlpIn, m.cfg)
		if profComp {
			comp.MoEDur += time.Since(t0)
			t0 = time.Now()
		}
		hidden = layer.MLPConn.Inject(ctx, mlpState, mlpOut, m.cfg)
		if profComp {
			comp.HCDur += time.Since(t0)
		}

		if lc != nil {
			lc.offset += L
		}

		// Commit layer groups to keep Metal command buffer peak memory low during large
		// prefills (only needed when PLE is GPU-resident and memory is tight), and
		// overlap host build with GPU execution via AsyncEvalOneFast during decode/verify.
		if i+1 < len(m.layers) {
			if isLargePrefill {
				if len(m.hostPLE) == 0 && (i+1)%layerEvalChunk == 0 {
					evalBuf = evalBuf[:0]
					evalBuf = append(evalBuf, hidden)
					startLayer := i + 1 - layerEvalChunk
					for j := startLayer; j <= i; j++ {
						if layerCaches != nil && layerCaches[j] != nil {
							evalBuf = append(evalBuf, layerCaches[j].InnerState()...)
						}
					}
					if err := mlx.Eval(evalBuf...); err != nil {
						panic(fmt.Errorf("qwen4moe: prefill eval layer %d: %w", i, err))
					}
				}
			} else if offset > 0 && !noAsyncEval && (i+1)%decodeAsyncChunk == 0 {
				if profComp {
					tA := time.Now()
					_ = mlx.AsyncEvalOneFast(hidden)
					comp.AsyncDur += time.Since(tA)
				} else {
					_ = mlx.AsyncEvalOneFast(hidden)
				}
			}
		}
	}

	multiHidden := hidden
	if !computeLogits {
		// Materialize final hidden & trailing layer cache states before next prefill chunk.
		evalBuf = evalBuf[:0]
		evalBuf = append(evalBuf, multiHidden)
		remStart := (len(m.layers) / layerEvalChunk) * layerEvalChunk
		for j := remStart; j < len(m.layers); j++ {
			if layerCaches != nil && layerCaches[j] != nil {
				evalBuf = append(evalBuf, layerCaches[j].InnerState()...)
			}
		}
		if err := mlx.Eval(evalBuf...); err != nil {
			panic(fmt.Errorf("qwen4moe: prefill chunk eval: %w", err))
		}
		return nil, multiHidden
	}

	// Only project the final token's hidden state through LMHead during normal prefill;
	// VerifySpec sets allLogits=true to verify all K+1 tokens in one call.
	var tLM time.Time
	if profComp {
		tLM = time.Now()
	}
	lmIn := multiHidden
	if L > 1 && !allLogits {
		hs := multiHidden.Shape()
		lmIn = mlx.Slice(multiHidden, []int{0, L - 1, 0}, []int{B, L, hs[2]}, []int{1, 1, 1})
	}
	finalHidden := m.outputMix.Reduce(ctx, lmIn, m.cfg)
	outLogits := m.lmHead.Forward(finalHidden)
	if profComp {
		comp.LMHeadDur = time.Since(tLM)
		m.lastVerify = comp
	}
	return outLogits, multiHidden
}
