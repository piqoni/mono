package qwen4moe

import (
	"context"
	"fmt"
	"strings"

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
	// layerEvalChunk mirrors Ollama's forwardDispatchChunk=4: during prefill we
	// synchronize every 4 layers so temporary MoE activations are released before
	// building the next group; during decode we AsyncEval every 4 layers to
	// overlap host graph construction with Metal GPU execution.
	layerEvalChunk = 4
)

// Model implements models.LanguageModel, models.CacheBuilder, and models.MapWeightLoader
// for the Qwen4-MoE family (including NVFP4 / MXFP4 / Affine / BF16 checkpoints).
type Model struct {
	cfg       *Config
	modelCfg  *models.ModelConfig
	ropeConst *ropeConstants
	embed     *embeddingLayer
	layers    []*Layer
	outputMix *hyperConnection
	lmHead    *linearLayer
	hostPLE   map[string]*hostPLETable
	loaded    bool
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
	return strings.HasPrefix(name, "model.visual.") ||
		strings.HasPrefix(name, "visual.") ||
		strings.HasPrefix(name, "mtp.")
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

	var layerCaches []*layerCache
	if carrier, ok := cache.(cacheListCarrier); ok {
		raw := carrier.Caches()
		if len(raw) == len(m.layers) {
			layerCaches = make([]*layerCache, len(raw))
			for i, rc := range raw {
				if lc, ok := rc.(*layerCache); ok {
					layerCaches[i] = lc
				}
			}
		}
	}

	s := inputs.Shape()
	B, L := s[0], s[1]

	// Extract input token IDs on CPU once before running any layers so host-backed
	// PLE can compute n-gram hashes in Go with ZERO mid-forward GPU stalls!
	var inputIDsCPU []int32
	if len(m.hostPLE) > 0 {
		idSrc := inputs
		if idSrc.Dtype() != mlx.Int32 {
			idSrc = mlx.Astype(idSrc, mlx.Int32)
		}
		if err := mlx.Eval(idSrc); err == nil {
			if ids, err := mlx.ToSlice[int32](idSrc); err == nil && len(ids) == B*L {
				inputIDsCPU = ids
			}
		}
	}

	if L <= prefillChunkSize {
		return m.forwardChunk(ctx, inputs, inputIDsCPU, layerCaches, true), cache
	}

	var logits *mlx.Array
	for start := 0; start < L; start += prefillChunkSize {
		end := start + prefillChunkSize
		if end > L {
			end = L
		}
		chunk := mlx.Slice(inputs, []int{0, start}, []int{B, end}, []int{1, 1})
		var chunkCPU []int32
		if len(inputIDsCPU) == B*L {
			if B == 1 {
				chunkCPU = inputIDsCPU[start:end]
			} else {
				chunkCPU = make([]int32, 0, B*(end-start))
				for b := 0; b < B; b++ {
					chunkCPU = append(chunkCPU, inputIDsCPU[b*L+start:b*L+end]...)
				}
			}
		}
		isLast := end == L
		logits = m.forwardChunk(ctx, chunk, chunkCPU, layerCaches, isLast)
		if !isLast {
			mlx.ClearCache()
		}
	}
	return logits, cache
}

func (m *Model) forwardChunk(ctx context.Context, inputs *mlx.Array, inputIDsCPU []int32, layerCaches []*layerCache, computeLogits bool) *mlx.Array {
	offset := 0
	if len(layerCaches) > 0 && layerCaches[0] != nil {
		offset = layerCaches[0].offset
	}

	s := inputs.Shape()
	B, L := s[0], s[1]
	isPrefill := L > 1

	emb := m.embed.Forward(inputs)
	rope := newRopeTables(m.ropeConst, m.cfg, B, L, offset, emb.Dtype())
	hidden := expandStreams(emb, m.cfg)

	var evalBuf []*mlx.Array
	for i, layer := range m.layers {
		var lc *layerCache
		if layerCaches != nil {
			lc = layerCaches[i]
		}
		if layer.PLE != nil {
			hidden = mlx.Add(hidden, layer.PLE.Forward(ctx, hidden, inputs, inputIDsCPU, lc, m.cfg))
		}

		branchIn, attnState := layer.AttnConn.Prepare(ctx, hidden, m.cfg)
		var branchOut *mlx.Array
		if layer.Linear != nil {
			branchOut = layer.Linear.Forward(ctx, branchIn, lc, m.cfg)
		} else {
			branchOut = layer.Attention.Forward(ctx, branchIn, lc, rope, offset, m.cfg)
		}
		hidden = layer.AttnConn.Inject(ctx, attnState, branchOut, m.cfg)

		mlpIn, mlpState := layer.MLPConn.Prepare(ctx, hidden, m.cfg)
		mlpOut := layer.MoE.Forward(ctx, mlpIn, m.cfg)
		hidden = layer.MLPConn.Inject(ctx, mlpState, mlpOut, m.cfg)

		if lc != nil {
			lc.offset += L
		}

		// Commit layer groups to keep Metal command buffer peak memory low.
		if (i+1)%layerEvalChunk == 0 && i+1 < len(m.layers) {
			if isPrefill {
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
			} else if offset > 0 {
				_ = mlx.AsyncEval(hidden)
			}
		}
	}

	if !computeLogits {
		// Materialize final hidden & trailing layer cache states before next prefill chunk.
		evalBuf = evalBuf[:0]
		evalBuf = append(evalBuf, hidden)
		remStart := (len(m.layers) / layerEvalChunk) * layerEvalChunk
		for j := remStart; j < len(m.layers); j++ {
			if layerCaches != nil && layerCaches[j] != nil {
				evalBuf = append(evalBuf, layerCaches[j].InnerState()...)
			}
		}
		if err := mlx.Eval(evalBuf...); err != nil {
			panic(fmt.Errorf("qwen4moe: prefill chunk eval: %w", err))
		}
		return nil
	}

	// Only project the final token's hidden state through LMHead during prefill:
	// avoids allocating a [B, L, 248320] logits tensor when decode only samples -1.
	if L > 1 {
		hs := hidden.Shape()
		hidden = mlx.Slice(hidden, []int{0, L - 1, 0}, []int{B, L, hs[2]}, []int{1, 1, 1})
	}
	finalHidden := m.outputMix.Reduce(ctx, hidden, m.cfg)
	return m.lmHead.Forward(finalHidden)
}
