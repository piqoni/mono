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

// Model implements models.LanguageModel, models.CacheBuilder, and models.MapWeightLoader
// for the Qwen4-MoE family (including NVFP4 / MXFP4 / Affine / BF16 checkpoints).
type Model struct {
	cfg        *Config
	modelCfg   *models.ModelConfig
	embed      *embeddingLayer
	layers     []*Layer
	outputMix  *hyperConnection
	lmHead     *linearLayer
	loaded     bool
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
		if l.PLE, err = loadPLE(m.cfg, weights, prefix+".ple"); err != nil {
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

// Forward runs one prefill or decode step and returns logits [B, L, VocabSize].
func (m *Model) Forward(_ context.Context, inputs *mlx.Array, cache models.Cache) (*mlx.Array, models.Cache) {
	if !m.loaded {
		panic("qwen4moe: Forward called before LoadWeights")
	}

	var layerCaches []*layerCache
	offset := 0
	if carrier, ok := cache.(cacheListCarrier); ok {
		raw := carrier.Caches()
		if len(raw) == len(m.layers) {
			layerCaches = make([]*layerCache, len(raw))
			for i, rc := range raw {
				if lc, ok := rc.(*layerCache); ok {
					layerCaches[i] = lc
				}
			}
			if layerCaches[0] != nil {
				offset = layerCaches[0].offset
			}
		}
	}

	s := inputs.Shape()
	B, L := s[0], s[1]

	emb := m.embed.Forward(inputs)
	rope := newRopeTables(m.cfg, B, L, offset, emb.Dtype())
	hidden := expandStreams(emb, m.cfg)

	for i, layer := range m.layers {
		var lc *layerCache
		if layerCaches != nil {
			lc = layerCaches[i]
		}
		if layer.PLE != nil {
			hidden = mlx.Add(hidden, layer.PLE.Forward(hidden, inputs, lc, m.cfg))
		}

		branchIn, attnState := layer.AttnConn.Prepare(hidden, m.cfg)
		var branchOut *mlx.Array
		if layer.Linear != nil {
			branchOut = layer.Linear.Forward(branchIn, lc, m.cfg)
		} else {
			branchOut = layer.Attention.Forward(branchIn, lc, rope, offset, m.cfg)
		}
		hidden = layer.AttnConn.Inject(attnState, branchOut, m.cfg)

		mlpIn, mlpState := layer.MLPConn.Prepare(hidden, m.cfg)
		mlpOut := layer.MoE.Forward(mlpIn, m.cfg)
		hidden = layer.MLPConn.Inject(mlpState, mlpOut, m.cfg)

		if lc != nil {
			lc.offset += L
		}
	}

	finalHidden := m.outputMix.Reduce(hidden, m.cfg)
	logits := m.lmHead.Forward(finalHidden)
	return logits, cache
}
