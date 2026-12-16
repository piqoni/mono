// Package qwen4moe implements the Qwen4-MoE (qwen4_moe / qwen4_exp) architecture
// on top of github.com/tmc/mlx-go and registers it with github.com/tmc/mlx-go-lm.
package qwen4moe

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
)

type ropeParameters struct {
	RopeTheta           float32 `json:"rope_theta"`
	PartialRotaryFactor float32 `json:"partial_rotary_factor"`
	MRoPEInterleaved    bool    `json:"mrope_interleaved"`
	MRoPESection        []int32 `json:"mrope_section"`
}

// QuantSpec holds default quantization parameters parsed from config.json.
type QuantSpec struct {
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
	Mode      string `json:"mode"`
}

// Config is the validated text configuration for a Qwen4-MoE checkpoint.
type Config struct {
	ModelType             string   `json:"model_type"`
	HiddenSize            int32    `json:"hidden_size"`
	NumHiddenLayers       int32    `json:"num_hidden_layers"`
	NumAttentionHeads     int32    `json:"num_attention_heads"`
	NumKeyValueHeads      int32    `json:"num_key_value_heads"`
	HeadDim               int32    `json:"head_dim"`
	RMSNormEps            float32  `json:"rms_norm_eps"`
	VocabSize             int32    `json:"vocab_size"`
	EOSTokenID            int64    `json:"eos_token_id"`
	MaxPositionEmbeddings int32    `json:"max_position_embeddings"`
	LayerTypes            []string `json:"layer_types"`

	FullAttentionInterval int32   `json:"full_attention_interval"`
	OutputGateType        string  `json:"output_gate_type"`
	AttentionBias         bool    `json:"attention_bias"`
	AttentionDropout      float32 `json:"attention_dropout"`
	HiddenAct             string  `json:"hidden_act"`
	MambaSSMDType         string  `json:"mamba_ssm_dtype"`
	TieWordEmbeddings     bool    `json:"tie_word_embeddings"`
	UseCache              bool    `json:"use_cache"`

	LinearNumValueHeads int32 `json:"linear_num_value_heads"`
	LinearNumKeyHeads   int32 `json:"linear_num_key_heads"`
	LinearKeyHeadDim    int32 `json:"linear_key_head_dim"`
	LinearValueHeadDim  int32 `json:"linear_value_head_dim"`
	LinearConvKernelDim int32 `json:"linear_conv_kernel_dim"`

	NumExperts                   int32 `json:"num_experts"`
	NumExpertsPerTok             int32 `json:"num_experts_per_tok"`
	MoeIntermediateSize          int32 `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize int32 `json:"shared_expert_intermediate_size"`

	HCCount   int32 `json:"hc_count"`
	HCLowRank int32 `json:"hc_lowrank"`

	IndexerBudget        int32 `json:"indexer_budget"`
	IndexerCompressRatio int32 `json:"indexer_compress_ratio"`
	IndexerHeadDim       int32 `json:"indexer_head_dim"`
	IndexerKVHeads       int32 `json:"indexer_kv_heads"`
	IndexerNumHeads      int32 `json:"indexer_n_heads"`

	PLEConvKernelSize int32   `json:"ple_conv_kernel_size"`
	PLEEmbedDim       int32   `json:"ple_embed_dim"`
	PLELayerIDs       []int32 `json:"ple_layer_ids"`

	HeadsPerNGram               int32 `json:"heads_per_ngram"`
	MakeNGramVocabSizeDivisible int32 `json:"make_ngram_vocab_size_divisible_by"`
	NGramSize                   int32 `json:"ngram_size"`
	NGramVocabSizeBase          int64 `json:"ngram_vocab_size_base"`
	SplitNGramParts             int32 `json:"split_ngram_parts"`

	PartialRotaryFactor float32        `json:"partial_rotary_factor"`
	RopeParameters      ropeParameters `json:"rope_parameters"`
	RopeTheta           float32        `json:"rope_theta"`

	DefaultQuant QuantSpec            `json:"-"`
	LayerQuant   map[string]QuantSpec `json:"-"`
	Scale        float32              `json:"-"`
	RopeDim      int32                `json:"-"`
}

func parseConfig(data []byte) (Config, error) {
	var envelope struct {
		TextConfig         json.RawMessage `json:"text_config"`
		Quantization       json.RawMessage `json:"quantization"`
		QuantizationConfig json.RawMessage `json:"quantization_config"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil {
		return Config{}, fmt.Errorf("parse qwen4_moe config envelope: %w", err)
	}

	active := data
	if len(envelope.TextConfig) > 0 && string(envelope.TextConfig) != "null" {
		active = envelope.TextConfig
	}

	var cfg Config
	if err := json.Unmarshal(active, &cfg); err != nil {
		return Config{}, fmt.Errorf("parse qwen4_moe text_config: %w", err)
	}

	// Parse optional quantization defaults and per-tensor overrides from either
	// top-level quantization/quantization_config or inside text_config.
	cfg.LayerQuant = make(map[string]QuantSpec)
	parseQuantBlock(envelope.QuantizationConfig, &cfg)
	parseQuantBlock(envelope.Quantization, &cfg)
	if len(envelope.TextConfig) > 0 && string(envelope.TextConfig) != "null" {
		var textQ struct {
			Quantization       json.RawMessage `json:"quantization"`
			QuantizationConfig json.RawMessage `json:"quantization_config"`
		}
		if json.Unmarshal(envelope.TextConfig, &textQ) == nil {
			parseQuantBlock(textQ.QuantizationConfig, &cfg)
			parseQuantBlock(textQ.Quantization, &cfg)
		}
	}

	if err := cfg.validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func parseQuantBlock(raw json.RawMessage, cfg *Config) {
	if len(raw) == 0 || string(raw) == "null" {
		return
	}
	var generic map[string]json.RawMessage
	if err := json.Unmarshal(raw, &generic); err != nil {
		return
	}
	var top QuantSpec
	if json.Unmarshal(raw, &top) == nil {
		if top.GroupSize > 0 {
			cfg.DefaultQuant.GroupSize = top.GroupSize
		}
		if top.Bits > 0 {
			cfg.DefaultQuant.Bits = top.Bits
		}
		if top.Mode != "" {
			cfg.DefaultQuant.Mode = strings.ToLower(top.Mode)
		}
	}
	// MLX checkpoints sometimes store per-module quant specs directly as nested objects
	// under "quantization" keyed by module prefix.
	for k, v := range generic {
		switch k {
		case "group_size", "bits", "mode", "quant_method":
			continue
		}
		var sub QuantSpec
		if json.Unmarshal(v, &sub) == nil && (sub.GroupSize > 0 || sub.Bits > 0 || sub.Mode != "") {
			sub.Mode = strings.ToLower(sub.Mode)
			cfg.LayerQuant[k] = sub
		}
	}
}

func (cfg *Config) validate() error {
	switch cfg.ModelType {
	case "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text":
	default:
		return fmt.Errorf("qwen4_moe: unsupported model_type %q", cfg.ModelType)
	}
	if cfg.HiddenSize <= 0 || cfg.NumHiddenLayers <= 0 {
		return fmt.Errorf("qwen4_moe: invalid dimensions hidden_size=%d num_hidden_layers=%d", cfg.HiddenSize, cfg.NumHiddenLayers)
	}
	if cfg.VocabSize <= 0 || cfg.EOSTokenID < 0 || cfg.EOSTokenID >= int64(cfg.VocabSize) {
		return fmt.Errorf("qwen4_moe: invalid eos_token_id=%d for vocab_size=%d", cfg.EOSTokenID, cfg.VocabSize)
	}
	if cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.HeadDim <= 0 {
		return fmt.Errorf("qwen4_moe: invalid attention dims heads=%d kv_heads=%d head_dim=%d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim)
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return fmt.Errorf("qwen4_moe: num_attention_heads (%d) must be divisible by num_key_value_heads (%d)", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	if cfg.MaxPositionEmbeddings <= 0 {
		cfg.MaxPositionEmbeddings = 262144
	}
	if len(cfg.LayerTypes) != int(cfg.NumHiddenLayers) {
		return fmt.Errorf("qwen4_moe: layer_types length %d != num_hidden_layers %d", len(cfg.LayerTypes), cfg.NumHiddenLayers)
	}
	for i, kind := range cfg.LayerTypes {
		switch kind {
		case "linear_attention", "full_attention":
		default:
			return fmt.Errorf("qwen4_moe: layer_types[%d] unsupported %q", i, kind)
		}
	}

	if cfg.LinearNumKeyHeads <= 0 || cfg.LinearNumValueHeads <= 0 || cfg.LinearKeyHeadDim <= 0 || cfg.LinearValueHeadDim <= 0 || cfg.LinearConvKernelDim <= 0 {
		return fmt.Errorf("qwen4_moe: invalid linear attention dimensions")
	}
	if cfg.LinearNumValueHeads%cfg.LinearNumKeyHeads != 0 {
		return fmt.Errorf("qwen4_moe: linear_num_value_heads (%d) not divisible by linear_num_key_heads (%d)", cfg.LinearNumValueHeads, cfg.LinearNumKeyHeads)
	}
	if cfg.OutputGateType != "" && cfg.OutputGateType != "sigmoid" {
		return fmt.Errorf("qwen4_moe: unsupported output_gate_type %q", cfg.OutputGateType)
	}
	if cfg.AttentionBias || cfg.AttentionDropout != 0 {
		return fmt.Errorf("qwen4_moe: unsupported attention bias=%v dropout=%v", cfg.AttentionBias, cfg.AttentionDropout)
	}
	if cfg.HiddenAct != "" && cfg.HiddenAct != "silu" {
		return fmt.Errorf("qwen4_moe: unsupported hidden_act %q", cfg.HiddenAct)
	}
	if cfg.MambaSSMDType != "" && cfg.MambaSSMDType != "float32" {
		return fmt.Errorf("qwen4_moe: unsupported mamba_ssm_dtype %q", cfg.MambaSSMDType)
	}

	if cfg.NumExperts <= 0 || cfg.NumExpertsPerTok <= 0 || cfg.NumExpertsPerTok > cfg.NumExperts {
		return fmt.Errorf("qwen4_moe: invalid MoE dims experts=%d topk=%d", cfg.NumExperts, cfg.NumExpertsPerTok)
	}
	if cfg.MoeIntermediateSize <= 0 || cfg.SharedExpertIntermediateSize <= 0 {
		return fmt.Errorf("qwen4_moe: invalid MoE intermediate dims")
	}
	if cfg.HCCount <= 0 || cfg.HCLowRank <= 0 {
		return fmt.Errorf("qwen4_moe: invalid hyper-connection dims hc_count=%d hc_lowrank=%d", cfg.HCCount, cfg.HCLowRank)
	}
	if cfg.IndexerBudget <= 0 || cfg.IndexerCompressRatio <= 0 || cfg.IndexerHeadDim <= 0 || cfg.IndexerKVHeads <= 0 || cfg.IndexerNumHeads <= 0 {
		return fmt.Errorf("qwen4_moe: invalid sparse indexer dims")
	}
	if cfg.IndexerBudget < cfg.IndexerCompressRatio {
		return fmt.Errorf("qwen4_moe: indexer_budget (%d) < indexer_compress_ratio (%d)", cfg.IndexerBudget, cfg.IndexerCompressRatio)
	}
	if cfg.IndexerKVHeads != 1 && cfg.IndexerKVHeads != cfg.IndexerNumHeads {
		return fmt.Errorf("qwen4_moe: indexer_kv_heads (%d) must be 1 or indexer_n_heads (%d)", cfg.IndexerKVHeads, cfg.IndexerNumHeads)
	}
	if len(cfg.PLELayerIDs) > 0 {
		if cfg.PLEEmbedDim != cfg.HiddenSize || cfg.PLEConvKernelSize <= 0 {
			return fmt.Errorf("qwen4_moe: invalid PLE dims embed_dim=%d conv_kernel=%d", cfg.PLEEmbedDim, cfg.PLEConvKernelSize)
		}
		seen := make(map[int32]struct{}, len(cfg.PLELayerIDs))
		for _, id := range cfg.PLELayerIDs {
			if id < 1 || id > cfg.NumHiddenLayers {
				return fmt.Errorf("qwen4_moe: PLE layer ID %d outside [1, %d]", id, cfg.NumHiddenLayers)
			}
			if _, ok := seen[id]; ok {
				return fmt.Errorf("qwen4_moe: duplicate PLE layer ID %d", id)
			}
			seen[id] = struct{}{}
		}
		if cfg.NGramSize <= 0 || cfg.HeadsPerNGram <= 0 || cfg.SplitNGramParts <= 0 || cfg.NGramVocabSizeBase <= 0 {
			return fmt.Errorf("qwen4_moe: invalid n-gram embedding dims")
		}
	}

	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.RopeParameters.RopeTheta <= 0 && cfg.RopeTheta > 0 {
		cfg.RopeParameters.RopeTheta = cfg.RopeTheta
	}
	if cfg.RopeParameters.RopeTheta <= 0 {
		return fmt.Errorf("qwen4_moe: invalid rope_theta %v", cfg.RopeParameters.RopeTheta)
	}
	if cfg.RopeParameters.PartialRotaryFactor > 0 {
		cfg.PartialRotaryFactor = cfg.RopeParameters.PartialRotaryFactor
	}
	if cfg.PartialRotaryFactor <= 0 {
		cfg.PartialRotaryFactor = 1.0
	}
	cfg.RopeDim = int32(float32(cfg.HeadDim) * cfg.PartialRotaryFactor)
	if cfg.RopeDim <= 0 || cfg.RopeDim > cfg.HeadDim || cfg.RopeDim > cfg.IndexerHeadDim || cfg.RopeDim%2 != 0 {
		return fmt.Errorf("qwen4_moe: invalid rotary dim %d from head_dim=%d partial_rotary_factor=%v", cfg.RopeDim, cfg.HeadDim, cfg.PartialRotaryFactor)
	}
	if cfg.RopeParameters.MRoPEInterleaved && len(cfg.RopeParameters.MRoPESection) == 3 {
		var sum int32
		for _, s := range cfg.RopeParameters.MRoPESection {
			sum += s
		}
		if sum != cfg.RopeDim/2 {
			return fmt.Errorf("qwen4_moe: mrope_section sum %d != rope_dim/2 %d", sum, cfg.RopeDim/2)
		}
	}

	cfg.Scale = float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	return nil
}

func (cfg *Config) toModelConfig() *models.ModelConfig {
	kv := int(cfg.NumKeyValueHeads)
	return &models.ModelConfig{
		ModelType:             cfg.ModelType,
		VocabSize:             int(cfg.VocabSize),
		HiddenSize:            int(cfg.HiddenSize),
		NumLayers:             int(cfg.NumHiddenLayers),
		NumHeads:              int(cfg.NumAttentionHeads),
		IntermediateSize:      int(cfg.MoeIntermediateSize),
		NumKeyValueHeads:      &kv,
		RopeTheta:             float64(cfg.RopeParameters.RopeTheta),
		RMSNormEps:            float64(cfg.RMSNormEps),
		TieWordEmbeddings:     cfg.TieWordEmbeddings,
		HeadDim:               int(cfg.HeadDim),
		MaxPositionEmbeddings: int(cfg.MaxPositionEmbeddings),
		KVCacheHeads:          kv,
		KVCacheDim:            int(cfg.HeadDim),
	}
}
