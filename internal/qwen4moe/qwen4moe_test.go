package qwen4moe

import (
	"testing"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go-lm/mlxlm/modelload"
)

const sampleQwen4MoeConfigJSON = `{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "quantization": {
    "group_size": 16,
    "bits": 4,
    "mode": "nvfp4"
  },
  "text_config": {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "vocab_size": 248320,
    "eos_token_id": 248044,
    "max_position_embeddings": 262144,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ],
    "full_attention_interval": 4,
    "output_gate_type": "sigmoid",
    "attention_bias": false,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "mamba_ssm_dtype": "float32",
    "tie_word_embeddings": false,
    "use_cache": true,
    "linear_num_value_heads": 32,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 64,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 16,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 8,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "heads_per_ngram": 8,
    "make_ngram_vocab_size_divisible_by": 128,
    "ngram_size": 3,
    "ngram_vocab_size_base": 500000,
    "split_ngram_parts": 4,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.25,
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10]
    }
  }
}`

func TestParseConfigEnvelope(t *testing.T) {
	cfg, err := parseConfig([]byte(sampleQwen4MoeConfigJSON))
	if err != nil {
		t.Fatalf("parseConfig failed: %v", err)
	}
	if cfg.ModelType != "qwen4_moe_text" {
		t.Fatalf("ModelType = %q, want qwen4_moe_text", cfg.ModelType)
	}
	if cfg.RopeDim != 64 {
		t.Fatalf("RopeDim = %d, want 64", cfg.RopeDim)
	}
	if cfg.DefaultQuant.Mode != "nvfp4" || cfg.DefaultQuant.GroupSize != 16 || cfg.DefaultQuant.Bits != 4 {
		t.Fatalf("DefaultQuant = %+v, want nvfp4/16/4", cfg.DefaultQuant)
	}
	mc := cfg.toModelConfig()
	if mc.NumLayers != 4 || mc.HiddenSize != 2048 || mc.VocabSize != 248320 {
		t.Fatalf("unexpected ModelConfig: %+v", mc)
	}
}

func TestBuiltinRegistryResolvesQwen4Moe(t *testing.T) {
	spec, err := modelload.ParseLoadSpec([]byte(sampleQwen4MoeConfigJSON))
	if err != nil {
		t.Fatalf("ParseLoadSpec failed: %v", err)
	}
	id, normSpec, ctor, err := models.BuiltinRegistry().Resolve(spec)
	if err != nil {
		t.Fatalf("BuiltinRegistry().Resolve failed: %v", err)
	}
	if id.Name != "qwen4_moe" {
		t.Fatalf("resolved identity = %q, want qwen4_moe", id.Name)
	}
	lm, err := ctor(normSpec)
	if err != nil {
		t.Fatalf("ctor failed: %v", err)
	}
	if lm.Config().NumLayers != 4 {
		t.Fatalf("NumLayers = %d, want 4", lm.Config().NumLayers)
	}

	// Verify CacheBuilder returns hybrid per-layer caches implementing StateCache.
	cb, ok := lm.(models.CacheBuilder)
	if !ok {
		t.Fatalf("Model does not implement models.CacheBuilder")
	}
	caches := cb.NewCaches()
	if len(caches) != 4 {
		t.Fatalf("NewCaches len = %d, want 4", len(caches))
	}
	if _, ok := caches[0].(models.StateCache); !ok {
		t.Fatalf("layerCache should implement models.StateCache")
	}
}

func TestShouldSkipTensor(t *testing.T) {
	if !shouldSkipTensor("model.visual.blocks.0.attn.qkv.weight") {
		t.Fatal("expected model.visual.* to be skipped")
	}
	if !shouldSkipTensor("mtp.layers.0.self_attn.q_proj.weight") {
		t.Fatal("expected mtp.* to be skipped")
	}
	if shouldSkipTensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") {
		t.Fatal("language_model tensor should not be skipped")
	}
	if shouldSkipTensor("lm_head.weight") {
		t.Fatal("lm_head tensor should not be skipped")
	}
}
