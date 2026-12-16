package qwen4moe

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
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
	if shouldSkipTensor("mtp.layers.0.self_attn.q_proj.weight") {
		t.Fatal("mtp.* should be loaded by default for MTP speculative decoding")
	}
	t.Setenv("MONO_NO_MTP", "1")
	if !shouldSkipTensor("mtp.layers.0.self_attn.q_proj.weight") {
		t.Fatal("expected mtp.* to be skipped when MONO_NO_MTP=1")
	}
	if shouldSkipTensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") {
		t.Fatal("language_model tensor should not be skipped")
	}
	if shouldSkipTensor("lm_head.weight") {
		t.Fatal("lm_head tensor should not be skipped")
	}
}

func TestOpenHostPLETablesFromSafetensors(t *testing.T) {
	cfg, err := parseConfig([]byte(sampleQwen4MoeConfigJSON))
	if err != nil {
		t.Fatalf("parseConfig: %v", err)
	}
	// PLE layer 2 -> index 1; headCount = (3-1)*8 = 16; rowWidth = 2048/16 = 128.
	// weightCols = 128/8 = 16 uint32 (64 bytes/row), scaleCols = 128/16 = 8 uint8 (8 bytes/row).
	dir := t.TempDir()
	const rows = 4
	const wBytes = rows * 16 * 4
	const sBytes = rows * 8
	const gsBytes = 4

	var indices []*safetensorsFileIndex
	for shard := 0; shard < int(cfg.SplitNGramParts); shard++ {
		base := "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + string(rune('0'+shard))
		hdrObj := map[string]any{
			base + ".weight": map[string]any{
				"dtype":        "U32",
				"shape":        []int{rows, 16},
				"data_offsets": []int{0, wBytes},
			},
			base + ".weight.scale": map[string]any{
				"dtype":        "U8",
				"shape":        []int{rows, 8},
				"data_offsets": []int{wBytes, wBytes + sBytes},
			},
			base + ".weight.global_scale": map[string]any{
				"dtype":        "F32",
				"shape":        []int{1},
				"data_offsets": []int{wBytes + sBytes, wBytes + sBytes + gsBytes},
			},
		}
		hdrBytes, _ := json.Marshal(hdrObj)
		blob := make([]byte, 8+len(hdrBytes)+wBytes+sBytes+gsBytes)
		binary.LittleEndian.PutUint64(blob[:8], uint64(len(hdrBytes)))
		copy(blob[8:], hdrBytes)
		gsOff := 8 + len(hdrBytes) + wBytes + sBytes
		binary.LittleEndian.PutUint32(blob[gsOff:], math.Float32bits(0.25))

		p := filepath.Join(dir, "ple_shard_"+string(rune('0'+shard))+".safetensors")
		if err := os.WriteFile(p, blob, 0o600); err != nil {
			t.Fatal(err)
		}
		idx, err := readSafetensorsHeader(p)
		if err != nil {
			t.Fatalf("readSafetensorsHeader: %v", err)
		}
		indices = append(indices, idx)
	}

	tables, skipped, err := openHostPLETablesFromIndex(&cfg, indices, "model.language_model.")
	if err != nil {
		t.Fatalf("openHostPLETablesFromIndex: %v", err)
	}
	defer closeHostPLETables(tables)

	tbl := tables["model.language_model.layers.1.ple"]
	if tbl == nil {
		t.Fatal("expected host PLE table for layer 1")
	}
	if tbl.rows != rows || len(tbl.shards) != int(cfg.SplitNGramParts) {
		t.Fatalf("unexpected table dims: rows=%d shards=%d", tbl.rows, len(tbl.shards))
	}
	if !tbl.hasGlobalScale || tbl.shards[0].globalScale != 0.25 {
		t.Fatalf("expected globalScale=0.25, got has=%v val=%v", tbl.hasGlobalScale, tbl.shards[0].globalScale)
	}
	if len(skipped) != int(cfg.SplitNGramParts)*3 {
		t.Fatalf("expected %d skipped PLE tensors, got %d", int(cfg.SplitNGramParts)*3, len(skipped))
	}

	// Verify parallel gatherRows + hot-row cache hits + duplicate ID handling under -race.
	reqIDs := []int32{0, 5, 10, 15, 2, 7, 12, 1, 5, 10, 0, 15}
	g1 := tbl.gatherRows(reqIDs, []int{1, 1, len(reqIDs)})
	g2 := tbl.gatherRows(reqIDs, []int{1, 1, len(reqIDs)})
	if len(g1.weights) != len(reqIDs)*16 || len(g1.scales) != len(reqIDs)*8 || len(g1.gsVals) != len(reqIDs) {
		t.Fatalf("unexpected gathered lengths: w=%d s=%d gs=%d", len(g1.weights), len(g1.scales), len(g1.gsVals))
	}
	for i := range g1.weights {
		if g1.weights[i] != g2.weights[i] {
			t.Fatalf("cache hit weight mismatch at %d", i)
		}
	}
	for i := range g1.gsVals {
		if g1.gsVals[i] != 0.25 {
			t.Fatalf("expected gsVals[%d]=0.25, got %v", i, g1.gsVals[i])
		}
	}
}

func TestComputePLEHashesCPU(t *testing.T) {
	// ngramSize=3 (histW=2), headsPerNGram=2 -> 4 heads (2 bigram + 2 trigram).
	const eos int64 = 99
	mult := []int64{3, 5, 7}
	offsets := []int64{0, 100, 200, 300}
	moduli := []int64{97, 89, 83, 79}

	hist := []int64{eos, eos}
	tokens := []int32{10, 20, 99, 30}
	ids := computePLEHashesCPU(tokens, hist, 1, 4, 3, 2, eos, mult, offsets, moduli)
	if len(ids) != 4*4 {
		t.Fatalf("got %d ids, want 16", len(ids))
	}
	// After [10, 20, 99, 30], trailing histW=2 tokens must be [99, 30].
	if hist[0] != 99 || hist[1] != 30 {
		t.Fatalf("updated hist = %v, want [99 30]", hist)
	}
	// Token at t=3 is 30; previous token at t=2 is EOS (99), so shifts must be [30, 99, 99].
	bgMix := (int64(30) * 3) ^ (eos * 5)
	tgMix := bgMix ^ (eos * 7)
	wantH0 := int32((bgMix%97+97)%97 + 0)
	wantH2 := int32((tgMix%83+83)%83 + 200)
	if ids[3*4+0] != wantH0 || ids[3*4+2] != wantH2 {
		t.Fatalf("EOS-masked t=3 hashes = (%d, %d), want (%d, %d)", ids[3*4+0], ids[3*4+2], wantH0, wantH2)
	}
	// Verify streaming 1 token at a time matches batch computation!
	histStream := []int64{eos, eos}
	var streamed []int32
	for _, tok := range tokens {
		streamed = append(streamed, computePLEHashesCPU([]int32{tok}, histStream, 1, 1, 3, 2, eos, mult, offsets, moduli)...)
	}
	for i := range ids {
		if streamed[i] != ids[i] {
			t.Fatalf("streaming mismatch at %d: got %d, want %d", i, streamed[i], ids[i])
		}
	}
}
