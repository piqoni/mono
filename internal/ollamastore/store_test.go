package ollamastore

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestParseModelRef(t *testing.T) {
	cases := []struct {
		in   string
		want ModelRef
	}{
		{"qwen4:35b-a3b-nvfp4", ModelRef{"registry.ollama.ai", "library", "qwen4", "35b-a3b-nvfp4"}},
		{"qwen4", ModelRef{"registry.ollama.ai", "library", "qwen4", "latest"}},
		{"user/custom:v1", ModelRef{"registry.ollama.ai", "user", "custom", "v1"}},
		{"hf.co/nvidia/Qwen4-35B-NVFP4:latest", ModelRef{"hf.co", "nvidia", "Qwen4-35B-NVFP4", "latest"}},
	}
	for _, tc := range cases {
		got, err := ParseModelRef(tc.in)
		if err != nil {
			t.Fatalf("ParseModelRef(%q) failed: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParseModelRef(%q) = %+v, want %+v", tc.in, got, tc.want)
		}
	}
}

func TestResolveOllamaSafetensorsManifest(t *testing.T) {
	modelsDir := t.TempDir()
	cacheDir := t.TempDir()
	blobsDir := filepath.Join(modelsDir, "blobs")
	if err := os.MkdirAll(blobsDir, 0o700); err != nil {
		t.Fatal(err)
	}

	writeBlob := func(data []byte) string {
		sum := sha256.Sum256(data)
		digest := "sha256:" + hex.EncodeToString(sum[:])
		path := filepath.Join(blobsDir, "sha256-"+hex.EncodeToString(sum[:]))
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return digest
	}

	// Build a minimal valid safetensors blob (8-byte LE header len + JSON header + payload).
	stHeader := []byte(`{"__metadata__":{"format":"pt"}}`)
	stBlob := make([]byte, 8+len(stHeader)+16)
	binary.LittleEndian.PutUint64(stBlob[:8], uint64(len(stHeader)))
	copy(stBlob[8:], stHeader)

	cfgDigest := writeBlob([]byte(`{"model_type":"qwen3_next","hidden_size":2048}`))
	tokDigest := writeBlob([]byte(`{"model":{"type":"BPE"},"added_tokens":[]}`))
	tokCfgDigest := writeBlob([]byte(`{"tokenizer_class":"Qwen2Tokenizer","chat_template":"..."}`))
	stDigest := writeBlob(stBlob)
	paramsDigest := writeBlob([]byte(`{"temperature":0.6,"stop":["<|im_end|>"]}`))

	manifest := ociManifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.docker.distribution.manifest.v2+json",
		Layers: []ociDescriptor{
			{
				MediaType:   "application/vnd.ollama.image.tensor",
				Digest:      stDigest,
				Annotations: map[string]string{"org.opencontainers.image.title": "model-00001-of-00001.safetensors"},
			},
			{MediaType: "application/json", Digest: cfgDigest},
			{MediaType: "application/json", Digest: tokDigest},
			{MediaType: "application/json", Digest: tokCfgDigest},
			{MediaType: "application/vnd.ollama.image.params", Digest: paramsDigest},
		},
	}

	manifestPath := filepath.Join(modelsDir, "manifests", "registry.ollama.ai", "library", "qwen4", "35b-a3b-nvfp4")
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	if err := os.WriteFile(manifestPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	resolved, err := Resolve("qwen4:35b-a3b-nvfp4", modelsDir, cacheDir)
	if err != nil {
		t.Fatalf("Resolve failed: %v", err)
	}
	if resolved.Format != "safetensors" || resolved.Source != "ollama-store" {
		t.Fatalf("unexpected resolved metadata: %+v", resolved)
	}

	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model-00001-of-00001.safetensors"} {
		if _, err := os.Stat(filepath.Join(resolved.Path, name)); err != nil {
			t.Fatalf("expected symlinked file %s in %s: %v", name, resolved.Path, err)
		}
	}
	if resolved.Params["temperature"] != 0.6 {
		t.Fatalf("expected temperature param 0.6, got %#v", resolved.Params)
	}

	list, err := ListLocalModels(modelsDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 1 || list[0] != "qwen4:35b-a3b-nvfp4" {
		t.Fatalf("unexpected ListLocalModels: %v", list)
	}
}

func TestResolveOllamaGGUFManifest(t *testing.T) {
	modelsDir := t.TempDir()
	cacheDir := t.TempDir()
	blobsDir := filepath.Join(modelsDir, "blobs")
	if err := os.MkdirAll(blobsDir, 0o700); err != nil {
		t.Fatal(err)
	}

	ggufBytes := append([]byte("GGUF"), make([]byte, 32)...)
	sum := sha256.Sum256(ggufBytes)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	if err := os.WriteFile(filepath.Join(blobsDir, "sha256-"+hex.EncodeToString(sum[:])), ggufBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	manifest := ociManifest{
		SchemaVersion: 2,
		Layers: []ociDescriptor{
			{MediaType: "application/vnd.ollama.image.model", Digest: digest},
		},
	}
	manifestPath := filepath.Join(modelsDir, "manifests", "registry.ollama.ai", "library", "qwen4", "35b-a3b-nvfp4")
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	if err := os.WriteFile(manifestPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	resolved, err := Resolve("qwen4:35b-a3b-nvfp4", modelsDir, cacheDir)
	if err != nil {
		t.Fatalf("Resolve GGUF failed: %v", err)
	}
	if resolved.Format != "gguf" || filepath.Ext(resolved.Path) != ".gguf" {
		t.Fatalf("expected .gguf symlink, got %+v", resolved)
	}
}

func TestResolveOllamaQwen4TensorAndCompatTokenizer(t *testing.T) {
	modelsDir := t.TempDir()
	cacheDir := t.TempDir()
	blobsDir := filepath.Join(modelsDir, "blobs")
	if err := os.MkdirAll(blobsDir, 0o700); err != nil {
		t.Fatal(err)
	}

	writeBlob := func(data []byte) string {
		sum := sha256.Sum256(data)
		digest := "sha256:" + hex.EncodeToString(sum[:])
		path := filepath.Join(blobsDir, "sha256-"+hex.EncodeToString(sum[:]))
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return digest
	}

	stHeader := []byte(`{"__metadata__":{"format":"mlx"}}`)
	stBlob := make([]byte, 8+len(stHeader)+16)
	binary.LittleEndian.PutUint64(stBlob[:8], uint64(len(stHeader)))
	copy(stBlob[8:], stHeader)

	cfgDigest := writeBlob([]byte(`{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048}}`))
	compatTokDigest := writeBlob([]byte(`{"model":{"type":"BPE"},"added_tokens":[]}`))
	tokCfgDigest := writeBlob([]byte(`{"tokenizer_class":"Qwen4Tokenizer","chat_template":"..."}`))
	tensorDigest := writeBlob(stBlob)

	manifest := ociManifest{
		SchemaVersion: 2,
		Layers: []ociDescriptor{
			{
				MediaType: "application/vnd.ollama.image.tensor",
				Digest:    tensorDigest,
				Name:      "model.language_model.embed_tokens.weight",
			},
			// Duplicate tensor digest should be deduplicated.
			{
				MediaType: "application/vnd.ollama.image.tensor",
				Digest:    tensorDigest,
				Name:      "model.language_model.embed_tokens.weight.scale",
			},
			{
				MediaType:   "application/json",
				Digest:      cfgDigest,
				Annotations: map[string]string{"org.opencontainers.image.title": "config.json"},
			},
			{
				MediaType:   "application/json",
				Digest:      compatTokDigest,
				Annotations: map[string]string{"org.opencontainers.image.title": "tokenizer-compat/tokenizer.json"},
			},
			{
				MediaType:   "application/json",
				Digest:      tokCfgDigest,
				Annotations: map[string]string{"org.opencontainers.image.title": "tokenizer_config.json"},
			},
		},
	}

	manifestPath := filepath.Join(modelsDir, "manifests", "registry.ollama.ai", "library", "qwen4", "35b-a3b-nvfp4")
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	if err := os.WriteFile(manifestPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	resolved, err := Resolve("qwen4:35b-a3b-nvfp4", modelsDir, cacheDir)
	if err != nil {
		t.Fatalf("Resolve failed: %v", err)
	}
	for _, name := range []string{
		"config.json",
		"tokenizer.json",
		"tokenizer_config.json",
		"model.language_model.embed_tokens.weight.safetensors",
	} {
		if _, err := os.Stat(filepath.Join(resolved.Path, name)); err != nil {
			t.Fatalf("expected %s in %s: %v", name, resolved.Path, err)
		}
	}
	matches, _ := filepath.Glob(filepath.Join(resolved.Path, "*.safetensors"))
	if len(matches) != 1 {
		t.Fatalf("expected 1 deduplicated .safetensors symlink, got %v", matches)
	}
}
