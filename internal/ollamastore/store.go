package ollamastore

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
)

// ResolvedModel describes a verified local model path ready for mlxlm.Load.
type ResolvedModel struct {
	// Ref is the original model reference (e.g. "qwen4:35b-a3b-nvfp4" or "/path/to/model").
	Ref string
	// Path is the local directory or .gguf file path passed to mlxlm.Load.
	Path string
	// Format is "safetensors", "gguf", or "local-dir".
	Format string
	// Source describes where the model came from (e.g. "ollama-store" or "local-path").
	Source string
	// ManifestPath is the Ollama manifest file path when resolved from an Ollama store.
	ManifestPath string
	// Params holds optional parameters parsed from an Ollama params layer (stop, temperature, etc.).
	Params map[string]any
	// Template holds optional template text from an Ollama template layer.
	Template string
}

// DefaultModelsDir returns $OLLAMA_MODELS or ~/.ollama/models.
func DefaultModelsDir() string {
	if env := strings.TrimSpace(os.Getenv("OLLAMA_MODELS")); env != "" {
		return expandHome(env)
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ".ollama/models"
	}
	return filepath.Join(home, ".ollama", "models")
}

// DefaultCacheDir returns ~/.mono/cache/models for zero-copy symlink views of Ollama blobs.
func DefaultCacheDir() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ".mono/cache/models"
	}
	return filepath.Join(home, ".mono", "cache", "models")
}

// ModelRef represents a parsed Ollama model reference: registry/namespace/name:tag.
type ModelRef struct {
	Registry  string
	Namespace string
	Name      string
	Tag       string
}

// ParseModelRef parses an Ollama model tag such as:
//   - "qwen4:35b-a3b-nvfp4" -> registry.ollama.ai / library / qwen4 / 35b-a3b-nvfp4
//   - "qwen4" -> registry.ollama.ai / library / qwen4 / latest
//   - "user/model:tag" -> registry.ollama.ai / user / model / tag
//   - "hf.co/org/repo:Q4_K_M" -> hf.co / org / repo / Q4_K_M
func ParseModelRef(raw string) (ModelRef, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ModelRef{}, errors.New("empty model reference")
	}

	tag := "latest"
	// Split tag only after the last slash so host:port in registry is preserved.
	lastSlash := strings.LastIndex(s, "/")
	if colon := strings.LastIndex(s, ":"); colon > lastSlash {
		tag = s[colon+1:]
		s = s[:colon]
		if tag == "" {
			return ModelRef{}, fmt.Errorf("empty tag in model reference %q", raw)
		}
	}

	parts := strings.Split(s, "/")
	switch len(parts) {
	case 1:
		return ModelRef{
			Registry:  "registry.ollama.ai",
			Namespace: "library",
			Name:      parts[0],
			Tag:       tag,
		}, nil
	case 2:
		return ModelRef{
			Registry:  "registry.ollama.ai",
			Namespace: parts[0],
			Name:      parts[1],
			Tag:       tag,
		}, nil
	case 3:
		return ModelRef{
			Registry:  parts[0],
			Namespace: parts[1],
			Name:      parts[2],
			Tag:       tag,
		}, nil
	default:
		return ModelRef{}, fmt.Errorf("invalid Ollama model reference %q", raw)
	}
}

// ManifestPath returns the on-disk manifest path inside modelsDir.
func (r ModelRef) ManifestPath(modelsDir string) string {
	return filepath.Join(modelsDir, "manifests", r.Registry, r.Namespace, r.Name, r.Tag)
}

// Resolve locates a model strictly on local disk (no network access):
//  1. Existing local file (.gguf) or directory (config.json / *.safetensors / *.gguf)
//  2. Downloaded Ollama manifest + blobs in modelsDir (materialized via zero-copy symlinks in cacheDir)
func Resolve(ref, modelsDir, cacheDir string) (*ResolvedModel, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return nil, errors.New("model reference is empty")
	}

	// 1. Check direct local filesystem path first (never contacts network).
	expanded := expandHome(ref)
	if info, err := os.Stat(expanded); err == nil {
		abs, err := filepath.Abs(expanded)
		if err != nil {
			abs = expanded
		}
		if info.IsDir() {
			if looksLikeModelDir(abs) {
				format := "local-dir"
				if hasGlob(abs, "*.safetensors") {
					format = "safetensors"
				} else if hasGlob(abs, "*.gguf") {
					format = "gguf"
				}
				return &ResolvedModel{
					Ref:    ref,
					Path:   abs,
					Format: format,
					Source: "local-path",
				}, nil
			}
			return nil, fmt.Errorf("directory %s exists but contains no config.json, *.safetensors, or *.gguf files", abs)
		}
		if hasGGUFMagic(abs) || strings.EqualFold(filepath.Ext(abs), ".gguf") {
			return &ResolvedModel{
				Ref:    ref,
				Path:   abs,
				Format: "gguf",
				Source: "local-path",
			}, nil
		}
		return nil, fmt.Errorf("path %s is not a model directory or GGUF file", abs)
	}

	// 2. Resolve from local Ollama models store.
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	} else {
		modelsDir = expandHome(modelsDir)
	}
	if cacheDir == "" {
		cacheDir = DefaultCacheDir()
	} else {
		cacheDir = expandHome(cacheDir)
	}

	parsed, err := ParseModelRef(ref)
	if err != nil {
		return nil, err
	}
	manifestPath := parsed.ManifestPath(modelsDir)
	rawManifest, err := os.ReadFile(manifestPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("model %q not found as local path or in Ollama store (%s)", ref, manifestPath)
		}
		return nil, fmt.Errorf("read Ollama manifest %s: %w", manifestPath, err)
	}

	return resolveFromOllamaManifest(ref, manifestPath, rawManifest, modelsDir, cacheDir)
}

type ociManifest struct {
	SchemaVersion int              `json:"schemaVersion"`
	MediaType     string           `json:"mediaType"`
	Config        ociDescriptor    `json:"config"`
	Layers        []ociDescriptor  `json:"layers"`
	Manifests     []ociIndexEntry  `json:"manifests"`
}

type ociIndexEntry struct {
	MediaType   string            `json:"mediaType"`
	Digest      string            `json:"digest"`
	Size        int64             `json:"size"`
	Platform    *ociPlatform      `json:"platform,omitempty"`
	Annotations map[string]string `json:"annotations,omitempty"`
}

type ociPlatform struct {
	OS           string `json:"os"`
	Architecture string `json:"architecture"`
}

type ociDescriptor struct {
	MediaType   string            `json:"mediaType"`
	Digest      string            `json:"digest"`
	Size        int64             `json:"size"`
	Name        string            `json:"name,omitempty"`
	From        string            `json:"from,omitempty"`
	Annotations map[string]string `json:"annotations,omitempty"`
}

func resolveFromOllamaManifest(ref, manifestPath string, rawManifest []byte, modelsDir, cacheDir string) (*ResolvedModel, error) {
	var m ociManifest
	if err := json.Unmarshal(rawManifest, &m); err != nil {
		return nil, fmt.Errorf("parse Ollama manifest %s: %w", manifestPath, err)
	}

	// Handle OCI manifest index / list (multi-engine / multi-arch manifests).
	if len(m.Manifests) > 0 && len(m.Layers) == 0 {
		chosen, err := selectIndexManifest(m.Manifests, modelsDir)
		if err != nil {
			return nil, fmt.Errorf("select manifest from index %s: %w", manifestPath, err)
		}
		blobPath := blobPathForDigest(modelsDir, chosen.Digest)
		subRaw, err := os.ReadFile(blobPath)
		if err != nil {
			return nil, fmt.Errorf("read indexed manifest blob %s: %w", blobPath, err)
		}
		rawManifest = subRaw
		m = ociManifest{}
		if err := json.Unmarshal(subRaw, &m); err != nil {
			return nil, fmt.Errorf("parse indexed manifest %s: %w", blobPath, err)
		}
	}

	if len(m.Layers) == 0 {
		return nil, fmt.Errorf("Ollama manifest %s contains no layers", manifestPath)
	}

	// Read optional config blob (may contain file metadata or architecture hints).
	configFileMap := make(map[string]string) // digest -> logical filename
	if m.Config.Digest != "" {
		cfgBlobPath := blobPathForDigest(modelsDir, m.Config.Digest)
		if cfgRaw, err := os.ReadFile(cfgBlobPath); err == nil {
			extractConfigFileMap(cfgRaw, configFileMap)
		}
	}

	var (
		params   map[string]any
		template string
	)

	type fileEntry struct {
		name     string
		blobPath string
		kind     string // "gguf", "safetensors", "meta"
	}
	var entries []fileEntry
	var deferredCompat []fileEntry
	usedNames := make(map[string]bool)
	seenSafetensorsDigests := make(map[string]bool)
	safetensorCount := 0

	for _, layer := range m.Layers {
		if layer.Digest == "" {
			continue
		}
		blobPath := blobPathForDigest(modelsDir, layer.Digest)
		if _, err := os.Stat(blobPath); err != nil {
			return nil, fmt.Errorf("missing Ollama blob %s (mediaType=%s): %w", blobPath, layer.MediaType, err)
		}

		mt := strings.ToLower(layer.MediaType)
		switch {
		case strings.Contains(mt, "image.params"):
			if raw, err := os.ReadFile(blobPath); err == nil {
				var p map[string]any
				if json.Unmarshal(raw, &p) == nil {
					params = p
				}
			}
			continue
		case strings.Contains(mt, "image.template"):
			if raw, err := os.ReadFile(blobPath); err == nil {
				template = string(raw)
			}
			continue
		case strings.Contains(mt, "image.license"), strings.Contains(mt, "image.system"):
			continue
		}

		// Determine logical filename for this blob.
		rawTitle := layerTitle(layer, configFileMap)
		cleanTitle := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(rawTitle)), "./")
		isCompatSubdir := strings.HasPrefix(cleanTitle, "tokenizer-compat/")
		name := ""
		if cleanTitle != "" {
			name = filepath.Base(cleanTitle)
		}

		kind := classifyBlob(blobPath, mt, name)
		if kind == "safetensors" {
			if seenSafetensorsDigests[layer.Digest] {
				continue
			}
			seenSafetensorsDigests[layer.Digest] = true
			if name == "" {
				safetensorCount++
				name = fmt.Sprintf("model-%05d.safetensors", safetensorCount)
			} else if !strings.HasSuffix(strings.ToLower(name), ".safetensors") {
				// mlxlm discovers weight shards via *.safetensors; Ollama tensor layers
				// can carry bare tensor names without an extension.
				name = sanitizeName(name) + ".safetensors"
			}
		} else if name == "" {
			switch kind {
			case "gguf":
				name = "model.gguf"
			default:
				name = sniffJSONFilename(blobPath)
			}
		}

		if name == "" {
			continue
		}

		// Defer tokenizer-compat/* files (e.g. Qwen4's tokenizer-compat/tokenizer.json)
		// so they only fill in if a root file with the same name is absent.
		if isCompatSubdir && kind == "meta" {
			deferredCompat = append(deferredCompat, fileEntry{name: name, blobPath: blobPath, kind: kind})
			continue
		}

		if usedNames[name] {
			ext := filepath.Ext(name)
			base := strings.TrimSuffix(name, ext)
			for i := 2; ; i++ {
				cand := fmt.Sprintf("%s-%d%s", base, i, ext)
				if !usedNames[cand] {
					name = cand
					break
				}
			}
		}
		usedNames[name] = true
		entries = append(entries, fileEntry{name: name, blobPath: blobPath, kind: kind})
	}

	// Promote tokenizer-compat/* files (such as tokenizer.json) when no root file exists.
	for _, ce := range deferredCompat {
		if !usedNames[ce.name] {
			usedNames[ce.name] = true
			entries = append(entries, ce)
		}
	}

	if len(entries) == 0 {
		return nil, fmt.Errorf("Ollama manifest %s has no recognizable model weight layers", manifestPath)
	}

	// Build a deterministic zero-copy symlink directory under cacheDir.
	manifestSum := sha256.Sum256(rawManifest)
	dirName := sanitizeName(ref) + "-" + hex.EncodeToString(manifestSum[:6])
	viewDir := filepath.Join(cacheDir, dirName)
	if err := os.MkdirAll(viewDir, 0o700); err != nil {
		return nil, fmt.Errorf("create model view dir %s: %w", viewDir, err)
	}

	// Rename single safetensors shard to model.safetensors if no index file is present.
	hasIndex := usedNames["model.safetensors.index.json"]
	if safetensorCount == 1 && !hasIndex && !usedNames["model.safetensors"] {
		for i := range entries {
			if entries[i].kind == "safetensors" && strings.HasPrefix(entries[i].name, "model-00001") {
				entries[i].name = "model.safetensors"
			}
		}
	}

	var ggufPaths []string
	hasSafetensors := false
	wanted := make(map[string]bool, len(entries))
	for _, e := range entries {
		wanted[e.name] = true
		linkPath := filepath.Join(viewDir, e.name)
		if err := ensureSymlink(e.blobPath, linkPath); err != nil {
			return nil, fmt.Errorf("symlink %s -> %s: %w", linkPath, e.blobPath, err)
		}
		if e.kind == "gguf" {
			ggufPaths = append(ggufPaths, linkPath)
		}
		if e.kind == "safetensors" {
			hasSafetensors = true
		}
	}
	// Remove any stale symlinks left behind by earlier versions of mono.
	if dirEntries, err := os.ReadDir(viewDir); err == nil {
		for _, de := range dirEntries {
			if !wanted[de.Name()] {
				_ = os.Remove(filepath.Join(viewDir, de.Name()))
			}
		}
	}

	// If this is a pure single-file GGUF model (no safetensors/config.json), return the .gguf symlink directly.
	if len(ggufPaths) == 1 && !hasSafetensors && !usedNames["config.json"] {
		return &ResolvedModel{
			Ref:          ref,
			Path:         ggufPaths[0],
			Format:       "gguf",
			Source:       "ollama-store",
			ManifestPath: manifestPath,
			Params:       params,
			Template:     template,
		}, nil
	}

	format := "safetensors"
	if !hasSafetensors && len(ggufPaths) > 0 {
		format = "gguf"
	}
	return &ResolvedModel{
		Ref:          ref,
		Path:         viewDir,
		Format:       format,
		Source:       "ollama-store",
		ManifestPath: manifestPath,
		Params:       params,
		Template:     template,
	}, nil
}

// ListLocalModels returns all model tags present in Ollama's local manifests directory.
func ListLocalModels(modelsDir string) ([]string, error) {
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	} else {
		modelsDir = expandHome(modelsDir)
	}
	root := filepath.Join(modelsDir, "manifests")
	var out []string
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return nil
		}
		parts := strings.Split(filepath.ToSlash(rel), "/")
		if len(parts) != 4 {
			return nil
		}
		reg, ns, name, tag := parts[0], parts[1], parts[2], parts[3]
		switch {
		case reg == "registry.ollama.ai" && ns == "library":
			out = append(out, name+":"+tag)
		case reg == "registry.ollama.ai":
			out = append(out, ns+"/"+name+":"+tag)
		default:
			out = append(out, reg+"/"+ns+"/"+name+":"+tag)
		}
		return nil
	})
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	sort.Strings(out)
	return out, nil
}

func selectIndexManifest(entries []ociIndexEntry, modelsDir string) (ociIndexEntry, error) {
	// Prefer a local blob matching current OS/arch (especially darwin/arm64 for MLX).
	bestIdx := -1
	bestScore := -1
	for i, e := range entries {
		if e.Digest == "" {
			continue
		}
		if _, err := os.Stat(blobPathForDigest(modelsDir, e.Digest)); err != nil {
			continue
		}
		score := 0
		if e.Platform != nil {
			if strings.EqualFold(e.Platform.OS, runtime.GOOS) {
				score += 4
			}
			if strings.EqualFold(e.Platform.Architecture, runtime.GOARCH) {
				score += 4
			}
		}
		if strings.Contains(strings.ToLower(e.MediaType), "mlx") ||
			strings.Contains(strings.ToLower(e.Annotations["org.ollama.engine"]), "mlx") {
			score += 2
		}
		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}
	if bestIdx >= 0 {
		return entries[bestIdx], nil
	}
	return ociIndexEntry{}, errors.New("no locally downloaded manifest blob found in manifest index")
}

func blobPathForDigest(modelsDir, digest string) string {
	filename := strings.Replace(digest, ":", "-", 1)
	return filepath.Join(modelsDir, "blobs", filename)
}

func layerTitle(layer ociDescriptor, cfgMap map[string]string) string {
	if layer.Annotations != nil {
		for _, k := range []string{"org.opencontainers.image.title", "org.ollama.file", "filename", "title"} {
			if v := strings.TrimSpace(layer.Annotations[k]); v != "" {
				return v
			}
		}
	}
	if v := strings.TrimSpace(layer.Name); v != "" {
		return v
	}
	if v := strings.TrimSpace(layer.From); v != "" {
		return v
	}
	if v, ok := cfgMap[layer.Digest]; ok && v != "" {
		return v
	}
	return ""
}

func extractConfigFileMap(cfgRaw []byte, out map[string]string) {
	var obj map[string]any
	if err := json.Unmarshal(cfgRaw, &obj); err != nil {
		return
	}
	for _, key := range []string{"files", "file_map", "blobs"} {
		if m, ok := obj[key].(map[string]any); ok {
			for k, v := range m {
				if s, ok := v.(string); ok {
					if strings.HasPrefix(s, "sha256:") {
						out[s] = k
					} else if strings.HasPrefix(k, "sha256:") {
						out[k] = s
					}
				}
			}
		}
	}
}

func classifyBlob(blobPath, mediaType, name string) string {
	lowerName := strings.ToLower(name)
	if strings.HasSuffix(lowerName, ".gguf") || hasGGUFMagic(blobPath) {
		return "gguf"
	}
	if strings.HasSuffix(lowerName, ".safetensors") ||
		strings.Contains(mediaType, "safetensors") ||
		strings.Contains(mediaType, "image.tensor") ||
		hasSafetensorsHeader(blobPath) {
		return "safetensors"
	}
	return "meta"
}

func hasGGUFMagic(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return false
	}
	return string(magic[:]) == "GGUF"
}

// hasSafetensorsHeader checks the safetensors binary framing:
// 8-byte little-endian header length N (reasonable size) followed by '{' ... '}' valid JSON.
func hasSafetensorsHeader(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || info.Size() < 16 {
		return false
	}
	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return false
	}
	if hdrLen < 2 || hdrLen > 64*1024*1024 || int64(8+hdrLen) > info.Size() {
		return false
	}
	var first [1]byte
	if _, err := io.ReadFull(f, first[:]); err != nil {
		return false
	}
	if first[0] != '{' {
		return false
	}
	// Spot-check up to 4KB if small, or validate JSON header for headers <= 4MB.
	if hdrLen <= 4*1024*1024 {
		buf := make([]byte, hdrLen)
		buf[0] = first[0]
		if _, err := io.ReadFull(f, buf[1:]); err != nil {
			return false
		}
		return json.Valid(buf)
	}
	return true
}

func sniffJSONFilename(blobPath string) string {
	info, err := os.Stat(blobPath)
	if err != nil || info.Size() == 0 || info.Size() > 32*1024*1024 {
		return ""
	}
	raw, err := os.ReadFile(blobPath)
	if err != nil {
		return ""
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return ""
	}
	if _, ok := m["weight_map"]; ok {
		return "model.safetensors.index.json"
	}
	if _, ok := m["model_type"]; ok {
		return "config.json"
	}
	if _, ok := m["added_tokens"]; ok {
		if _, hasModel := m["model"]; hasModel {
			return "tokenizer.json"
		}
	}
	if _, ok := m["chat_template"]; ok {
		return "tokenizer_config.json"
	}
	if _, ok := m["tokenizer_class"]; ok {
		return "tokenizer_config.json"
	}
	if _, ok := m["eos_token_id"]; ok {
		if _, ok2 := m["bos_token_id"]; ok2 {
			return "generation_config.json"
		}
	}
	return ""
}

func ensureSymlink(target, linkPath string) error {
	if existing, err := os.Readlink(linkPath); err == nil {
		if existing == target {
			return nil
		}
		_ = os.Remove(linkPath)
	} else if _, err := os.Lstat(linkPath); err == nil {
		_ = os.Remove(linkPath)
	}
	return os.Symlink(target, linkPath)
}

func looksLikeModelDir(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err == nil {
		return true
	}
	return hasGlob(dir, "*.safetensors") || hasGlob(dir, "*.gguf")
}

func hasGlob(dir, pattern string) bool {
	matches, err := filepath.Glob(filepath.Join(dir, pattern))
	return err == nil && len(matches) > 0
}

func sanitizeName(s string) string {
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func expandHome(p string) string {
	if p == "~" {
		if home, err := os.UserHomeDir(); err == nil {
			return home
		}
		return p
	}
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}
