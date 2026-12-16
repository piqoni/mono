package qwen4moe

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"syscall"

	"github.com/tmc/mlx-go/mlx"
)

var errHostPLEUnsupported = errors.New("host-backed PLE requires NVFP4 uint32/uint8 shards")

// safetensorsMeta describes one tensor inside a .safetensors file.
type safetensorsTensorMeta struct {
	Dtype       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type safetensorsFileIndex struct {
	path       string
	dataOffset int64
	tensors    map[string]safetensorsTensorMeta
}

func readSafetensorsHeader(path string) (*safetensorsFileIndex, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return nil, fmt.Errorf("read safetensors header length %s: %w", path, err)
	}
	if hdrLen < 2 || hdrLen > 128*1024*1024 {
		return nil, fmt.Errorf("invalid safetensors header length %d in %s", hdrLen, path)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, fmt.Errorf("read safetensors header %s: %w", path, err)
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &raw); err != nil {
		return nil, fmt.Errorf("parse safetensors header %s: %w", path, err)
	}
	tensors := make(map[string]safetensorsTensorMeta, len(raw))
	for name, val := range raw {
		if name == "__metadata__" {
			continue
		}
		var tm safetensorsTensorMeta
		if err := json.Unmarshal(val, &tm); err == nil {
			tensors[name] = tm
		}
	}
	return &safetensorsFileIndex{
		path:       path,
		dataOffset: int64(8 + hdrLen),
		tensors:    tensors,
	}, nil
}

type mmapFile struct {
	f    *os.File
	data []byte
}

func openMmapFile(path string) (*mmapFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	size := int(info.Size())
	if size <= 0 {
		_ = f.Close()
		return nil, fmt.Errorf("empty file %s", path)
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, size, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("mmap %s: %w", path, err)
	}
	return &mmapFile{f: f, data: data}, nil
}

func (m *mmapFile) slice(start, end int64) ([]byte, error) {
	if m == nil || m.data == nil {
		return nil, errors.New("mmap file is closed")
	}
	if start < 0 || end < start || end > int64(len(m.data)) {
		return nil, fmt.Errorf("mmap slice [%d:%d] out of range [0:%d]", start, end, len(m.data))
	}
	return m.data[start:end], nil
}

func (m *mmapFile) Close() error {
	if m == nil {
		return nil
	}
	var firstErr error
	if m.data != nil {
		if err := syscall.Munmap(m.data); err != nil {
			firstErr = err
		}
		m.data = nil
	}
	if m.f != nil {
		if err := m.f.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.f = nil
	}
	return firstErr
}

type hostPLEShard struct {
	weightMap     *mmapFile
	scaleMap      *mmapFile // may alias weightMap when both live in the same file
	ownsScaleMap  bool
	weightStart   int64
	scaleStart    int64
	rows          int
	weightCols    int     // uint32 columns (rowWidth / 8)
	scaleCols     int     // uint8 columns (rowWidth / 16)
	globalScale   float32 // raw checkpoint multiplier (0 = none / 1.0)
	consumedNames []string
}

func (s *hostPLEShard) close() error {
	if s == nil {
		return nil
	}
	var firstErr error
	if s.ownsScaleMap && s.scaleMap != nil {
		if err := s.scaleMap.Close(); err != nil {
			firstErr = err
		}
	}
	if s.weightMap != nil {
		if err := s.weightMap.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	s.weightMap = nil
	s.scaleMap = nil
	return firstErr
}

// hostPLETable keeps Qwen4's large NVFP4 n-gram embedding shards memory-mapped
// on the host instead of consuming multiple GB of Metal GPU RAM.
type hostPLETable struct {
	shards         []*hostPLEShard
	rows           int
	rowWidth       int
	hasGlobalScale bool
}

func (t *hostPLETable) close() error {
	if t == nil {
		return nil
	}
	var firstErr error
	for _, s := range t.shards {
		if err := s.close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	t.shards = nil
	return firstErr
}

func closeHostPLETables(tables map[string]*hostPLETable) error {
	var firstErr error
	for _, t := range tables {
		if err := t.close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// openHostPLETablesFromIndex scans the safetensors header index and memory-maps
// NVFP4 PLE shards directly on disk. Returns the tables and the exact set of
// tensor names that must be skipped when loading weights onto the GPU.
func openHostPLETablesFromIndex(cfg *Config, indices []*safetensorsFileIndex, prefixRoot string) (map[string]*hostPLETable, map[string]bool, error) {
	if len(cfg.PLELayerIDs) == 0 || cfg.SplitNGramParts <= 0 {
		return nil, nil, nil
	}
	headCount := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	if headCount <= 0 || int(cfg.PLEEmbedDim)%headCount != 0 {
		return nil, nil, nil
	}
	rowWidth := int(cfg.PLEEmbedDim) / headCount
	if rowWidth%16 != 0 {
		return nil, nil, nil
	}

	// Build tensorName -> safetensorsFileIndex lookup.
	tensorLoc := make(map[string]*safetensorsFileIndex)
	for _, idx := range indices {
		for name := range idx.tensors {
			tensorLoc[name] = idx
		}
	}

	tables := make(map[string]*hostPLETable, len(cfg.PLELayerIDs))
	skipped := make(map[string]bool)

	for _, id := range cfg.PLELayerIDs {
		plePrefix := fmt.Sprintf("%slayers.%d.ple", prefixRoot, id-1)
		tbl, names, err := openHostPLETableFromLoc(tensorLoc, plePrefix, int(cfg.SplitNGramParts), rowWidth)
		if errors.Is(err, errHostPLEUnsupported) {
			_ = closeHostPLETables(tables)
			return nil, nil, nil
		}
		if err != nil {
			_ = closeHostPLETables(tables)
			return nil, nil, fmt.Errorf("open host PLE %s: %w", plePrefix, err)
		}
		tables[plePrefix] = tbl
		for _, n := range names {
			skipped[n] = true
		}
	}
	return tables, skipped, nil
}

func openHostPLETableFromLoc(tensorLoc map[string]*safetensorsFileIndex, plePrefix string, shardCount, rowWidth int) (*hostPLETable, []string, error) {
	tbl := &hostPLETable{
		shards:   make([]*hostPLEShard, shardCount),
		rowWidth: rowWidth,
	}
	var allNames []string

	for i := 0; i < shardCount; i++ {
		base := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d", plePrefix, i)
		shard, err := openHostPLEShardFromLoc(tensorLoc, base, rowWidth)
		if err != nil {
			_ = tbl.close()
			return nil, nil, err
		}
		if i == 0 {
			tbl.rows = shard.rows
		} else if shard.rows != tbl.rows {
			_ = shard.close()
			_ = tbl.close()
			return nil, nil, fmt.Errorf("shard %d rows=%d != %d", i, shard.rows, tbl.rows)
		}
		tbl.shards[i] = shard
		if shard.globalScale != 0 {
			tbl.hasGlobalScale = true
		}
		allNames = append(allNames, shard.consumedNames...)
	}
	return tbl, allNames, nil
}

func openHostPLEShardFromLoc(tensorLoc map[string]*safetensorsFileIndex, base string, rowWidth int) (*hostPLEShard, error) {
	var weightKey string
	var weightIdx *safetensorsFileIndex
	for _, cand := range []string{base + ".weight", base} {
		if idx := tensorLoc[cand]; idx != nil {
			weightKey = cand
			weightIdx = idx
			break
		}
	}
	if weightIdx == nil {
		return nil, errHostPLEUnsupported
	}
	wMeta := weightIdx.tensors[weightKey]

	var scaleKey string
	var scaleIdx *safetensorsFileIndex
	for _, cand := range []string{
		base + ".scales",
		weightKey + ".scale",
		weightKey + "_scale",
		base + ".scale",
		base + "_scale",
	} {
		if idx := tensorLoc[cand]; idx != nil {
			scaleKey = cand
			scaleIdx = idx
			break
		}
	}
	if scaleIdx == nil {
		return nil, errHostPLEUnsupported
	}
	sMeta := scaleIdx.tensors[scaleKey]

	// Must be NVFP4: U32 [rows, rowWidth/8] (or U8 [rows, rowWidth/2]) + U8 [rows, rowWidth/16].
	if len(wMeta.Shape) != 2 || len(sMeta.Shape) != 2 || wMeta.Shape[0] <= 0 || sMeta.Shape[0] != wMeta.Shape[0] {
		return nil, errHostPLEUnsupported
	}
	if strings.ToUpper(sMeta.Dtype) != "U8" || int(sMeta.Shape[1])*16 != rowWidth {
		return nil, errHostPLEUnsupported
	}
	wDtype := strings.ToUpper(wMeta.Dtype)
	weightCols := rowWidth / 8
	switch wDtype {
	case "U32":
		if int(wMeta.Shape[1]) != weightCols {
			return nil, errHostPLEUnsupported
		}
	case "U8":
		if int(wMeta.Shape[1]) != rowWidth/2 {
			return nil, errHostPLEUnsupported
		}
	default:
		return nil, errHostPLEUnsupported
	}

	consumed := []string{weightKey, scaleKey}

	// Optional scalar F32 global scale (raw checkpoint multiplier).
	var globalScale float32
	for _, cand := range []string{
		weightKey + ".global_scale",
		base + ".global_scale",
		weightKey + "_scale_2",
		base + "_scale_2",
		base + ".weight_scale_2",
	} {
		if gsIdx := tensorLoc[cand]; gsIdx != nil {
			gsMeta := gsIdx.tensors[cand]
			val, err := readScalarF32FromFile(gsIdx.path, gsIdx.dataOffset+gsMeta.DataOffsets[0], gsMeta)
			if err != nil {
				return nil, fmt.Errorf("read global_scale %s: %w", cand, err)
			}
			globalScale = val
			consumed = append(consumed, cand)
			break
		}
	}

	wMap, err := openMmapFile(weightIdx.path)
	if err != nil {
		return nil, err
	}
	sMap := wMap
	ownsScale := false
	if scaleIdx.path != weightIdx.path {
		sMap, err = openMmapFile(scaleIdx.path)
		if err != nil {
			_ = wMap.Close()
			return nil, err
		}
		ownsScale = true
	}

	return &hostPLEShard{
		weightMap:     wMap,
		scaleMap:      sMap,
		ownsScaleMap:  ownsScale,
		weightStart:   weightIdx.dataOffset + wMeta.DataOffsets[0],
		scaleStart:    scaleIdx.dataOffset + sMeta.DataOffsets[0],
		rows:          int(wMeta.Shape[0]),
		weightCols:    weightCols,
		scaleCols:     int(sMeta.Shape[1]),
		globalScale:   globalScale,
		consumedNames: consumed,
	}, nil
}

func readScalarF32FromFile(path string, offset int64, meta safetensorsTensorMeta) (float32, error) {
	if strings.ToUpper(meta.Dtype) != "F32" {
		return 0, fmt.Errorf("expected F32 scalar, got %s", meta.Dtype)
	}
	nbytes := meta.DataOffsets[1] - meta.DataOffsets[0]
	if nbytes != 4 {
		return 0, fmt.Errorf("expected 4-byte F32 scalar, got %d bytes", nbytes)
	}
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var buf [4]byte
	if _, err := f.ReadAt(buf[:], offset); err != nil {
		return 0, err
	}
	v := math.Float32frombits(binary.LittleEndian.Uint32(buf[:]))
	if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= 0 {
		return 0, fmt.Errorf("non-positive/non-finite global_scale %v", v)
	}
	return v, nil
}

// lookup gathers only the requested n-gram rows from host mmap'd NVFP4 shards,
// uploads those tiny gathered slices to MLX, and dequantizes on GPU.
func (t *hostPLETable) lookup(globalIDs *mlx.Array) *mlx.Array {
	shape := globalIDs.Shape()
	idsArr := mlx.Astype(globalIDs, mlx.Int32)
	if err := mlx.Eval(idsArr); err != nil {
		panic(fmt.Errorf("qwen4moe: eval host PLE ids: %w", err))
	}
	ids, err := mlx.ToSlice[int32](idsArr)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: read host PLE ids: %w", err))
	}
	return t.lookupIDs(ids, shape)
}

// lookupIDs performs zero-stall host mmap row lookup directly from CPU-computed
// n-gram IDs, avoiding any mid-forward GPU synchronization or GPU->CPU readback.
func (t *hostPLETable) lookupIDs(ids []int32, shape []int) *mlx.Array {

	maxID := len(t.shards) * t.rows
	order := make([]int, len(ids))
	for i, id := range ids {
		if id < 0 || int(id) >= maxID {
			panic(fmt.Sprintf("qwen4moe: PLE row ID %d outside [0,%d)", id, maxID))
		}
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return ids[order[i]] < ids[order[j]]
	})

	weightCols := t.shards[0].weightCols
	scaleCols := t.shards[0].scaleCols
	weights := make([]uint32, len(ids)*weightCols)
	scales := make([]uint8, len(ids)*scaleCols)

	prevID := int32(-1)
	prevOut := -1
	for _, outIdx := range order {
		id := ids[outIdx]
		wDst := weights[outIdx*weightCols : (outIdx+1)*weightCols]
		sDst := scales[outIdx*scaleCols : (outIdx+1)*scaleCols]
		if id == prevID {
			copy(wDst, weights[prevOut*weightCols:(prevOut+1)*weightCols])
			copy(sDst, scales[prevOut*scaleCols:(prevOut+1)*scaleCols])
			continue
		}

		shard := t.shards[int(id)/t.rows]
		row := int64(int(id) % t.rows)
		wRowBytes := int64(weightCols * 4)
		wBytes, err := shard.weightMap.slice(shard.weightStart+row*wRowBytes, shard.weightStart+(row+1)*wRowBytes)
		if err != nil {
			panic(fmt.Errorf("qwen4moe: read PLE weight row %d: %w", id, err))
		}
		for i := 0; i < weightCols; i++ {
			wDst[i] = binary.LittleEndian.Uint32(wBytes[i*4:])
		}
		sRowBytes := int64(scaleCols)
		sBytes, err := shard.scaleMap.slice(shard.scaleStart+row*sRowBytes, shard.scaleStart+(row+1)*sRowBytes)
		if err != nil {
			panic(fmt.Errorf("qwen4moe: read PLE scale row %d: %w", id, err))
		}
		copy(sDst, sBytes)

		prevID = id
		prevOut = outIdx
	}

	wShape := append(append([]int(nil), shape...), weightCols)
	sShape := append(append([]int(nil), shape...), scaleCols)
	wArr, err := mlx.FromSlice(weights, wShape, mlx.Uint32)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: upload PLE weights: %w", err))
	}
	sArr, err := mlx.FromSlice(scales, sShape, mlx.Uint8)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: upload PLE scales: %w", err))
	}

	out := mlx.Dequantize(wArr, sArr, nil, mlx.OptInt(16), mlx.OptInt(4), mlx.QuantizationModeNvfp4, nil, mlx.OptDtype(mlx.Bfloat16))
	if t.hasGlobalScale {
		gsVals := make([]float32, len(ids))
		for i, id := range ids {
			v := t.shards[int(id)/t.rows].globalScale
			if v == 0 {
				v = 1.0
			}
			gsVals[i] = v
		}
		gsShape := append(append([]int(nil), shape...), 1)
		gsArr, err := mlx.FromSlice(gsVals, gsShape, mlx.Float32)
		if err != nil {
			panic(fmt.Errorf("qwen4moe: upload PLE global scale: %w", err))
		}
		out = mlx.Multiply(out, mlx.Astype(gsArr, out.Dtype()))
	}
	return out
}
