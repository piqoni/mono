package qwen4moe

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
	"github.com/tmc/mlx-go/mlx/fast"
)

var (
	qsaCompileOnce sync.Once
	qsaOutGateComp *mlxcompile.Compiled
)

func getCompiledQSAOutGate() *mlxcompile.Compiled {
	qsaCompileOnce.Do(func() {
		qsaOutGateComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			out, gate := in[0], in[1]
			return []*mlx.Array{mlx.Multiply(out, mlx.Sigmoid(gate))}, nil
		}, mlxcompile.WithShapeless(true))
	})
	return qsaOutGateComp
}

// ropeConstants holds load-time precomputed MRoPE selector and inverse frequencies
// so every decode token avoids math.Pow and host-to-GPU uploads.
type ropeConstants struct {
	invFreq  *mlx.Array // [1, 1, 1, half] float32
	selector *mlx.Array // [half] int32
}

func newRopeConstants(cfg *Config) *ropeConstants {
	half := int(cfg.RopeDim) / 2
	selector := make([]int32, half)
	sections := cfg.RopeParameters.MRoPESection
	if len(sections) == 3 && cfg.RopeParameters.MRoPEInterleaved {
		for ch := int32(1); ch <= 2; ch++ {
			limit := int(sections[ch]) * 3
			if limit > half {
				limit = half
			}
			for i := int(ch); i < limit; i += 3 {
				selector[i] = ch
			}
		}
	}
	invFreq := make([]float32, half)
	theta := float64(cfg.RopeParameters.RopeTheta)
	ropeDimF := float64(cfg.RopeDim)
	for i := range invFreq {
		invFreq[i] = float32(1.0 / math.Pow(theta, float64(2*i)/ropeDimF))
	}
	return &ropeConstants{
		invFreq:  mustFromSliceFloat32(invFreq, 1, 1, 1, half),
		selector: mustFromSliceInt32(selector, half),
	}
}

type fullAttention struct {
	packedQKV *packedLinear // fused q_proj + k_proj + v_proj when compatible
	qProj     *linearLayer
	kProj     *linearLayer
	vProj     *linearLayer
	oProj     *linearLayer
	qNorm     *zeroCenteredRMSNorm
	kNorm     *zeroCenteredRMSNorm
	indexer   *attentionIndexer

	// Precomputed constants for sparse indexer scoring.
	zeroF32    *mlx.Array
	invSqrtIdx *mlx.Array
}

type attentionIndexer struct {
	qkProj *linearLayer
	qNorm  *zeroCenteredRMSNorm
	kNorm  *zeroCenteredRMSNorm
}

func loadFullAttention(cfg *Config, tensors map[string]*mlx.Array, prefix string) (*fullAttention, error) {
	hidden := int(cfg.HiddenSize)
	qProj, err := loadLinear(cfg, tensors, prefix+".q_proj", hidden)
	if err != nil {
		return nil, err
	}
	kProj, err := loadLinear(cfg, tensors, prefix+".k_proj", hidden)
	if err != nil {
		return nil, err
	}
	vProj, err := loadLinear(cfg, tensors, prefix+".v_proj", hidden)
	if err != nil {
		return nil, err
	}
	oProj, err := loadLinear(cfg, tensors, prefix+".o_proj", int(cfg.NumAttentionHeads*cfg.HeadDim))
	if err != nil {
		return nil, err
	}
	qNorm, err := loadZeroCenteredNorm(tensors, prefix+".q_norm", cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	kNorm, err := loadZeroCenteredNorm(tensors, prefix+".k_norm", cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}

	idxQK, err := loadLinear(cfg, tensors, prefix+".indexer.index_qk_proj", hidden)
	if err != nil {
		return nil, err
	}
	idxQNorm, err := loadZeroCenteredNorm(tensors, prefix+".indexer.q_layernorm", cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	idxKNorm, err := loadZeroCenteredNorm(tensors, prefix+".indexer.k_layernorm", cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}

	fa := &fullAttention{
		oProj:      oProj,
		qNorm:      qNorm,
		kNorm:      kNorm,
		zeroF32:    mustScalarFloat32(0),
		invSqrtIdx: mustScalarFloat32(float32(1.0 / math.Sqrt(float64(cfg.IndexerHeadDim)))),
		indexer: &attentionIndexer{
			qkProj: idxQK,
			qNorm:  idxQNorm,
			kNorm:  idxKNorm,
		},
	}
	if packed := packLinears(qProj, kProj, vProj); packed != nil {
		fa.packedQKV = packed
	} else {
		fa.qProj = qProj
		fa.kProj = kProj
		fa.vProj = vProj
	}
	return fa, nil
}

func (a *fullAttention) Forward(ctx context.Context, x *mlx.Array, cache *layerCache, rope ropeTables, offset int, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	nHeads := int(cfg.NumAttentionHeads)
	nKV := int(cfg.NumKeyValueHeads)
	headDim := int(cfg.HeadDim)

	var qRaw, kRaw, vRaw *mlx.Array
	if a.packedQKV != nil {
		parts := a.packedQKV.ForwardSplit(x)
		qRaw, kRaw, vRaw = parts[0], parts[1], parts[2]
	} else {
		qRaw = a.qProj.Forward(x)
		kRaw = a.kProj.Forward(x)
		vRaw = a.vProj.Forward(x)
	}

	qg := mlx.Reshape(qRaw, B, L, nHeads, headDim*2)
	q := mlx.Slice(qg, []int{0, 0, 0, 0}, []int{B, L, nHeads, headDim}, []int{1, 1, 1, 1})
	gate := mlx.Slice(qg, []int{0, 0, 0, headDim}, []int{B, L, nHeads, headDim * 2}, []int{1, 1, 1, 1})
	gate = mlx.Reshape(gate, B, L, nHeads*headDim)

	k := mlx.Reshape(kRaw, B, L, nKV, headDim)
	v := mlx.Reshape(vRaw, B, L, nKV, headDim)

	q = a.qNorm.Forward(q)
	k = a.kNorm.Forward(k)

	q = mlx.TransposeAxes(q, 0, 2, 1, 3)
	k = mlx.TransposeAxes(k, 0, 2, 1, 3)
	v = mlx.TransposeAxes(v, 0, 2, 1, 3)

	q = fast.Rope(q, &fast.RopeOptions{
		Dims:        cfg.RopeDim,
		Traditional: false,
		Base:        &cfg.RopeParameters.RopeTheta,
		Scale:       1.0,
		Offset:      int32(offset),
	})
	k = fast.Rope(k, &fast.RopeOptions{
		Dims:        cfg.RopeDim,
		Traditional: false,
		Base:        &cfg.RopeParameters.RopeTheta,
		Scale:       1.0,
		Offset:      int32(offset),
	})

	needIndexQ := cache == nil || cache.kvOffset+L > int(cfg.IndexerBudget)
	indexQ, rawIndexK := a.indexer.Forward(x, offset, needIndexQ, cfg)

	kHist, vHist := k, v
	var compressedIndexK *mlx.Array
	if cache != nil {
		kHist, vHist = cache.updateMainKV(k, v)
		compressedIndexK = cache.updateIndexer(rawIndexK, rope.positions, a.indexer, rope.rc, cfg)
	}

	keyLen := kHist.Shape()[2]
	var out *mlx.Array
	if compressedIndexK == nil || keyLen <= int(cfg.IndexerBudget) {
		maskMode := ""
		if L > 1 {
			maskMode = "causal"
		}
		var err error
		out, err = fast.ScaledDotProductAttention(q, kHist, vHist, cfg.Scale, maskMode, nil, nil, nil)
		if err != nil {
			panic(fmt.Errorf("qwen4moe: dense SDPA: %w", err))
		}
	} else {
		// Sparse block-compressed QSA path (active when total sequence exceeds indexer_budget).
		scores := mlx.Matmul(
			mlx.Astype(indexQ, mlx.Float32),
			mlx.TransposeAxes(mlx.Astype(compressedIndexK, mlx.Float32), 0, 1, 3, 2),
		)
		reluScores := mlx.Maximum(scores, a.zeroF32)
		scores = mlx.Multiply(mlx.SumAxis(reluScores, 1, false), a.invSqrtIdx)

		blocks, queryEnds := qsaLogicalBlocks(scores, B, L, offset, keyLen, cfg)
		out = qsaSparseAttention(q, kHist, vHist, blocks, queryEnds, int(cfg.IndexerCompressRatio), cfg.Scale)
	}

	out = mlx.Reshape(mlx.TransposeAxes(out, 0, 2, 1, 3), B, L, nHeads*headDim)
	if gated := sigmoidGateMetal(out, gate, B, L, nHeads*headDim); gated != nil {
		out = gated
	} else if useSubgraphCompile() {
		if res, err := getCompiledQSAOutGate().Compute(ctx, out, gate); err == nil && len(res) == 1 {
			out = res[0]
		} else {
			out = mlx.Multiply(out, mlx.Sigmoid(gate))
		}
	} else {
		out = mlx.Multiply(out, mlx.Sigmoid(gate))
	}
	return a.oProj.Forward(out)
}

func (a *attentionIndexer) Forward(x *mlx.Array, offset int, needQ bool, cfg *Config) (*mlx.Array, *mlx.Array) {
	s := x.Shape()
	B, L := s[0], s[1]
	idxHeads := int(cfg.IndexerNumHeads)
	idxKV := int(cfg.IndexerKVHeads)
	idxDim := int(cfg.IndexerHeadDim)

	proj := a.qkProj.Forward(x)
	split := idxHeads * idxDim
	total := (idxHeads + idxKV) * idxDim

	var q *mlx.Array
	if needQ {
		q = mlx.Slice(proj, []int{0, 0, 0}, []int{B, L, split}, []int{1, 1, 1})
		q = mlx.Reshape(q, B, L, idxHeads, idxDim)
		q = a.qNorm.Forward(q)
		q = fast.Rope(mlx.TransposeAxes(q, 0, 2, 1, 3), &fast.RopeOptions{
			Dims:        cfg.RopeDim,
			Traditional: false,
			Base:        &cfg.RopeParameters.RopeTheta,
			Scale:       1.0,
			Offset:      int32(offset),
		})
	}

	// Keep raw K un-normalized and un-rotated in cache; compression averages in FP32
	// before applying k_layernorm and rotating at each block's first position.
	k := mlx.Slice(proj, []int{0, 0, split}, []int{B, L, total}, []int{1, 1, 1})
	k = mlx.TransposeAxes(mlx.Reshape(k, B, L, idxKV, idxDim), 0, 2, 1, 3)
	return q, k
}

// Partial interleaved MRoPE ---------------------------------------------------

type ropeTables struct {
	rc        *ropeConstants
	positions *mlx.Array // [B, 1, L, 3] int32
}

func newRopeTables(rc *ropeConstants, _ *Config, B, L, offset int, _ mlx.Dtype) ropeTables {
	// Text-only inference uses fused fast.Rope directly for Q/K/indexQ (all 3 MRoPE
	// channels equal offset+i), so we only build the tiny [B, 1, L, 3] positions
	// array needed by the QSA sparse indexer cache.
	var positions *mlx.Array
	if B == 1 && L == 1 {
		p := int32(offset)
		positions = mustFromSliceInt32([]int32{p, p, p}, 1, 1, 1, 3)
	} else {
		pos := make([]int32, B*L*3)
		for b := 0; b < B; b++ {
			for i := 0; i < L; i++ {
				p := int32(offset + i)
				base := (b*L + i) * 3
				pos[base] = p
				pos[base+1] = p
				pos[base+2] = p
			}
		}
		positions = mustFromSliceInt32(pos, B, 1, L, 3)
	}
	return ropeTables{rc: rc, positions: positions}
}

func qsaRopeCosSin(rc *ropeConstants, cfg *Config, positions *mlx.Array, dtype mlx.Dtype) (cos, sin *mlx.Array) {
	if rc == nil {
		rc = newRopeConstants(cfg)
	}
	selected := mlx.Astype(mlx.TakeAxis(positions, rc.selector, 3), mlx.Float32)
	angles := mlx.Multiply(selected, rc.invFreq)
	emb := mlx.Tile(angles, []int{1, 1, 1, 2})
	return mlx.Astype(mlx.Cos(emb), dtype), mlx.Astype(mlx.Sin(emb), dtype)
}

func applyQwenRoPE(x, cos, sin *mlx.Array, ropeDim int) *mlx.Array {
	s := x.Shape()
	B, H, L, headDim := s[0], s[1], s[2], s[3]
	rot := mlx.Slice(x, []int{0, 0, 0, 0}, []int{B, H, L, ropeDim}, []int{1, 1, 1, 1})
	half := ropeDim / 2
	left := mlx.Slice(rot, []int{0, 0, 0, 0}, []int{B, H, L, half}, []int{1, 1, 1, 1})
	right := mlx.Slice(rot, []int{0, 0, 0, half}, []int{B, H, L, ropeDim}, []int{1, 1, 1, 1})
	rotated := mustConcatAxis([]*mlx.Array{mlx.Negative(right), left}, -1)

	c, sn := cos, sin
	if c.Dtype() != x.Dtype() {
		c = mlx.Astype(c, x.Dtype())
		sn = mlx.Astype(sn, x.Dtype())
	}
	out := mlx.Add(mlx.Multiply(rot, c), mlx.Multiply(rotated, sn))
	if ropeDim == headDim {
		return out
	}
	pass := mlx.Slice(x, []int{0, 0, 0, ropeDim}, []int{B, H, L, headDim}, []int{1, 1, 1, 1})
	return mustConcatAxis([]*mlx.Array{out, pass}, -1)
}

// Sparse block indexer compression & attention --------------------------------

func qsaCompressedKeys(rawKeys, positions *mlx.Array, indexer *attentionIndexer, rc *ropeConstants, cfg *Config) *mlx.Array {
	ratio := int(cfg.IndexerCompressRatio)
	rs := rawKeys.Shape()
	B, H, total, D := rs[0], rs[1], rs[2], rs[3]
	groups := total / ratio
	complete := groups * ratio

	rawKeys = mlx.Slice(rawKeys, []int{0, 0, 0, 0}, []int{B, H, complete, D}, []int{1, 1, 1, 1})
	rawKeys = mlx.Reshape(rawKeys, B, H, groups, ratio, D)
	pooled := mlx.Astype(mlx.MeanAxis(mlx.Astype(rawKeys, mlx.Float32), 3, false), rawKeys.Dtype())
	pooled = indexer.kNorm.Forward(pooled)

	ps := positions.Shape()
	positions = mlx.Slice(positions, []int{0, 0, 0, 0}, []int{ps[0], ps[1], complete, 3}, []int{1, 1, 1, 1})
	positions = mlx.Reshape(positions, ps[0], ps[1], groups, ratio, 3)
	firstPos := mlx.SqueezeAxis(mlx.Slice(positions, []int{0, 0, 0, 0, 0}, []int{ps[0], ps[1], groups, 1, 3}, []int{1, 1, 1, 1, 1}), 3)
	cos, sin := qsaRopeCosSin(rc, cfg, firstPos, pooled.Dtype())
	return applyQwenRoPE(pooled, cos, sin, int(cfg.RopeDim))
}

func qsaLogicalBlocks(scores *mlx.Array, B, L, offset, keyLen int, cfg *Config) (selected, queryEnds *mlx.Array) {
	ratio := int(cfg.IndexerCompressRatio)
	budget := int(cfg.IndexerBudget)
	blocks := keyLen / ratio
	blockIDs := mlx.Reshape(mlx.Arange(0, float64(blocks), 1, mlx.Int32), 1, 1, blocks)

	vis := make([]int32, B*L)
	for b := 0; b < B; b++ {
		for i := 0; i < L; i++ {
			vis[b*L+i] = int32(offset + i + 1)
		}
	}
	visibleTokens := mustFromSliceInt32(vis, B, L, 1)
	visibleBlocks := mlx.FloorDivide(visibleTokens, mlx.ScalarInt32(int32(ratio)))
	queryEnds = mlx.Reshape(visibleTokens, B, L)

	selectedCount := budget / ratio
	if blocks < selectedCount {
		selectedCount = blocks
	}
	blockValid := mlx.Less(blockIDs, visibleBlocks)
	if blocks > selectedCount {
		negMax := mustScalarAs(-float32(math.MaxFloat32), scores.Dtype())
		masked := mlx.Where(blockValid, scores, negMax)
		part := mlx.ArgpartitionAxis(mlx.Negative(masked), int32(selectedCount-1), -1)
		selected = mlx.Slice(part, []int{0, 0, 0}, []int{B, L, selectedCount}, []int{1, 1, 1})
	} else {
		selected = mlx.Tile(blockIDs, []int{B, L, 1})
	}
	selValid := mlx.Less(selected, visibleBlocks)
	selected = mlx.Astype(mlx.Where(selValid, selected, mlx.ScalarInt32(-1)), mlx.Int32)
	return selected, queryEnds
}

// qsaSparseAttention attends each query to its selected compressed blocks plus
// its incomplete causal tail block. Large prefills chunk along L so peak memory
// stays bounded on Apple Silicon unified memory.
func qsaSparseAttention(q, k, v, blockIndices, queryEnds *mlx.Array, blockSize int, scale float32) *mlx.Array {
	qs := q.Shape()
	B, qH, L, D := qs[0], qs[1], qs[2], qs[3]
	const maxQueryChunk = 64
	if L <= maxQueryChunk {
		return qsaSparseAttentionChunk(q, k, v, blockIndices, queryEnds, blockSize, scale)
	}
	topK := blockIndices.Shape()[2]
	var chunks []*mlx.Array
	for start := 0; start < L; start += maxQueryChunk {
		end := start + maxQueryChunk
		if end > L {
			end = L
		}
		qC := mlx.Slice(q, []int{0, 0, start, 0}, []int{B, qH, end, D}, []int{1, 1, 1, 1})
		bC := mlx.Slice(blockIndices, []int{0, start, 0}, []int{B, end, topK}, []int{1, 1, 1})
		eC := mlx.Slice(queryEnds, []int{0, start}, []int{B, end}, []int{1, 1})
		chunks = append(chunks, qsaSparseAttentionChunk(qC, k, v, bC, eC, blockSize, scale))
	}
	return mustConcatAxis(chunks, 2)
}

func qsaSparseAttentionChunk(q, k, v, blockIndices, queryEnds *mlx.Array, blockSize int, scale float32) *mlx.Array {
	outDtype := q.Dtype()
	qs := q.Shape()
	B, qH, L, D := qs[0], qs[1], qs[2], qs[3]
	ks := k.Shape()
	kvH, keyLen := ks[1], ks[2]
	topK := blockIndices.Shape()[2]
	repeats := qH / kvH

	bsArr := mlx.ScalarInt32(int32(blockSize))
	offsets := mlx.Reshape(mlx.Arange(0, float64(blockSize), 1, mlx.Int32), 1, 1, 1, blockSize)
	indices := mlx.Add(mlx.Multiply(mlx.ExpandDims(blockIndices, -1), bsArr), offsets)

	validBlocks := mlx.ExpandDims(mlx.Greater(blockIndices, mlx.ScalarInt32(-1)), -1)
	queryLimit := mlx.ExpandDims(mlx.ExpandDims(queryEnds, -1), -1)
	keyLimit := mlx.ScalarInt32(int32(keyLen))
	valid := mlx.LogicalAnd(validBlocks, mlx.Less(indices, queryLimit))
	valid = mlx.LogicalAnd(valid, mlx.Less(indices, keyLimit))
	indices = mlx.Reshape(indices, B, L, topK*blockSize)
	valid = mlx.Reshape(valid, B, L, topK*blockSize)

	tailWidth := blockSize - 1
	if tailWidth > 0 {
		tailOffsets := mlx.Reshape(mlx.Arange(0, float64(tailWidth), 1, mlx.Int32), 1, 1, tailWidth)
		tailStart := mlx.Multiply(mlx.ExpandDims(mlx.FloorDivide(queryEnds, bsArr), -1), bsArr)
		tail := mlx.Add(tailStart, tailOffsets)
		tailValid := mlx.LogicalAnd(mlx.Less(tail, mlx.ExpandDims(queryEnds, -1)), mlx.Less(tail, keyLimit))
		indices = mustConcatAxis([]*mlx.Array{indices, tail}, -1)
		valid = mustConcatAxis([]*mlx.Array{valid, tailValid}, -1)
	}

	indices = mlx.Astype(mlx.Where(valid, indices, mlx.ScalarInt32(0)), mlx.Int32)

	batchOffsets := make([]int32, B)
	for b := 0; b < B; b++ {
		batchOffsets[b] = int32(b * keyLen)
	}
	logical := mlx.Add(indices, mustFromSliceInt32(batchOffsets, B, 1, 1))

	gather := func(hist *mlx.Array) *mlx.Array {
		flat := mlx.Reshape(mlx.TransposeAxes(hist, 1, 0, 2, 3), kvH, B*keyLen, D)
		return mlx.TransposeAxes(mlx.TakeAxis(flat, logical, 1), 1, 0, 2, 3, 4)
	}
	selK := gather(k)
	selV := gather(v)

	qr := mlx.Reshape(q, B, kvH, repeats, L, 1, D)
	kr := mlx.TransposeAxes(mlx.ExpandDims(selK, 2), 0, 1, 2, 3, 5, 4)
	scores := mlx.SqueezeAxis(mlx.Matmul(mlx.Astype(qr, mlx.Float32), mlx.Astype(kr, mlx.Float32)), 4)
	scores = mlx.Multiply(scores, mustScalarFloat32(scale))

	mask := mlx.ExpandDims(mlx.ExpandDims(valid, 1), 1)
	negMax := mustScalarFloat32(-float32(math.MaxFloat32))
	scores = mlx.Where(mask, scores, negMax)
	probs := mlx.SoftmaxAxis(scores, -1, true)

	vr := mlx.ExpandDims(mlx.Astype(selV, mlx.Float32), 2)
	out := mlx.SqueezeAxis(mlx.Matmul(mlx.ExpandDims(probs, 4), vr), 4)
	return mlx.Astype(mlx.Reshape(out, B, qH, L, D), outDtype)
}
