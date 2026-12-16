package qwen4moe

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
)

// PLE (Engram) is Qwen4's n-gram embedding module attached to layers listed in
// ple_layer_ids. Its logical embedding table is split across split_ngram_parts shards.
type PLE struct {
	convWeight *mlx.Array // [hcCount*hidden, pleConvKernel, 1]
	convGroups int32
	convDilate int32

	keyProj   *linearLayer
	valueProj *linearLayer
	normConv  *streamRMSNorm
	normKey   *streamRMSNorm
	normQuery *streamRMSNorm

	headOffsets      *mlx.Array // int64 [numHeads]
	multiplierScales []*mlx.Array
	headModuli       []*mlx.Array
	eosBoundary      *mlx.Array

	// Precomputed CPU hash constants for zero-stall host PLE lookup.
	multCPU    []int64
	offsetsCPU []int64
	moduliCPU  []int64

	// Precomputed scalar constants (zero per-token host uploads).
	invSqrtH *mlx.Array
	gateEps  *mlx.Array

	shards        []*embeddingLayer
	shardRows     int64
	shardRowsArr  *mlx.Array
	zeroIDArr     *mlx.Array
	shardIdxArrs  []*mlx.Array
	hostEmbedding *hostPLETable
}

var (
	pleGateOnce sync.Once
	pleGateComp *mlxcompile.Compiled
)

func getCompiledPLEGate() *mlxcompile.Compiled {
	pleGateOnce.Do(func() {
		pleGateComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			key, query, invSqrtH, eps, valProj := in[0], in[1], in[2], in[3], in[4]
			gate := mlx.Multiply(mlx.SumAxis(mlx.Multiply(key, query), -1, false), invSqrtH)
			gate = mlx.Multiply(mlx.Sqrt(mlx.Maximum(mlx.Abs(gate), eps)), mlx.Sign(gate))
			gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)
			value := mlx.Multiply(gate, mlx.ExpandDims(valProj, 2))
			return []*mlx.Array{value}, nil
		}, mlxcompile.WithShapeless(true))
	})
	return pleGateComp
}

func loadPLE(cfg *Config, tensors map[string]*mlx.Array, prefix string, hostTable *hostPLETable) (*PLE, error) {
	streamDim := int(cfg.HCCount * cfg.HiddenSize)
	hidden := int(cfg.HiddenSize)

	convW, err := requiredArray(tensors, prefix+".conv1d.weight", prefix+".conv1d")
	if err != nil {
		return nil, err
	}
	cs := convW.Shape()
	if len(cs) != 3 || cs[1] != 1 || cs[2] != int(cfg.PLEConvKernelSize) {
		return nil, fmt.Errorf("%s.conv1d.weight shape %v, want [%d, 1, %d]", prefix, cs, streamDim, cfg.PLEConvKernelSize)
	}
	convW = mlx.TransposeAxes(convW, 0, 2, 1)

	keyProj, err := loadLinear(cfg, tensors, prefix+".key_proj", hidden)
	if err != nil {
		return nil, err
	}
	valProj, err := loadLinear(cfg, tensors, prefix+".value_proj", hidden)
	if err != nil {
		return nil, err
	}
	normConv, err := loadStreamNorm(tensors, prefix+".norm_conv", cfg)
	if err != nil {
		return nil, err
	}
	normKey, err := loadStreamNorm(tensors, prefix+".norm_key", cfg)
	if err != nil {
		return nil, err
	}
	normQuery, err := loadStreamNorm(tensors, prefix+".norm_query", cfg)
	if err != nil {
		return nil, err
	}

	layerMult, err := requiredArray(tensors, prefix+".ple_embedding.layer_multipliers")
	if err != nil {
		return nil, err
	}
	headOffsets, err := requiredArray(tensors, prefix+".ple_embedding.ngram_heads_offsets")
	if err != nil {
		return nil, err
	}
	headVocabSizes, err := requiredArray(tensors, prefix+".ple_embedding.ngram_heads_vocab_sizes")
	if err != nil {
		return nil, err
	}

	layerMult = mlx.Astype(layerMult, mlx.Int64)
	headOffsets = mlx.Astype(headOffsets, mlx.Int64)
	headVocabSizes = mlx.Astype(headVocabSizes, mlx.Int64)

	numHeads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	perHeadDim := 0
	if numHeads > 0 && hidden%numHeads == 0 {
		perHeadDim = hidden / numHeads
	}

	var shards []*embeddingLayer
	var shardRows int64
	var multCPU, offsetsCPU, moduliCPU []int64

	if hostTable != nil {
		shardRows = int64(hostTable.rows)
		// Extract tiny hash constant tables onto CPU once at load for zero-stall hashing.
		if err := mlx.Eval(layerMult, headOffsets, headVocabSizes); err == nil {
			if m, err := mlx.ToSlice[int64](layerMult); err == nil && len(m) >= int(cfg.NGramSize) {
				if o, err := mlx.ToSlice[int64](headOffsets); err == nil && len(o) >= numHeads {
					if v, err := mlx.ToSlice[int64](headVocabSizes); err == nil && len(v) >= numHeads {
						multCPU, offsetsCPU, moduliCPU = m, o, v
					}
				}
			}
		}
	} else {
		shards = make([]*embeddingLayer, cfg.SplitNGramParts)
		for i := 0; i < int(cfg.SplitNGramParts); i++ {
			path := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d", prefix, i)
			emb, err := loadEmbedding(cfg, tensors, path, perHeadDim)
			if err != nil {
				return nil, err
			}
			if i == 0 {
				shardRows = int64(emb.numRows)
			} else if int64(emb.numRows) != shardRows {
				return nil, fmt.Errorf("%s has %d rows, want %d", path, emb.numRows, shardRows)
			}
			shards[i] = emb
		}
	}

	multScales := make([]*mlx.Array, cfg.NGramSize)
	for k := 0; k < int(cfg.NGramSize); k++ {
		multScales[k] = mlx.TakeAxis(layerMult, mlx.ScalarInt32(int32(k)), 0)
	}
	headModuli := make([]*mlx.Array, numHeads)
	for h := 0; h < numHeads; h++ {
		headModuli[h] = mlx.TakeAxis(headVocabSizes, mlx.ScalarInt32(int32(h)), 0)
	}

	var shardRowsArr, zeroIDArr *mlx.Array
	var shardIdxArrs []*mlx.Array
	if len(shards) > 0 {
		shardRowsArr = mustScalarInt64(shardRows)
		zeroIDArr = mustScalarInt64(0)
		shardIdxArrs = make([]*mlx.Array, len(shards))
		for i := range shards {
			shardIdxArrs[i] = mustScalarInt64(int64(i))
		}
	}

	actDtype := normKey.weight.Dtype()
	return &PLE{
		convWeight:       convW,
		convGroups:       int32(streamDim),
		convDilate:       cfg.NGramSize,
		keyProj:          keyProj,
		valueProj:        valProj,
		normConv:         normConv,
		normKey:          normKey,
		normQuery:        normQuery,
		headOffsets:      headOffsets,
		multiplierScales: multScales,
		headModuli:       headModuli,
		eosBoundary:      mustScalarInt64(cfg.EOSTokenID),
		multCPU:          multCPU,
		offsetsCPU:       offsetsCPU,
		moduliCPU:        moduliCPU,
		invSqrtH:         mustScalarAs(float32(1.0/math.Sqrt(float64(hidden))), actDtype),
		gateEps:          mustScalarAs(1e-6, actDtype),
		shards:           shards,
		shardRows:        shardRows,
		shardRowsArr:     shardRowsArr,
		zeroIDArr:        zeroIDArr,
		shardIdxArrs:     shardIdxArrs,
		hostEmbedding:    hostTable,
	}, nil
}

// computePLEHashesCPU computes exact n-gram XOR hashes on CPU with EOS boundary
// masking, returning [B*L*numHeads] int32 global IDs and updating hist in place.
func computePLEHashesCPU(tokens []int32, hist []int64, B, L, ngramSize, headsPerNGram int, eos int64, mult, offsets, moduli []int64) []int32 {
	histW := ngramSize - 1
	numHeads := histW * headsPerNGram
	out := make([]int32, B*L*numHeads)
	shifts := make([]int64, ngramSize)
	joined := make([]int64, histW+L)

	for b := 0; b < B; b++ {
		hOff := b * histW
		tOff := b * L
		copy(joined[:histW], hist[hOff:hOff+histW])
		for t := 0; t < L; t++ {
			joined[histW+t] = int64(tokens[tOff+t])
		}

		for t := 0; t < L; t++ {
			base := histW + t
			shifts[0] = joined[base]
			for k := 1; k < ngramSize; k++ {
				val := joined[base-k]
				for prev := 1; prev <= k; prev++ {
					if joined[base-prev] == eos {
						val = eos
						break
					}
				}
				shifts[k] = val
			}

			outBase := (b*L + t) * numHeads
			head := 0
			for ngram := 2; ngram <= ngramSize; ngram++ {
				mix := shifts[0] * mult[0]
				for k := 1; k < ngram; k++ {
					mix ^= shifts[k] * mult[k]
				}
				for h := 0; h < headsPerNGram; h++ {
					mod := moduli[head]
					rem := mix % mod
					if rem < 0 {
						rem += mod
					}
					out[outBase+head] = int32(rem + offsets[head])
					head++
				}
			}
		}

		// Advance rolling token history to trailing histW tokens.
		copy(hist[hOff:hOff+histW], joined[L:L+histW])
	}
	return out
}

func (p *PLE) hashes(inputIDs, history *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	tokens := mlx.Astype(inputIDs, mlx.Int64)
	B := tokens.Shape()[0]
	L := tokens.Shape()[1]
	joined := mustConcatAxis([]*mlx.Array{history, tokens}, 1)

	ngramSize := int(cfg.NGramSize)
	shifts := make([]*mlx.Array, ngramSize)
	for k := 0; k < ngramSize; k++ {
		start := ngramSize - 1 - k
		shifts[k] = mlx.Slice(joined, []int{0, start}, []int{B, start + L}, []int{1, 1})
		for prev := 1; prev <= k; prev++ {
			bStart := ngramSize - 1 - prev
			boundary := mlx.Slice(joined, []int{0, bStart}, []int{B, bStart + L}, []int{1, 1})
			shifts[k] = mlx.Where(mlx.Equal(boundary, p.eosBoundary), p.eosBoundary, shifts[k])
		}
	}

	numHeads := (ngramSize - 1) * int(cfg.HeadsPerNGram)
	hashes := make([]*mlx.Array, 0, numHeads)
	head := 0
	for ngram := 2; ngram <= ngramSize; ngram++ {
		mix := mlx.Multiply(shifts[0], p.multiplierScales[0])
		for k := 1; k < ngram; k++ {
			mix = mlx.BitwiseXor(mix, mlx.Multiply(shifts[k], p.multiplierScales[k]))
		}
		for h := 0; h < int(cfg.HeadsPerNGram); h++ {
			hashes = append(hashes, mlx.Remainder(mix, p.headModuli[head]))
			head++
		}
	}
	return mlx.Add(mlx.StackAxis(2, hashes...), p.headOffsets), tokens
}

func (p *PLE) lookup(globalIDs *mlx.Array) *mlx.Array {
	if p.hostEmbedding != nil {
		return p.hostEmbedding.lookup(globalIDs)
	}
	shardIDs := mlx.FloorDivide(globalIDs, p.shardRowsArr)
	localIDs := mlx.Remainder(globalIDs, p.shardRowsArr)

	var result *mlx.Array
	for i, shard := range p.shards {
		mask := mlx.Equal(shardIDs, p.shardIdxArrs[i])
		indices := mlx.Astype(mlx.Where(mask, localIDs, p.zeroIDArr), mlx.Int32)
		vals := shard.Forward(indices)
		vals = mlx.Multiply(vals, mlx.Astype(mlx.ExpandDims(mask, -1), vals.Dtype()))
		if result == nil {
			result = vals
		} else {
			result = mlx.Add(result, vals)
		}
	}
	return result
}

type plePrefetchResult struct {
	gathered     gatheredPLERows
	tokWindowCPU []int64
}

// startHostPrefetch computes n-gram hashes and starts gathering host-mmap NVFP4 rows
// on a background goroutine (pure Go, zero MLX calls) so disk/cache I/O overlaps
// with earlier transformer layers.
func (p *PLE) startHostPrefetch(inputIDsCPU []int32, B, L int, cache *layerCache, cfg *Config, captureSpec bool) <-chan plePrefetchResult {
	if p == nil || p.hostEmbedding == nil || len(p.multCPU) == 0 || len(inputIDsCPU) != B*L {
		return nil
	}
	var hist []int64
	if cache != nil {
		hist = cache.getPLETokenHistoryCPU(B)
	} else {
		hist = make([]int64, B*int(cfg.NGramSize-1))
		for i := range hist {
			hist[i] = cfg.EOSTokenID
		}
	}
	var tokWindowCPU []int64
	if captureSpec && L > 1 && cache != nil {
		histW := int(cfg.NGramSize - 1)
		tokWindowCPU = make([]int64, B*(histW+L))
		histCopy := append([]int64(nil), hist...)
		for b := 0; b < B; b++ {
			copy(tokWindowCPU[b*(histW+L):b*(histW+L)+histW], hist[b*histW:(b+1)*histW])
			for t := 0; t < L; t++ {
				tokWindowCPU[b*(histW+L)+histW+t] = int64(inputIDsCPU[b*L+t])
			}
		}
		hist = histCopy
	}
	numHeads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	ids := computePLEHashesCPU(
		inputIDsCPU, hist, B, L,
		int(cfg.NGramSize), int(cfg.HeadsPerNGram),
		cfg.EOSTokenID, p.multCPU, p.offsetsCPU, p.moduliCPU,
	)
	ch := make(chan plePrefetchResult, 1)
	go func() {
		g := p.hostEmbedding.gatherRows(ids, []int{B, L, numHeads})
		ch <- plePrefetchResult{gathered: g, tokWindowCPU: tokWindowCPU}
	}()
	return ch
}

func (p *PLE) Forward(ctx context.Context, hidden, inputIDs *mlx.Array, inputIDsCPU []int32, prefetched <-chan plePrefetchResult, cache *layerCache, cfg *Config, captureSpec bool) *mlx.Array {
	s := hidden.Shape()
	B, L := s[0], s[1]
	hc := int(cfg.HCCount)
	H := int(cfg.HiddenSize)
	streams := mlx.Reshape(hidden, B, L, hc, H)

	var emb *mlx.Array
	var tokens64 *mlx.Array
	var tokWindowGPU *mlx.Array
	var tokWindowCPU []int64
	usedCPUHash := false

	if prefetched != nil {
		res := <-prefetched
		tokWindowCPU = res.tokWindowCPU
		emb = mlx.Reshape(p.hostEmbedding.uploadGathered(res.gathered), B, L, H)
		usedCPUHash = true
	} else if p.hostEmbedding != nil && len(p.multCPU) > 0 && len(inputIDsCPU) == B*L {
		var hist []int64
		if cache != nil {
			hist = cache.getPLETokenHistoryCPU(B)
		} else {
			hist = make([]int64, B*int(cfg.NGramSize-1))
			for i := range hist {
				hist[i] = cfg.EOSTokenID
			}
		}
		if captureSpec && L > 1 && cache != nil {
			// Preserve [hist | inputIDs] window without mutating cache.pleTokenHistCPU yet.
			histW := int(cfg.NGramSize - 1)
			tokWindowCPU = make([]int64, B*(histW+L))
			histCopy := append([]int64(nil), hist...)
			for b := 0; b < B; b++ {
				copy(tokWindowCPU[b*(histW+L):b*(histW+L)+histW], hist[b*histW:(b+1)*histW])
				for t := 0; t < L; t++ {
					tokWindowCPU[b*(histW+L)+histW+t] = int64(inputIDsCPU[b*L+t])
				}
			}
			hist = histCopy
		}
		numHeads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
		ids := computePLEHashesCPU(
			inputIDsCPU, hist, B, L,
			int(cfg.NGramSize), int(cfg.HeadsPerNGram),
			cfg.EOSTokenID, p.multCPU, p.offsetsCPU, p.moduliCPU,
		)
		emb = mlx.Reshape(p.hostEmbedding.lookupIDs(ids, []int{B, L, numHeads}), B, L, H)
		usedCPUHash = true
	} else {
		var tokHist *mlx.Array
		if cache != nil {
			tokHist = cache.getPLETokenHistory(B)
		} else {
			tokHist = mlx.Full([]int{B, int(cfg.NGramSize - 1)}, p.eosBoundary, mlx.Int64)
		}
		var hashes *mlx.Array
		hashes, tokens64 = p.hashes(inputIDs, tokHist, cfg)
		if captureSpec && L > 1 && cache != nil {
			tokWindowGPU = mustConcatAxis([]*mlx.Array{tokHist, tokens64}, 1)
		}
		emb = mlx.Reshape(p.lookup(hashes), B, L, H)
	}

	key := p.normKey.Forward(ctx, mlx.Reshape(p.keyProj.Forward(emb), B, L, hc, H))
	query := p.normQuery.Forward(ctx, streams)

	invSqrtH := p.invSqrtH
	eps := p.gateEps
	if invSqrtH.Dtype() != key.Dtype() {
		invSqrtH = mlx.Astype(invSqrtH, key.Dtype())
		eps = mlx.Astype(eps, key.Dtype())
	}
	valProj := p.valueProj.Forward(emb)
	var value *mlx.Array
	if useSubgraphCompile() {
		if res, err := getCompiledPLEGate().Compute(ctx, key, query, invSqrtH, eps, valProj); err == nil && len(res) == 1 {
			value = res[0]
		}
	}
	if value == nil {
		gate := mlx.Multiply(mlx.SumAxis(mlx.Multiply(key, query), -1, false), invSqrtH)
		gate = mlx.Multiply(mlx.Sqrt(mlx.Maximum(mlx.Abs(gate), eps)), mlx.Sign(gate))
		gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)
		value = mlx.Multiply(gate, mlx.ExpandDims(valProj, 2))
	}

	convInput := mlx.Reshape(p.normConv.Forward(ctx, value), B, L, hc*H)

	var convHist *mlx.Array
	if cache != nil {
		convHist = cache.getPLEConvHistory(B, convInput.Dtype())
	} else {
		convHist = mlx.Zeros([]int{B, int((cfg.PLEConvKernelSize - 1) * cfg.NGramSize), hc * H}, convInput.Dtype())
	}

	convWindow := mustConcatAxis([]*mlx.Array{convHist, convInput}, 1)
	conv := mlx.Conv1d(convWindow, p.convWeight, 1, 0, p.convDilate, p.convGroups)
	conv = mlx.Reshape(silu(conv), B, L, hc, H)

	if cache != nil {
		if captureSpec && L > 1 {
			cache.specPLETokWindow = tokWindowGPU
			cache.specPLETokWinCPU = tokWindowCPU
			cache.specPLEConvWindow = convWindow
		} else if usedCPUHash {
			cache.putPLEConvHistory(convInput)
		} else {
			cache.putPLEHistory(tokens64, convInput)
		}
	}

	out := mlx.Reshape(mlx.Add(value, conv), B, L, hc*H)
	if out.Dtype() != hidden.Dtype() {
		out = mlx.Astype(out, hidden.Dtype())
	}
	return out
}
