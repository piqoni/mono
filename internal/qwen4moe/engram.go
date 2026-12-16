package qwen4moe

import (
	"fmt"
	"math"

	"github.com/tmc/mlx-go/mlx"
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

	shards        []*embeddingLayer
	shardRows     int64
	hostEmbedding *hostPLETable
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
	if hostTable != nil {
		shardRows = int64(hostTable.rows)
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
		shards:           shards,
		shardRows:        shardRows,
		hostEmbedding:    hostTable,
	}, nil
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
	rows := mustScalarInt64(p.shardRows)
	shardIDs := mlx.FloorDivide(globalIDs, rows)
	localIDs := mlx.Remainder(globalIDs, rows)
	zeroID := mustScalarInt64(0)

	var result *mlx.Array
	for i, shard := range p.shards {
		mask := mlx.Equal(shardIDs, mustScalarInt64(int64(i)))
		indices := mlx.Astype(mlx.Where(mask, localIDs, zeroID), mlx.Int32)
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

func (p *PLE) Forward(hidden, inputIDs *mlx.Array, cache *layerCache, cfg *Config) *mlx.Array {
	s := hidden.Shape()
	B, L := s[0], s[1]
	hc := int(cfg.HCCount)
	H := int(cfg.HiddenSize)
	streams := mlx.Reshape(hidden, B, L, hc, H)

	var tokHist *mlx.Array
	if cache != nil {
		tokHist = cache.getPLETokenHistory(B)
	} else {
		tokHist = mlx.Full([]int{B, int(cfg.NGramSize - 1)}, p.eosBoundary, mlx.Int64)
	}

	hashes, tokens64 := p.hashes(inputIDs, tokHist, cfg)
	emb := mlx.Reshape(p.lookup(hashes), B, L, H)

	key := mlx.Reshape(p.keyProj.Forward(emb), B, L, hc, H)
	key = p.normKey.Forward(key)
	query := p.normQuery.Forward(streams)

	invSqrtH := mustScalarAs(float32(1.0/math.Sqrt(float64(H))), key.Dtype())
	gate := mlx.Multiply(mlx.SumAxis(mlx.Multiply(key, query), -1, false), invSqrtH)
	eps := mustScalarAs(1e-6, gate.Dtype())
	gate = mlx.Multiply(mlx.Sqrt(mlx.Maximum(mlx.Abs(gate), eps)), mlx.Sign(gate))
	gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)

	value := mlx.Multiply(gate, mlx.ExpandDims(p.valueProj.Forward(emb), 2))
	convInput := mlx.Reshape(p.normConv.Forward(value), B, L, hc*H)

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
		cache.putPLEHistory(tokens64, convInput)
	}

	out := mlx.Reshape(mlx.Add(value, conv), B, L, hc*H)
	if out.Dtype() != hidden.Dtype() {
		out = mlx.Astype(out, hidden.Dtype())
	}
	return out
}
