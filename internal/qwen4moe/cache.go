package qwen4moe

import (
	"context"
	"errors"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go/mlx"
)

const kvAllocStep = 256

// layerCache implements models.Cache (and models.StateCache) for one Qwen4-MoE
// decoder layer. Each layer holds either linear-attention recurrent state OR
// full-attention QSA K/V + sparse indexer caches, plus optional PLE n-gram state.
//
// Implementing models.StateCache signals to mlxengine that hybrid recurrent/PLE
// state cannot be arbitrarily trimmed mid-sequence (forcing a clean reset if the
// user edits earlier transcript turns, while still reusing the full prefix on
// normal multi-turn appends).
type layerCache struct {
	offset int

	// Linear attention (GatedDeltaNet) state.
	isLinear  bool
	convState *mlx.Array // [B, convKernel-1, convDim]
	ssmState  *mlx.Array // [B, Hv, Dv, Dk] float32

	// Full attention (QSA) main K/V cache + sparse indexer cache.
	isFull       bool
	kvKeys       *mlx.Array // [B, kvHeads, cap, headDim]
	kvValues     *mlx.Array // [B, kvHeads, cap, headDim]
	kvOffset     int
	rawIdxKeys   *mlx.Array // [B, idxKVHeads, cap, idxHeadDim]
	rawIdxPos    *mlx.Array // [B, 1, cap, 3] int32
	rawIdxOffset int
	compIdxKeys  *mlx.Array // [B, idxKVHeads, blocks, idxHeadDim]
	compBlocks   int

	// PLE (Engram) state (optional, present on layers listed in ple_layer_ids).
	hasPLE          bool
	pleTokenHist    *mlx.Array // [B, ngramSize-1] int64 (GPU fallback path)
	pleTokenHistCPU []int64    // [B * (ngramSize-1)] int64 (zero-stall host PLE path)
	pleConvHist     *mlx.Array // [B, (pleConvKernel-1)*ngramSize, hcCount*hiddenSize]
	pleTokenWidth   int
	pleConvWidth    int
	pleConvChannels int
	pleEOSTokenID   int64

	// Speculative verification rollback snapshots (populated only during VerifySpec
	// and cleared immediately by CommitSpec).
	specBaseOffset    int
	specConvWindow    *mlx.Array // [B, convTail + V, convDim]
	specSSMInterior   *mlx.Array // [V-1, B, Hv, Dv, Dk] float32
	specSSMEnd        *mlx.Array // [B, Hv, Dv, Dk] float32
	specPLETokWindow  *mlx.Array // [B, pleTokenWidth + V] int64 (GPU path)
	specPLETokWinCPU  []int64    // [B * (pleTokenWidth + V)] int64 (CPU path)
	specPLEConvWindow *mlx.Array // [B, pleConvWidth + V, hc*H]
}

var (
	_ models.Cache      = (*layerCache)(nil)
	_ models.StateCache = (*layerCache)(nil)
)

func newLayerCache(layer *Layer, cfg *Config) *layerCache {
	c := &layerCache{
		isLinear: layer.Linear != nil,
		isFull:   layer.Attention != nil,
		hasPLE:   layer.PLE != nil,
	}
	if c.hasPLE {
		c.pleTokenWidth = int(cfg.NGramSize - 1)
		c.pleConvWidth = int((cfg.PLEConvKernelSize - 1) * cfg.NGramSize)
		c.pleConvChannels = int(cfg.HCCount * cfg.HiddenSize)
		c.pleEOSTokenID = cfg.EOSTokenID
	}
	return c
}

// Models.Cache interface methods ----------------------------------------------

func (c *layerCache) UpdateAndFetch(_ context.Context, keys, values *mlx.Array) (*mlx.Array, *mlx.Array, error) {
	k, v := c.updateMainKV(keys, values)
	return k, v, nil
}

func (c *layerCache) GetValidPortion() (*mlx.Array, *mlx.Array) {
	if c.kvKeys == nil || c.kvOffset == 0 {
		return nil, nil
	}
	s := c.kvKeys.Shape()
	k := mlx.Slice(c.kvKeys, []int{0, 0, 0, 0}, []int{s[0], s[1], c.kvOffset, s[3]}, []int{1, 1, 1, 1})
	vs := c.kvValues.Shape()
	v := mlx.Slice(c.kvValues, []int{0, 0, 0, 0}, []int{vs[0], vs[1], c.kvOffset, vs[3]}, []int{1, 1, 1, 1})
	return k, v
}

func (c *layerCache) Reset() {
	c.offset = 0
	c.convState = nil
	c.ssmState = nil
	c.kvKeys = nil
	c.kvValues = nil
	c.kvOffset = 0
	c.rawIdxKeys = nil
	c.rawIdxPos = nil
	c.rawIdxOffset = 0
	c.compIdxKeys = nil
	c.compBlocks = 0
	c.pleTokenHist = nil
	c.pleTokenHistCPU = nil
	c.pleConvHist = nil
	c.clearSpecState()
}

func (c *layerCache) clearSpecState() {
	c.specBaseOffset = 0
	c.specConvWindow = nil
	c.specSSMInterior = nil
	c.specSSMEnd = nil
	c.specPLETokWindow = nil
	c.specPLETokWinCPU = nil
	c.specPLEConvWindow = nil
}

// RewindKV rewinds a full-attention layerCache (such as the MTP draft cache)
// back to targetOffset in O(1).
func (c *layerCache) RewindKV(targetOffset int, ratio int) {
	if targetOffset < 0 {
		targetOffset = 0
	}
	if targetOffset < c.kvOffset {
		c.kvOffset = targetOffset
	}
	if targetOffset < c.rawIdxOffset {
		c.rawIdxOffset = targetOffset
	}
	if ratio > 0 {
		maxBlocks := targetOffset / ratio
		if maxBlocks < c.compBlocks {
			c.compBlocks = maxBlocks
		}
	}
	if targetOffset < c.offset {
		c.offset = targetOffset
	}
}

// CommitSpec finalizes nAccepted (1 <= nAccepted <= V) verified tokens on this
// layerCache in O(1), slicing exact conv/SSM/PLE states at nAccepted and
// discarding any rejected speculative tail.
func (c *layerCache) CommitSpec(nAccepted, verifyLen, convTail, idxRatio int) {
	targetOffset := c.specBaseOffset + nAccepted
	if c.isFull {
		c.RewindKV(targetOffset, idxRatio)
	}
	if c.isLinear {
		if c.specConvWindow != nil && convTail > 0 {
			ws := c.specConvWindow.Shape()
			B, D := ws[0], ws[2]
			c.convState = mlx.Slice(c.specConvWindow, []int{0, nAccepted, 0}, []int{B, nAccepted + convTail, D}, []int{1, 1, 1})
		}
		if nAccepted >= verifyLen {
			if c.specSSMEnd != nil {
				c.ssmState = c.specSSMEnd
			}
		} else if c.specSSMInterior != nil && nAccepted > 0 {
			is := c.specSSMInterior.Shape()
			st := mlx.Slice(c.specSSMInterior, []int{nAccepted - 1, 0, 0, 0, 0}, []int{nAccepted, is[1], is[2], is[3], is[4]}, []int{1, 1, 1, 1, 1})
			c.ssmState = mlx.SqueezeAxis(st, 0)
		}
	}
	if c.hasPLE {
		if c.specPLETokWindow != nil && c.pleTokenWidth > 0 {
			ts := c.specPLETokWindow.Shape()
			B := ts[0]
			c.pleTokenHist = mlx.Slice(c.specPLETokWindow, []int{0, nAccepted}, []int{B, nAccepted + c.pleTokenWidth}, []int{1, 1})
		}
		if len(c.specPLETokWinCPU) > 0 && c.pleTokenWidth > 0 {
			winLen := c.pleTokenWidth + verifyLen
			B := len(c.specPLETokWinCPU) / winLen
			hist := make([]int64, B*c.pleTokenWidth)
			for b := 0; b < B; b++ {
				src := c.specPLETokWinCPU[b*winLen+nAccepted : b*winLen+nAccepted+c.pleTokenWidth]
				copy(hist[b*c.pleTokenWidth:(b+1)*c.pleTokenWidth], src)
			}
			c.pleTokenHistCPU = hist
		}
		if c.specPLEConvWindow != nil && c.pleConvWidth > 0 {
			cs := c.specPLEConvWindow.Shape()
			B := cs[0]
			c.pleConvHist = mlx.Slice(c.specPLEConvWindow, []int{0, nAccepted, 0}, []int{B, nAccepted + c.pleConvWidth, c.pleConvChannels}, []int{1, 1, 1})
		}
	}
	c.offset = targetOffset
	c.clearSpecState()
}

func (c *layerCache) Close() error {
	c.Reset()
	return nil
}

func (c *layerCache) Offset() int          { return c.offset }
func (c *layerCache) Step() int            { return kvAllocStep }
func (c *layerCache) OffsetArray() *mlx.Array { return mlx.ScalarInt32(int32(c.offset)) }
func (c *layerCache) IsStatic() bool       { return false }
func (c *layerCache) Sync()                {}

func (c *layerCache) InnerState() []*mlx.Array {
	var state []*mlx.Array
	appendIf := func(a *mlx.Array) {
		if a != nil {
			state = append(state, a)
		}
	}
	appendIf(c.convState)
	appendIf(c.ssmState)
	appendIf(c.kvKeys)
	appendIf(c.kvValues)
	appendIf(c.rawIdxKeys)
	appendIf(c.rawIdxPos)
	appendIf(c.compIdxKeys)
	appendIf(c.pleTokenHist)
	appendIf(c.pleConvHist)
	return state
}

func (c *layerCache) DropState() {
	c.Reset()
}

func (c *layerCache) UpdateInternal(_ []*mlx.Array) error {
	return errors.New("qwen4moe: compiled iterator UpdateInternal is not supported; disable iterator compile")
}

// models.StateCache methods (marks cache as hybrid/non-trimmable for mlxengine)
func (c *layerCache) Size() int { return len(c.InnerState()) }

func (c *layerCache) Get(idx int) *mlx.Array {
	st := c.InnerState()
	if idx < 0 || idx >= len(st) {
		return nil
	}
	return st[idx]
}

func (c *layerCache) Set(_ int, _ *mlx.Array) {}

// Internal append helpers for preallocated KV & indexer buffers ---------------

func appendSeqAxis2(buf **mlx.Array, curLen *int, incoming *mlx.Array) *mlx.Array {
	inShape := incoming.Shape()
	B, H, L, D := inShape[0], inShape[1], inShape[2], inShape[3]
	prev := *curLen
	next := prev + L

	if *buf == nil || next > (*buf).Shape()[2] {
		newCap := ((next + kvAllocStep - 1) / kvAllocStep) * kvAllocStep
		if *buf == nil {
			*buf = mlx.Zeros([]int{B, H, newCap, D}, incoming.Dtype())
		} else {
			curCap := (*buf).Shape()[2]
			grow := newCap - curCap
			pad := mlx.Zeros([]int{B, H, grow, D}, (*buf).Dtype())
			// Trim valid prefix first if prev < curCap, else concat directly.
			if prev < curCap {
				valid := mlx.Slice(*buf, []int{0, 0, 0, 0}, []int{B, H, prev, D}, []int{1, 1, 1, 1})
				pad = mlx.Zeros([]int{B, H, newCap - prev, D}, (*buf).Dtype())
				*buf = mustConcatAxis([]*mlx.Array{valid, pad}, 2)
			} else {
				*buf = mustConcatAxis([]*mlx.Array{*buf, pad}, 2)
			}
		}
	}

	*buf = mlx.SliceUpdate(*buf, incoming, []int{0, 0, prev, 0}, []int{B, H, next, D}, []int{1, 1, 1, 1})
	*curLen = next
	return mlx.Slice(*buf, []int{0, 0, 0, 0}, []int{B, H, next, D}, []int{1, 1, 1, 1})
}

func (c *layerCache) updateMainKV(k, v *mlx.Array) (*mlx.Array, *mlx.Array) {
	prev := c.kvOffset
	kLen := prev
	vLen := prev
	kAll := appendSeqAxis2(&c.kvKeys, &kLen, k)
	vAll := appendSeqAxis2(&c.kvValues, &vLen, v)
	c.kvOffset = kLen
	return kAll, vAll
}

// updateIndexer stores raw indexer keys and 3-axis positions, and lazily builds
// compressed block keys only once total length exceeds cfg.IndexerBudget.
func (c *layerCache) updateIndexer(rawK, positions *mlx.Array, indexer *attentionIndexer, rc *ropeConstants, cfg *Config) *mlx.Array {
	prev := c.rawIdxOffset
	kLen := prev
	pLen := prev
	allK := appendSeqAxis2(&c.rawIdxKeys, &kLen, rawK)
	allPos := appendSeqAxis2(&c.rawIdxPos, &pLen, positions)
	c.rawIdxOffset = kLen

	if kLen <= int(cfg.IndexerBudget) {
		return nil
	}
	ratio := int(cfg.IndexerCompressRatio)
	wantBlocks := kLen / ratio
	if wantBlocks > c.compBlocks {
		fromTok := c.compBlocks * ratio
		toTok := wantBlocks * ratio
		ks := allK.Shape()
		ps := allPos.Shape()
		newRawK := mlx.Slice(allK, []int{0, 0, fromTok, 0}, []int{ks[0], ks[1], toTok, ks[3]}, []int{1, 1, 1, 1})
		newPos := mlx.Slice(allPos, []int{0, 0, fromTok, 0}, []int{ps[0], ps[1], toTok, ps[3]}, []int{1, 1, 1, 1})
		compressed := qsaCompressedKeys(newRawK, newPos, indexer, rc, cfg)
		compLen := c.compBlocks
		c.compIdxKeys = appendSeqAxis2(&c.compIdxKeys, &compLen, compressed)
		c.compBlocks = wantBlocks
	}
	if c.compBlocks == 0 || c.compIdxKeys == nil {
		return nil
	}
	cs := c.compIdxKeys.Shape()
	return mlx.Slice(c.compIdxKeys, []int{0, 0, 0, 0}, []int{cs[0], cs[1], c.compBlocks, cs[3]}, []int{1, 1, 1, 1})
}

// PLE history helpers ---------------------------------------------------------

func (c *layerCache) getPLETokenHistoryCPU(B int) []int64 {
	need := B * c.pleTokenWidth
	if len(c.pleTokenHistCPU) == need {
		return c.pleTokenHistCPU
	}
	hist := make([]int64, need)
	for i := range hist {
		hist[i] = c.pleEOSTokenID
	}
	c.pleTokenHistCPU = hist
	return hist
}

func (c *layerCache) putPLEConvHistory(convInput *mlx.Array) {
	if c.pleConvWidth <= 0 {
		return
	}
	B := convInput.Shape()[0]
	prev := c.getPLEConvHistory(B, convInput.Dtype())
	joined := mustConcatAxis([]*mlx.Array{prev, convInput}, 1)
	total := joined.Shape()[1]
	tail := mlx.Slice(joined, []int{0, total - c.pleConvWidth, 0}, []int{B, total, c.pleConvChannels}, []int{1, 1, 1})
	if convInput.Shape()[1] > 1 {
		tail = mlx.Contiguous(tail, false)
	}
	c.pleConvHist = tail
}

func (c *layerCache) getPLETokenHistory(B int) *mlx.Array {
	if c.pleTokenHist != nil {
		return c.pleTokenHist
	}
	eos := mustScalarInt64(c.pleEOSTokenID)
	return mlx.Full([]int{B, c.pleTokenWidth}, eos, mlx.Int64)
}

func (c *layerCache) getPLEConvHistory(B int, dt mlx.Dtype) *mlx.Array {
	if c.pleConvHist != nil {
		return c.pleConvHist
	}
	return mlx.Zeros([]int{B, c.pleConvWidth, c.pleConvChannels}, dt)
}

func (c *layerCache) putPLEHistory(tokens, convInput *mlx.Array) {
	B := tokens.Shape()[0]
	if c.pleTokenWidth > 0 {
		prev := c.getPLETokenHistory(B)
		joined := mustConcatAxis([]*mlx.Array{prev, tokens}, 1)
		total := joined.Shape()[1]
		tail := mlx.Slice(joined, []int{0, total - c.pleTokenWidth}, []int{B, total}, []int{1, 1})
		c.pleTokenHist = mlx.Contiguous(tail, false)
	}
	if c.pleConvWidth > 0 {
		prev := c.getPLEConvHistory(B, convInput.Dtype())
		joined := mustConcatAxis([]*mlx.Array{prev, convInput}, 1)
		total := joined.Shape()[1]
		tail := mlx.Slice(joined, []int{0, total - c.pleConvWidth, 0}, []int{B, total, c.pleConvChannels}, []int{1, 1, 1})
		c.pleConvHist = mlx.Contiguous(tail, false)
	}
}
