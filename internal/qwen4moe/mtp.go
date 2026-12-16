package qwen4moe

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go/mlx"
)

// MTPHead is Qwen4's native 1-layer Multi-Token Prediction speculative draft head.
// Given (token[S+1], targetMultiHidden[S]) at position S, it predicts token[S+2]
// in a single full-attention + MoE layer (~1/40th the cost of a target forward).
type MTPHead struct {
	embeddingNorm *zeroCenteredRMSNorm
	hiddenNorm    *zeroCenteredRMSNorm
	fcEmbedding   *linearLayer
	fcHidden      *linearLayer
	mixer         *hyperConnection
	layer         *Layer
	draftHead     *linearLayer // 4-bit copy of 8-bit lm_head for 2x faster draft unembed, else m.lmHead
}

func (m *Model) tryLoadMTP(weights map[string]*mlx.Array) (*MTPHead, error) {
	if os.Getenv("MONO_NO_MTP") == "1" {
		return nil, nil
	}
	if weights["mtp.pre_fc_norm_embedding.weight"] == nil && weights["mtp.pre_fc_norm_embedding"] == nil {
		return nil, nil
	}

	hidden := int(m.cfg.HiddenSize)
	embNorm, err := loadZeroCenteredNorm(weights, "mtp.pre_fc_norm_embedding", m.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	hidNorm, err := loadZeroCenteredNorm(weights, "mtp.pre_fc_norm_hidden", m.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	fcEmb, err := loadLinear(m.cfg, weights, "mtp.fc_embedding", hidden)
	if err != nil {
		return nil, err
	}
	fcHid, err := loadLinear(m.cfg, weights, "mtp.fc_hidden", hidden)
	if err != nil {
		return nil, err
	}
	mixer, err := loadHyperConnection(m.cfg, weights, "mtp.hyper_connection_mixer", false)
	if err != nil {
		return nil, err
	}
	layer, err := m.loadLayer(weights, "mtp.layers.0", "full_attention", false)
	if err != nil {
		return nil, err
	}

	// Quantize 8-bit MXFP8/affine lm_head to 4-bit affine for MTP drafting (halves
	// draft unembed bandwidth from ~510 MB to ~255 MB; target still verifies with full lm_head).
	draftHead := m.lmHead
	if os.Getenv("MONO_DRAFT_HEAD_8BIT") != "1" {
		draftHead = m.buildDraftHead()
	}
	return &MTPHead{
		embeddingNorm: embNorm,
		hiddenNorm:    hidNorm,
		fcEmbedding:   fcEmb,
		fcHidden:      fcHid,
		mixer:         mixer,
		layer:         layer,
		draftHead:     draftHead,
	}, nil
}

// buildDraftHead creates a 4-bit affine copy of an 8-bit lm_head (exact match with
// Ollama's DraftHead optimization): drafting reads half the lm_head bytes while
// the target's full-precision lm_head still verifies every committed token.
func (m *Model) buildDraftHead() *linearLayer {
	if m.lmHead == nil || m.lmHead.scales == nil || m.lmHead.bits != 8 {
		return m.lmHead
	}
	w := mlx.Dequantize(
		m.lmHead.weight, m.lmHead.scales, m.lmHead.qbiases,
		mlx.OptInt(m.lmHead.groupSize), mlx.OptInt(m.lmHead.bits),
		m.lmHead.mode, nil, mlx.OptDtype(mlx.Bfloat16),
	)
	if m.lmHead.globalScale != nil {
		gs := m.lmHead.globalScale
		if gs.Dtype() != w.Dtype() {
			gs = mlx.Astype(gs, w.Dtype())
		}
		w = mlx.Multiply(w, gs)
	}
	q := mlx.Quantize(w, mlx.OptInt(64), mlx.OptInt(4), mlx.QuantizationModeAffine, nil)
	if len(q) < 3 {
		return m.lmHead
	}
	return &linearLayer{
		weight:    q[0],
		scales:    q[1],
		qbiases:   q[2],
		bias:      m.lmHead.bias,
		groupSize: 64,
		bits:      4,
		mode:      mlx.QuantizationModeAffine,
		outDim:    m.lmHead.outDim,
	}
}

// HasMTP reports whether this loaded checkpoint includes an active MTP draft head.
func (m *Model) HasMTP() bool {
	return m != nil && m.mtp != nil && m.loaded
}

// NewMTPCache constructs the single-layer full-attention KV + QSA cache for MTP.
func (m *Model) NewMTPCache() models.Cache {
	if m == nil || m.mtp == nil {
		return nil
	}
	return newLayerCache(m.mtp.layer, m.cfg)
}

// RewindMTPCache rewinds the MTP draft layer's KV cache back to targetOffset in O(1).
func (m *Model) RewindMTPCache(mtpCache models.Cache, targetOffset int) {
	if lc, ok := mtpCache.(*layerCache); ok && lc != nil {
		lc.RewindKV(targetOffset, int(m.cfg.IndexerCompressRatio))
	}
}

func (m *Model) forwardMTP(ctx context.Context, tokenIDs, prevMultiHidden *mlx.Array, mtpCache *layerCache, pos int, reduceLastOnly bool) (sampleHidden, multiHidden *mlx.Array) {
	s := tokenIDs.Shape()
	B, L := s[0], s[1]
	hc := int(m.cfg.HCCount)
	H := int(m.cfg.HiddenSize)

	emb := m.embed.Forward(tokenIDs)
	emb = m.mtp.fcEmbedding.Forward(m.mtp.embeddingNorm.Forward(emb))

	var backbone *mlx.Array
	if m.mtp.hiddenNorm.weight.Shape()[0] == H {
		backbone = mlx.Reshape(prevMultiHidden, B, L, hc, H)
		backbone = m.mtp.hiddenNorm.Forward(backbone)
	} else {
		backbone = m.mtp.hiddenNorm.Forward(prevMultiHidden)
		backbone = mlx.Reshape(backbone, B, L, hc, H)
	}
	backbone = m.mtp.fcHidden.Forward(backbone)
	backbone = mlx.Add(backbone, mlx.ExpandDims(emb, -2))
	backbone = mlx.Reshape(backbone, B, L, hc*H)

	rope := newRopeTables(m.ropeConst, m.cfg, B, L, pos, backbone.Dtype())

	branchIn, attnState := m.mtp.layer.AttnConn.Prepare(ctx, backbone, m.cfg)
	branchOut := m.mtp.layer.Attention.Forward(ctx, branchIn, mtpCache, rope, pos, m.cfg)
	hidden := m.mtp.layer.AttnConn.Inject(ctx, attnState, branchOut, m.cfg)

	mlpIn, mlpState := m.mtp.layer.MLPConn.Prepare(ctx, hidden, m.cfg)
	mlpOut := m.mtp.layer.MoE.Forward(ctx, mlpIn, m.cfg)
	multi := m.mtp.layer.MLPConn.Inject(ctx, mlpState, mlpOut, m.cfg)

	if mtpCache != nil {
		mtpCache.offset += L
	}
	if !reduceLastOnly {
		return nil, multi
	}
	lastMulti := multi
	if L > 1 {
		lastMulti = mlx.Slice(multi, []int{0, L - 1, 0}, []int{B, L, hc * H}, []int{1, 1, 1})
	}
	sample := m.mtp.mixer.Reduce(ctx, lastMulti, m.cfg)
	return sample, lastMulti
}

// MTPDraftStep runs one 1-layer MTP draft step at position pos and returns
// (draftLogits [B, 1, V], nextMultiHidden [B, 1, hc*H]).
func (m *Model) MTPDraftStep(ctx context.Context, tokenID, prevMultiHidden *mlx.Array, mtpCache models.Cache, pos int) (logits, nextMultiHidden *mlx.Array) {
	if ctx == nil {
		ctx = context.Background()
	}
	lc, _ := mtpCache.(*layerCache)
	sample, multi := m.forwardMTP(ctx, tokenID, prevMultiHidden, lc, pos, true)
	return m.mtp.draftHead.Forward(sample), multi
}

// CatchUpMTPCache feeds accepted (tokenIDs, targetMultiHiddens) pairs into mtpCache
// in one batched 1-layer forward pass without computing logits.
func (m *Model) CatchUpMTPCache(ctx context.Context, tokenIDs, targetMultiHiddens *mlx.Array, mtpCache models.Cache, startPos int) {
	if ctx == nil {
		ctx = context.Background()
	}
	lc, _ := mtpCache.(*layerCache)
	_, _ = m.forwardMTP(ctx, tokenIDs, targetMultiHiddens, lc, startPos, false)
}

// CatchUpAndHoldMTP feeds (accepted draft tokens + next committed token) with their
// corresponding target multi-stream hiddens into mtpCache in a single batched 1-layer
// pass, returning (draftLogits [B, 1, V], auxMultiHidden [B, 1, hc*H]) for the final
// row so the next round's j=0 draft step skips a redundant MTP forward.
func (m *Model) CatchUpAndHoldMTP(ctx context.Context, tokenIDs, targetMultiHiddens *mlx.Array, mtpCache models.Cache, startPos int) (logits, auxMultiHidden *mlx.Array) {
	if ctx == nil {
		ctx = context.Background()
	}
	lc, _ := mtpCache.(*layerCache)
	sample, lastMulti := m.forwardMTP(ctx, tokenIDs, targetMultiHiddens, lc, startPos, true)
	return m.mtp.draftHead.Forward(sample), lastMulti
}

// PrefillForSpec runs chunked prefill on the target model while incrementally
// populating mtpCache with exact (token[S+1], targetMultiHidden[S]) pairs so
// peak memory stays low even on long prompts.
//
// carryHidden is the frontier multi-stream hidden from the previous turn (when
// appending to an existing prefix cache); pass nil when starting from offset 0.
// Returns (lastTokenLogits [B, 1, V], frontierMultiHidden [B, 1, hc*H]).
func (m *Model) PrefillForSpec(ctx context.Context, inputs *mlx.Array, cache models.Cache, mtpCache models.Cache, carryHidden *mlx.Array) (logits, frontierHidden *mlx.Array) {
	if !m.loaded {
		panic("qwen4moe: PrefillForSpec called before LoadWeights")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	layerCaches := m.extractLayerCaches(cache)
	mtpLC, _ := mtpCache.(*layerCache)
	inputIDsCPU := m.extractInputIDsCPU(inputs)

	s := inputs.Shape()
	B, L := s[0], s[1]
	prevCarry := carryHidden

	for start := 0; start < L; start += prefillChunkSize {
		end := start + prefillChunkSize
		if end > L {
			end = L
		}
		chunkLen := end - start
		chunk := inputs
		if start > 0 || end < L {
			chunk = mlx.Slice(inputs, []int{0, start}, []int{B, end}, []int{1, 1})
		}
		chunkCPU := sliceInputIDsCPU(inputIDsCPU, B, L, start, end)
		isLast := end == L

		chunkPos := 0
		if len(layerCaches) > 0 && layerCaches[0] != nil {
			chunkPos = layerCaches[0].offset
		}

		chunkLogits, chunkMulti := m.forwardChunkFull(ctx, chunk, chunkCPU, layerCaches, isLast, false, false)

		// Update MTP cache with pairs from this chunk immediately so we never retain
		// full-prompt multiHidden across chunks.
		if m.mtp != nil && mtpLC != nil {
			ms := chunkMulti.Shape()
			hcH := ms[2]
			var pairTokens, pairHiddens *mlx.Array
			var pairPos int

			if prevCarry != nil {
				// Pair chunk[0] with prevCarry at chunkPos-1, and chunk[1..chunkLen-1] with chunkMulti[0..chunkLen-2].
				pairPos = chunkPos - 1
				pairTokens = chunk
				if chunkLen == 1 {
					pairHiddens = prevCarry
				} else {
					prevPart := mlx.Slice(chunkMulti, []int{0, 0, 0}, []int{B, chunkLen - 1, hcH}, []int{1, 1, 1})
					pairHiddens = mustConcatAxis([]*mlx.Array{prevCarry, prevPart}, 1)
				}
			} else if chunkLen > 1 {
				// Fresh prompt start (chunkPos == 0): pair chunk[1..chunkLen-1] with chunkMulti[0..chunkLen-2].
				pairPos = chunkPos
				pairTokens = mlx.Slice(chunk, []int{0, 1}, []int{B, chunkLen}, []int{1, 1})
				pairHiddens = mlx.Slice(chunkMulti, []int{0, 0, 0}, []int{B, chunkLen - 1, hcH}, []int{1, 1, 1})
			}

			if pairTokens != nil && pairHiddens != nil {
				_, _ = m.forwardMTP(ctx, pairTokens, pairHiddens, mtpLC, pairPos, false)
			}
			prevCarry = mlx.Slice(chunkMulti, []int{0, chunkLen - 1, 0}, []int{B, chunkLen, hcH}, []int{1, 1, 1})
		}

		if isLast {
			logits = chunkLogits
			frontierHidden = prevCarry
		} else {
			// Evaluate frontier hidden and MTP cache state before freeing chunk intermediates.
			var toEval []*mlx.Array
			if prevCarry != nil {
				toEval = append(toEval, prevCarry)
			}
			if mtpLC != nil {
				toEval = append(toEval, mtpLC.InnerState()...)
			}
			if len(toEval) > 0 {
				if err := mlx.Eval(toEval...); err != nil {
					panic(fmt.Errorf("qwen4moe: prefill MTP chunk eval: %w", err))
				}
			}
			mlx.ClearCache()
		}
	}
	return logits, frontierHidden
}

// VerifySpec runs a single batched target forward over verifyTokens ([B, V], V = 1+K)
// while capturing interior GDN/conv/PLE states for O(1) rollback, and returns
// (allLogits [B, V, VocabSize], allMultiHidden [B, V, hc*H]).
func (m *Model) VerifySpec(ctx context.Context, verifyTokens *mlx.Array, cache models.Cache) (allLogits, allMultiHidden *mlx.Array) {
	if !m.loaded {
		panic("qwen4moe: VerifySpec called before LoadWeights")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	layerCaches := m.extractLayerCaches(cache)
	for _, lc := range layerCaches {
		if lc != nil {
			lc.specBaseOffset = lc.offset
		}
	}
	initRuntimeFlags()
	var inputIDsCPU []int32
	if profileEnabled && len(m.hostPLE) > 0 {
		tP := time.Now()
		inputIDsCPU = m.extractInputIDsCPU(verifyTokens)
		m.lastVerify.PLEWaitDur = time.Since(tP)
	} else {
		m.lastVerify.PLEWaitDur = 0
		inputIDsCPU = m.extractInputIDsCPU(verifyTokens)
	}
	return m.forwardChunkFull(ctx, verifyTokens, inputIDsCPU, layerCaches, true, true, true)
}

// CommitSpec commits nAccepted (1 <= nAccepted <= verifyLen) tokens on every
// target layer cache in O(1), rolling back any rejected speculative tail.
func (m *Model) CommitSpec(cache models.Cache, nAccepted, verifyLen int) {
	layerCaches := m.extractLayerCaches(cache)
	convTail := int(m.cfg.LinearConvKernelDim - 1)
	idxRatio := int(m.cfg.IndexerCompressRatio)
	for _, lc := range layerCaches {
		if lc != nil {
			lc.CommitSpec(nAccepted, verifyLen, convTail, idxRatio)
		}
	}
}
