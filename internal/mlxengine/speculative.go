package mlxengine

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"strconv"
	"time"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/sample"
	"github.com/tmc/mlx-go/mlx"
	"github.com/tmc/mlx-go/mlx/random"

	"mono/internal/qwen4moe"
)

const specShortlistSize = 256

// speculativeMTPModel is implemented by models with an inline 1-layer MTP
// speculative draft head and O(1) speculative cache commit/rollback (qwen4moe.Model).
type speculativeMTPModel interface {
	HasMTP() bool
	NewMTPCache() models.Cache
	RewindMTPCache(mtpCache models.Cache, targetOffset int)
	PrefillForSpec(ctx context.Context, inputs *mlx.Array, cache models.Cache, mtpCache models.Cache, carryHidden *mlx.Array) (logits, frontierHidden *mlx.Array)
	MTPDraftStep(ctx context.Context, tokenID, prevMultiHidden *mlx.Array, mtpCache models.Cache, pos int) (logits, nextMultiHidden *mlx.Array)
	VerifySpec(ctx context.Context, verifyTokens *mlx.Array, cache models.Cache) (allLogits, allMultiHidden *mlx.Array)
	CommitSpec(cache models.Cache, nAccepted, verifyLen int)
	CatchUpMTPCache(ctx context.Context, tokenIDs, targetMultiHiddens *mlx.Array, mtpCache models.Cache, startPos int)
	CatchUpAndHoldMTP(ctx context.Context, tokenIDs, targetMultiHiddens *mlx.Array, mtpCache models.Cache, startPos int) (logits, auxMultiHidden *mlx.Array)
}

type specDecodeParams struct {
	temp      float64
	topP      float64
	topK      int
	maxTokens int
	eosTokens []int32
}

type shortlistCand struct {
	id      int32
	logit   float64
	origIdx int
}

// runSpeculativeDecode executes exact lossless MTP speculative decoding (Leviathan et al.):
// drafts K=2..4 tokens with the 1-layer MTP head (~2.5% of a target pass each), then
// verifies all K+1 tokens in a single batched 40-layer forward pass.
func (e *Engine) runSpeculativeDecode(
	ctx context.Context,
	sm speculativeMTPModel,
	deltaTokens []int32,
	params specDecodeParams,
	onToken func(tokID int32) (stop bool),
) (genTokens []int32, finishReason string, err error) {
	finishReason = "stop"
	profile := os.Getenv("MONO_PROFILE") == "1"

	// Ensure MTP cache matches the current target prefix offset.
	prefixOffset := e.cache.Offset()
	if prefixOffset == 0 {
		if e.mtpCache != nil {
			e.mtpCache.Reset()
		}
		e.mtpFrontierHidden = nil
	}

	inputArr, err := mlx.FromSlice(deltaTokens, []int{1, len(deltaTokens)}, mlx.Int32)
	if err != nil {
		return nil, "", fmt.Errorf("create speculative input tensor: %w", err)
	}
	defer inputArr.Free()

	// 1. Chunked prefill + incremental MTP cache catch-up.
	prefillStart := time.Now()
	prefillLogits, frontierHidden := sm.PrefillForSpec(ctx, inputArr, e.cache, e.mtpCache, e.mtpFrontierHidden)
	tok0, err := samplePrefillAndFrontier(ctx, prefillLogits, frontierHidden, params.temp, params.topP, params.topK)
	if err != nil {
		return nil, "", fmt.Errorf("sample prefill token: %w", err)
	}
	prefillDur := time.Since(prefillStart)
	e.mtpFrontierHidden = frontierHidden
	mlx.FlushFreeQueue()

	genTokens = append(genTokens, tok0)
	if isEOSToken(tok0, params.eosTokens) {
		if profile {
			e.logProfile(len(deltaTokens), prefillDur, 1, 0, 0, 0, profilePhases{})
		}
		return genTokens, "stop", nil
	}
	if onToken(tok0) {
		return genTokens, "stop", nil
	}
	if len(genTokens) >= params.maxTokens {
		return genTokens, "length", nil
	}

	greedy := params.temp < 0.01
	var invTempArr *mlx.Array
	if !greedy {
		invTempArr, err = mlx.ScalarAs(float32(1.0/params.temp), mlx.Float32)
		if err != nil {
			return genTokens, "", err
		}
		defer invTempArr.Free()
	}

	// Default to depth 1 (verifying L=2 tokens): on 256-expert MoE, L=2 keeps
	// expert bandwidth tight and j=0 is already precomputed in catchup!
	// Adaptively rises to 2 on sustained full-accept streaks (e.g. code/JSON).
	draftDepth := 1
	fixedDepth := 0
	if raw := os.Getenv("MONO_DRAFT_DEPTH"); raw != "" {
		if n, convErr := strconv.Atoi(raw); convErr == nil && n >= 1 && n <= 8 {
			draftDepth = n
			fixedDepth = n
		}
	}
	fullAcceptStreak := 0
	var (
		heldAuxHidden *mlx.Array
		heldTok0      *mlx.Array
		heldScaled0   *mlx.Array
		heldLSE0      *mlx.Array
	)

	decodeStart := time.Now()
	var (
		rounds        int
		totalAccepted int
		phases        profilePhases
	)
	if profile {
		defer func() {
			e.logProfile(len(deltaTokens), prefillDur, len(genTokens), time.Since(decodeStart), rounds, totalAccepted, phases)
		}()
	}

	// 2. Speculative decode loop.
	for len(genTokens) < params.maxTokens {
		if ctx.Err() != nil {
			return genTokens, "", ctx.Err()
		}
		rounds++

		remaining := params.maxTokens - len(genTokens)
		k := draftDepth
		if k > remaining {
			k = remaining
		}
		if k < 1 {
			k = 1
		}

		baseOffset := e.cache.Offset() // N
		mtpStartPos := baseOffset - 1  // slot N-1 pairs (tok0, frontierHidden)

		var t0 time.Time
		if profile {
			t0 = time.Now()
		}

		tok0Arr, err := mlx.FromSlice([]int32{tok0}, []int{1, 1}, mlx.Int32)
		if err != nil {
			return genTokens, "", err
		}

		// 2a. Draft K candidate tokens using the 1-layer MTP head (kept lazy across all K steps!).
		// Reuse held (j=0) logits/auxHidden produced by the previous round's CatchUpAndHoldMTP.
		curTok := tok0Arr
		curHid := frontierHidden
		draftTokArrs := make([]*mlx.Array, k)
		var draftScaled, draftLSE []*mlx.Array
		if !greedy {
			draftScaled = make([]*mlx.Array, k)
			draftLSE = make([]*mlx.Array, k)
		}
		for j := 0; j < k; j++ {
			if j == 0 && heldTok0 != nil && heldAuxHidden != nil {
				draftTokArrs[0] = heldTok0
				if !greedy {
					draftScaled[0] = heldScaled0
					draftLSE[0] = heldLSE0
				}
				curTok = heldTok0
				curHid = heldAuxHidden
				heldTok0, heldScaled0, heldLSE0, heldAuxHidden = nil, nil, nil, nil
				continue
			}
			dLogits, nextHid := sm.MTPDraftStep(ctx, curTok, curHid, e.mtpCache, mtpStartPos+j)
			var dTok *mlx.Array
			if greedy {
				dTok = mlx.Reshape(mlx.Astype(mlx.ArgmaxAxis(dLogits, -1, false), mlx.Int32), 1, 1)
			} else {
				scaled, lse, sampledTok := sampleDraftLogits(dLogits, invTempArr)
				draftScaled[j] = scaled
				draftLSE[j] = lse
				dTok = sampledTok
			}
			draftTokArrs[j] = dTok
			curTok = dTok
			curHid = nextHid
		}

		// Build verifyTokens = [tok0, d_0, ..., d_{k-1}] of shape [1, k+1].
		verifyParts := make([]*mlx.Array, 0, k+1)
		verifyParts = append(verifyParts, tok0Arr)
		verifyParts = append(verifyParts, draftTokArrs...)
		verifyArr, err := mlx.ConcatenateAxis(verifyParts, 1)
		if err != nil {
			return genTokens, "", fmt.Errorf("concat verify tokens: %w", err)
		}

		// 2b. Verify all K+1 tokens in ONE batched target forward pass.
		var tVerify time.Time
		if profile {
			phases.draft += time.Since(t0)
			tVerify = time.Now()
		}
		targetLogits, targetMultiHidden := sm.VerifySpec(ctx, verifyArr, e.cache)

		if profile {
			vTotal := time.Since(tVerify)
			var comp qwen4moe.VerifyComponentTimings
			if vt, ok := any(e.model).(interface {
				LastVerifyComponentTimings() qwen4moe.VerifyComponentTimings
			}); ok {
				comp = vt.LastVerifyComponentTimings()
			}
			vOps := vTotal - comp.AsyncDur - comp.PLEWaitDur
			if vOps < 0 {
				vOps = 0
			}
			phases.verifyOps += vOps
			phases.verifyAsync += comp.AsyncDur
			phases.pleWait += comp.PLEWaitDur
			phases.pleComp += comp.PLECompDur
			phases.hc += comp.HCDur
			phases.linear += comp.LinearDur
			phases.attn += comp.AttnDur
			phases.moe += comp.MoEDur
			phases.lmhead += comp.LMHeadDur
			t0 = time.Now()
		}

		// 2c. Exact lossless rejection sampling in ONE single GPU Eval!
		var accepted int
		var draftIDs []int32
		var nextTok int32

		if greedy {
			tArgmax := mlx.Reshape(mlx.Astype(mlx.ArgmaxAxis(targetLogits, -1, false), mlx.Int32), k+1)
			dFlat := mlx.Reshape(mlx.Slice(verifyArr, []int{0, 1}, []int{1, k + 1}, []int{1, 1}), k)
			if err := mlx.Eval(dFlat, tArgmax); err != nil {
				return genTokens, "", fmt.Errorf("eval greedy verify: %w", err)
			}
			var err1, err2 error
			draftIDs, err1 = mlx.ToSlice[int32](dFlat)
			targetIDs, err2 := mlx.ToSlice[int32](tArgmax)
			if err1 != nil || err2 != nil {
				return genTokens, "", fmt.Errorf("read greedy verify ids: %v / %v", err1, err2)
			}
			accepted = 0
			for i := 0; i < k; i++ {
				if draftIDs[i] == targetIDs[i] {
					accepted++
				} else {
					break
				}
			}
			nextTok = targetIDs[accepted]
		} else {
			// Fast top-S shortlist (O(V) Argpartition instead of O(V log V) 1.2M-element ArgsortAxis):
			// evaluates only ~14 KB total and samples residual/bonus tokens on CPU in ~5µs
			// with ZERO second GPU sync and ZERO 9 MB vocab probability materialization!
			vSize := targetLogits.Shape()[2]
			shortS := specShortlistSize
			if params.topK > 0 && params.topK < shortS {
				shortS = params.topK
			}
			if shortS > vSize {
				shortS = vSize
			}

			tFlat := mlx.Reshape(mlx.Astype(targetLogits, mlx.Float32), k+1, vSize)
			tScaled := mlx.Multiply(tFlat, invTempArr)
			tLSE := mlx.LogsumexpAxis(tScaled, -1, false) // [k+1] float32

			var topIdx *mlx.Array
			if shortS < vSize {
				part := mlx.ArgpartitionAxis(mlx.Negative(tScaled), int32(shortS-1), -1)
				topIdx = mlx.Astype(mlx.Slice(part, []int{0, 0}, []int{k + 1, shortS}, []int{1, 1}), mlx.Int32)
			} else {
				iotaRow := mlx.Reshape(mlx.Arange(0, float64(vSize), 1, mlx.Int32), 1, vSize)
				topIdx = mlx.Tile(iotaRow, []int{k + 1, 1})
			}
			topTLogits := mlx.TakeAlongAxis(tScaled, topIdx, -1) // [k+1, S] float32

			dFlat := mlx.Reshape(mlx.Slice(verifyArr, []int{0, 1}, []int{1, k + 1}, []int{1, 1}), k)
			dIdx2D := mlx.Reshape(dFlat, k, 1)
			dScaledStack, err := mlx.ConcatenateAxis(draftScaled, 0) // [k, V]
			if err != nil {
				return genTokens, "", fmt.Errorf("stack draft scaled: %w", err)
			}
			dLSEStack, err := mlx.ConcatenateAxis(draftLSE, 0) // [k, 1]
			if err != nil {
				return genTokens, "", fmt.Errorf("stack draft lse: %w", err)
			}
			qAtDraft := mlx.Reshape(mlx.Exp(mlx.Subtract(mlx.TakeAlongAxis(dScaledStack, dIdx2D, 1), dLSEStack)), k)
			topIdxFirstK := mlx.Slice(topIdx, []int{0, 0}, []int{k, shortS}, []int{1, 1})
			qAtTop := mlx.Exp(mlx.Subtract(mlx.TakeAlongAxis(dScaledStack, topIdxFirstK, 1), dLSEStack)) // [k, S]

			if err := mlx.Eval(dFlat, topIdx, topTLogits, tLSE, qAtDraft, qAtTop); err != nil {
				return genTokens, "", fmt.Errorf("eval stochastic verify: %w", err)
			}
			var e1, e2, e3, e4, e5, e6 error
			draftIDs, e1 = mlx.ToSlice[int32](dFlat)
			topIdxVals, e2 := mlx.ToSlice[int32](topIdx)
			topTLogitVals, e3 := mlx.ToSlice[float32](topTLogits)
			tLSEVals, e4 := mlx.ToSlice[float32](tLSE)
			qAtDraftVals, e5 := mlx.ToSlice[float32](qAtDraft)
			qAtTopVals, e6 := mlx.ToSlice[float32](qAtTop)
			if e1 != nil || e2 != nil || e3 != nil || e4 != nil || e5 != nil || e6 != nil {
				return genTokens, "", fmt.Errorf("read stochastic verify: %v / %v / %v / %v / %v / %v", e1, e2, e3, e4, e5, e6)
			}

			renormTopK := params.topK > 0 && params.topK <= shortS
			accepted, nextTok = acceptOrSampleShortlist(
				k, shortS,
				draftIDs, topIdxVals, topTLogitVals, tLSEVals, qAtDraftVals, qAtTopVals,
				params.topP, renormTopK,
			)
		}

		if profile {
			phases.eval += time.Since(t0)
		}
		totalAccepted += accepted

		// 2d. Emit accepted drafts + nextTok, stopping BEFORE emitting any EOS token.
		stoppedEarly := false
		commitCount := accepted + 1 // default: commit [tok0, d_0..d_{accepted-1}], leaving nextTok as next tok0
		for i := 0; i < accepted; i++ {
			tok := draftIDs[i]
			genTokens = append(genTokens, tok)
			if isEOSToken(tok, params.eosTokens) {
				commitCount = i + 1 // commit [tok0, d_0..d_{i-1}], leaving EOS tok un-fed
				finishReason = "stop"
				stoppedEarly = true
				break
			}
			if onToken(tok) {
				commitCount = i + 1
				finishReason = "stop"
				stoppedEarly = true
				break
			}
			if len(genTokens) >= params.maxTokens {
				commitCount = i + 1
				finishReason = "length"
				stoppedEarly = true
				break
			}
		}
		if !stoppedEarly {
			genTokens = append(genTokens, nextTok)
			if isEOSToken(nextTok, params.eosTokens) {
				finishReason = "stop"
				stoppedEarly = true
			} else if onToken(nextTok) {
				finishReason = "stop"
				stoppedEarly = true
			} else if len(genTokens) >= params.maxTokens {
				finishReason = "length"
				stoppedEarly = true
			}
		}

		if profile {
			t0 = time.Now()
		}

		// 2e. O(1) commit/rollback of target and MTP caches to exact commitCount!
		sm.CommitSpec(e.cache, commitCount, k+1)

		// Rewind MTP cache back to baseOffset (keeps slot baseOffset-1 which already
		// paired (tok0, oldFrontierHidden) accurately!).
		sm.RewindMTPCache(e.mtpCache, baseOffset)
		hcH := targetMultiHidden.Shape()[2]
		frontierHidden = mlx.Slice(targetMultiHidden, []int{0, commitCount - 1, 0}, []int{1, commitCount, hcH}, []int{1, 1, 1})
		e.mtpFrontierHidden = frontierHidden

		evalState := make([]*mlx.Array, 0, 140)
		evalState = append(evalState, frontierHidden)

		if !stoppedEarly {
			// Batch accepted draft pairs + next round's j=0 frontier pair into ONE 1-layer
			// MTP forward pass, and immediately sample next round's d_0 inside AsyncEval
			// so it finishes on GPU while Go cleans up and starts the next round!
			catchIDs := make([]int32, commitCount)
			copy(catchIDs, draftIDs[:accepted])
			catchIDs[accepted] = nextTok
			catchToks, err := mlx.FromSlice(catchIDs, []int{1, commitCount}, mlx.Int32)
			if err != nil {
				return genTokens, "", fmt.Errorf("build mtp catchup tokens: %w", err)
			}
			catchHids := mlx.Slice(targetMultiHidden, []int{0, 0, 0}, []int{1, commitCount, hcH}, []int{1, 1, 1})
			var nextLogits *mlx.Array
			nextLogits, heldAuxHidden = sm.CatchUpAndHoldMTP(ctx, catchToks, catchHids, e.mtpCache, baseOffset)
			if greedy {
				heldTok0 = mlx.Reshape(mlx.Astype(mlx.ArgmaxAxis(nextLogits, -1, false), mlx.Int32), 1, 1)
				evalState = append(evalState, heldTok0, heldAuxHidden)
			} else {
				heldScaled0, heldLSE0, heldTok0 = sampleDraftLogits(nextLogits, invTempArr)
				evalState = append(evalState, heldTok0, heldLSE0, heldAuxHidden)
			}
		} else {
			// End of turn: only catch up acceptedCommitted tokens so mtpCache.Offset() == targetOffset-1
			// matches the multi-turn prefix reuse invariant.
			acceptedCommitted := commitCount - 1
			if acceptedCommitted > 0 {
				accToks := mlx.Slice(verifyArr, []int{0, 1}, []int{1, 1 + acceptedCommitted}, []int{1, 1})
				accHids := mlx.Slice(targetMultiHidden, []int{0, 0, 0}, []int{1, acceptedCommitted, hcH}, []int{1, 1, 1})
				sm.CatchUpMTPCache(ctx, accToks, accHids, e.mtpCache, baseOffset)
			}
		}

		// Materialize committed cache states + held MTP outputs asynchronously so the
		// rejected draft states can be freed immediately, then flush the MLX free queue!
		evalState = append(evalState, e.cache.InnerState()...)
		if e.mtpCache != nil {
			evalState = append(evalState, e.mtpCache.InnerState()...)
		}
		_ = mlx.AsyncEval(evalState...)
		mlx.FlushFreeQueue()

		if profile {
			phases.catchup += time.Since(t0)
		}

		if stoppedEarly {
			return genTokens, finishReason, nil
		}

		// Adaptive draft depth in [1, 2] for MoE bandwidth efficiency (override with MONO_DRAFT_DEPTH).
		if fixedDepth == 0 {
			if accepted == k {
				fullAcceptStreak++
				if fullAcceptStreak >= 3 && draftDepth < 2 {
					draftDepth = 2
					fullAcceptStreak = 0
				}
			} else {
				fullAcceptStreak = 0
				if draftDepth > 1 {
					draftDepth = 1
				}
			}
		}
		tok0 = nextTok
	}

	return genTokens, "length", nil
}

// sampleDraftLogits returns lazy (scaledLogits [1,V], lse [1,1], sampledToken [1,1])
// without writing a [1,V] softmax probability buffer to unified memory.
func sampleDraftLogits(logits, invTemp *mlx.Array) (scaled, lse, tokArr *mlx.Array) {
	v := logits.Shape()[len(logits.Shape())-1]
	flat := mlx.Reshape(mlx.Astype(logits, mlx.Float32), 1, v)
	scaled = mlx.Multiply(flat, invTemp)
	lse = mlx.LogsumexpAxis(scaled, -1, true)
	tok := random.Categorical(scaled, -1, nil, nil)
	return scaled, lse, mlx.Reshape(mlx.Astype(tok, mlx.Int32), 1, 1)
}

// buildShortlistProbs sorts one row's top-S candidates descending, applies top-P
// truncation, and returns normalized probabilities in probs[:keep] aligned with cands[:keep].
func buildShortlistProbs(
	rowIdx []int32,
	rowLogits []float32,
	rowLSE float64,
	topP float64,
	renormTopK bool,
	cands []shortlistCand,
	probs []float64,
) int {
	n := len(rowIdx)
	for j := 0; j < n; j++ {
		cands[j] = shortlistCand{
			id:      rowIdx[j],
			logit:   float64(rowLogits[j]),
			origIdx: j,
		}
	}
	sort.Slice(cands[:n], func(i, j int) bool {
		return cands[i].logit > cands[j].logit
	})

	lse := rowLSE
	if renormTopK && n > 0 {
		maxL := cands[0].logit
		sumExp := 0.0
		for j := 0; j < n; j++ {
			sumExp += math.Exp(cands[j].logit - maxL)
		}
		lse = maxL + math.Log(sumExp)
	}

	keep := n
	sumP := 0.0
	if topP > 0 && topP < 1.0 {
		cum := 0.0
		for j := 0; j < n; j++ {
			p := math.Exp(cands[j].logit - lse)
			probs[j] = p
			cum += p
			sumP += p
			if cum >= topP {
				keep = j + 1
				break
			}
		}
	} else {
		for j := 0; j < n; j++ {
			p := math.Exp(cands[j].logit - lse)
			probs[j] = p
			sumP += p
		}
	}
	if keep < 1 && n > 0 {
		keep = 1
	}
	if sumP > 0 {
		inv := 1.0 / sumP
		for j := 0; j < keep; j++ {
			probs[j] *= inv
		}
	} else if keep > 0 {
		probs[0] = 1.0
	}
	return keep
}

func sampleCategoricalCPU(cands []shortlistCand, weights []float64, n int) int32 {
	total := 0.0
	for j := 0; j < n; j++ {
		if weights[j] > 0 {
			total += weights[j]
		}
	}
	if total <= 0 {
		return cands[0].id
	}
	u := rand.Float64() * total
	acc := 0.0
	for j := 0; j < n; j++ {
		if weights[j] > 0 {
			acc += weights[j]
			if u <= acc {
				return cands[j].id
			}
		}
	}
	return cands[n-1].id
}

func acceptOrSampleShortlist(
	k, shortS int,
	draftIDs []int32,
	topIdxVals []int32,
	topTLogitVals []float32,
	tLSEVals []float32,
	qAtDraftVals []float32,
	qAtTopVals []float32,
	topP float64,
	renormTopK bool,
) (accepted int, nextTok int32) {
	cands := make([]shortlistCand, shortS)
	probs := make([]float64, shortS)
	residual := make([]float64, shortS)

	for i := 0; i < k; i++ {
		off := i * shortS
		keep := buildShortlistProbs(
			topIdxVals[off:off+shortS],
			topTLogitVals[off:off+shortS],
			float64(tLSEVals[i]),
			topP,
			renormTopK,
			cands,
			probs,
		)
		d := draftIDs[i]
		pDraft := 0.0
		for j := 0; j < keep; j++ {
			if cands[j].id == d {
				pDraft = probs[j]
				break
			}
		}
		qDraft := float64(qAtDraftVals[i])
		if pDraft > 0 && (qDraft <= 0 || pDraft >= qDraft || rand.Float64() <= pDraft/qDraft) {
			accepted++
			continue
		}
		// Rejected at position i: sample exact replacement from norm(max(0, p_i - q_i)) on CPU.
		qRow := qAtTopVals[off : off+shortS]
		resSum := 0.0
		for j := 0; j < keep; j++ {
			diff := probs[j] - float64(qRow[cands[j].origIdx])
			if diff > 0 {
				residual[j] = diff
				resSum += diff
			} else {
				residual[j] = 0
			}
		}
		if resSum > 1e-12 {
			return accepted, sampleCategoricalCPU(cands, residual, keep)
		}
		return accepted, sampleCategoricalCPU(cands, probs, keep)
	}

	// All K draft tokens accepted: sample bonus token from row k on CPU.
	off := k * shortS
	keep := buildShortlistProbs(
		topIdxVals[off:off+shortS],
		topTLogitVals[off:off+shortS],
		float64(tLSEVals[k]),
		topP,
		renormTopK,
		cands,
		probs,
	)
	return accepted, sampleCategoricalCPU(cands, probs, keep)
}

// samplePrefillAndFrontier samples tok0 and evaluates frontierHidden in ONE single mlx.Eval
// using the fast shortlist path (no 248K ArgsortAxis).
func samplePrefillAndFrontier(ctx context.Context, logits, frontierHidden *mlx.Array, temp, topP float64, topK int) (int32, error) {
	if temp < 0.01 {
		tok32 := mlx.Reshape(mlx.Astype(mlx.ArgmaxAxis(logits, -1, false), mlx.Int32), 1)
		if frontierHidden != nil {
			if err := mlx.Eval(tok32, frontierHidden); err != nil {
				return 0, err
			}
		} else if err := mlx.Eval(tok32); err != nil {
			return 0, err
		}
		vals, err := mlx.ToSlice[int32](tok32)
		if err != nil || len(vals) == 0 {
			return 0, fmt.Errorf("read greedy prefill token: %w", err)
		}
		return vals[0], nil
	}

	shape := logits.Shape()
	vSize := shape[len(shape)-1]
	shortS := specShortlistSize
	if topK > 0 && topK < shortS {
		shortS = topK
	}
	if shortS > vSize {
		shortS = vSize
	}

	invTemp, err := mlx.ScalarAs(float32(1.0/temp), mlx.Float32)
	if err != nil {
		return 0, err
	}
	defer invTemp.Free()

	flat := mlx.Reshape(mlx.Astype(logits, mlx.Float32), 1, vSize)
	scaled := mlx.Multiply(flat, invTemp)
	lse := mlx.LogsumexpAxis(scaled, -1, false)
	var topIdx *mlx.Array
	if shortS < vSize {
		part := mlx.ArgpartitionAxis(mlx.Negative(scaled), int32(shortS-1), -1)
		topIdx = mlx.Astype(mlx.Slice(part, []int{0, 0}, []int{1, shortS}, []int{1, 1}), mlx.Int32)
	} else {
		topIdx = mlx.Reshape(mlx.Arange(0, float64(vSize), 1, mlx.Int32), 1, vSize)
	}
	topLogits := mlx.TakeAlongAxis(scaled, topIdx, -1)

	toEval := []*mlx.Array{topIdx, topLogits, lse}
	if frontierHidden != nil {
		toEval = append(toEval, frontierHidden)
	}
	if err := mlx.Eval(toEval...); err != nil {
		// Fallback to mlx-go-lm sampler if anything unexpected happens.
		tok, fErr := sampleTokenID(ctx, logits, temp, topP, topK)
		if fErr != nil {
			return 0, err
		}
		if frontierHidden != nil {
			if evalErr := mlx.Eval(frontierHidden); evalErr != nil {
				return 0, evalErr
			}
		}
		return tok, nil
	}
	idxVals, e1 := mlx.ToSlice[int32](topIdx)
	logitVals, e2 := mlx.ToSlice[float32](topLogits)
	lseVals, e3 := mlx.ToSlice[float32](lse)
	if e1 != nil || e2 != nil || e3 != nil || len(lseVals) == 0 {
		return 0, fmt.Errorf("read prefill shortlist: %v / %v / %v", e1, e2, e3)
	}
	cands := make([]shortlistCand, shortS)
	probs := make([]float64, shortS)
	renormTopK := topK > 0 && topK <= shortS
	keep := buildShortlistProbs(idxVals, logitVals, float64(lseVals[0]), topP, renormTopK, cands, probs)
	return sampleCategoricalCPU(cands, probs, keep), nil
}

func sampleTokenID(ctx context.Context, logits *mlx.Array, temp, topP float64, topK int) (int32, error) {
	tokArr, err := sample.Token(ctx, logits, temp, topP, 0, topK)
	if err != nil {
		return 0, err
	}
	tok32 := tokArr
	if tok32.Dtype() != mlx.Int32 {
		tok32 = mlx.Astype(tok32, mlx.Int32)
	}
	if err := mlx.Eval(tok32); err != nil {
		return 0, err
	}
	vals, err := mlx.ToSlice[int32](tok32)
	if err != nil || len(vals) == 0 {
		return 0, fmt.Errorf("read sampled token: %w", err)
	}
	return vals[0], nil
}

type profilePhases struct {
	draft       time.Duration
	pleWait     time.Duration
	verifyOps   time.Duration
	verifyAsync time.Duration
	eval        time.Duration
	catchup     time.Duration
	pleComp     time.Duration
	hc          time.Duration
	linear      time.Duration
	attn        time.Duration
	moe         time.Duration
	lmhead      time.Duration
}

func (e *Engine) logProfile(
	promptToks int,
	prefillDur time.Duration,
	genToks int,
	decodeDur time.Duration,
	rounds, totalAccepted int,
	ph profilePhases,
) {
	pleMode := "n/a"
	if pm, ok := any(e.model).(interface{ PLEMode() string }); ok {
		pleMode = pm.PLEMode()
	}
	diagStr := ""
	if dm, ok := any(e.model).(interface{ DiagSummary() string }); ok {
		if s := dm.DiagSummary(); s != "" {
			diagStr = " | " + s
		}
	}
	prefillTPS := 0.0
	if prefillDur > 0 {
		prefillTPS = float64(promptToks) / prefillDur.Seconds()
	}
	decodeToks := genToks - 1
	if decodeToks < 0 {
		decodeToks = 0
	}
	decodeTPS := 0.0
	if decodeDur > 0 && decodeToks > 0 {
		decodeTPS = float64(decodeToks) / decodeDur.Seconds()
	}
	avgAccept := 0.0
	if rounds > 0 {
		avgAccept = float64(totalAccepted) / float64(rounds)
	}
	activeGB := float64(mlx.GetActiveMemory()) / (1024 * 1024 * 1024)
	devInfoStr := ""
	if mlx.Metal.IsAvailable() {
		if info, err := mlx.Metal.DeviceInfo(); err == nil {
			maxGB := float64(info.MaxRecommendedWorkingSetSize) / (1024 * 1024 * 1024)
			devInfoStr = fmt.Sprintf(" max=%.1fGB (%s)", maxGB, info.Architecture)
		}
	}
	fmt.Fprintf(os.Stderr,
		"\n[mono profile] prefill: %d tok in %s (%.1f tok/s) | decode: %d tok in %s (%.1f tok/s) | mtp: %d rounds, avg_accept=%.2f (%.2f tok/round) | phases: draft=%s ple=%s v_ops=%s v_async=%s eval=%s catchup=%s | v_ops_split: ple_lu=%s hc=%s lin=%s attn=%s moe=%s lmh=%s | ple=%s active=%.2fGB%s%s\n",
		promptToks, prefillDur.Round(time.Millisecond), prefillTPS,
		decodeToks, decodeDur.Round(time.Millisecond), decodeTPS,
		rounds, avgAccept, avgAccept+1.0,
		ph.draft.Round(time.Millisecond), ph.pleWait.Round(time.Millisecond),
		ph.verifyOps.Round(time.Millisecond), ph.verifyAsync.Round(time.Millisecond),
		ph.eval.Round(time.Millisecond), ph.catchup.Round(time.Millisecond),
		ph.pleComp.Round(time.Millisecond), ph.hc.Round(time.Millisecond),
		ph.linear.Round(time.Millisecond), ph.attn.Round(time.Millisecond),
		ph.moe.Round(time.Millisecond), ph.lmhead.Round(time.Millisecond),
		pleMode, activeGB, devInfoStr, diagStr,
	)
}
