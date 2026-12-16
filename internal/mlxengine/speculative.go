package mlxengine

import (
	"context"
	"fmt"
	"math/rand/v2"

	"github.com/tmc/mlx-go-lm/mlxlm/llm/models"
	"github.com/tmc/mlx-go-lm/mlxlm/llm/sample"
	"github.com/tmc/mlx-go/mlx"
	"github.com/tmc/mlx-go/mlx/random"
)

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
}

type specDecodeParams struct {
	temp      float64
	topP      float64
	topK      int
	maxTokens int
	eosTokens []int32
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
	prefillLogits, frontierHidden := sm.PrefillForSpec(ctx, inputArr, e.cache, e.mtpCache, e.mtpFrontierHidden)
	tok0, err := sampleTokenID(ctx, prefillLogits, params.temp, params.topP, params.topK)
	if err != nil {
		return nil, "", fmt.Errorf("sample prefill token: %w", err)
	}
	if frontierHidden != nil {
		if evalErr := mlx.Eval(frontierHidden); evalErr != nil {
			return nil, "", fmt.Errorf("eval prefill frontier hidden: %w", evalErr)
		}
	}
	e.mtpFrontierHidden = frontierHidden

	genTokens = append(genTokens, tok0)
	if isEOSToken(tok0, params.eosTokens) {
		return genTokens, "stop", nil
	}
	if onToken(tok0) {
		return genTokens, "stop", nil
	}
	if len(genTokens) >= params.maxTokens {
		return genTokens, "length", nil
	}

	greedy := params.temp < 0.01
	draftDepth := 3
	zeroStreak := 0

	// 2. Speculative decode loop.
	for len(genTokens) < params.maxTokens {
		if ctx.Err() != nil {
			return genTokens, "", ctx.Err()
		}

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

		tok0Arr, err := mlx.FromSlice([]int32{tok0}, []int{1, 1}, mlx.Int32)
		if err != nil {
			return genTokens, "", err
		}

		// 2a. Draft K candidate tokens using the 1-layer MTP head (kept lazy across all K steps!).
		curTok := tok0Arr
		curHid := frontierHidden
		draftTokArrs := make([]*mlx.Array, k)
		var draftQProbs []*mlx.Array
		if !greedy {
			draftQProbs = make([]*mlx.Array, k)
		}
		for j := 0; j < k; j++ {
			dLogits, nextHid := sm.MTPDraftStep(ctx, curTok, curHid, e.mtpCache, mtpStartPos+j)
			var dTok *mlx.Array
			if greedy {
				dTok = mlx.Reshape(mlx.Astype(mlx.ArgmaxAxis(dLogits, -1, false), mlx.Int32), 1, 1)
			} else {
				// Pure temperature softmax on draft (no expensive 248K top-P sort on draft steps;
				// exact rejection sampling against target's WarpProbs preserves 100% exact distribution!).
				qProbs, sampledTok := sampleTemperatureProbs(dLogits, params.temp)
				draftQProbs[j] = qProbs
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
		targetLogits, targetMultiHidden := sm.VerifySpec(ctx, verifyArr, e.cache)

		// 2c. Exact lossless rejection sampling (only ~16-48 bytes transferred GPU->CPU!).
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
			tProbs := sample.WarpProbs(targetLogits, params.temp, params.topP, 0, params.topK) // [k+1, V] float32
			qStacked, err := mlx.ConcatenateAxis(draftQProbs, 0)                               // [k, V] float32
			if err != nil {
				return genTokens, "", fmt.Errorf("stack draft probs: %w", err)
			}
			dFlat := mlx.Reshape(mlx.Slice(verifyArr, []int{0, 1}, []int{1, k + 1}, []int{1, 1}), k)
			dIdx2D := mlx.Reshape(dFlat, k, 1)

			tFirstK := mlx.Slice(tProbs, []int{0, 0}, []int{k, tProbs.Shape()[1]}, []int{1, 1})
			pAtDraft := mlx.Reshape(mlx.TakeAlongAxis(tFirstK, dIdx2D, 1), k)
			qAtDraft := mlx.Reshape(mlx.TakeAlongAxis(qStacked, dIdx2D, 1), k)

			if err := mlx.Eval(dFlat, pAtDraft, qAtDraft, tProbs, qStacked); err != nil {
				return genTokens, "", fmt.Errorf("eval stochastic verify: %w", err)
			}
			var e1, e2, e3 error
			draftIDs, e1 = mlx.ToSlice[int32](dFlat)
			pVals, e2 := mlx.ToSlice[float32](pAtDraft)
			qVals, e3 := mlx.ToSlice[float32](qAtDraft)
			if e1 != nil || e2 != nil || e3 != nil {
				return genTokens, "", fmt.Errorf("read stochastic verify: %v / %v / %v", e1, e2, e3)
			}

			accepted = 0
			rejected := false
			for i := 0; i < k; i++ {
				p := float64(pVals[i])
				q := float64(qVals[i])
				if q <= 0 || p >= q || rand.Float64() <= p/q {
					if p > 0 {
						accepted++
						continue
					}
				}
				// Rejected at position i: sample exact replacement from norm(max(0, p_i - q_i)).
				vSize := tProbs.Shape()[1]
				pRow := mlx.Slice(tProbs, []int{i, 0}, []int{i + 1, vSize}, []int{1, 1})
				qRow := mlx.Slice(qStacked, []int{i, 0}, []int{i + 1, vSize}, []int{1, 1})
				nextTok, err = sampleResidualToken(pRow, qRow)
				if err != nil {
					return genTokens, "", fmt.Errorf("sample residual token: %w", err)
				}
				rejected = true
				break
			}
			if !rejected {
				// All K draft tokens accepted: sample bonus token from target's final row tProbs[k].
				vSize := tProbs.Shape()[1]
				bonusRow := mlx.Slice(tProbs, []int{k, 0}, []int{k + 1, vSize}, []int{1, 1})
				nextTok, err = sampleFromProbsRow(bonusRow)
				if err != nil {
					return genTokens, "", fmt.Errorf("sample bonus token: %w", err)
				}
			}
		}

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

		// 2e. O(1) commit/rollback of target and MTP caches to exact commitCount!
		sm.CommitSpec(e.cache, commitCount, k+1)

		// Rewind MTP cache back to baseOffset (keeps slot baseOffset-1 which already
		// paired (tok0, oldFrontierHidden) accurately!).
		sm.RewindMTPCache(e.mtpCache, baseOffset)
		acceptedCommitted := commitCount - 1 // number of draft tokens committed into target cache
		hcH := targetMultiHidden.Shape()[2]
		if acceptedCommitted > 0 {
			accToks := mlx.Slice(verifyArr, []int{0, 1}, []int{1, 1 + acceptedCommitted}, []int{1, 1})
			accHids := mlx.Slice(targetMultiHidden, []int{0, 0, 0}, []int{1, acceptedCommitted, hcH}, []int{1, 1, 1})
			sm.CatchUpMTPCache(ctx, accToks, accHids, e.mtpCache, baseOffset)
		}
		frontierHidden = mlx.Slice(targetMultiHidden, []int{0, commitCount - 1, 0}, []int{1, commitCount, hcH}, []int{1, 1, 1})
		e.mtpFrontierHidden = frontierHidden

		// Materialize committed cache states + frontierHidden asynchronously so the
		// rejected draft states can be freed immediately.
		evalState := make([]*mlx.Array, 0, 128)
		evalState = append(evalState, frontierHidden)
		evalState = append(evalState, e.cache.InnerState()...)
		if e.mtpCache != nil {
			evalState = append(evalState, e.mtpCache.InnerState()...)
		}
		_ = mlx.AsyncEval(evalState...)

		if stoppedEarly {
			return genTokens, finishReason, nil
		}

		// Adaptive draft depth: push up to 4 on high acceptance, pull back to 2 on misses.
		if accepted == k && draftDepth < 4 {
			draftDepth++
			zeroStreak = 0
		} else if accepted == 0 {
			zeroStreak++
			if zeroStreak >= 2 && draftDepth > 2 {
				draftDepth--
			}
		} else {
			zeroStreak = 0
		}
		tok0 = nextTok
	}

	return genTokens, "length", nil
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

func sampleTemperatureProbs(logits *mlx.Array, temp float64) (probsRow *mlx.Array, tokArr *mlx.Array) {
	v := logits.Shape()[len(logits.Shape())-1]
	flat := mlx.Reshape(mlx.Astype(logits, mlx.Float32), 1, v)
	invTemp, err := mlx.ScalarAs(float32(1.0/temp), mlx.Float32)
	if err != nil {
		panic(err)
	}
	scaled := mlx.Multiply(flat, invTemp)
	probs := mlx.SoftmaxAxis(scaled, -1, true)
	tok := random.Categorical(scaled, -1, nil, nil)
	return probs, mlx.Reshape(mlx.Astype(tok, mlx.Int32), 1, 1)
}

func sampleResidualToken(pRow, qRow *mlx.Array) (int32, error) {
	zero, err := mlx.ScalarAs(float32(0), mlx.Float32)
	if err != nil {
		return 0, err
	}
	diff := mlx.Maximum(mlx.Subtract(pRow, qRow), zero)
	// Guard against all-zero numerical edge case by falling back to pRow.
	sum := mlx.SumAxis(diff, -1, true)
	eps, err := mlx.ScalarAs(float32(1e-12), mlx.Float32)
	if err != nil {
		return 0, err
	}
	safeProbs := mlx.Where(mlx.Greater(sum, eps), diff, pRow)
	return sampleFromProbsRow(safeProbs)
}

func sampleFromProbsRow(probsRow *mlx.Array) (int32, error) {
	eps, err := mlx.ScalarAs(float32(1e-30), mlx.Float32)
	if err != nil {
		return 0, err
	}
	logP := mlx.Log(mlx.Maximum(probsRow, eps))
	tok := mlx.Astype(random.Categorical(logP, -1, nil, nil), mlx.Int32)
	if err := mlx.Eval(tok); err != nil {
		return 0, err
	}
	vals, err := mlx.ToSlice[int32](tok)
	if err != nil || len(vals) == 0 {
		return 0, fmt.Errorf("read categorical token: %w", err)
	}
	return vals[0], nil
}
