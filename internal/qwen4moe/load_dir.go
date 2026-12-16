package qwen4moe

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"

	"github.com/tmc/mlx-go/mlx"
)

// LoadWeightsFromDir loads a Qwen4-MoE checkpoint directory using Ollama's
// memory-efficient loading strategy:
//  1. Scans safetensors JSON headers first without touching GPU memory.
//  2. Memory-maps NVFP4 PLE n-gram shards on the host (saves ~8-12 GB GPU RAM).
//  3. Skips loading any safetensors file containing only vision, MTP, or host-backed PLE tensors.
//  4. Eagerly evaluates loaded and derived weights before clearing MLX cache, and
//     caps MLX wired memory at min(activeMemory, maxRecommendedWorkingSetSize).
func (m *Model) LoadWeightsFromDir(ctx context.Context, modelDir string) error {
	weightFiles, err := filepath.Glob(filepath.Join(modelDir, "*.safetensors"))
	if err != nil {
		return fmt.Errorf("qwen4moe: glob safetensors in %s: %w", modelDir, err)
	}
	if len(weightFiles) == 0 {
		return fmt.Errorf("qwen4moe: no *.safetensors files found in %s", modelDir)
	}
	sort.Strings(weightFiles)

	// 1. Read safetensors headers in pure Go (no GPU allocation).
	indices := make([]*safetensorsFileIndex, 0, len(weightFiles))
	prefixRoot := "model.language_model."
	for _, f := range weightFiles {
		if ctx != nil && ctx.Err() != nil {
			return ctx.Err()
		}
		idx, err := readSafetensorsHeader(f)
		if err != nil {
			return err
		}
		indices = append(indices, idx)
		for _, cand := range []string{"model.language_model.", "language_model.model.", "model."} {
			if _, ok := idx.tensors[cand+"embed_tokens.weight"]; ok {
				prefixRoot = cand
			} else if _, ok := idx.tensors[cand+"embed_tokens"]; ok {
				prefixRoot = cand
			}
		}
	}

	// 2. Open host-backed mmap PLE tables (NVFP4 shards stay off GPU unless we have
	//    plenty of unified memory headroom to keep PLE GPU-resident with zero CPU sync).
	hostPLE, skippedPLE, err := openHostPLETablesFromIndex(m.cfg, indices, prefixRoot)
	if err != nil {
		return err
	}
	var pleBytes uint64
	for _, idx := range indices {
		for name, meta := range idx.tensors {
			if skippedPLE[name] && meta.DataOffsets[1] > meta.DataOffsets[0] {
				pleBytes += uint64(meta.DataOffsets[1] - meta.DataOffsets[0])
			}
		}
	}
	m.hostPLE = hostPLE

	isSkipped := func(name string) bool {
		if shouldSkipTensor(name) {
			return true
		}
		return skippedPLE[name]
	}

	// 3. Load only safetensors files that contain at least one non-skipped tensor.
	//    Materialize each batch eagerly so the first forward pass never has to
	//    bundle disk reads + weight transforms + prefill into one Metal command buffer.
	weights := make(map[string]*mlx.Array)
	pendingEval := make([]*mlx.Array, 0, 256)
	flushEval := func() error {
		if len(pendingEval) == 0 {
			return nil
		}
		if err := mlx.Eval(pendingEval...); err != nil {
			return err
		}
		pendingEval = pendingEval[:0]
		return nil
	}

	for _, idx := range indices {
		if ctx != nil && ctx.Err() != nil {
			_ = m.Close()
			return ctx.Err()
		}
		needFile := false
		for name := range idx.tensors {
			if !isSkipped(name) {
				needFile = true
				break
			}
		}
		if !needFile {
			continue
		}

		loaded, _, err := mlx.LoadWeightFileWithMetadata(idx.path)
		if err != nil {
			_ = m.Close()
			return fmt.Errorf("qwen4moe: load %s: %w", filepath.Base(idx.path), err)
		}
		for name, arr := range loaded {
			if isSkipped(name) {
				if arr != nil {
					arr.Free()
				}
				continue
			}
			weights[name] = arr
			pendingEval = append(pendingEval, arr)
		}
		if len(pendingEval) >= 256 {
			if err := flushEval(); err != nil {
				_ = m.Close()
				return fmt.Errorf("qwen4moe: materialize weights: %w", err)
			}
		}
	}
	if err := flushEval(); err != nil {
		_ = m.Close()
		return fmt.Errorf("qwen4moe: materialize weights: %w", err)
	}

	// 3b. Promote PLE shards to GPU memory automatically if unified memory has >= 4 GiB
	//     headroom beyond active weights + PLE tables (eliminates per-token CPU sync stalls
	//     and unlocks full async CPU/GPU pipelining). Override with MONO_PLE_HOST=1 or 0.
	if len(m.hostPLE) > 0 && shouldPromotePLEToGPU(pleBytes) {
		_ = closeHostPLETables(m.hostPLE)
		m.hostPLE = nil
		for _, idx := range indices {
			needPLE := false
			for name := range idx.tensors {
				if skippedPLE[name] {
					needPLE = true
					break
				}
			}
			if !needPLE {
				continue
			}
			loaded, _, err := mlx.LoadWeightFileWithMetadata(idx.path)
			if err != nil {
				_ = m.Close()
				return fmt.Errorf("qwen4moe: load PLE %s: %w", filepath.Base(idx.path), err)
			}
			for name, arr := range loaded {
				if !skippedPLE[name] {
					if arr != nil && weights[name] != arr {
						arr.Free()
					}
					continue
				}
				weights[name] = arr
				pendingEval = append(pendingEval, arr)
			}
			if len(pendingEval) >= 256 {
				if err := flushEval(); err != nil {
					_ = m.Close()
					return fmt.Errorf("qwen4moe: materialize PLE weights: %w", err)
				}
			}
		}
		if err := flushEval(); err != nil {
			_ = m.Close()
			return fmt.Errorf("qwen4moe: materialize PLE weights: %w", err)
		}
	}

	// 4. Assemble layers and eagerly materialize all derived weights (weight+1,
	//    transposed dense weights, exp(A_log), transposed conv1d kernels, etc.).
	if err := m.LoadWeightsFromMap(weights); err != nil {
		_ = m.Close()
		return err
	}
	if err := m.materializeDerivedWeights(); err != nil {
		_ = m.Close()
		return fmt.Errorf("qwen4moe: materialize derived weights: %w", err)
	}
	clear(weights)
	runtime.GC()
	mlx.FlushFreeQueue()
	mlx.ClearCache()

	// 5. Cap wired memory at min(active, maxRecommended) just like Ollama so
	//    remaining unified memory stays available for Metal command buffers & KV cache.
	configureWiredMemory()
	return nil
}

func (m *Model) materializeDerivedWeights() error {
	var derived []*mlx.Array
	add := func(a *mlx.Array) {
		if a != nil {
			derived = append(derived, a)
		}
	}
	addLinear := func(l *linearLayer) {
		if l == nil {
			return
		}
		add(l.weight)
		add(l.weightT)
		add(l.globalScale)
	}
	addPacked := func(p *packedLinear) {
		if p == nil {
			return
		}
		if p.base != nil {
			add(p.base.weight)
			add(p.base.scales)
			add(p.base.weightT)
		}
		for _, gs := range p.gScales {
			add(gs)
		}
	}
	addHC := func(h *hyperConnection) {
		if h == nil {
			return
		}
		if h.norm != nil {
			add(h.norm.weight)
			add(h.norm.epsArr)
		}
		add(h.count)
		add(h.two)
		addPacked(h.packedInput)
		addLinear(h.inputMixDown)
		addLinear(h.inputMixUp)
		addLinear(h.blockInject)
	}

	if m.ropeConst != nil {
		add(m.ropeConst.invFreq)
		add(m.ropeConst.selector)
	}

	if m.embed != nil {
		add(m.embed.globalScale)
	}
	addLinear(m.lmHead)
	addHC(m.outputMix)

	for _, l := range m.layers {
		if l == nil {
			continue
		}
		addHC(l.AttnConn)
		addHC(l.MLPConn)
		if l.Linear != nil {
			addPacked(l.Linear.packedQKVZ)
			addPacked(l.Linear.packedBA)
			addLinear(l.Linear.inProjQKV)
			addLinear(l.Linear.inProjZ)
			addLinear(l.Linear.inProjB)
			addLinear(l.Linear.inProjA)
			addLinear(l.Linear.outProj)
			add(l.Linear.convWeight)
			add(l.Linear.convWeight2D)
			add(l.Linear.aExp)
			add(l.Linear.qkScale)
			add(l.Linear.qScale)
			add(l.Linear.kScale)
		}
		if l.Attention != nil {
			addPacked(l.Attention.packedQKV)
			addLinear(l.Attention.qProj)
			addLinear(l.Attention.kProj)
			addLinear(l.Attention.vProj)
			addLinear(l.Attention.oProj)
			add(l.Attention.zeroF32)
			add(l.Attention.invSqrtIdx)
			if l.Attention.qNorm != nil {
				add(l.Attention.qNorm.weight)
			}
			if l.Attention.kNorm != nil {
				add(l.Attention.kNorm.weight)
			}
			if l.Attention.indexer != nil {
				addLinear(l.Attention.indexer.qkProj)
				if l.Attention.indexer.qNorm != nil {
					add(l.Attention.indexer.qNorm.weight)
				}
				if l.Attention.indexer.kNorm != nil {
					add(l.Attention.indexer.kNorm.weight)
				}
			}
		}
		if l.MoE != nil {
			addLinear(l.MoE.gate)
			addLinear(l.MoE.sharedGate)
			add(l.MoE.topKIdx)
			if l.MoE.gateUp != nil {
				add(l.MoE.gateUp.weight)
				add(l.MoE.gateUp.globalScale)
			}
			if l.MoE.down != nil {
				add(l.MoE.down.weight)
				add(l.MoE.down.globalScale)
			}
			if l.MoE.shared != nil {
				addPacked(l.MoE.shared.packedGateUp)
				addLinear(l.MoE.shared.gateProj)
				addLinear(l.MoE.shared.upProj)
				addLinear(l.MoE.shared.downProj)
			}
		}
		if l.PLE != nil {
			add(l.PLE.convWeight)
			addLinear(l.PLE.keyProj)
			addLinear(l.PLE.valueProj)
			add(l.PLE.invSqrtH)
			add(l.PLE.gateEps)
			if l.PLE.normConv != nil {
				add(l.PLE.normConv.weight)
				add(l.PLE.normConv.epsArr)
			}
			if l.PLE.normKey != nil {
				add(l.PLE.normKey.weight)
				add(l.PLE.normKey.epsArr)
			}
			if l.PLE.normQuery != nil {
				add(l.PLE.normQuery.weight)
				add(l.PLE.normQuery.epsArr)
			}
			add(l.PLE.headOffsets)
			add(l.PLE.eosBoundary)
			for _, ms := range l.PLE.multiplierScales {
				add(ms)
			}
			for _, hm := range l.PLE.headModuli {
				add(hm)
			}
			add(l.PLE.shardRowsArr)
			add(l.PLE.zeroIDArr)
			for _, si := range l.PLE.shardIdxArrs {
				add(si)
			}
			for _, sh := range l.PLE.shards {
				if sh != nil {
					add(sh.globalScale)
				}
			}
		}
	}

	if m.mtp != nil {
		if m.mtp.embeddingNorm != nil {
			add(m.mtp.embeddingNorm.weight)
		}
		if m.mtp.hiddenNorm != nil {
			add(m.mtp.hiddenNorm.weight)
		}
		addLinear(m.mtp.fcEmbedding)
		addLinear(m.mtp.fcHidden)
		addHC(m.mtp.mixer)
		if m.mtp.draftHead != nil && m.mtp.draftHead != m.lmHead {
			add(m.mtp.draftHead.weight)
			add(m.mtp.draftHead.scales)
			add(m.mtp.draftHead.qbiases)
		}
		if m.mtp.layer != nil {
			addHC(m.mtp.layer.AttnConn)
			addHC(m.mtp.layer.MLPConn)
			if m.mtp.layer.Attention != nil {
				addPacked(m.mtp.layer.Attention.packedQKV)
				addLinear(m.mtp.layer.Attention.qProj)
				addLinear(m.mtp.layer.Attention.kProj)
				addLinear(m.mtp.layer.Attention.vProj)
				addLinear(m.mtp.layer.Attention.oProj)
				add(m.mtp.layer.Attention.zeroF32)
				add(m.mtp.layer.Attention.invSqrtIdx)
				if m.mtp.layer.Attention.qNorm != nil {
					add(m.mtp.layer.Attention.qNorm.weight)
				}
				if m.mtp.layer.Attention.kNorm != nil {
					add(m.mtp.layer.Attention.kNorm.weight)
				}
				if m.mtp.layer.Attention.indexer != nil {
					addLinear(m.mtp.layer.Attention.indexer.qkProj)
					if m.mtp.layer.Attention.indexer.qNorm != nil {
						add(m.mtp.layer.Attention.indexer.qNorm.weight)
					}
					if m.mtp.layer.Attention.indexer.kNorm != nil {
						add(m.mtp.layer.Attention.indexer.kNorm.weight)
					}
				}
			}
			if m.mtp.layer.MoE != nil {
				addLinear(m.mtp.layer.MoE.gate)
				addLinear(m.mtp.layer.MoE.sharedGate)
				add(m.mtp.layer.MoE.topKIdx)
				if m.mtp.layer.MoE.gateUp != nil {
					add(m.mtp.layer.MoE.gateUp.weight)
					add(m.mtp.layer.MoE.gateUp.globalScale)
				}
				if m.mtp.layer.MoE.down != nil {
					add(m.mtp.layer.MoE.down.weight)
					add(m.mtp.layer.MoE.down.globalScale)
				}
				if m.mtp.layer.MoE.shared != nil {
					addPacked(m.mtp.layer.MoE.shared.packedGateUp)
					addLinear(m.mtp.layer.MoE.shared.gateProj)
					addLinear(m.mtp.layer.MoE.shared.upProj)
					addLinear(m.mtp.layer.MoE.shared.downProj)
				}
			}
		}
	}

	const batchSize = 256
	for start := 0; start < len(derived); start += batchSize {
		end := start + batchSize
		if end > len(derived) {
			end = len(derived)
		}
		if err := mlx.Eval(derived[start:end]...); err != nil {
			return err
		}
	}
	return nil
}

func shouldPromotePLEToGPU(pleBytes uint64) bool {
	if v := os.Getenv("MONO_PLE_HOST"); v != "" {
		return v == "0" || v == "false"
	}
	if pleBytes == 0 || !mlx.Metal.IsAvailable() {
		return false
	}
	info, err := mlx.Metal.DeviceInfo()
	if err != nil || info.MaxRecommendedWorkingSetSize == 0 {
		return false
	}
	active := uint64(mlx.GetActiveMemory())
	const headroom = 4 * 1024 * 1024 * 1024 // keep >= 4 GiB for KV cache + activations
	return active+pleBytes+headroom <= uint64(info.MaxRecommendedWorkingSetSize)
}

func configureWiredMemory() {
	if !mlx.Metal.IsAvailable() {
		return
	}
	deviceInfo, err := mlx.Metal.DeviceInfo()
	if err != nil {
		return
	}
	maxRec := uint(deviceInfo.MaxRecommendedWorkingSetSize)
	active := mlx.GetActiveMemory()
	limit := active
	if maxRec > 0 && (limit == 0 || limit > maxRec) {
		limit = maxRec
	}
	if limit > 0 {
		mlx.SetWiredLimit(limit)
	}
}
