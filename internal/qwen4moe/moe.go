package qwen4moe

import (
	"context"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
	"github.com/tmc/mlx-go/mlx/fast"
)

type moeSwiGLUCfgKey struct {
	dt     mlx.Dtype
	gsdt   mlx.Dtype
	rows   int
	d      int
	perExp bool
	hasGS  bool
}

type moeCombineCfgKey struct {
	dt   mlx.Dtype
	sdt  mlx.Dtype
	gdt  mlx.Dtype
	b, l int
	k, h int
}

var (
	moeCompileOnce      sync.Once
	moeCombineComp      *mlxcompile.Compiled
	moeSwiGLUScaledComp *mlxcompile.Compiled
	moeSwiGLURawComp    *mlxcompile.Compiled
	moeRouterMu         sync.Mutex
	moeRouterByTopK     = make(map[int]*mlxcompile.Compiled)

	moeMetalOnce     sync.Once
	moeSwiGLUKern    *fast.Kernel
	moeCombineKern   *fast.Kernel
	moeMetalErr      error
	moeSwiGLUCfgMu   sync.RWMutex
	moeSwiGLUCfgMap  = make(map[moeSwiGLUCfgKey]*fast.KernelConfig)
	moeCombineCfgMu  sync.RWMutex
	moeCombineCfgMap = make(map[moeCombineCfgKey]*fast.KernelConfig)
)

func initMoEMetalKernels() error {
	moeMetalOnce.Do(func() {
		const swigluSrc = `
uint idx = thread_position_in_grid.x;
uint total = uint(Rows) * uint(D);
if (idx >= total) return;
uint row = idx / uint(D);
uint d = idx % uint(D);
size_t base = size_t(row) * uint(2 * D);
float scale = HasGS ? float(gs[PerExp ? row : 0]) : 1.0f;
float g = float(gateUp[base + d]) * scale;
float u = float(gateUp[base + uint(D) + d]) * scale;
float sig = 1.0f / (1.0f + metal::exp(-g));
out[idx] = static_cast<T>(g * sig * u);
`
		moeSwiGLUKern, moeMetalErr = fast.MetalKernelWithHeader(
			"qwen4_moe_swiglu",
			[]string{"gateUp", "gs"},
			[]string{"out"},
			swigluSrc,
			"",
			true,
			false,
		)
		if moeMetalErr != nil {
			return
		}
		const combineSrc = `
uint idx = thread_position_in_grid.x;
uint total = uint(BL) * uint(H);
if (idx >= total) return;
uint tok = idx / uint(H);
uint h = idx % uint(H);
float acc = 0.0f;
size_t dbase = size_t(tok) * uint(K) * uint(H) + h;
size_t sbase = size_t(tok) * uint(K);
for (uint k = 0; k < uint(K); ++k) {
  acc += float(diff[dbase + k * uint(H)]) * float(scores[sbase + k]);
}
float sg = float(sharedGate[tok]);
float sig = 1.0f / (1.0f + metal::exp(-sg));
acc += float(shared[idx]) * sig;
out[idx] = static_cast<T>(acc);
`
		moeCombineKern, moeMetalErr = fast.MetalKernelWithHeader(
			"qwen4_moe_combine",
			[]string{"diff", "scores", "shared", "sharedGate"},
			[]string{"out"},
			combineSrc,
			"",
			true,
			false,
		)
	})
	return moeMetalErr
}

func moeSwiGLUMetal(gateUp, gs *mlx.Array, perExp bool) *mlx.Array {
	dt := gateUp.Dtype()
	if dt != mlx.Bfloat16 && dt != mlx.Float16 && dt != mlx.Float32 {
		return nil
	}
	shape := gateUp.Shape()
	if len(shape) != 4 || shape[2] != 1 || shape[3]%2 != 0 {
		return nil
	}
	if initMoEMetalKernels() != nil || moeSwiGLUKern == nil {
		return nil
	}
	hasGS := gs != nil
	gsIn := gs
	if !hasGS {
		gsIn = gateUp // unused when HasGS == 0
	}
	gsdt := gsIn.Dtype()
	if gsdt != mlx.Bfloat16 && gsdt != mlx.Float16 && gsdt != mlx.Float32 {
		return nil
	}
	rows := shape[0] * shape[1]
	d := shape[3] / 2
	key := moeSwiGLUCfgKey{dt: dt, gsdt: gsdt, rows: rows, d: d, perExp: perExp, hasGS: hasGS}
	moeSwiGLUCfgMu.RLock()
	kc := moeSwiGLUCfgMap[key]
	moeSwiGLUCfgMu.RUnlock()
	if kc == nil {
		total := rows * d
		grid := ((total + 255) / 256) * 256
		hasGSInt := 0
		if hasGS {
			hasGSInt = 1
		}
		perExpInt := 0
		if perExp {
			perExpInt = 1
		}
		kc = moeSwiGLUKern.NewConfig(
			[3]int{grid, 1, 1},
			[3]int{256, 1, 1},
			[][]int{{shape[0], shape[1], 1, d}},
			[]mlx.Dtype{dt},
			fast.Dtype("T", dt),
			fast.Int("Rows", rows),
			fast.Int("D", d),
			fast.Int("HasGS", hasGSInt),
			fast.Int("PerExp", perExpInt),
		)
		moeSwiGLUCfgMu.Lock()
		moeSwiGLUCfgMap[key] = kc
		moeSwiGLUCfgMu.Unlock()
	}
	return moeSwiGLUKern.ApplyConfig1(kc, []*mlx.Array{gateUp, gsIn})
}

func moeCombineMetal(diff, scores, shared, sharedGate *mlx.Array, b, l, k, h int) *mlx.Array {
	dt := diff.Dtype()
	sdt := scores.Dtype()
	gdt := sharedGate.Dtype()
	if (dt != mlx.Bfloat16 && dt != mlx.Float16 && dt != mlx.Float32) || shared.Dtype() != dt ||
		(sdt != mlx.Bfloat16 && sdt != mlx.Float16 && sdt != mlx.Float32) ||
		(gdt != mlx.Bfloat16 && gdt != mlx.Float16 && gdt != mlx.Float32) {
		return nil
	}
	if initMoEMetalKernels() != nil || moeCombineKern == nil {
		return nil
	}
	key := moeCombineCfgKey{dt: dt, sdt: sdt, gdt: gdt, b: b, l: l, k: k, h: h}
	moeCombineCfgMu.RLock()
	kc := moeCombineCfgMap[key]
	moeCombineCfgMu.RUnlock()
	if kc == nil {
		total := b * l * h
		grid := ((total + 255) / 256) * 256
		kc = moeCombineKern.NewConfig(
			[3]int{grid, 1, 1},
			[3]int{256, 1, 1},
			[][]int{{b, l, h}},
			[]mlx.Dtype{dt},
			fast.Dtype("T", dt),
			fast.Int("BL", b*l),
			fast.Int("K", k),
			fast.Int("H", h),
		)
		moeCombineCfgMu.Lock()
		moeCombineCfgMap[key] = kc
		moeCombineCfgMu.Unlock()
	}
	return moeCombineKern.ApplyConfig1(kc, []*mlx.Array{diff, scores, shared, sharedGate})
}

func getCompiledMoECombine() *mlxcompile.Compiled {
	moeCompileOnce.Do(func() {
		moeCombineComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			diff, scores, shared, sharedGate := in[0], in[1], in[2], in[3]
			out := mlx.SumAxis(mlx.Multiply(diff, mlx.ExpandDims(scores, -1)), 2, false)
			gatedShared := mlx.Multiply(shared, mlx.Sigmoid(sharedGate))
			return []*mlx.Array{mlx.Add(out, gatedShared)}, nil
		}, mlxcompile.WithShapeless(true))

		// Shape-specialized decode fused SwiGLU + split + optional per-expert globalScale.
		moeSwiGLUScaledComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			gateUp, gs := in[0], in[1]
			scaled := mlx.Multiply(gateUp, gs)
			parts := mlx.Split(scaled, 2, -1)
			gate, up := parts[0], parts[1]
			return []*mlx.Array{mlx.Multiply(mlx.Multiply(gate, mlx.Sigmoid(gate)), up)}, nil
		}, mlxcompile.WithShapeless(false))

		moeSwiGLURawComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			parts := mlx.Split(in[0], 2, -1)
			gate, up := parts[0], parts[1]
			return []*mlx.Array{mlx.Multiply(mlx.Multiply(gate, mlx.Sigmoid(gate)), up)}, nil
		}, mlxcompile.WithShapeless(false))
	})
	return moeCombineComp
}

func getCompiledMoERouter(topK int) *mlxcompile.Compiled {
	moeRouterMu.Lock()
	defer moeRouterMu.Unlock()
	if c, ok := moeRouterByTopK[topK]; ok {
		return c
	}
	// Shape-specialized compile (WithShapeless(false)) for L==1 decode: Argpartition +
	// TakeAxis cannot be compiled shapelessly in MLX because output shapes depend on L.
	c := mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
		logits, topKIdx := in[0], in[1]
		probs := mlx.SoftmaxAxis(logits, -1, true)
		part := mlx.ArgpartitionAxis(mlx.Negative(probs), int32(topK-1), -1)
		indices := mlx.TakeAxis(part, topKIdx, -1)
		scores := mlx.TakeAlongAxis(probs, indices, -1)
		scores = mlx.Divide(scores, mlx.SumAxis(scores, -1, true))
		return []*mlx.Array{indices, scores}, nil
	}, mlxcompile.WithShapeless(false))
	moeRouterByTopK[topK] = c
	return c
}

type denseMLP struct {
	packedGateUp *packedLinear // fused gate_proj + up_proj when compatible
	gateProj     *linearLayer
	upProj       *linearLayer
	downProj     *linearLayer
}

func (m *denseMLP) Forward(x *mlx.Array) *mlx.Array {
	var gate, up *mlx.Array
	if m.packedGateUp != nil {
		parts := m.packedGateUp.ForwardSplit(x)
		gate, up = parts[0], parts[1]
	} else {
		gate = m.gateProj.Forward(x)
		up = m.upProj.Forward(x)
	}
	return m.downProj.Forward(swiGLU(gate, up))
}

type sparseMoE struct {
	gate       *linearLayer
	gateUp     *expertProjection
	down       *expertProjection
	sharedGate *linearLayer
	shared     *denseMLP
	topKIdx    *mlx.Array // [0..topK-1] int32 for shapeless compiled router
}

func loadSparseMoE(cfg *Config, tensors map[string]*mlx.Array, prefix string) (*sparseMoE, error) {
	hidden := int(cfg.HiddenSize)
	gate, err := loadLinear(cfg, tensors, prefix+".gate", hidden)
	if err != nil {
		return nil, err
	}
	gateUp, err := loadExpertProjection(cfg, tensors, prefix+".experts.gate_up_proj", hidden)
	if err != nil {
		return nil, err
	}
	down, err := loadExpertProjection(cfg, tensors, prefix+".experts.down_proj", int(cfg.MoeIntermediateSize))
	if err != nil {
		return nil, err
	}
	sharedGate, err := loadLinear(cfg, tensors, prefix+".shared_expert_gate", hidden)
	if err != nil {
		return nil, err
	}
	sGate, err := loadLinear(cfg, tensors, prefix+".shared_expert.gate_proj", hidden)
	if err != nil {
		return nil, err
	}
	sUp, err := loadLinear(cfg, tensors, prefix+".shared_expert.up_proj", hidden)
	if err != nil {
		return nil, err
	}
	sDown, err := loadLinear(cfg, tensors, prefix+".shared_expert.down_proj", int(cfg.SharedExpertIntermediateSize))
	if err != nil {
		return nil, err
	}

	shared := &denseMLP{downProj: sDown}
	if packed := packLinears(sGate, sUp); packed != nil {
		shared.packedGateUp = packed
	} else {
		shared.gateProj = sGate
		shared.upProj = sUp
	}

	return &sparseMoE{
		gate:       gate,
		gateUp:     gateUp,
		down:       down,
		sharedGate: sharedGate,
		shared:     shared,
		topKIdx:    mlx.Arange(0, float64(cfg.NumExpertsPerTok), 1, mlx.Int32),
	}, nil
}

func (m *sparseMoE) Forward(ctx context.Context, x *mlx.Array, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	hidden := int(cfg.HiddenSize)
	topK := int(cfg.NumExpertsPerTok)

	routerLogits := m.gate.Forward(x)
	var indices, scores *mlx.Array
	// Use shape-specialized compiled router on L==1 decode (constant [B, 1, E] shape);
	// use eager ops on prefill chunks so arbitrary chunk tail lengths never retrace.
	if L == 1 && useSubgraphCompile() {
		if res, err := getCompiledMoERouter(topK).Compute(ctx, routerLogits, m.topKIdx); err == nil && len(res) == 2 {
			indices, scores = res[0], res[1]
		}
	}
	if indices == nil {
		probs := mlx.SoftmaxAxis(routerLogits, -1, true)
		part := mlx.ArgpartitionAxis(mlx.Negative(probs), int32(topK-1), -1)
		indices = mlx.Slice(part, []int{0, 0, 0}, []int{B, L, topK}, []int{1, 1, 1})
		scores = mlx.TakeAlongAxis(probs, indices, -1)
		scores = mlx.Divide(scores, mlx.SumAxis(scores, -1, true))
	}

	nTok := B * L
	xFlat := mlx.Reshape(x, nTok, 1, 1, hidden)
	idxFlat := mlx.Reshape(indices, nTok, topK)

	doSort := nTok >= 64
	var inverse *mlx.Array
	if doSort {
		all := mlx.Flatten(idxFlat, 0, -1)
		order := mlx.ArgsortAxis(all, 0)
		inverse = mlx.ArgsortAxis(order, 0)
		tokIdx := mlx.FloorDivide(order, mlx.ScalarInt32(int32(topK)))
		xFlat = mlx.ExpandDims(mlx.TakeAxis(mlx.SqueezeAxis(xFlat, 1), tokIdx, 0), 1)
		idxFlat = mlx.Reshape(mlx.TakeAxis(all, order, 0), nTok*topK, 1)
	}

	gateUpRaw := m.gateUp.ForwardRaw(xFlat, idxFlat, doSort)
	var act *mlx.Array
	if m.gateUp.globalScale != nil {
		gs := m.gateUp.globalScale
		if m.gateUp.globalScalePerExp {
			gs = mlx.TakeAxis(gs, idxFlat, 0)
		}
		act = moeSwiGLUMetal(gateUpRaw, gs, m.gateUp.globalScalePerExp)
		if act == nil {
			if m.gateUp.globalScalePerExp {
				is := idxFlat.Shape()
				gs = mlx.Reshape(gs, is[0], is[1], 1, 1)
			}
			if gs.Dtype() != gateUpRaw.Dtype() {
				gs = mlx.Astype(gs, gateUpRaw.Dtype())
			}
			if !doSort && L <= 8 && useSubgraphCompile() {
				getCompiledMoECombine()
				if res, err := moeSwiGLUScaledComp.Compute(ctx, gateUpRaw, gs); err == nil && len(res) == 1 {
					act = res[0]
				}
			}
			if act == nil {
				scaled := mlx.Multiply(gateUpRaw, gs)
				parts := mlx.Split(scaled, 2, -1)
				act = swiGLU(parts[0], parts[1])
			}
		}
	} else {
		act = moeSwiGLUMetal(gateUpRaw, nil, false)
		if act == nil {
			if !doSort && L <= 8 && useSubgraphCompile() {
				getCompiledMoECombine()
				if res, err := moeSwiGLURawComp.Compute(ctx, gateUpRaw); err == nil && len(res) == 1 {
					act = res[0]
				}
			}
			if act == nil {
				parts := mlx.Split(gateUpRaw, 2, -1)
				act = swiGLU(parts[0], parts[1])
			}
		}
	}

	// Fold down.globalScale into the tiny [B, L, topK] router scores instead of
	// multiplying the full [B, L, topK, hiddenSize] expert outputs!
	downRaw := m.down.ForwardRaw(act, idxFlat, doSort)
	if doSort {
		unsorted := mlx.TakeAxis(mlx.SqueezeAxis(mlx.SqueezeAxis(downRaw, 2), 1), inverse, 0)
		downRaw = mlx.Reshape(unsorted, nTok, topK, hidden)
	}
	diff := downRaw

	effScores := scores
	if m.down.globalScale != nil {
		dgs := m.down.globalScale
		if m.down.globalScalePerExp {
			dgs = mlx.TakeAxis(dgs, indices, 0)
		}
		if dgs.Dtype() != effScores.Dtype() {
			dgs = mlx.Astype(dgs, effScores.Dtype())
		}
		effScores = mlx.Multiply(effScores, dgs)
	}

	shared := m.shared.Forward(x)
	sharedGate := m.sharedGate.Forward(x)
	if out := moeCombineMetal(diff, effScores, shared, sharedGate, B, L, topK, hidden); out != nil {
		return out
	}
	if !doSort {
		diff = mlx.Reshape(mlx.SqueezeAxis(diff, 2), B, L, topK, hidden)
	} else {
		diff = mlx.Reshape(diff, B, L, topK, hidden)
	}
	if useSubgraphCompile() {
		if res, err := getCompiledMoECombine().Compute(ctx, diff, effScores, shared, sharedGate); err == nil && len(res) == 1 {
			return res[0]
		}
	}
	out := mlx.SumAxis(mlx.Multiply(diff, mlx.ExpandDims(effScores, -1)), 2, false)
	return mlx.Add(out, mlx.Multiply(shared, mlx.Sigmoid(sharedGate)))
}
