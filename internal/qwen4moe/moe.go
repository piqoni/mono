package qwen4moe

import (
	"context"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
)

var (
	moeCompileOnce  sync.Once
	moeCombineComp  *mlxcompile.Compiled
	moeRouterMu     sync.Mutex
	moeRouterByTopK = make(map[int]*mlxcompile.Compiled)
)

func getCompiledMoECombine() *mlxcompile.Compiled {
	moeCompileOnce.Do(func() {
		moeCombineComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			diff, scores, shared, sharedGate := in[0], in[1], in[2], in[3]
			out := mlx.SumAxis(mlx.Multiply(diff, mlx.ExpandDims(scores, -1)), 2, false)
			gatedShared := mlx.Multiply(shared, mlx.Sigmoid(sharedGate))
			return []*mlx.Array{mlx.Add(out, gatedShared)}, nil
		}, mlxcompile.WithShapeless(true))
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
	if L == 1 {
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

	gateUp := m.gateUp.Forward(xFlat, idxFlat, doSort)
	gs := gateUp.Shape()
	mid := gs[len(gs)-1] / 2
	gate := mlx.Slice(gateUp, []int{0, 0, 0, 0}, []int{gs[0], gs[1], gs[2], mid}, []int{1, 1, 1, 1})
	up := mlx.Slice(gateUp, []int{0, 0, 0, mid}, []int{gs[0], gs[1], gs[2], gs[3]}, []int{1, 1, 1, 1})
	act := swiGLU(gate, up)
	down := m.down.Forward(act, idxFlat, doSort)
	if doSort {
		unsorted := mlx.TakeAxis(mlx.SqueezeAxis(mlx.SqueezeAxis(down, 2), 1), inverse, 0)
		down = mlx.Reshape(unsorted, nTok, topK, hidden)
	} else {
		down = mlx.SqueezeAxis(down, 2)
	}
	diff := mlx.Reshape(down, B, L, topK, hidden)

	shared := m.shared.Forward(x)
	sharedGate := m.sharedGate.Forward(x)
	if res, err := getCompiledMoECombine().Compute(ctx, diff, scores, shared, sharedGate); err == nil && len(res) == 1 {
		return res[0]
	}
	out := mlx.SumAxis(mlx.Multiply(diff, mlx.ExpandDims(scores, -1)), 2, false)
	return mlx.Add(out, mlx.Multiply(shared, mlx.Sigmoid(sharedGate)))
}
