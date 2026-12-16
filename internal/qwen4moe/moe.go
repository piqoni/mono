package qwen4moe

import (
	"github.com/tmc/mlx-go/mlx"
)

type denseMLP struct {
	gateProj *linearLayer
	upProj   *linearLayer
	downProj *linearLayer
}

func (m *denseMLP) Forward(x *mlx.Array) *mlx.Array {
	return m.downProj.Forward(swiGLU(m.gateProj.Forward(x), m.upProj.Forward(x)))
}

type sparseMoE struct {
	gate       *linearLayer
	gateUp     *expertProjection
	down       *expertProjection
	sharedGate *linearLayer
	shared     *denseMLP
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
	return &sparseMoE{
		gate:       gate,
		gateUp:     gateUp,
		down:       down,
		sharedGate: sharedGate,
		shared: &denseMLP{
			gateProj: sGate,
			upProj:   sUp,
			downProj: sDown,
		},
	}, nil
}

func (m *sparseMoE) Forward(x *mlx.Array, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	hidden := int(cfg.HiddenSize)
	topK := int(cfg.NumExpertsPerTok)

	probs := mlx.SoftmaxAxis(m.gate.Forward(x), -1, true)
	part := mlx.ArgpartitionAxis(mlx.Negative(probs), int32(topK-1), -1)
	indices := mlx.Slice(part, []int{0, 0, 0}, []int{B, L, topK}, []int{1, 1, 1})
	scores := mlx.TakeAlongAxis(probs, indices, -1)
	scores = mlx.Divide(scores, mlx.SumAxis(scores, -1, true))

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
	out := mlx.SumAxis(mlx.Multiply(diff, mlx.ExpandDims(scores, -1)), 2, false)

	shared := m.shared.Forward(x)
	shared = mlx.Multiply(shared, mlx.Sigmoid(m.sharedGate.Forward(x)))
	return mlx.Add(out, shared)
}
