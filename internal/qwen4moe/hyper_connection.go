package qwen4moe

import (
	"context"
	"fmt"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
	"github.com/tmc/mlx-go/mlx/fast"
)

var (
	hcCompileOnce sync.Once
	hcSiLUComp    *mlxcompile.Compiled
	hcMixComp     *mlxcompile.Compiled
	hcInjectComp  *mlxcompile.Compiled
	hcNormComp    *mlxcompile.Compiled
)

func initHCCompiled() {
	hcCompileOnce.Do(func() {
		hcSiLUComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			x, count := in[0], in[1]
			scaled := mlx.Divide(x, count)
			return []*mlx.Array{mlx.Multiply(scaled, mlx.Sigmoid(scaled))}, nil
		}, mlxcompile.WithShapeless(true))

		hcMixComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			streams, mix, count := in[0], in[1], in[2]
			return []*mlx.Array{mlx.Divide(mlx.SumAxis(mlx.Multiply(streams, mlx.Sigmoid(mix)), 2, false), count)}, nil
		}, mlxcompile.WithShapeless(true))

		hcInjectComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			residual, branch, logits, count, two := in[0], in[1], in[2], in[3], in[4]
			weight := mlx.Multiply(mlx.Sigmoid(mlx.Divide(logits, count)), two)
			update := mlx.Multiply(mlx.ExpandDims(weight, -1), mlx.ExpandDims(branch, -2))
			return []*mlx.Array{mlx.Add(residual, update)}, nil
		}, mlxcompile.WithShapeless(true))

		hcNormComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			x, weight, eps := in[0], in[1], in[2]
			dt := x.Dtype()
			v := mlx.Astype(x, mlx.Float32)
			ms := mlx.MeanAxis(mlx.Multiply(v, v), -1, true)
			invRMS := mlx.Rsqrt(mlx.Add(ms, eps))
			out := mlx.Multiply(mlx.Multiply(v, invRMS), mlx.Astype(weight, mlx.Float32))
			return []*mlx.Array{mlx.Astype(out, dt)}, nil
		}, mlxcompile.WithShapeless(true))
	})
}

type streamRMSNorm struct {
	weight    *mlx.Array // [hcCount, hiddenSize], already zero-centered (+1)
	epsArr    *mlx.Array // scalar float32 eps precomputed at load
	hcCount   int
	hiddenDim int
	eps       float32
}

func loadStreamNorm(tensors map[string]*mlx.Array, prefix string, cfg *Config) (*streamRMSNorm, error) {
	w, err := requiredArray(tensors, prefix+".weight", prefix)
	if err != nil {
		return nil, err
	}
	want := int(cfg.HCCount * cfg.HiddenSize)
	if w.Size() != want {
		return nil, fmt.Errorf("%s has %d elements, want %d", prefix, w.Size(), want)
	}
	one := mustScalarAs(1, w.Dtype())
	wPlus1 := mlx.Reshape(mlx.Add(w, one), int(cfg.HCCount), int(cfg.HiddenSize))
	return &streamRMSNorm{
		weight:    wPlus1,
		epsArr:    mustScalarFloat32(cfg.RMSNormEps),
		hcCount:   int(cfg.HCCount),
		hiddenDim: int(cfg.HiddenSize),
		eps:       cfg.RMSNormEps,
	}, nil
}

// Forward normalizes each stream independently across its HiddenSize axis,
// preserving the input tensor's original shape ([B, L, hcCount*H] or [B, L, hcCount, H]).
func (n *streamRMSNorm) Forward(ctx context.Context, x *mlx.Array) *mlx.Array {
	initHCCompiled()
	origShape := x.Shape()
	flat := origShape[len(origShape)-1] == n.hcCount*n.hiddenDim
	if flat {
		reshaped := make([]int, 0, len(origShape)+1)
		reshaped = append(reshaped, origShape[:len(origShape)-1]...)
		reshaped = append(reshaped, n.hcCount, n.hiddenDim)
		x = mlx.Reshape(x, reshaped...)
	}
	var out *mlx.Array
	if res, err := hcNormComp.Compute(ctx, x, n.weight, n.epsArr); err == nil && len(res) == 1 {
		out = res[0]
	} else {
		normed := fast.RMSNorm(x, nil, n.eps, nil)
		w := n.weight
		if w.Dtype() != x.Dtype() {
			w = mlx.Astype(w, x.Dtype())
		}
		out = mlx.Multiply(normed, w)
	}
	if flat {
		return mlx.Reshape(out, origShape...)
	}
	return out
}

type hyperConnection struct {
	norm         *streamRMSNorm
	packedInput  *packedLinear // fused input_mix_weight_down + block_inject_weight when compatible
	inputMixDown *linearLayer
	inputMixUp   *linearLayer
	blockInject  *linearLayer
	count        *mlx.Array
	two          *mlx.Array
}

type hyperConnectionState struct {
	residual *mlx.Array
	normed   *mlx.Array
	inject   *mlx.Array
}

func loadHyperConnection(cfg *Config, tensors map[string]*mlx.Array, prefix string, withInjection bool) (*hyperConnection, error) {
	norm, err := loadStreamNorm(tensors, prefix+".hc_norm", cfg)
	if err != nil {
		return nil, err
	}
	streamDim := int(cfg.HCCount * cfg.HiddenSize)
	mixDown, err := loadLinear(cfg, tensors, prefix+".input_mix_weight_down", streamDim)
	if err != nil {
		return nil, err
	}
	mixUp, err := loadLinear(cfg, tensors, prefix+".input_mix_weight_up", mixDown.OutputDim())
	if err != nil {
		return nil, err
	}
	dt := norm.weight.Dtype()
	h := &hyperConnection{
		norm:         norm,
		inputMixDown: mixDown,
		inputMixUp:   mixUp,
		count:        mustScalarAs(float32(cfg.HCCount), dt),
		two:          mustScalarAs(2, dt),
	}
	if withInjection {
		inject, err := loadLinear(cfg, tensors, prefix+".block_inject_weight", streamDim)
		if err != nil {
			return nil, err
		}
		if packed := packLinears(mixDown, inject); packed != nil {
			h.packedInput = packed
			h.inputMixDown = nil
			h.blockInject = nil
		} else {
			h.blockInject = inject
		}
	}
	return h, nil
}

func (h *hyperConnection) countFor(dt mlx.Dtype) *mlx.Array {
	if h.count.Dtype() == dt {
		return h.count
	}
	return mlx.Astype(h.count, dt)
}

func (h *hyperConnection) twoFor(dt mlx.Dtype) *mlx.Array {
	if h.two.Dtype() == dt {
		return h.two
	}
	return mlx.Astype(h.two, dt)
}

func expandStreams(x *mlx.Array, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	expanded := mlx.Tile(mlx.ExpandDims(x, -2), []int{1, 1, int(cfg.HCCount), 1})
	return mlx.Reshape(expanded, B, L, int(cfg.HCCount*cfg.HiddenSize))
}

// Prepare reduces the multi-stream residual into a single branch input.
func (h *hyperConnection) Prepare(ctx context.Context, residual *mlx.Array, cfg *Config) (*mlx.Array, hyperConnectionState) {
	initHCCompiled()
	s := residual.Shape()
	B, L := s[0], s[1]
	normed := h.norm.Forward(ctx, residual)

	var down, inject *mlx.Array
	if h.packedInput != nil {
		parts := h.packedInput.ForwardSplit(normed)
		down, inject = parts[0], parts[1]
	} else {
		down = h.inputMixDown.Forward(normed)
	}

	count := h.countFor(down.Dtype())
	var mixHidden *mlx.Array
	if res, err := hcSiLUComp.Compute(ctx, down, count); err == nil && len(res) == 1 {
		mixHidden = res[0]
	} else {
		mixHidden = silu(mlx.Divide(down, count))
	}

	mix := mlx.Reshape(h.inputMixUp.Forward(mixHidden), B, L, int(cfg.HCCount), int(cfg.HiddenSize))
	streams := mlx.Reshape(normed, B, L, int(cfg.HCCount), int(cfg.HiddenSize))

	var branch *mlx.Array
	if res, err := hcMixComp.Compute(ctx, streams, mix, count); err == nil && len(res) == 1 {
		branch = res[0]
	} else {
		branch = mlx.Divide(mlx.SumAxis(mlx.Multiply(streams, mlx.Sigmoid(mix)), 2, false), count)
	}
	return branch, hyperConnectionState{residual: residual, normed: normed, inject: inject}
}

// Inject broadcasts a branch output back into the multi-stream residual.
func (h *hyperConnection) Inject(ctx context.Context, state hyperConnectionState, branch *mlx.Array, cfg *Config) *mlx.Array {
	initHCCompiled()
	s := branch.Shape()
	B, L := s[0], s[1]
	logits := state.inject
	if logits == nil {
		logits = h.blockInject.Forward(state.normed)
	}
	count := h.countFor(logits.Dtype())
	two := h.twoFor(logits.Dtype())
	residual := mlx.Reshape(state.residual, B, L, int(cfg.HCCount), int(cfg.HiddenSize))

	var out *mlx.Array
	if res, err := hcInjectComp.Compute(ctx, residual, branch, logits, count, two); err == nil && len(res) == 1 {
		out = res[0]
	} else {
		weight := mlx.Multiply(mlx.Sigmoid(mlx.Divide(logits, count)), two)
		update := mlx.Multiply(mlx.ExpandDims(weight, -1), mlx.ExpandDims(branch, -2))
		out = mlx.Add(residual, update)
	}
	return mlx.Reshape(out, B, L, int(cfg.HCCount*cfg.HiddenSize))
}

// Reduce applies the final stream reduction mixer before LMHead.
func (h *hyperConnection) Reduce(ctx context.Context, residual *mlx.Array, cfg *Config) *mlx.Array {
	branch, _ := h.Prepare(ctx, residual, cfg)
	return branch
}
