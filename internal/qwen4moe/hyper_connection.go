package qwen4moe

import (
	"fmt"

	"github.com/tmc/mlx-go/mlx"
	"github.com/tmc/mlx-go/mlx/fast"
)

type streamRMSNorm struct {
	weight    *mlx.Array // [hcCount, hiddenSize], already zero-centered (+1)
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
		hcCount:   int(cfg.HCCount),
		hiddenDim: int(cfg.HiddenSize),
		eps:       cfg.RMSNormEps,
	}, nil
}

// Forward normalizes each stream independently across its HiddenSize axis,
// preserving the input tensor's original shape ([B, L, hcCount*H] or [B, L, hcCount, H]).
func (n *streamRMSNorm) Forward(x *mlx.Array) *mlx.Array {
	origShape := x.Shape()
	flat := origShape[len(origShape)-1] == n.hcCount*n.hiddenDim
	if flat {
		reshaped := make([]int, 0, len(origShape)+1)
		reshaped = append(reshaped, origShape[:len(origShape)-1]...)
		reshaped = append(reshaped, n.hcCount, n.hiddenDim)
		x = mlx.Reshape(x, reshaped...)
	}
	// Per-stream RMSNorm over the last axis (HiddenSize) in float32, scaled by
	// stream-specific zero-centered weight [hcCount, hiddenSize].
	dtype := x.Dtype()
	// fast.RMSNorm with nil weight normalizes over the last axis in FP32 with Metal fusion!
	normed := fast.RMSNorm(x, nil, n.eps, nil)
	w := n.weight
	if w.Dtype() != dtype {
		w = mlx.Astype(w, dtype)
	}
	out := mlx.Multiply(normed, w)
	if flat {
		return mlx.Reshape(out, origShape...)
	}
	return out
}

type hyperConnection struct {
	norm         *streamRMSNorm
	inputMixDown *linearLayer
	inputMixUp   *linearLayer
	blockInject  *linearLayer
	count        *mlx.Array
}

type hyperConnectionState struct {
	residual *mlx.Array
	normed   *mlx.Array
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
	h := &hyperConnection{
		norm:         norm,
		inputMixDown: mixDown,
		inputMixUp:   mixUp,
		count:        mustScalarAs(float32(cfg.HCCount), norm.weight.Dtype()),
	}
	if withInjection {
		inject, err := loadLinear(cfg, tensors, prefix+".block_inject_weight", streamDim)
		if err != nil {
			return nil, err
		}
		h.blockInject = inject
	}
	return h, nil
}

func (h *hyperConnection) countFor(dt mlx.Dtype) *mlx.Array {
	if h.count.Dtype() == dt {
		return h.count
	}
	return mlx.Astype(h.count, dt)
}

func expandStreams(x *mlx.Array, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	expanded := mlx.Tile(mlx.ExpandDims(x, -2), []int{1, 1, int(cfg.HCCount), 1})
	return mlx.Reshape(expanded, B, L, int(cfg.HCCount*cfg.HiddenSize))
}

// Prepare reduces the multi-stream residual into a single branch input.
func (h *hyperConnection) Prepare(residual *mlx.Array, cfg *Config) (*mlx.Array, hyperConnectionState) {
	s := residual.Shape()
	B, L := s[0], s[1]
	normed := h.norm.Forward(residual)
	down := h.inputMixDown.Forward(normed)
	count := h.countFor(down.Dtype())
	mixHidden := silu(mlx.Divide(down, count))
	mix := h.inputMixUp.Forward(mixHidden)
	mix = mlx.Reshape(mix, B, L, int(cfg.HCCount), int(cfg.HiddenSize))
	streams := mlx.Reshape(normed, B, L, int(cfg.HCCount), int(cfg.HiddenSize))
	branch := mlx.Divide(mlx.SumAxis(mlx.Multiply(streams, mlx.Sigmoid(mix)), 2, false), count)
	return branch, hyperConnectionState{residual: residual, normed: normed}
}

// Inject broadcasts a branch output back into the multi-stream residual.
func (h *hyperConnection) Inject(state hyperConnectionState, branch *mlx.Array, cfg *Config) *mlx.Array {
	s := branch.Shape()
	B, L := s[0], s[1]
	logits := h.blockInject.Forward(state.normed)
	count := h.countFor(logits.Dtype())
	weight := mlx.Sigmoid(mlx.Divide(logits, count))
	two := mustScalarAs(2, weight.Dtype())
	weight = mlx.Multiply(weight, two)
	update := mlx.Multiply(mlx.ExpandDims(weight, -1), mlx.ExpandDims(branch, -2))
	residual := mlx.Reshape(state.residual, B, L, int(cfg.HCCount), int(cfg.HiddenSize))
	out := mlx.Add(residual, update)
	return mlx.Reshape(out, B, L, int(cfg.HCCount*cfg.HiddenSize))
}

// Reduce applies the final stream reduction mixer before LMHead.
func (h *hyperConnection) Reduce(residual *mlx.Array, cfg *Config) *mlx.Array {
	branch, _ := h.Prepare(residual, cfg)
	return branch
}
