package qwen4moe

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	mlxcompile "github.com/tmc/mlx-go/mlx/compile"
	"github.com/tmc/mlx-go/mlx/fast"
)

type streamNormCfgKey struct {
	dt      mlx.Dtype
	wdt     mlx.Dtype
	b       int
	l       int
	streams int
	width   int
	epsBits uint32
}

var (
	hcCompileOnce    sync.Once
	hcSiLUComp       *mlxcompile.Compiled
	hcMixComp        *mlxcompile.Compiled
	hcInjectComp     *mlxcompile.Compiled
	hcNormComp       *mlxcompile.Compiled
	streamNormOnce   sync.Once
	streamNormKern   *fast.Kernel
	streamNormErr    error
	streamNormCfgMu  sync.RWMutex
	streamNormCfgMap = make(map[streamNormCfgKey]*fast.KernelConfig)
)

func getStreamRMSNormMetalKernel() (*fast.Kernel, error) {
	streamNormOnce.Do(func() {
		const header = `
#pragma METAL fp contract(off)
`
		const source = `
uint row = threadgroup_position_in_grid.x;
uint lane = thread_index_in_threadgroup;
uint simd_lane = thread_index_in_simdgroup;
uint simd_group = simdgroup_index_in_threadgroup;
threadgroup float partial[32];

const float eps = as_type<float>(int(EpsBits));
const float recip = as_type<float>(int(RecipW));

size_t base = size_t(row) * W;
float acc = 0.0f;
uint i = lane * 4;
for (; i + 3 < uint(W); i += uint(Threads) * 4) {
  acc += float(x[base + i]) * float(x[base + i]);
  acc += float(x[base + i + 1]) * float(x[base + i + 1]);
  acc += float(x[base + i + 2]) * float(x[base + i + 2]);
  acc += float(x[base + i + 3]) * float(x[base + i + 3]);
}
for (; i < uint(W); ++i) {
  acc += float(x[base + i]) * float(x[base + i]);
}

acc = simd_sum(acc);
if (simd_group == 0) {
  partial[simd_lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_lane == 0) {
  partial[simd_group] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group == 0) {
  acc = simd_sum(partial[simd_lane]);
  if (simd_lane == 0) {
    partial[0] = 1.0f / metal::precise::sqrt(acc * recip + eps);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = partial[0];

size_t wbase = size_t(row % uint(C)) * W;
for (uint j = lane * 4; j < uint(W); j += uint(Threads) * 4) {
  for (uint k = 0; k < 4; ++k) {
    float v = float(x[base + j + k]) * inv * float(w[wbase + j + k]);
    out[base + j + k] = static_cast<T>(v);
  }
}
`
		streamNormKern, streamNormErr = fast.MetalKernelWithHeader(
			"qwen4_stream_rms_norm",
			[]string{"x", "w"},
			[]string{"out"},
			source,
			header,
			true,
			false,
		)
	})
	return streamNormKern, streamNormErr
}

func streamRMSNormMetal(x, weight *mlx.Array, eps float32) *mlx.Array {
	dt := x.Dtype()
	wdt := weight.Dtype()
	if (dt != mlx.Bfloat16 && dt != mlx.Float16 && dt != mlx.Float32) || (wdt != mlx.Bfloat16 && wdt != mlx.Float16 && wdt != mlx.Float32) {
		return nil
	}
	shape := x.Shape()
	if len(shape) != 4 || shape[2] < 1 || shape[3] < 1 {
		return nil
	}
	streams, width := shape[2], shape[3]
	if width%4 != 0 || width/4 > 1024 {
		return nil
	}
	rows := shape[0] * shape[1] * streams
	threads := ((width/4 + 31) / 32) * 32
	if rows < 1 || rows > math.MaxInt32/threads {
		return nil
	}
	kern, err := getStreamRMSNormMetalKernel()
	if err != nil || kern == nil {
		return nil
	}
	epsBits := math.Float32bits(eps)
	key := streamNormCfgKey{dt: dt, wdt: wdt, b: shape[0], l: shape[1], streams: streams, width: width, epsBits: epsBits}
	streamNormCfgMu.RLock()
	kc := streamNormCfgMap[key]
	streamNormCfgMu.RUnlock()
	if kc == nil {
		kc = kern.NewConfig(
			[3]int{threads * rows, 1, 1},
			[3]int{threads, 1, 1},
			[][]int{shape},
			[]mlx.Dtype{dt},
			fast.Dtype("T", dt),
			fast.Dtype("WT", wdt),
			fast.Int("W", width),
			fast.Int("C", streams),
			fast.Int("Threads", threads),
			fast.Int("EpsBits", int(int32(epsBits))),
			fast.Int("RecipW", int(int32(math.Float32bits(1.0/float32(width))))),
		)
		streamNormCfgMu.Lock()
		streamNormCfgMap[key] = kc
		streamNormCfgMu.Unlock()
	}
	return kern.ApplyConfig1(kc, []*mlx.Array{x, weight})
}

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
	out := streamRMSNormMetal(x, n.weight, n.eps)
	if out == nil {
		diagNormFallbacks.Add(1)
		if useSubgraphCompile() {
			if res, err := hcNormComp.Compute(ctx, x, n.weight, n.epsArr); err == nil && len(res) == 1 {
				out = res[0]
			}
		}
		if out == nil {
			normed := fast.RMSNorm(x, nil, n.eps, nil)
			w := n.weight
			if w.Dtype() != x.Dtype() {
				w = mlx.Astype(w, x.Dtype())
			}
			out = mlx.Multiply(normed, w)
		}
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
	if useSubgraphCompile() {
		if res, err := hcSiLUComp.Compute(ctx, down, count); err == nil && len(res) == 1 {
			mixHidden = res[0]
		}
	}
	if mixHidden == nil {
		mixHidden = silu(mlx.Divide(down, count))
	}

	mix := mlx.Reshape(h.inputMixUp.Forward(mixHidden), B, L, int(cfg.HCCount), int(cfg.HiddenSize))
	streams := mlx.Reshape(normed, B, L, int(cfg.HCCount), int(cfg.HiddenSize))

	var branch *mlx.Array
	if useSubgraphCompile() {
		if res, err := hcMixComp.Compute(ctx, streams, mix, count); err == nil && len(res) == 1 {
			branch = res[0]
		}
	}
	if branch == nil {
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
	if useSubgraphCompile() {
		if res, err := hcInjectComp.Compute(ctx, residual, branch, logits, count, two); err == nil && len(res) == 1 {
			out = res[0]
		}
	}
	if out == nil {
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
