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

type sigmoidGateCfgKey struct {
	dt   mlx.Dtype
	gdt  mlx.Dtype
	b, l int
	d    int
}

var (
	linGateOnce       sync.Once
	linGateComp       *mlxcompile.Compiled
	sigmoidGateOnce   sync.Once
	sigmoidGateKern   *fast.Kernel
	sigmoidGateErr    error
	sigmoidGateCfgMu  sync.RWMutex
	sigmoidGateCfgMap = make(map[sigmoidGateCfgKey]*fast.KernelConfig)
)

func getSigmoidGateKernel() (*fast.Kernel, error) {
	sigmoidGateOnce.Do(func() {
		const src = `
uint idx = thread_position_in_grid.x;
if (idx >= uint(Total)) return;
float g = float(gate[idx]);
float sig = 1.0f / (1.0f + metal::exp(-g));
out[idx] = static_cast<T>(float(x[idx]) * sig);
`
		sigmoidGateKern, sigmoidGateErr = fast.MetalKernelWithHeader(
			"qwen4_sigmoid_gate",
			[]string{"x", "gate"},
			[]string{"out"},
			src,
			"",
			true,
			false,
		)
	})
	return sigmoidGateKern, sigmoidGateErr
}

func sigmoidGateMetal(x, gate *mlx.Array, b, l, d int) *mlx.Array {
	dt := x.Dtype()
	gdt := gate.Dtype()
	if (dt != mlx.Bfloat16 && dt != mlx.Float16 && dt != mlx.Float32) ||
		(gdt != mlx.Bfloat16 && gdt != mlx.Float16 && gdt != mlx.Float32) {
		return nil
	}
	kern, err := getSigmoidGateKernel()
	if err != nil || kern == nil {
		return nil
	}
	key := sigmoidGateCfgKey{dt: dt, gdt: gdt, b: b, l: l, d: d}
	sigmoidGateCfgMu.RLock()
	kc := sigmoidGateCfgMap[key]
	sigmoidGateCfgMu.RUnlock()
	if kc == nil {
		total := b * l * d
		grid := ((total + 255) / 256) * 256
		kc = kern.NewConfig(
			[3]int{grid, 1, 1},
			[3]int{256, 1, 1},
			[][]int{{b, l, d}},
			[]mlx.Dtype{dt},
			fast.Dtype("T", dt),
			fast.Int("Total", total),
		)
		sigmoidGateCfgMu.Lock()
		sigmoidGateCfgMap[key] = kc
		sigmoidGateCfgMu.Unlock()
	}
	return kern.ApplyConfig1(kc, []*mlx.Array{x, gate})
}

func getCompiledLinearOutGate() *mlxcompile.Compiled {
	linGateOnce.Do(func() {
		linGateComp = mlxcompile.Func(func(_ context.Context, in ...*mlx.Array) ([]*mlx.Array, error) {
			out, gate := in[0], in[1]
			dt := out.Dtype()
			gated := mlx.Multiply(mlx.Astype(out, mlx.Float32), mlx.Sigmoid(mlx.Astype(gate, mlx.Float32)))
			return []*mlx.Array{mlx.Astype(gated, dt)}, nil
		}, mlxcompile.WithShapeless(true))
	})
	return linGateComp
}

type linearAttention struct {
	packedQKVZ *packedLinear // fused in_proj_qkv + in_proj_z when compatible
	packedBA   *packedLinear // fused in_proj_b + in_proj_a when compatible
	inProjQKV  *linearLayer
	inProjZ    *linearLayer
	inProjB    *linearLayer
	inProjA    *linearLayer
	outProj    *linearLayer

	convWeight   *mlx.Array // [convDim, convKernel, 1]
	convWeight2D *mlx.Array // [convDim, convKernel] for fused DepthwiseConvSiLU Metal kernel
	convGroups   int32
	convKernel   int
	convDim      int

	normWeight *mlx.Array // regular (non-zero-centered) RMSNorm weight [Dv]
	dtBias     *mlx.Array // [Hv]
	aExp       *mlx.Array // exp(A_log.float32) [Hv]
	qkScale    *mlx.Array // [2] float32: {1/Dk, 1/sqrt(Dk)}

	numKHeads int
	numVHeads int
	headKDim  int
	headVDim  int
	keyDim    int
	valueDim  int
	qScale    *mlx.Array // 1 / Dk
	kScale    *mlx.Array // 1 / sqrt(Dk)
}

func loadLinearAttention(cfg *Config, tensors map[string]*mlx.Array, prefix string) (*linearAttention, error) {
	hidden := int(cfg.HiddenSize)
	numKHeads := int(cfg.LinearNumKeyHeads)
	numVHeads := int(cfg.LinearNumValueHeads)
	headKDim := int(cfg.LinearKeyHeadDim)
	headVDim := int(cfg.LinearValueHeadDim)
	keyDim := numKHeads * headKDim
	valueDim := numVHeads * headVDim

	qkv, err := loadLinear(cfg, tensors, prefix+".in_proj_qkv", hidden)
	if err != nil {
		return nil, err
	}
	z, err := loadLinear(cfg, tensors, prefix+".in_proj_z", hidden)
	if err != nil {
		return nil, err
	}
	bProj, err := loadLinear(cfg, tensors, prefix+".in_proj_b", hidden)
	if err != nil {
		return nil, err
	}
	aProj, err := loadLinear(cfg, tensors, prefix+".in_proj_a", hidden)
	if err != nil {
		return nil, err
	}
	outProj, err := loadLinear(cfg, tensors, prefix+".out_proj", valueDim)
	if err != nil {
		return nil, err
	}

	convW, err := requiredArray(tensors, prefix+".conv1d.weight", prefix+".conv1d")
	if err != nil {
		return nil, err
	}
	cs := convW.Shape()
	if len(cs) == 3 && cs[1] == 1 {
		// PyTorch [C, 1, K] -> MLX depthwise [C, K, 1]
		convW = mlx.TransposeAxes(convW, 0, 2, 1)
	} else if len(cs) == 2 {
		convW = mlx.ExpandDims(convW, 2)
	} else if len(cs) != 3 || cs[2] != 1 {
		return nil, fmt.Errorf("%s.conv1d.weight unexpected shape %v", prefix, cs)
	}

	normW, err := requiredArray(tensors, prefix+".norm.weight", prefix+".norm")
	if err != nil {
		return nil, err
	}
	dtBias, err := requiredArray(tensors, prefix+".dt_bias", prefix+".dt_proj")
	if err != nil {
		return nil, err
	}
	aLog, err := requiredArray(tensors, prefix+".A_log", prefix+".a_log")
	if err != nil {
		return nil, err
	}
	aExp := mlx.Exp(mlx.Astype(aLog, mlx.Float32))

	convW2D := mlx.Contiguous(mlx.Reshape(convW, convW.Shape()[0], convW.Shape()[1]), false)
	invSqrtDk := float32(1.0 / math.Sqrt(float64(headKDim)))
	la := &linearAttention{
		outProj:      outProj,
		convWeight:   convW,
		convWeight2D: convW2D,
		convGroups:   int32(convW.Shape()[0]),
		convKernel: convW.Shape()[1],
		convDim:    convW.Shape()[0],
		normWeight: normW,
		dtBias:     dtBias,
		aExp:       aExp,
		qkScale:    mustFromSliceFloat32([]float32{invSqrtDk * invSqrtDk, invSqrtDk}, 2),
		numKHeads:  numKHeads,
		numVHeads:  numVHeads,
		headKDim:   headKDim,
		headVDim:   headVDim,
		keyDim:     keyDim,
		valueDim:   valueDim,
		qScale:     mustScalarFloat32(invSqrtDk * invSqrtDk),
		kScale:     mustScalarFloat32(invSqrtDk),
	}

	if packed := packLinears(qkv, z); packed != nil {
		la.packedQKVZ = packed
	} else {
		la.inProjQKV = qkv
		la.inProjZ = z
	}
	if packed := packLinears(bProj, aProj); packed != nil {
		la.packedBA = packed
	} else {
		la.inProjB = bProj
		la.inProjA = aProj
	}
	return la, nil
}

func (a *linearAttention) Forward(ctx context.Context, x *mlx.Array, cache *layerCache, cfg *Config, captureSpec bool) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	inDtype := x.Dtype()

	var qkv, zFlat *mlx.Array
	if a.packedQKVZ != nil {
		parts := a.packedQKVZ.ForwardSplit(x)
		qkv, zFlat = parts[0], parts[1]
	} else {
		qkv = a.inProjQKV.Forward(x)
		zFlat = a.inProjZ.Forward(x)
	}

	var ba *mlx.Array
	var betaLogits, alphaLogits *mlx.Array
	if a.packedBA != nil {
		if !a.packedBA.hasGlobalScales() {
			// Single matmul produces packed [beta | alpha] directly for the fused Metal kernel!
			ba = a.packedBA.ForwardRaw(x)
		} else {
			parts := a.packedBA.ForwardSplit(x)
			betaLogits, alphaLogits = parts[0], parts[1]
			ba = mustConcatAxis([]*mlx.Array{betaLogits, alphaLogits}, -1)
		}
	} else {
		betaLogits = a.inProjB.Forward(x)
		alphaLogits = a.inProjA.Forward(x)
		ba = mustConcatAxis([]*mlx.Array{betaLogits, alphaLogits}, -1)
	}

	// Causal depthwise Conv1d + SiLU with rolling [convKernel-1] state.
	convTail := a.convKernel - 1
	var prevConv *mlx.Array
	if cache != nil && cache.convState != nil {
		prevConv = cache.convState
	} else {
		prevConv = mlx.Zeros([]int{B, convTail, a.convDim}, qkv.Dtype())
	}
	convInput := mustConcatAxis([]*mlx.Array{prevConv, qkv}, 1)
	if cache != nil && convTail > 0 {
		if captureSpec && L > 1 {
			cache.specConvWindow = convInput
		} else {
			totalLen := convInput.Shape()[1]
			newConv := mlx.Slice(convInput, []int{0, totalLen - convTail, 0}, []int{B, totalLen, a.convDim}, []int{1, 1, 1})
			if L > 1 {
				newConv = mlx.Contiguous(newConv, false)
			}
			cache.convState = newConv
		}
	}
	convOut := depthwiseConvSiLUMetal(convInput, a.convWeight2D, L)
	if convOut == nil {
		diagDWConvFallbacks.Add(1)
		convOut = silu(mlx.Conv1d(convInput, a.convWeight, 1, 0, 1, a.convGroups))
	}

	// Recurrent state [B, Hv, Dv, Dk] in float32.
	var state *mlx.Array
	if cache != nil && cache.ssmState != nil {
		state = cache.ssmState
	} else {
		state = mlx.Zeros([]int{B, a.numVHeads, a.headVDim, a.headKDim}, mlx.Float32)
	}

	// Fast path: single fused Metal kernel (Q/K RMSNorm + scaling + softplus + exp decay +
	// sigmoid beta + FP32-state recurrence in one launch, ported from Ollama's gated_delta.go).
	wantInterior := captureSpec && L > 1 && cache != nil
	out, nextState, allStates, fusedOK := fusedGatedDeltaMetal(
		convOut, ba, a.dtBias, a.aExp, a.qkScale, state,
		B, L, a.numKHeads, a.numVHeads, a.headKDim, a.headVDim, wantInterior,
	)
	if !fusedOK {
		diagGDNFallbacks.Add(1)
		out, nextState, allStates = a.unfusedGatedDelta(convOut, ba, betaLogits, alphaLogits, state, B, L, wantInterior)
	}
	if cache != nil {
		if wantInterior {
			cache.specSSMAll = allStates
		} else {
			cache.ssmState = nextState
		}
	}

	// Non-zero-centered RMSNorm followed by Qwen4's FP32 sigmoid output gate.
	outDtype := out.Dtype()
	normW := a.normWeight
	if normW.Dtype() != outDtype {
		normW = mlx.Astype(normW, outDtype)
	}
	out = fast.RMSNorm(out, normW, cfg.RMSNormEps, nil)
	if gated := sigmoidGateMetal(out, zFlat, B, L, a.valueDim); gated != nil {
		out = gated
	} else {
		z := mlx.Reshape(zFlat, B, L, a.numVHeads, a.headVDim)
		if useSubgraphCompile() {
			if res, err := getCompiledLinearOutGate().Compute(ctx, out, z); err == nil && len(res) == 1 {
				out = res[0]
			} else {
				out = mlx.Astype(mlx.Multiply(mlx.Astype(out, mlx.Float32), mlx.Sigmoid(mlx.Astype(z, mlx.Float32))), outDtype)
			}
		} else {
			out = mlx.Astype(mlx.Multiply(mlx.Astype(out, mlx.Float32), mlx.Sigmoid(mlx.Astype(z, mlx.Float32))), outDtype)
		}
		out = mlx.Reshape(out, B, L, a.valueDim)
	}
	if out.Dtype() != inDtype {
		out = mlx.Astype(out, inDtype)
	}
	return a.outProj.Forward(out)
}

func (a *linearAttention) unfusedGatedDelta(convOut, ba, betaLogits, alphaLogits, state *mlx.Array, B, L int, wantInterior bool) (*mlx.Array, *mlx.Array, *mlx.Array) {
	if betaLogits == nil || alphaLogits == nil {
		betaLogits = mlx.Slice(ba, []int{0, 0, 0}, []int{B, L, a.numVHeads}, []int{1, 1, 1})
		alphaLogits = mlx.Slice(ba, []int{0, 0, a.numVHeads}, []int{B, L, 2 * a.numVHeads}, []int{1, 1, 1})
	}

	q := mlx.Slice(convOut, []int{0, 0, 0}, []int{B, L, a.keyDim}, []int{1, 1, 1})
	k := mlx.Slice(convOut, []int{0, 0, a.keyDim}, []int{B, L, 2 * a.keyDim}, []int{1, 1, 1})
	v := mlx.Slice(convOut, []int{0, 0, 2 * a.keyDim}, []int{B, L, 2*a.keyDim + a.valueDim}, []int{1, 1, 1})
	q = mlx.Reshape(q, B, L, a.numKHeads, a.headKDim)
	k = mlx.Reshape(k, B, L, a.numKHeads, a.headKDim)
	v = mlx.Reshape(v, B, L, a.numVHeads, a.headVDim)

	qScale := a.qScale
	kScale := a.kScale
	if qScale.Dtype() != q.Dtype() {
		qScale = mlx.Astype(qScale, q.Dtype())
		kScale = mlx.Astype(kScale, k.Dtype())
	}
	q = mlx.Multiply(fast.RMSNorm(q, nil, 1e-6, nil), qScale)
	k = mlx.Multiply(fast.RMSNorm(k, nil, 1e-6, nil), kScale)

	dtBias := a.dtBias
	if dtBias.Dtype() != alphaLogits.Dtype() {
		dtBias = mlx.Astype(dtBias, alphaLogits.Dtype())
	}
	gateIn := mlx.Add(alphaLogits, dtBias)
	zeroGate := mustScalarAs(0, gateIn.Dtype())
	softplus := mlx.Logaddexp(gateIn, zeroGate)
	negDecay := mlx.Multiply(mlx.Negative(mlx.Astype(softplus, mlx.Float32)), a.aExp)
	g := mlx.Astype(mlx.Exp(negDecay), q.Dtype())
	beta := mlx.Sigmoid(betaLogits)
	if beta.Dtype() != q.Dtype() {
		beta = mlx.Astype(beta, q.Dtype())
	}
	return gatedDeltaRecurrenceGraph(q, k, v, g, beta, state, B, L, a.numKHeads, a.numVHeads, a.headKDim, a.headVDim, wantInterior)
}

// Fused DepthwiseConv1d + SiLU Metal kernel (ported from Ollama's depthwise_conv.go)

type dwConvCfgKey struct {
	dt     mlx.Dtype
	b      int
	outLen int
	c      int
	k      int
}

type gdnCfgKey struct {
	dt        mlx.Dtype
	b, l      int
	hk, hv    int
	dk, dv    int
	packedDim int
	capture   bool
}

var (
	dwConvKernelOnce sync.Once
	dwConvKernel     *fast.Kernel
	dwConvKernelErr  error
	dwConvCfgMu      sync.RWMutex
	dwConvCfgMap     = make(map[dwConvCfgKey]*fast.KernelConfig)
	gdnCfgMu         sync.RWMutex
	gdnCfgMap        = make(map[gdnCfgKey]*fast.KernelConfig)
)

func getDepthwiseConvSiLUKernel() (*fast.Kernel, error) {
	dwConvKernelOnce.Do(func() {
		const header = `
template <typename T>
inline T dw_stable_sigmoid(T x) {
  auto y = static_cast<T>(1) / (static_cast<T>(1) + metal::precise::exp(metal::abs(x)));
  return (x < static_cast<T>(0)) ? y : static_cast<T>(1) - y;
}
`
		const source = `
auto elem = thread_position_in_grid.x;
int B = dims[0];
int T = dims[1];
uint total = uint(B) * uint(T) * uint(C);
if (elem >= total) {
  return;
}

int c = int(elem % uint(C));
int t = int(elem / uint(C)) % T;
int b = int(elem) / (C * T);
auto in_base = (b * (T + K - 1) + t) * C + c;

float acc = 0.0f;
for (int i = 0; i < K; ++i) {
  acc += static_cast<float>(x[in_base + i * C]) * static_cast<float>(w[c * K + i]);
}

InT conv_out = static_cast<InT>(acc);
InT sig = dw_stable_sigmoid(conv_out);
out[elem] = static_cast<InT>(conv_out * sig);
`
		dwConvKernel, dwConvKernelErr = fast.MetalKernelWithHeader(
			"qwen4_depthwise_conv_silu",
			[]string{"x", "w", "dims"},
			[]string{"out"},
			source,
			header,
			true,
			false,
		)
	})
	return dwConvKernel, dwConvKernelErr
}

func depthwiseConvSiLUMetal(x, w2d *mlx.Array, outLen int) *mlx.Array {
	if x == nil || w2d == nil {
		return nil
	}
	dt := x.Dtype()
	if dt != mlx.Bfloat16 && dt != mlx.Float16 && dt != mlx.Float32 {
		return nil
	}
	if w2d.Dtype() != dt {
		w2d = mlx.Astype(w2d, dt)
	}
	xs := x.Shape()
	ws := w2d.Shape()
	B, C, K := xs[0], xs[2], ws[1]
	if ws[0] != C || K <= 0 || xs[1] != outLen+K-1 {
		return nil
	}
	kern, err := getDepthwiseConvSiLUKernel()
	if err != nil || kern == nil {
		return nil
	}
	dimsArr := mustFromSliceInt32([]int32{int32(B), int32(outLen)}, 2)
	key := dwConvCfgKey{dt: dt, b: B, outLen: outLen, c: C, k: K}
	dwConvCfgMu.RLock()
	kc := dwConvCfgMap[key]
	dwConvCfgMu.RUnlock()
	if kc == nil {
		total := B * outLen * C
		kc = kern.NewConfig(
			[3]int{((total + 255) / 256) * 256, 1, 1},
			[3]int{256, 1, 1},
			[][]int{{B, outLen, C}},
			[]mlx.Dtype{dt},
			fast.Dtype("InT", dt),
			fast.Int("C", C),
			fast.Int("K", K),
		)
		dwConvCfgMu.Lock()
		dwConvCfgMap[key] = kc
		dwConvCfgMu.Unlock()
	}
	return kern.ApplyConfig1(kc, []*mlx.Array{x, w2d, dimsArr})
}

// Single-launch fused GatedDeltaNet Metal kernel ------------------------------

var (
	fusedGDNKernelOnce        sync.Once
	fusedGDNKernel            *fast.Kernel
	fusedGDNKernelCapture     *fast.Kernel
	fusedGDNKernelErr         error
	fusedGDNKernelCaptureErr  error
)

func getFusedGatedDeltaKernel(captureInterior bool) (*fast.Kernel, error) {
	fusedGDNKernelOnce.Do(func() {
		const header = `
template <typename T>
inline T gdn_sigmoid(T x) {
  auto y = static_cast<T>(1) / (static_cast<T>(1) + metal::exp(metal::abs(x)));
  return (x < static_cast<T>(0)) ? y : static_cast<T>(1) - y;
}

template <typename T>
inline T gdn_logaddexp(T x, T y) {
  if (metal::isnan(x) || metal::isnan(y)) {
    return metal::numeric_limits<T>::quiet_NaN();
  }
  constexpr T inf = metal::numeric_limits<T>::infinity();
  T maxval = metal::max(x, y);
  T minval = metal::min(x, y);
  if (minval == -inf || maxval == inf) {
    return maxval;
  }
  float e = metal::exp(static_cast<float>(minval - maxval));
  float u = 1.0f + e;
  float lp = (u == 1.0f) ? e : (e * metal::log(u) / (u - 1.0f));
  return maxval + static_cast<T>(lp);
}
`
		const source = `
constexpr int SIMDGroups = 4;
constexpr int ValuesPerSIMD = DvTile / SIMDGroups;
constexpr int StatePerLane = Dk / 32;
constexpr int QDim = Hk * Dk;

auto lane = thread_position_in_threadgroup.x;
auto simd_idx = thread_position_in_threadgroup.y;
auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
auto value_tile = threadgroup_position_in_grid.y;
int seq_len = T[0];

threadgroup InT q_cache[Dk];
threadgroup InT k_cache[Dk];
threadgroup InT decay_cache[1];
threadgroup InT beta_cache[1];

float state[ValuesPerSIMD][StatePerLane];
for (int value_iter = 0; value_iter < ValuesPerSIMD; ++value_iter) {
  auto dv_idx = value_tile * DvTile + simd_idx + value_iter * SIMDGroups;
  auto state_offset = (n * Dv + dv_idx) * Dk;
  for (int i = 0; i < StatePerLane; ++i) {
    auto d = StatePerLane * lane + i;
    state[value_iter][i] = state_in[state_offset + d];
  }
}

for (int t = 0; t < seq_len; ++t) {
  if (simd_idx == 0) {
    auto token = packed + (b_idx * seq_len + t) * PackedDim;
    float q_values[StatePerLane];
    float k_values[StatePerLane];
    float q_squares = 0.0f;
    float k_squares = 0.0f;

    for (int i = 0; i < StatePerLane; ++i) {
      auto d = StatePerLane * lane + i;
      float q_value = static_cast<float>(token[hk_idx * Dk + d]);
      float k_value = static_cast<float>(token[QDim + hk_idx * Dk + d]);
      q_values[i] = q_value;
      k_values[i] = k_value;
      q_squares += q_value * q_value;
      k_squares += k_value * k_value;
    }

    q_squares = simd_sum(q_squares);
    k_squares = simd_sum(k_squares);
    float q_inv_rms = metal::precise::rsqrt(q_squares / float(Dk) + 1.0e-6f);
    float k_inv_rms = metal::precise::rsqrt(k_squares / float(Dk) + 1.0e-6f);
    InT q_scale = static_cast<InT>(qk_scale[0]);
    InT k_scale = static_cast<InT>(qk_scale[1]);
    for (int i = 0; i < StatePerLane; ++i) {
      auto d = StatePerLane * lane + i;
      InT q_norm = static_cast<InT>(q_values[i] * q_inv_rms);
      InT k_norm = static_cast<InT>(k_values[i] * k_inv_rms);
      q_cache[d] = static_cast<InT>(q_norm * q_scale);
      k_cache[d] = static_cast<InT>(k_norm * k_scale);
    }

    if (lane == 0) {
      auto ba_row = (b_idx * seq_len + t) * 2 * Hv;
      InT gate_input = static_cast<InT>(ba[ba_row + Hv + hv_idx] + dt_bias[hv_idx]);
      InT softplus = gdn_logaddexp(gate_input, static_cast<InT>(0));
      float decay = metal::precise::exp(-static_cast<float>(softplus) * a_exp[hv_idx]);
      decay_cache[0] = static_cast<InT>(decay);
      beta_cache[0] = gdn_sigmoid(ba[ba_row + hv_idx]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int value_iter = 0; value_iter < ValuesPerSIMD; ++value_iter) {
    auto dv_idx = value_tile * DvTile + simd_idx + value_iter * SIMDGroups;
    float projection = 0.0f;
    for (int i = 0; i < StatePerLane; ++i) {
      auto d = StatePerLane * lane + i;
      state[value_iter][i] *= static_cast<float>(decay_cache[0]);
      projection += state[value_iter][i] * static_cast<float>(k_cache[d]);
    }
    projection = simd_sum(projection);

    auto token = packed + (b_idx * seq_len + t) * PackedDim;
    float v_value = static_cast<float>(token[2 * QDim + hv_idx * Dv + dv_idx]);
    float delta = (v_value - projection) * static_cast<float>(beta_cache[0]);

    float out = 0.0f;
    for (int i = 0; i < StatePerLane; ++i) {
      auto d = StatePerLane * lane + i;
      state[value_iter][i] += static_cast<float>(k_cache[d]) * delta;
      out += state[value_iter][i] * static_cast<float>(q_cache[d]);
    }
    out = simd_sum(out);
    if (lane == 0) {
      y[((b_idx * seq_len + t) * Hv + hv_idx) * Dv + dv_idx] = static_cast<InT>(out);
    }

    auto seq_offset = ((t * threads_per_grid.z + n) * Dv + dv_idx) * Dk;
    for (int i = 0; i < StatePerLane; ++i) {
      auto d = StatePerLane * lane + i;
      GDN_STORE_STEP(seq_offset + d, state[value_iter][i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (int value_iter = 0; value_iter < ValuesPerSIMD; ++value_iter) {
  auto dv_idx = value_tile * DvTile + simd_idx + value_iter * SIMDGroups;
  auto state_offset = (n * Dv + dv_idx) * Dk;
  for (int i = 0; i < StatePerLane; ++i) {
    auto d = StatePerLane * lane + i;
    GDN_STORE_FINAL(state_offset + d, state[value_iter][i]);
  }
}
`
		fusedGDNKernel, fusedGDNKernelErr = fast.MetalKernelWithHeader(
			"qwen4_fused_gated_delta",
			[]string{"packed", "ba", "dt_bias", "a_exp", "qk_scale", "state_in", "T"},
			[]string{"y", "state_out"},
			source,
			header+"#define GDN_STORE_STEP(idx, val) ((void)0)\n#define GDN_STORE_FINAL(idx, val) (state_out[(idx)] = (val))\n",
			true,
			false,
		)
		fusedGDNKernelCapture, fusedGDNKernelCaptureErr = fast.MetalKernelWithHeader(
			"qwen4_fused_gated_delta_capture",
			[]string{"packed", "ba", "dt_bias", "a_exp", "qk_scale", "state_in", "T"},
			[]string{"y", "state_out"},
			source,
			header+"#define GDN_STORE_STEP(idx, val) (state_out[(idx)] = (val))\n#define GDN_STORE_FINAL(idx, val) ((void)0)\n",
			true,
			false,
		)
	})
	if captureInterior {
		return fusedGDNKernelCapture, fusedGDNKernelCaptureErr
	}
	return fusedGDNKernel, fusedGDNKernelErr
}

func fusedGatedDeltaMetal(packed, ba, dtBias, aExp, qkScale, state *mlx.Array, B, L, Hk, Hv, Dk, Dv int, captureInterior bool) (*mlx.Array, *mlx.Array, *mlx.Array, bool) {
	if Dk%32 != 0 || Dv%16 != 0 || Hv%Hk != 0 || L <= 0 {
		return nil, nil, nil, false
	}
	inDtype := packed.Dtype()
	if inDtype != mlx.Bfloat16 && inDtype != mlx.Float16 {
		return nil, nil, nil, false
	}
	if ba.Dtype() != inDtype {
		ba = mlx.Astype(ba, inDtype)
	}
	if dtBias.Dtype() != inDtype {
		dtBias = mlx.Astype(dtBias, inDtype)
	}
	if aExp.Dtype() != mlx.Float32 || state.Dtype() != mlx.Float32 {
		return nil, nil, nil, false
	}

	wantCapture := captureInterior && L > 1
	kernel, err := getFusedGatedDeltaKernel(wantCapture)
	if err != nil || kernel == nil {
		return nil, nil, nil, false
	}
	dvTile := 32
	if Dv%dvTile != 0 {
		dvTile = 16
	}
	packedDim := packed.Shape()[2]
	key := gdnCfgKey{dt: inDtype, b: B, l: L, hk: Hk, hv: Hv, dk: Dk, dv: Dv, packedDim: packedDim, capture: wantCapture}
	gdnCfgMu.RLock()
	kc := gdnCfgMap[key]
	gdnCfgMu.RUnlock()
	if kc == nil {
		stateShape := []int{B, Hv, Dv, Dk}
		if wantCapture {
			stateShape = []int{L, B, Hv, Dv, Dk}
		}
		kc = kernel.NewConfig(
			[3]int{32, (Dv / dvTile) * 4, B * Hv},
			[3]int{32, 4, 1},
			[][]int{{B, L, Hv, Dv}, stateShape},
			[]mlx.Dtype{inDtype, mlx.Float32},
			fast.Dtype("InT", inDtype),
			fast.Int("Hk", Hk),
			fast.Int("Dk", Dk),
			fast.Int("Hv", Hv),
			fast.Int("Dv", Dv),
			fast.Int("PackedDim", packedDim),
			fast.Int("DvTile", dvTile),
		)
		gdnCfgMu.Lock()
		gdnCfgMap[key] = kc
		gdnCfgMu.Unlock()
	}
	y, stOut := kernel.ApplyConfig2(kc, []*mlx.Array{packed, ba, dtBias, aExp, qkScale, state, mlx.ScalarInt32(int32(L))})
	if wantCapture {
		return y, nil, stOut, true
	}
	return y, stOut, nil, true
}

func gatedDeltaRecurrenceGraph(q, k, v, g, beta, state *mlx.Array, B, L, Hk, Hv, Dk, Dv int, captureInterior bool) (*mlx.Array, *mlx.Array, *mlx.Array) {
	inDtype := q.Dtype()
	repeat := Hv / Hk
	if repeat > 1 {
		q = mlx.RepeatAxis(q, int32(repeat), 2)
		k = mlx.RepeatAxis(k, int32(repeat), 2)
	}
	nextState := state
	if nextState.Dtype() != mlx.Float32 {
		nextState = mlx.Astype(nextState, mlx.Float32)
	}

	step := func(qt, kt, vt, gt, bt, st *mlx.Array) (*mlx.Array, *mlx.Array) {
		st = mlx.Multiply(st, mlx.ExpandDims(mlx.ExpandDims(gt, -1), -1))
		kvMem := mlx.SumAxis(mlx.Multiply(st, mlx.ExpandDims(kt, 2)), -1, false)
		delta := mlx.Multiply(mlx.Subtract(vt, kvMem), mlx.ExpandDims(bt, -1))
		st = mlx.Add(st, mlx.Multiply(mlx.ExpandDims(kt, 2), mlx.ExpandDims(delta, -1)))
		yt := mlx.SumAxis(mlx.Multiply(st, mlx.ExpandDims(qt, 2)), -1, false)
		return mlx.Astype(yt, inDtype), st
	}

	if L == 1 {
		yt, st := step(
			mlx.SqueezeAxis(q, 1),
			mlx.SqueezeAxis(k, 1),
			mlx.SqueezeAxis(v, 1),
			mlx.SqueezeAxis(g, 1),
			mlx.SqueezeAxis(beta, 1),
			nextState,
		)
		return mlx.ExpandDims(yt, 1), st, nil
	}

	outs := make([]*mlx.Array, L)
	var allStates []*mlx.Array
	if captureInterior {
		allStates = make([]*mlx.Array, 0, L)
	}
	for t := 0; t < L; t++ {
		qt := mlx.SqueezeAxis(mlx.Slice(q, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}), 1)
		kt := mlx.SqueezeAxis(mlx.Slice(k, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}), 1)
		vt := mlx.SqueezeAxis(mlx.Slice(v, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dv}, []int{1, 1, 1, 1}), 1)
		gt := mlx.SqueezeAxis(mlx.Slice(g, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}), 1)
		bt := mlx.SqueezeAxis(mlx.Slice(beta, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}), 1)
		var yt *mlx.Array
		yt, nextState = step(qt, kt, vt, gt, bt, nextState)
		outs[t] = mlx.ExpandDims(yt, 1)
		if captureInterior {
			allStates = append(allStates, nextState)
		}
	}
	var allArr *mlx.Array
	if len(allStates) > 0 {
		allArr = mlx.StackAxis(0, allStates...)
	}
	return mustConcatAxis(outs, 1), nextState, allArr
}
