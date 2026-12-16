package qwen4moe

import (
	"fmt"
	"math"
	"sync"

	"github.com/tmc/mlx-go/mlx"
	"github.com/tmc/mlx-go/mlx/fast"
)

type linearAttention struct {
	inProjQKV *linearLayer
	inProjZ   *linearLayer
	inProjB   *linearLayer
	inProjA   *linearLayer
	outProj   *linearLayer

	convWeight *mlx.Array // [convDim, convKernel, 1]
	convGroups int32
	convKernel int
	convDim    int

	normWeight *mlx.Array // regular (non-zero-centered) RMSNorm weight [Dv]
	dtBias     *mlx.Array // [Hv]
	aExp       *mlx.Array // exp(A_log.float32) [Hv]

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

	invSqrtDk := float32(1.0 / math.Sqrt(float64(headKDim)))
	return &linearAttention{
		inProjQKV:  qkv,
		inProjZ:    z,
		inProjB:    bProj,
		inProjA:    aProj,
		outProj:    outProj,
		convWeight: convW,
		convGroups: int32(convW.Shape()[0]),
		convKernel: convW.Shape()[1],
		convDim:    convW.Shape()[0],
		normWeight: normW,
		dtBias:     dtBias,
		aExp:       aExp,
		numKHeads:  numKHeads,
		numVHeads:  numVHeads,
		headKDim:   headKDim,
		headVDim:   headVDim,
		keyDim:     keyDim,
		valueDim:   valueDim,
		qScale:     mustScalarFloat32(invSqrtDk * invSqrtDk),
		kScale:     mustScalarFloat32(invSqrtDk),
	}, nil
}

func (a *linearAttention) Forward(x *mlx.Array, cache *layerCache, cfg *Config) *mlx.Array {
	s := x.Shape()
	B, L := s[0], s[1]
	inDtype := x.Dtype()

	qkv := a.inProjQKV.Forward(x)
	z := mlx.Reshape(a.inProjZ.Forward(x), B, L, a.numVHeads, a.headVDim)
	betaLogits := a.inProjB.Forward(x)
	alphaLogits := a.inProjA.Forward(x)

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
		totalLen := convInput.Shape()[1]
		newConv := mlx.Slice(convInput, []int{0, totalLen - convTail, 0}, []int{B, totalLen, a.convDim}, []int{1, 1, 1})
		cache.convState = mlx.Contiguous(newConv, false)
	}
	convOut := silu(mlx.Conv1d(convInput, a.convWeight, 1, 0, 1, a.convGroups))

	// Split [q | k | v] from convOut and reshape into heads.
	q := mlx.Slice(convOut, []int{0, 0, 0}, []int{B, L, a.keyDim}, []int{1, 1, 1})
	k := mlx.Slice(convOut, []int{0, 0, a.keyDim}, []int{B, L, 2 * a.keyDim}, []int{1, 1, 1})
	v := mlx.Slice(convOut, []int{0, 0, 2 * a.keyDim}, []int{B, L, 2*a.keyDim + a.valueDim}, []int{1, 1, 1})
	q = mlx.Reshape(q, B, L, a.numKHeads, a.headKDim)
	k = mlx.Reshape(k, B, L, a.numKHeads, a.headKDim)
	v = mlx.Reshape(v, B, L, a.numVHeads, a.headVDim)

	// Q/K L2 normalization via RMSNorm (RMSNorm divides by sqrt(mean(x^2)+1e-6) = ||x||_2 / sqrt(Dk)):
	//   q_norm = RMSNorm(q) * (1 / Dk)        = q / (||q||_2 * sqrt(Dk))
	//   k_norm = RMSNorm(k) * (1 / sqrt(Dk))  = k / ||k||_2
	qScale := a.qScale
	kScale := a.kScale
	if qScale.Dtype() != q.Dtype() {
		qScale = mlx.Astype(qScale, q.Dtype())
		kScale = mlx.Astype(kScale, k.Dtype())
	}
	q = mlx.Multiply(fast.RMSNorm(q, nil, 1e-6, nil), qScale)
	k = mlx.Multiply(fast.RMSNorm(k, nil, 1e-6, nil), kScale)

	// Decay gate g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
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

	// Recurrent state [B, Hv, Dv, Dk] in float32.
	var state *mlx.Array
	if cache != nil && cache.ssmState != nil {
		state = cache.ssmState
	} else {
		state = mlx.Zeros([]int{B, a.numVHeads, a.headVDim, a.headKDim}, mlx.Float32)
	}

	out, nextState := gatedDeltaRecurrence(q, k, v, g, beta, state, B, L, a.numKHeads, a.numVHeads, a.headKDim, a.headVDim)
	if cache != nil {
		cache.ssmState = nextState
	}

	// Non-zero-centered RMSNorm followed by Qwen4's sigmoid output gate (computed in FP32).
	outDtype := out.Dtype()
	normW := a.normWeight
	if normW.Dtype() != outDtype {
		normW = mlx.Astype(normW, outDtype)
	}
	out = fast.RMSNorm(out, normW, cfg.RMSNormEps, nil)
	out = mlx.Astype(mlx.Multiply(mlx.Astype(out, mlx.Float32), mlx.Sigmoid(mlx.Astype(z, mlx.Float32))), outDtype)
	out = mlx.Reshape(out, B, L, a.valueDim)
	if out.Dtype() != inDtype {
		out = mlx.Astype(out, inDtype)
	}
	return a.outProj.Forward(out)
}

// GatedDeltaNet Metal kernel (FP32 state) + pure-MLX fallback -----------------

var (
	gdnKernelOnce sync.Once
	gdnKernel     *fast.Kernel
	gdnKernelErr  error
)

func getGatedDeltaMetalKernel() (*fast.Kernel, error) {
	gdnKernelOnce.Do(func() {
		const source = `
auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
constexpr int n_per_t = Dk / 32;
int seq_len = T[0];

auto q_ = q + b_idx * seq_len * Hk * Dk + hk_idx * Dk;
auto k_ = k + b_idx * seq_len * Hk * Dk + hk_idx * Dk;
auto v_ = v + b_idx * seq_len * Hv * Dv + hv_idx * Dv;
y += b_idx * seq_len * Hv * Dv + hv_idx * Dv;

auto dk_idx = thread_position_in_threadgroup.x;
auto dv_idx = thread_position_in_grid.y;

auto i_state = state_in + (n * Dv + dv_idx) * Dk;
auto o_state = state_out + (n * Dv + dv_idx) * Dk;

float state[n_per_t];
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  state[i] = static_cast<float>(i_state[s_idx]);
}

auto g_ = g + b_idx * seq_len * Hv;
auto beta_ = beta + b_idx * seq_len * Hv;

for (int t = 0; t < seq_len; ++t) {
  float kv_mem = 0.0f;
  float decay = static_cast<float>(g_[hv_idx]);
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] * decay;
    kv_mem += state[i] * static_cast<float>(k_[s_idx]);
  }
  kv_mem = simd_sum(kv_mem);

  float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

  float out = 0.0f;
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
    out += state[i] * static_cast<float>(q_[s_idx]);
  }
  out = simd_sum(out);
  if (thread_index_in_simdgroup == 0) {
    y[dv_idx] = static_cast<InT>(out);
  }
  q_ += Hk * Dk;
  k_ += Hk * Dk;
  v_ += Hv * Dv;
  y += Hv * Dv;
  g_ += Hv;
  beta_ += Hv;
}

for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  o_state[s_idx] = static_cast<StT>(state[i]);
}
`
		gdnKernel, gdnKernelErr = fast.MetalKernel(
			"qwen4_gated_delta_recurrence",
			[]string{"q", "k", "v", "g", "beta", "state_in", "T"},
			[]string{"y", "state_out"},
			source,
		)
	})
	return gdnKernel, gdnKernelErr
}

func gatedDeltaRecurrence(q, k, v, g, beta, state *mlx.Array, B, L, Hk, Hv, Dk, Dv int) (*mlx.Array, *mlx.Array) {
	if Dk%32 == 0 && Hv%Hk == 0 && Dv > 0 {
		if kernel, err := getGatedDeltaMetalKernel(); err == nil && kernel != nil {
			inDtype := q.Dtype()
			tgY := 4
			if Dv < tgY {
				tgY = Dv
			}
			for Dv%tgY != 0 && tgY > 1 {
				tgY--
			}
			outs, err := kernel.ApplyWithOptions(
				[]*mlx.Array{q, k, v, g, beta, state, mlx.ScalarInt32(int32(L))},
				fast.ApplyOptions{
					Grid:         [3]int{32, Dv, B * Hv},
					ThreadGroup:  [3]int{32, tgY, 1},
					OutputShapes: [][]int{{B, L, Hv, Dv}, {B, Hv, Dv, Dk}},
					OutputDtypes: []mlx.Dtype{inDtype, mlx.Float32},
					TemplateArgs: []fast.TemplateArg{
						fast.Dtype("InT", inDtype),
						fast.Dtype("StT", mlx.Float32),
						fast.Int("Dk", Dk),
						fast.Int("Dv", Dv),
						fast.Int("Hk", Hk),
						fast.Int("Hv", Hv),
					},
				},
			)
			if err == nil && len(outs) == 2 {
				return outs[0], outs[1]
			}
		}
	}
	return gatedDeltaRecurrenceGraph(q, k, v, g, beta, state, B, L, Hk, Hv, Dk, Dv)
}

func gatedDeltaRecurrenceGraph(q, k, v, g, beta, state *mlx.Array, B, L, Hk, Hv, Dk, Dv int) (*mlx.Array, *mlx.Array) {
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
		return mlx.ExpandDims(yt, 1), st
	}

	outs := make([]*mlx.Array, L)
	for t := 0; t < L; t++ {
		qt := mlx.SqueezeAxis(mlx.Slice(q, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}), 1)
		kt := mlx.SqueezeAxis(mlx.Slice(k, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}), 1)
		vt := mlx.SqueezeAxis(mlx.Slice(v, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dv}, []int{1, 1, 1, 1}), 1)
		gt := mlx.SqueezeAxis(mlx.Slice(g, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}), 1)
		bt := mlx.SqueezeAxis(mlx.Slice(beta, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}), 1)
		var yt *mlx.Array
		yt, nextState = step(qt, kt, vt, gt, bt, nextState)
		outs[t] = mlx.ExpandDims(yt, 1)
	}
	return mustConcatAxis(outs, 1), nextState
}
