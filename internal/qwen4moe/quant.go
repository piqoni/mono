package qwen4moe

import (
	"fmt"
	"strings"

	"github.com/tmc/mlx-go/mlx"
	"github.com/tmc/mlx-go/mlx/fast"
	"github.com/tmc/mlx-go/mlx/nn"
)

// scalar / tensor helpers -----------------------------------------------------

func mustScalarFloat32(v float32) *mlx.Array {
	a, err := mlx.ScalarAs(v, mlx.Float32)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: scalar float32: %w", err))
	}
	return a
}

func mustScalarAs(v float32, dt mlx.Dtype) *mlx.Array {
	a, err := mlx.ScalarAs(v, dt)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: scalar %v: %w", dt, err))
	}
	return a
}

func mustScalarInt64(v int64) *mlx.Array {
	a, err := mlx.ScalarAs(v, mlx.Int64)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: scalar int64: %w", err))
	}
	return a
}

func mustFromSliceInt32(data []int32, shape ...int) *mlx.Array {
	a, err := mlx.FromSlice(data, shape, mlx.Int32)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: from slice int32: %w", err))
	}
	return a
}

func mustFromSliceFloat32(data []float32, shape ...int) *mlx.Array {
	a, err := mlx.FromSlice(data, shape, mlx.Float32)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: from slice float32: %w", err))
	}
	return a
}

func mustConcatAxis(arrays []*mlx.Array, axis int32) *mlx.Array {
	out, err := mlx.ConcatenateAxis(arrays, axis)
	if err != nil {
		panic(fmt.Errorf("qwen4moe: concat axis %d: %w", axis, err))
	}
	return out
}

func silu(x *mlx.Array) *mlx.Array {
	return nn.SiLU(x)
}

func swiGLU(gate, up *mlx.Array) *mlx.Array {
	// nn.SwiGLU computes silu(gate) * up with compiled kernel fusion; note arg order (up, gate).
	return nn.SwiGLU(up, gate)
}

// zeroCenteredRMSNorm stores (weight + 1) at load time and runs fast.RMSNorm.
type zeroCenteredRMSNorm struct {
	weight *mlx.Array
	eps    float32
}

func loadZeroCenteredNorm(tensors map[string]*mlx.Array, prefix string, eps float32) (*zeroCenteredRMSNorm, error) {
	w, err := requiredArray(tensors, prefix+".weight", prefix)
	if err != nil {
		return nil, err
	}
	one := mustScalarAs(1, w.Dtype())
	return &zeroCenteredRMSNorm{
		weight: mlx.Add(w, one),
		eps:    eps,
	}, nil
}

func (n *zeroCenteredRMSNorm) Forward(x *mlx.Array) *mlx.Array {
	return fast.RMSNorm(x, n.weight, n.eps, nil)
}

// weight lookup & quantization resolution -------------------------------------

func requiredArray(tensors map[string]*mlx.Array, keys ...string) (*mlx.Array, error) {
	for _, k := range keys {
		if a := tensors[k]; a != nil {
			return a, nil
		}
	}
	return nil, fmt.Errorf("missing tensor %q", keys[0])
}

func firstArray(tensors map[string]*mlx.Array, keys ...string) *mlx.Array {
	for _, k := range keys {
		if a := tensors[k]; a != nil {
			return a
		}
	}
	return nil
}

// findQuantCompanions looks up scales, quantization biases, and global scale
// using both Ollama safetensors conventions (.weight.scale / _scale / _qbias /
// _scale_2 / .global_scale) and MLX/HF conventions (.scales / .biases).
func findQuantCompanions(tensors map[string]*mlx.Array, base, weightKey string) (scales, qbiases, globalScale *mlx.Array) {
	scales = firstArray(tensors,
		base+".scales",
		weightKey+".scale",
		weightKey+"_scale",
		base+".scale",
		base+"_scale",
	)
	qbiases = firstArray(tensors,
		base+".biases",
		weightKey+"_qbias",
		base+"_qbias",
		weightKey+".qbias",
		base+".qbias",
	)
	// Some Ollama affine layers store zero-point bias at weightKey+".bias" ONLY when
	// quantized (and scales != nil) and bias shape matches scales shape!
	if qbiases == nil && scales != nil {
		if cand := tensors[weightKey+".bias"]; cand != nil && sameShape(cand.Shape(), scales.Shape()) {
			qbiases = cand
		}
	}
	globalScale = firstArray(tensors,
		weightKey+".global_scale",
		base+".global_scale",
		weightKey+"_scale_2",
		base+"_scale_2",
		weightKey+".scale_2",
		base+".scale_2",
		base+".weight_scale_2",
	)
	return scales, qbiases, globalScale
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func parseQuantMode(mode string) mlx.QuantizationMode {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "nvfp4":
		return mlx.QuantizationModeNvfp4
	case "mxfp4":
		return mlx.QuantizationModeMxfp4
	case "mxfp8":
		return mlx.QuantizationModeMxfp8
	default:
		return mlx.QuantizationModeAffine
	}
}

// resolveQuantParams infers (groupSize, bits, mode) for a quantized weight+scales pair.
// When expectedInDim > 0, exact bits and groupSize are derived directly from tensor shapes.
func resolveQuantParams(cfg *Config, base string, weight, scales *mlx.Array, expectedInDim int) (groupSize, bits int, mode mlx.QuantizationMode, err error) {
	wShape := weight.Shape()
	sShape := scales.Shape()
	if len(wShape) < 2 || len(sShape) < 2 {
		return 0, 0, mlx.QuantizationModeAffine, fmt.Errorf("quantized %q: invalid shapes w=%v s=%v", base, wShape, sShape)
	}
	wLast := wShape[len(wShape)-1]
	sLast := sShape[len(sShape)-1]
	if wLast <= 0 || sLast <= 0 {
		return 0, 0, mlx.QuantizationModeAffine, fmt.Errorf("quantized %q: empty last dim w=%v s=%v", base, wShape, sShape)
	}

	// 1. Check explicit per-layer config override first.
	if spec, ok := cfg.LayerQuant[base]; ok && spec.GroupSize > 0 && spec.Bits > 0 {
		modeStr := spec.Mode
		if modeStr == "" {
			modeStr = cfg.DefaultQuant.Mode
		}
		if scales.Dtype() == mlx.Uint8 {
			if spec.GroupSize == 16 && spec.Bits == 4 {
				return 16, 4, mlx.QuantizationModeNvfp4, nil
			}
			if spec.GroupSize == 32 && spec.Bits == 4 {
				return 32, 4, mlx.QuantizationModeMxfp4, nil
			}
		}
		return spec.GroupSize, spec.Bits, parseQuantMode(modeStr), nil
	}

	// 2. Uint8 scales always indicate FP4/FP8 micro-scaling formats (NVFP4 / MXFP4 / MXFP8).
	if scales.Dtype() == mlx.Uint8 {
		// Packed uint32 holds 32/bits elements; for 4-bit FP4, logicalIn = wLast * 8.
		if expectedInDim > 0 {
			bits = (wLast * 32) / expectedInDim
			groupSize = expectedInDim / sLast
		} else {
			// Default to 4-bit FP4: logicalIn = wLast * 8.
			bits = 4
			groupSize = (wLast * 8) / sLast
			if groupSize != 16 && groupSize != 32 && (wLast*4)%sLast == 0 && (wLast*4)/sLast == 32 {
				bits = 8
				groupSize = 32
			}
		}
		switch {
		case bits == 4 && groupSize == 16:
			return 16, 4, mlx.QuantizationModeNvfp4, nil
		case bits == 4 && groupSize == 32:
			return 32, 4, mlx.QuantizationModeMxfp4, nil
		case bits == 8 && groupSize == 32:
			return 32, 8, mlx.QuantizationModeMxfp8, nil
		default:
			return groupSize, bits, mlx.QuantizationModeNvfp4, nil
		}
	}

	// 3. Float scales -> affine quantization. Derive exact bits & groupSize when expectedInDim is known.
	if expectedInDim > 0 && (wLast*32)%expectedInDim == 0 && expectedInDim%sLast == 0 {
		bits = (wLast * 32) / expectedInDim
		groupSize = expectedInDim / sLast
		if bits > 0 && groupSize > 0 {
			return groupSize, bits, mlx.QuantizationModeAffine, nil
		}
	}

	// 4. Fallback to config default if it matches the wLast/sLast ratio.
	if cfg.DefaultQuant.Bits > 0 && cfg.DefaultQuant.GroupSize > 0 {
		if (wLast*32)%cfg.DefaultQuant.Bits == 0 && ((wLast*32)/cfg.DefaultQuant.Bits) == sLast*cfg.DefaultQuant.GroupSize {
			return cfg.DefaultQuant.GroupSize, cfg.DefaultQuant.Bits, mlx.QuantizationModeAffine, nil
		}
	}

	// 5. Try standard MLX affine combinations.
	for _, cand := range [][2]int{{64, 4}, {64, 8}, {32, 4}, {32, 8}, {128, 4}, {128, 8}} {
		gs, b := cand[0], cand[1]
		if (wLast*32)%b == 0 && (wLast*32)/b == sLast*gs {
			return gs, b, mlx.QuantizationModeAffine, nil
		}
	}

	return 0, 0, mlx.QuantizationModeAffine, fmt.Errorf("quantized %q: cannot infer group_size/bits for w=%v (%v) s=%v (%v) expectedIn=%d",
		base, wShape, weight.Dtype(), sShape, scales.Dtype(), expectedInDim)
}

// Linear projection (dense or quantized, with optional NVFP4 global scale) ----

type linearLayer struct {
	weight      *mlx.Array // dense: [out, in] (pre-transposed to [in, out] in weightT); quant: packed [out, in*bits/32]
	weightT     *mlx.Array // dense only: [in, out]
	bias        *mlx.Array // optional additive linear bias (dense or separate from qbias)
	scales      *mlx.Array // quantized only
	qbiases     *mlx.Array // affine quantized only
	globalScale *mlx.Array // optional NVFP4 raw output multiplier (scalar or broadcastable)
	groupSize   int
	bits        int
	mode        mlx.QuantizationMode
	outDim      int
}

// normalizePackedWeight reinterprets ModelOpt Uint8-packed FP4 weights ([..., in/2])
// as MLX Uint32-packed weights ([..., in/8]) when scales are Uint8.
func normalizePackedWeight(weight, scales *mlx.Array) *mlx.Array {
	if weight != nil && scales != nil && weight.Dtype() == mlx.Uint8 && scales.Dtype() == mlx.Uint8 {
		shape := weight.Shape()
		if len(shape) >= 2 && shape[len(shape)-1]%4 == 0 {
			return mlx.View(weight, mlx.Uint32)
		}
	}
	return weight
}

func loadLinear(cfg *Config, tensors map[string]*mlx.Array, base string, expectedInDim int) (*linearLayer, error) {
	var weight *mlx.Array
	var weightKey string
	for _, cand := range []string{base + ".weight", base} {
		if w := tensors[cand]; w != nil {
			weight = w
			weightKey = cand
			break
		}
	}
	if weight == nil {
		return nil, fmt.Errorf("missing linear weight %q", base)
	}
	shape := weight.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("linear %q has shape %v, want 2D", weightKey, shape)
	}

	scales, qbiases, globalScale := findQuantCompanions(tensors, base, weightKey)
	weight = normalizePackedWeight(weight, scales)
	var addBias *mlx.Array
	if b := tensors[base+".bias"]; b != nil && (scales == nil || b != qbiases) {
		addBias = b
	}

	l := &linearLayer{
		weight:  weight,
		bias:    addBias,
		scales:  scales,
		qbiases: qbiases,
		outDim:  shape[0],
	}
	if scales == nil {
		l.weightT = mlx.Transpose(weight)
		return l, nil
	}

	gs, bits, mode, err := resolveQuantParams(cfg, base, weight, scales, expectedInDim)
	if err != nil {
		return nil, err
	}
	l.groupSize = gs
	l.bits = bits
	l.mode = mode
	if globalScale != nil {
		// Pre-cast globalScale to Bfloat16 (matches activation dtype) to avoid per-token Astype kernels.
		l.globalScale = mlx.Astype(globalScale, mlx.Bfloat16)
	}
	return l, nil
}

// packedLinear fuses 2+ compatible linear projections sharing the same input x
// into a single Matmul / QuantizedMatmul launch, then slices the output and
// applies each slice's optional per-tensor globalScale.
type packedLinear struct {
	base    *linearLayer // combined projection with globalScale == nil
	splits  []int        // cumulative output split offsets
	gScales []*mlx.Array // per-slice globalScale (may contain nils)
}

func packLinears(layers ...*linearLayer) *packedLinear {
	if len(layers) < 2 {
		return nil
	}
	first := layers[0]
	if first == nil || first.bias != nil {
		return nil
	}
	isQuant := first.scales != nil
	hasQBiases := first.qbiases != nil
	wCols := first.weight.Shape()[1]
	sCols := 0
	if isQuant {
		sCols = first.scales.Shape()[1]
	}

	ws := make([]*mlx.Array, len(layers))
	var ss, qbs []*mlx.Array
	if isQuant {
		ss = make([]*mlx.Array, len(layers))
		if hasQBiases {
			qbs = make([]*mlx.Array, len(layers))
		}
	}
	splits := make([]int, len(layers))
	gScales := make([]*mlx.Array, len(layers))
	outTotal := 0

	for i, l := range layers {
		if l == nil || l.bias != nil {
			return nil
		}
		if (l.scales != nil) != isQuant || (l.qbiases != nil) != hasQBiases {
			return nil
		}
		if l.weight.Shape()[1] != wCols || l.weight.Dtype() != first.weight.Dtype() {
			return nil
		}
		if isQuant {
			if l.groupSize != first.groupSize || l.bits != first.bits || l.mode != first.mode ||
				l.scales.Shape()[1] != sCols || l.scales.Dtype() != first.scales.Dtype() {
				return nil
			}
			ss[i] = l.scales
			if hasQBiases {
				if l.qbiases.Shape()[1] != sCols || l.qbiases.Dtype() != first.qbiases.Dtype() {
					return nil
				}
				qbs[i] = l.qbiases
			}
		}
		ws[i] = l.weight
		gScales[i] = l.globalScale
		outTotal += l.outDim
		splits[i] = outTotal
	}

	combinedW := mustConcatAxis(ws, 0)
	base := &linearLayer{
		weight: combinedW,
		outDim: outTotal,
	}
	if isQuant {
		base.scales = mustConcatAxis(ss, 0)
		if hasQBiases {
			base.qbiases = mustConcatAxis(qbs, 0)
		}
		base.groupSize = first.groupSize
		base.bits = first.bits
		base.mode = first.mode
	} else {
		base.weightT = mlx.Transpose(combinedW)
	}
	return &packedLinear{
		base:    base,
		splits:  splits,
		gScales: gScales,
	}
}

func (p *packedLinear) ForwardSplit(x *mlx.Array) []*mlx.Array {
	y := p.base.Forward(x)
	ys := y.Shape()
	B, L := ys[0], ys[1]
	out := make([]*mlx.Array, len(p.splits))
	prev := 0
	for i, end := range p.splits {
		part := mlx.Slice(y, []int{0, 0, prev}, []int{B, L, end}, []int{1, 1, 1})
		if gs := p.gScales[i]; gs != nil {
			if gs.Dtype() != part.Dtype() {
				gs = mlx.Astype(gs, part.Dtype())
			}
			part = mlx.Multiply(part, gs)
		}
		out[i] = part
		prev = end
	}
	return out
}

func (p *packedLinear) ForwardRaw(x *mlx.Array) *mlx.Array {
	return p.base.Forward(x)
}

func (p *packedLinear) hasGlobalScales() bool {
	for _, gs := range p.gScales {
		if gs != nil {
			return true
		}
	}
	return false
}

func (l *linearLayer) Forward(x *mlx.Array) *mlx.Array {
	var out *mlx.Array
	if l.scales != nil {
		out = mlx.QuantizedMatmul(
			x, l.weight, l.scales, l.qbiases,
			true,
			mlx.OptInt(l.groupSize), mlx.OptInt(l.bits), l.mode,
		)
		if l.globalScale != nil {
			gs := l.globalScale
			if gs.Dtype() != out.Dtype() {
				gs = mlx.Astype(gs, out.Dtype())
			}
			out = mlx.Multiply(out, gs)
		}
	} else {
		out = mlx.Matmul(x, l.weightT)
	}
	if l.bias != nil {
		out = mlx.Add(out, l.bias)
	}
	return out
}

func (l *linearLayer) OutputDim() int { return l.outDim }

// Embedding layer (dense or quantized, row-wise gather + dequantize) ----------

type embeddingLayer struct {
	weight      *mlx.Array
	scales      *mlx.Array
	qbiases     *mlx.Array
	globalScale *mlx.Array
	groupSize   int
	bits        int
	mode        mlx.QuantizationMode
	numRows     int
}

func loadEmbedding(cfg *Config, tensors map[string]*mlx.Array, base string, expectedDim int) (*embeddingLayer, error) {
	var weight *mlx.Array
	var weightKey string
	for _, cand := range []string{base + ".weight", base} {
		if w := tensors[cand]; w != nil {
			weight = w
			weightKey = cand
			break
		}
	}
	if weight == nil {
		return nil, fmt.Errorf("missing embedding weight %q", base)
	}
	shape := weight.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("embedding %q has shape %v, want 2D", weightKey, shape)
	}

	scales, qbiases, globalScale := findQuantCompanions(tensors, base, weightKey)
	weight = normalizePackedWeight(weight, scales)
	e := &embeddingLayer{
		weight:  weight,
		scales:  scales,
		qbiases: qbiases,
		numRows: shape[0],
	}
	if scales == nil {
		return e, nil
	}

	gs, bits, mode, err := resolveQuantParams(cfg, base, weight, scales, expectedDim)
	if err != nil {
		return nil, err
	}
	e.groupSize = gs
	e.bits = bits
	e.mode = mode
	if globalScale != nil {
		e.globalScale = mlx.Astype(globalScale, mlx.Float32)
	}
	return e, nil
}

func (e *embeddingLayer) Forward(indices *mlx.Array) *mlx.Array {
	wRows := mlx.TakeAxis(e.weight, indices, 0)
	if e.scales == nil {
		return wRows
	}
	sRows := mlx.TakeAxis(e.scales, indices, 0)
	var bRows *mlx.Array
	if e.qbiases != nil {
		bRows = mlx.TakeAxis(e.qbiases, indices, 0)
	}
	// Dequantize only the gathered rows into bfloat16 (NVFP4/MXFP4) or scale dtype (affine).
	var outDtype mlx.OptionalDtype
	if e.scales.Dtype() == mlx.Uint8 {
		outDtype = mlx.OptDtype(mlx.Bfloat16)
	}
	out := mlx.Dequantize(wRows, sRows, bRows, mlx.OptInt(e.groupSize), mlx.OptInt(e.bits), e.mode, nil, outDtype)
	if e.globalScale != nil {
		gs := e.globalScale
		if gs.Dtype() != out.Dtype() {
			gs = mlx.Astype(gs, out.Dtype())
		}
		out = mlx.Multiply(out, gs)
	}
	return out
}

// Packed 3D expert projection (dense GatherMM or quantized GatherQMM) ---------

type expertProjection struct {
	weight            *mlx.Array // dense: pre-transposed [E, in, out]; quant: [E, out, in*bits/32]
	scales            *mlx.Array
	qbiases           *mlx.Array
	globalScale       *mlx.Array // scalar [1] or per-expert [E]
	globalScalePerExp bool
	groupSize         int
	bits              int
	mode              mlx.QuantizationMode
}

func loadExpertProjection(cfg *Config, tensors map[string]*mlx.Array, base string, expectedInDim int) (*expertProjection, error) {
	var weight *mlx.Array
	var weightKey string
	for _, cand := range []string{base, base + ".weight"} {
		if w := tensors[cand]; w != nil {
			weight = w
			weightKey = cand
			break
		}
	}
	if weight == nil {
		return nil, fmt.Errorf("missing packed expert tensor %q", base)
	}
	shape := weight.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("packed expert tensor %q has shape %v, want 3D", weightKey, shape)
	}
	numExperts := shape[0]

	scales, qbiases, globalScale := findQuantCompanions(tensors, base, weightKey)
	weight = normalizePackedWeight(weight, scales)
	p := &expertProjection{
		weight:  weight,
		scales:  scales,
		qbiases: qbiases,
	}
	if scales == nil {
		p.weight = mlx.TransposeAxes(weight, 0, 2, 1)
		return p, nil
	}

	gs, bits, mode, err := resolveQuantParams(cfg, base, weight, scales, expectedInDim)
	if err != nil {
		return nil, err
	}
	p.groupSize = gs
	p.bits = bits
	p.mode = mode

	if globalScale != nil {
		n := globalScale.Size()
		if n != 1 && n != numExperts {
			return nil, fmt.Errorf("expert tensor %q has %d global scales for %d experts", base, n, numExperts)
		}
		if n == numExperts && numExperts > 1 {
			p.globalScale = mlx.Reshape(mlx.Astype(globalScale, mlx.Bfloat16), numExperts)
			p.globalScalePerExp = true
		} else {
			p.globalScale = mlx.Reshape(mlx.Astype(globalScale, mlx.Bfloat16), 1)
		}
	}
	return p, nil
}

func (p *expertProjection) ForwardRaw(x, indices *mlx.Array, sorted bool) *mlx.Array {
	if p.scales != nil {
		return mlx.GatherQMM(
			x, p.weight, p.scales, p.qbiases,
			nil, indices, true,
			mlx.OptInt(p.groupSize), mlx.OptInt(p.bits), p.mode, sorted,
		)
	}
	return mlx.GatherMM(x, p.weight, nil, indices, sorted)
}

func (p *expertProjection) Forward(x, indices *mlx.Array, sorted bool) *mlx.Array {
	out := p.ForwardRaw(x, indices, sorted)
	if p.globalScale != nil {
		var gs *mlx.Array
		if p.globalScalePerExp {
			// indices has shape [N, K]; GatherQMM output has shape [N, K, 1, D].
			idxShape := indices.Shape()
			gs = mlx.TakeAxis(p.globalScale, indices, 0)
			gs = mlx.Reshape(gs, idxShape[0], idxShape[1], 1, 1)
		} else {
			gs = p.globalScale
		}
		if gs.Dtype() != out.Dtype() {
			gs = mlx.Astype(gs, out.Dtype())
		}
		out = mlx.Multiply(out, gs)
	}
	return out
}
