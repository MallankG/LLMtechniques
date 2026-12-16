"""
14_quantization_methods.py  --  how weights/activations are compressed to int8/int4 and why some methods beat plain rounding.

Run:  python 14_quantization_methods.py
Convention: a linear layer computes  Y = X @ W   with X [N, d_in] (activations) and W [d_in, d_out] (weights).
Sections
  1  absmax (symmetric) vs asymmetric (zero-point) quantization; per-tensor / per-channel / per-group granularity
  2  the OUTLIER problem (why LLM activations are hard)
  3  LLM.int8()  : keep outlier channels in high precision (mixed-precision decomposition)
  4  SmoothQuant : move the difficulty from activations to weights with an EXACT rescaling
  5  GPTQ-lite  : quantize weights column by column and COMPENSATE the error using the Hessian X^T X
  6  AWQ-lite   : protect the salient weight channels (those that see large activations) by scaling before quantizing
  7  apply plain round-to-nearest to the real toy model and see accuracy vs bits
"""
import torch
import common

torch.manual_seed(0)


def sqnr_db(ref, approx):
    """Signal-to-quantization-noise ratio in dB: 10*log10(||ref||^2 / ||ref-approx||^2). Higher is better; +6 dB ~ one extra bit."""
    return 10 * torch.log10(ref.pow(2).sum() / (ref - approx).pow(2).sum().clamp_min(1e-30)).item()


# =====================================================================================================================
# 1. BASIC QUANTIZERS
# =====================================================================================================================
def quant_absmax(x, bits=8, dim=None):
    """
    SYMMETRIC absmax:  scale = max|x| / (2^(bits-1)-1);  q = round(x/scale) clipped to [-2^(b-1), 2^(b-1)-1];  x_hat = q*scale.
    dim=None -> ONE scale for the whole tensor; dim=k -> one scale per slice along every other axis (per-channel).
    Zero maps exactly to zero. Wastes range if the data are not centred (e.g. post-ReLU values are all >= 0).
    """
    qmax = 2 ** (bits - 1) - 1
    amax = x.abs().max() if dim is None else x.abs().amax(dim=dim, keepdim=True)
    scale = (amax / qmax).clamp_min(1e-12)
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return q * scale


def quant_asym(x, bits=8, dim=None):
    """
    ASYMMETRIC (affine):  scale = (max-min)/(2^b-1),  zero_point z = round(-min/scale);  q = round(x/scale)+z in [0, 2^b-1];  x_hat=(q-z)*scale.
    Uses the full integer range for skewed data (good for activations); costs an extra zero-point in the integer matmul.
    """
    lo = x.min() if dim is None else x.amin(dim=dim, keepdim=True)
    hi = x.max() if dim is None else x.amax(dim=dim, keepdim=True)
    scale = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-12)
    z = torch.round(-lo / scale)
    q = torch.clamp(torch.round(x / scale) + z, 0, 2 ** bits - 1)
    return (q - z) * scale


def quant_groupwise(w, bits=4, group=32):
    """
    PER-GROUP weight quantization: split the d_in axis into groups of `group` rows, one scale per (group, output column).
    Smaller groups -> each scale fits its values better (less error) but you store more scales (extra bits/weight = 16/group).
    This is what 4-bit GPTQ/AWQ/GGUF formats use (group 32/64/128).
    """
    d_in, d_out = w.shape
    wg = w.view(d_in // group, group, d_out)
    return quant_absmax(wg, bits, dim=1).view(d_in, d_out)


print("=" * 100, "\n1. quantizer basics and GRANULARITY\n" + "=" * 100)
W = torch.randn(256, 128) * 0.05
W[:, 5] *= 6                                           # one output channel with a much larger scale (realistic: channels differ)
print(f"{'method':38s} {'SQNR dB':>8s}")
for name, wq in [("int8 absmax per-tensor", quant_absmax(W, 8)),
                 ("int8 absmax per-output-channel", quant_absmax(W, 8, dim=0)),
                 ("int4 absmax per-tensor", quant_absmax(W, 4)),
                 ("int4 absmax per-output-channel", quant_absmax(W, 4, dim=0)),
                 ("int4 absmax per-group (g=32)", quant_groupwise(W, 4, 32)),
                 ("int4 absmax per-group (g=128)", quant_groupwise(W, 4, 128))]:
    print(f"{name:38s} {sqnr_db(W, wq):8.1f}")
relu = torch.relu(torch.randn(100000))                 # all values >= 0 (like post-activation)
print(f"\nskewed data (post-ReLU) int8: symmetric {sqnr_db(relu, quant_absmax(relu, 8)):.1f} dB  vs asymmetric {sqnr_db(relu, quant_asym(relu, 8)):.1f} dB"
      "  (symmetric wastes the whole negative half of its range)")
print("EFFECT: finer granularity = lower error but more scale metadata; each extra bit is worth about 6 dB.\n")


# =====================================================================================================================
# 2. OUTLIERS.  Real LLM activations have a few channels (hidden dims) that are 10-100x larger than the rest.
#    With ONE activation scale, the outliers set the step size, and all the normal channels collapse into few levels.
# =====================================================================================================================
N, d_in, d_out = 512, 256, 128
X = torch.randn(N, d_in)
outlier_ch = [3, 77, 190]
X[:, outlier_ch] *= 40                                 # three outlier channels, 40x larger
W = torch.randn(d_in, d_out) * 0.05
Y = X @ W                                              # the full-precision output we want to match
print("=" * 100, "\n2. the outlier problem (W8A8: both weights and activations int8)\n" + "=" * 100)
Y_naive = quant_absmax(X, 8) @ quant_absmax(W, 8, dim=0)
print(f"W8A8 per-tensor activation scale: output SQNR {sqnr_db(Y, Y_naive):.1f} dB   (activation outliers wreck the resolution of normal channels)")
Y_wonly = X @ quant_absmax(W, 8, dim=0)
print(f"W8 only (activations kept fp):   output SQNR {sqnr_db(Y, Y_wonly):.1f} dB   (weights are easy: no outlier channels)\n")

# =====================================================================================================================
# 3. LLM.int8()  (Dettmers et al. 2022): find the OUTLIER feature columns, multiply them in fp16; everything else in int8.
# =====================================================================================================================
def llm_int8_matmul(X, W, threshold=6.0):
    """
    1. outlier columns = input features where max|X[:, j]| > threshold
    2. Y = X[:, outliers] @ W[outliers, :]            in HIGH precision   (a handful of columns - cheap)
       + Xq[:, rest] @ Wq[rest, :]                    in INT8 with per-row (token) activation scale and per-column weight scale
    Vector-wise scales (a scale per row of X and per column of W) make int8 accurate on the non-outlier part.
    Cost: two kernels and some overhead -> LLM.int8 is accurate but often SLOWER than fp16; it is a memory-saving tool.
    """
    out = X.abs().amax(0) > threshold
    Xo, Wo = X[:, out], W[out, :]
    Xr, Wr = X[:, ~out], W[~out, :]
    Xq = quant_absmax(Xr, 8, dim=1)                    # per-token scale
    Wq = quant_absmax(Wr, 8, dim=0)                    # per-output-channel scale
    return Xo @ Wo + Xq @ Wq, int(out.sum())


Y_i8, n_out = llm_int8_matmul(X, W)
print("=" * 100, "\n3. LLM.int8(): mixed-precision decomposition\n" + "=" * 100)
print(f"outlier columns found: {n_out} (planted {len(outlier_ch)})   output SQNR {sqnr_db(Y, Y_i8):.1f} dB  vs naive {sqnr_db(Y, Y_naive):.1f} dB\n")


# =====================================================================================================================
# 4. SmoothQuant (Xiao et al. 2023).  Y = X W = (X diag(s)^-1)(diag(s) W).  The product is IDENTICAL, but dividing outlier
#    channels of X by s_j and multiplying the matching ROWS of W by s_j flattens X (easy to quantize) and slightly roughens W
#    (still easy).  s_j = max|X_j|^a / max|W_j|^(1-a), a~0.5 balances the two.  The 1/s is FOLDED into the previous LayerNorm
#    so it costs nothing at inference.
# =====================================================================================================================
def smoothquant(X, W, alpha=0.5):
    sx = X.abs().amax(0)                               # per input-channel activation range
    sw = W.abs().amax(1)                               # per input-channel weight range (row j of W)
    s = (sx.pow(alpha) / sw.pow(1 - alpha)).clamp_min(1e-5)
    return X / s, W * s.unsqueeze(1), s


print("=" * 100, "\n4. SmoothQuant\n" + "=" * 100)
Xs, Ws, s = smoothquant(X, W, 0.5)
print(f"exactness check: max |X W - Xs Ws| = {(X @ W - Xs @ Ws).abs().max():.2e}   (rescaling is mathematically lossless before quantization)")
print(f"activation range  max|X| {X.abs().max():.1f} -> {Xs.abs().max():.1f};  weight range {W.abs().max():.2f} -> {Ws.abs().max():.2f}")
Y_sq = quant_absmax(Xs, 8) @ quant_absmax(Ws, 8, dim=0)
print(f"W8A8 after smoothing: output SQNR {sqnr_db(Y, Y_sq):.1f} dB   (vs {sqnr_db(Y, Y_naive):.1f} dB naive)")
for a in (0.3, 0.5, 0.7, 0.9):
    xs, ws, _ = smoothquant(X, W, a)
    print(f"   alpha={a}: SQNR {sqnr_db(Y, quant_absmax(xs, 8) @ quant_absmax(ws, 8, dim=0)):.1f} dB")
print("EFFECT: alpha shifts quantization difficulty between activations (alpha large moves more onto weights).\n")


# =====================================================================================================================
# 5. GPTQ-lite  (Frantar et al. 2022).  Goal: choose quantized weights minimising the LAYER OUTPUT error ||X W - X W_q||^2,
#    not the weight error.  Round columns one at a time; after rounding row i of W (an input channel), push the rounding
#    error onto the not-yet-quantized rows using the inverse Hessian H = X^T X (second-order / Optimal Brain Surgeon update),
#    so later weights absorb the damage.  Uses a Cholesky factor of H^-1 for numerical stability.
# =====================================================================================================================
def gptq_quantize(W, X, bits=4, group=32, damp=0.01):
    W = W.clone()
    d_in, d_out = W.shape
    H = X.T @ X / X.shape[0]
    H += damp * H.diag().mean() * torch.eye(d_in)      # dampening keeps H invertible (like ridge)
    U = torch.linalg.cholesky(torch.linalg.inv(H), upper=True)
    qmax = 2 ** (bits - 1) - 1
    Q = torch.zeros_like(W)
    for i in range(d_in):
        if i % group == 0:                             # new group: fit scales to the CURRENT (error-adjusted) weights
            scale = (W[i:i + group].abs().amax(0) / qmax).clamp_min(1e-12)
        w = W[i]
        q = torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale
        Q[i] = q
        err = (w - q) / U[i, i]                        # normalised rounding error of this input channel
        W[i + 1:] -= U[i, i + 1:].unsqueeze(1) * err.unsqueeze(0)   # spread it over the remaining channels
    return Q


print("=" * 100, "\n5. GPTQ-lite vs round-to-nearest (4-bit, group 32), error measured on the LAYER OUTPUT\n" + "=" * 100)
Xc = torch.randn(2048, 256) @ (torch.randn(256, 256) * 0.3 + torch.eye(256))      # correlated activations (as in real layers)
Xc[:, outlier_ch] *= 8
Wc = torch.randn(256, 128) * 0.05
Yc = Xc @ Wc
rtn = quant_groupwise(Wc, 4, 32)
gq = gptq_quantize(Wc, Xc, 4, 32)
print(f"RTN  : weight SQNR {sqnr_db(Wc, rtn):5.1f} dB   output SQNR {sqnr_db(Yc, Xc @ rtn):5.1f} dB")
print(f"GPTQ : weight SQNR {sqnr_db(Wc, gq):5.1f} dB   output SQNR {sqnr_db(Yc, Xc @ gq):5.1f} dB")
print("EFFECT: GPTQ is WORSE on the weights themselves but BETTER on the outputs - it optimises what the next layer actually sees.")
print("        Needs a small calibration set (to form X^T X); 3-4 bit models stay usable thanks to this.\n")


# =====================================================================================================================
# 6. AWQ-lite  (Lin et al. 2023).  Weight channels (input rows) that multiply LARGE activations matter most.  Scale those rows UP
#    by s before quantizing (their relative rounding error shrinks) and fold 1/s into the activations:
#        X W = (X / s)(s W).   s_j = mean|X_j|^alpha,  alpha chosen by a grid search on calibration output error.
# =====================================================================================================================
def awq_quantize(W, X, bits=4, group=32):
    best = None
    act = X.abs().mean(0)
    for alpha in torch.linspace(0, 1, 11):
        s = act.pow(alpha).clamp_min(1e-5)
        s = s / (s.max() * s.min()).sqrt()             # keep scales centred
        Wq = quant_groupwise(W * s.unsqueeze(1), bits, group) / s.unsqueeze(1)   # quantize scaled weights, then undo the scale
        err = (X @ W - X @ Wq).pow(2).mean().item()
        if best is None or err < best[0]:
            best = (err, alpha.item(), Wq)
    return best[2], best[1]


awq, a_best = awq_quantize(Wc, Xc, 4, 32)
print("=" * 100, "\n6. AWQ-lite\n" + "=" * 100)
print(f"AWQ  : output SQNR {sqnr_db(Yc, Xc @ awq):5.1f} dB  (best alpha={a_best:.1f}; alpha=0 is plain RTN)   vs RTN {sqnr_db(Yc, Xc @ rtn):5.1f} dB, GPTQ {sqnr_db(Yc, Xc @ gq):5.1f} dB")
print("EFFECT: no backprop and no weight updates, just a per-channel scale search -> fast, robust to calibration-set choice.\n")


# =====================================================================================================================
# 7. WEIGHT QUANTIZATION OF THE REAL TOY MODEL (round-to-nearest, per-output-channel / per-group)
# =====================================================================================================================
print("=" * 100, "\n7. quantizing the trained toy model's weights (RTN)\n" + "=" * 100)
import copy
base = common.get_base_model()
print(f"fp32 greedy accuracy {common.accuracy(base):.3f}")
for bits in (8, 6, 4, 3, 2):
    m = copy.deepcopy(base)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 2 and "embed" not in name:                  # linear weights only (embedding is tied to the head)
                w = p.T                                                # nn.Linear stores [out,in]; our helpers expect [in,out]
                p.copy_(quant_groupwise(w.contiguous(), bits, 32 if w.shape[0] % 32 == 0 else w.shape[0]).T)
    print(f"  {bits}-bit weights: accuracy {common.accuracy(m):.3f}")
print("EFFECT: accuracy is flat down to a few bits then falls off a cliff; the literature reports larger LLMs tolerate low bits better, but that is NOT something this toy shows.")

"""
ANSWERS
Q: Symmetric vs asymmetric?  Symmetric: zero-point 0, scale=max|x|/qmax - simple and fast; asymmetric adds a zero point to use the full range of skewed data.
Q: Per-tensor vs per-channel vs per-group?  Granularity of the scale; finer = more accurate, more metadata. 4-bit LLM weights use groups of 32-128.
Q: Why are activations harder than weights?  A few hidden channels have values 10-100x larger (outliers), so one scale ruins resolution for everyone else.
Q: LLM.int8?  Split out outlier features and compute them in fp16; the rest in int8 with vector-wise scales. Accurate, memory-saving, not always faster.
Q: SmoothQuant?  Divide activation channels by s and multiply weight rows by s - an exact identity - to move outliers from X into W so W8A8 works.
Q: GPTQ?  Layer-wise PTQ minimising output error: quantize one input channel at a time, compensate the error on the remaining weights with H^-1 (OBS).
Q: AWQ?  Protect salient weight channels (large activations) by scaling them up before quantization; scales found by grid search; no weight updates.
Q: PTQ vs QAT?  PTQ quantizes a trained model with a tiny calibration set (cheap); QAT trains with fake-quant in the loop (better at very low bits, costly).
Q: What does quantization buy at inference?  Less memory and, since decode is memory-bound, proportionally fewer bytes streamed per token -> faster; KV cache can be quantized too.
Q: What do you check after quantizing?  Task accuracy on your own eval (not just perplexity), long-context and safety behaviour, outlier-heavy domains like code/math.
"""
