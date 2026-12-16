"""
06_qlora.py  --  QLoRA: NF4 4-bit quantization, double quantization, and LoRA on a frozen 4-bit base.

Run:  python 06_qlora.py
Three QLoRA ideas:
  1) NF4  : a 4-bit data type whose 16 levels sit at quantiles of a NORMAL distribution (weights are ~normal).
  2) Double quantization: quantize the per-block scale constants too.
  3) Paged optimizers : spill optimizer state to CPU RAM on memory spikes (a CUDA feature, described not coded here).
Compute happens in higher precision: weights are DEQUANTIZED on the fly; only LoRA adapters get gradients.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import common
from common import PROMPT_LEN, VOCAB_SIZE, make_dataset, sample_accuracy
from importlib import import_module

lora = import_module("05_lora")                           # reuse LoRALinear and training helpers

# ---------------------------------------------------------------------------- 1. build the NF4 code book
def nf4_levels():
    """16 numbers in [-1,1]: 8 positive quantiles, 0, 7 negative quantiles of N(0,1), scaled by the max.
    WHY quantiles: each level then represents an EQUAL share of the weight mass, so error is balanced.
    WHY an exact 0: padding and zero weights are represented without error."""
    n = Normal(0.0, 1.0)
    offset = 0.9677083
    pos = n.icdf(torch.linspace(offset, 0.5, 9)[:-1])      # 8 positive levels (probabilities from 0.9677 down to just above 0.5)
    neg = -n.icdf(torch.linspace(offset, 0.5, 8)[:-1])     # 7 negative levels
    lv = torch.cat([pos, torch.zeros(1), neg]).sort().values
    return lv / lv.abs().max()                             # normalise so the extremes are exactly -1 and +1


NF4 = nf4_levels()
UNIFORM4 = torch.linspace(-1, 1, 16)                       # plain 4-bit uniform grid for comparison
print("NF4 levels:", NF4.numpy().round(3))


def quantize_blockwise(w, levels, block=64):
    """
    w -> (codes, scales).   For each block of 64 weights:
      scale = max|w| in the block ; normalised = w / scale (now in [-1,1]) ; code = index of nearest level.
    WHY blocks: ONE outlier only hurts its own 64 neighbours, not the whole tensor.
    """
    flat = w.reshape(-1, block)                            # [n_blocks, 64]
    scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)   # absmax per block (the stored fp32 constant)
    norm = flat / scale                                    # values now in [-1, 1]
    codes = (norm.unsqueeze(-1) - levels).abs().argmin(-1) # nearest level index 0..15 (4 bits each; stored as uint8 here)
    return codes.to(torch.uint8), scale.squeeze(1)


def dequantize_blockwise(codes, scale, levels, shape):
    return (levels[codes.long()] * scale.unsqueeze(1)).reshape(shape)   # level value * block scale


# ---------------------------------------------------------------------------- 2. NF4 vs uniform on normal weights
torch.manual_seed(0)
w = torch.randn(4096, 64) * 0.02                           # pretrained weights are close to zero-mean normal
for name, lv in [("uniform int4-like", UNIFORM4), ("NF4", NF4)]:
    c, s = quantize_blockwise(w, lv)
    err = (dequantize_blockwise(c, s, lv, w.shape) - w).pow(2).mean().item()
    print(f"{name:18s} reconstruction MSE {err:.3e}")
print("  NF4 has lower error on normal-shaped weights: levels are dense near 0 where most weights live.\n")

# ---------------------------------------------------------------------------- 3. double quantization: memory arithmetic
bits_plain = 4 + 32 / 64                                   # 4-bit code + one fp32 scale per 64 weights = 4.5 bits/param
bits_double = 4 + 8 / 64 + 32 / (64 * 256)                 # scales stored in 8 bits (blocks of 256) + a few fp32 meta-scales
print(f"bits/param: plain NF4 {bits_plain:.3f} | with double quantization {bits_double:.3f} (saves {bits_plain - bits_double:.3f} bits/param)")


def double_quantize_scales(scale, block=256):
    """Quantize the fp32 scales themselves to 8 bits (absmax, blocks of 256)."""
    pad = (-scale.numel()) % block
    s = F.pad(scale, (0, pad)).reshape(-1, block)
    meta = s.abs().amax(1, keepdim=True).clamp(min=1e-8)   # second-level scale (fp32, only 1 per 256 scales)
    q8 = torch.round(s / meta * 127).to(torch.int8)        # 8-bit codes
    return q8, meta, pad


_, scales = quantize_blockwise(w, NF4)                     # the fp32 per-block scales we want to compress
q8, meta, pad = double_quantize_scales(scales)
rec = (q8.float() / 127 * meta).reshape(-1)[: scales.numel()]   # dequantize the scales again
print(f"  scale reconstruction relative error {((rec - scales).abs().mean() / scales.mean()).item():.4f}  (tiny, so 8-bit scales are enough)\n")


# ---------------------------------------------------------------------------- 4. a frozen 4-bit Linear + LoRA on top
class QLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.shape = base.weight.shape
        codes, scale = quantize_blockwise(base.weight.data, NF4)
        self.register_buffer("codes", codes)               # buffers, NOT parameters: frozen and never given gradients
        self.register_buffer("scale", scale)
        self.r, self.s = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, self.shape[1]) / math.sqrt(self.shape[1]))
        self.B = nn.Parameter(torch.zeros(self.shape[0], r))

    def forward(self, x):
        W = dequantize_blockwise(self.codes, self.scale, NF4, self.shape)   # dequantize on the fly (compute in float)
        return F.linear(x, W) + self.s * (x @ self.A.T @ self.B.T)          # frozen 4-bit path + trainable low-rank path


def quantize_model(model, r=8, alpha=16, targets=("wq", "wv", "wo", "w1", "w2", "w3")):
    for p in model.parameters():
        p.requires_grad = False
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, QLoRALinear(child, r, alpha))
    return model


# ---------------------------------------------------------------------------- 5. compare: 16-bit base, 4-bit base, QLoRA
common.set_seed(0)
base = common.get_base_model()
print(f"16-bit base               sampled acc {sample_accuracy(base):.3f}")
q = quantize_model(common.get_base_model())
print(f"4-bit NF4 base, no adapter (B=0)  sampled acc {sample_accuracy(q):.3f}   <- close to the 16-bit number (noise-level change here; real models lose a little)")
loss = lora.train(q, steps=300, lr=2e-3)                   # only A, B (requires_grad) are optimised
print(f"QLoRA after training      sampled acc {sample_accuracy(q):.3f}  final loss {loss:.4f}  (adapters repair the damage and learn the task)")

# ---------------------------------------------------------------------------- 6. memory arithmetic for real models
for n_b in (7, 13, 70):
    n = n_b * 1e9
    print(f"{n_b:3d}B model: fp16 weights {2 * n / 1e9:6.1f} GB | NF4+DQ weights {n * bits_double / 8 / 1e9:6.1f} GB | "
          f"full fine-tune (16 B/param) {16 * n / 1e9:7.1f} GB")

"""
ANSWERS
Q: Why does QLoRA work?  The frozen base is stored in 4 bits (small), LoRA adapters carry the gradients in 16-bit, and
   dequantization happens on the fly, so forward/backward behave like a 16-bit model with a little noise.
Q: What is NF4?  4-bit levels at quantiles of N(0,1): information-theoretically good for normally distributed weights.
Q: Double quantization?  Quantizes the per-block fp32 scales to 8 bits: 0.5 -> ~0.127 bits/param overhead.
Q: Paged optimizers?  Optimizer state moves to CPU memory during GPU memory spikes (unified memory paging).
Q: What is NOT quantized?  The LoRA adapters (and usually norms/embeddings); gradients flow through the dequantized weights to the adapters.
Q: Cost?  Slower than 16-bit LoRA (dequantize every forward) but fits a 65-70B model on one big GPU.
"""
