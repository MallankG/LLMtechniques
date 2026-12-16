"""
02_rope.py  --  Rotary Position Embedding: the math, the relative-position proof, and context extension.

Run:  python 02_rope.py
Key fact to prove numerically:  (R_m q) . (R_n k)  depends ONLY on the offset n - m.
"""
import math
import torch
from tiny_gpt import rope_tables, apply_rope

torch.manual_seed(0)

# =====================================================================================
# PART 1. One 2-D pair: rotation by angle m*theta
# =====================================================================================
def rot(x2, angle):
    """Rotate a 2-vector by `angle`.  WHAT: [cos -sin; sin cos] @ x.  WHY: a rotation keeps the vector's
    LENGTH (so attention scale is unchanged) and only changes its DIRECTION by an amount tied to position."""
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([c * x2[0] - s * x2[1], s * x2[0] + c * x2[1]])


q, k, theta = torch.randn(2), torch.randn(2), 0.3
print("PART 1  score between query at position m and key at position n, for several (m, n):")
for m, n in [(2, 5), (10, 13), (100, 103), (7, 4)]:
    score = rot(q, m * theta) @ rot(k, n * theta)        # rotate q by m*theta, k by n*theta, then dot product
    print(f"  m={m:3d} n={n:3d} offset n-m={n - m:2d}  score={score.item():.6f}")
print("  -> equal scores for equal offsets (3,3,3); the offset -3 differs. PROOF: R_m^T R_n = R_(n-m) because")
print("     rotations compose and the transpose of a rotation is its inverse.\n")

# =====================================================================================
# PART 2. The same on a full head with the tiny_gpt implementation
# =====================================================================================
D, L = 16, 64
cos, sin = rope_tables(D, L)                              # [L, D/2] tables: cos/sin of position*theta_i
qv, kv = torch.randn(1, 1, 1, D), torch.randn(1, 1, 1, D)


def score_at(m, n):
    qm = apply_rope(qv, cos[m:m + 1], sin[m:m + 1])       # rotate the SAME query vector to position m
    kn = apply_rope(kv, cos[n:n + 1], sin[n:n + 1])       # rotate the SAME key vector to position n
    return (qm * kn).sum().item()


print("PART 2  full-head check:", [round(score_at(m, m + 5), 5) for m in (0, 10, 30)], "(offset 5 everywhere -> equal)")
print("  rotation preserves length:", torch.allclose(apply_rope(qv, cos[9:10], sin[9:10]).norm(), qv.norm()), "\n")

# =====================================================================================
# PART 3. Frequencies: fast pairs encode nearby order, slow pairs encode long range
# =====================================================================================
theta = 10000.0 ** (-torch.arange(0, D, 2).float() / D)  # theta_i = base^(-2i/D)
print("PART 3  wavelength (tokens per full turn) of each pair, head size", D)
print("  ", [round(2 * math.pi / t.item(), 1) for t in theta])
print("  first pair repeats every ~6 tokens (local order), last pair every thousands (long range).\n")

# =====================================================================================
# PART 4. Context extension: positions beyond the training length
# =====================================================================================
train_len, new_len = 64, 256
print("PART 4  extending context from", train_len, "to", new_len)
fast = torch.arange(new_len).float() * theta[0]           # angles of the FASTEST pair at each position
print(f"  max angle seen in training {(train_len - 1) * theta[0]:.1f} rad, at position {new_len - 1} without scaling {fast[-1]:.1f} rad")
print("  -> angles never seen in training = out-of-distribution = quality collapses.")
scale = new_len / train_len
print(f"  POSITION INTERPOLATION: divide positions by {scale:.0f}: max angle becomes {(new_len - 1) / scale * theta[0]:.1f} rad (about the trained range of 63 rad).")
print("     cost: neighbouring positions become closer, so a short fine-tune is needed.")
ntk_base = 10000.0 * scale ** (D / (D - 2))               # NTK-aware: raise the base instead of squeezing positions
print(f"  NTK-AWARE: base 10000 -> {ntk_base:.0f}: slow pairs stretch, fast pairs (local detail) stay almost unchanged.")
cos_i, sin_i = rope_tables(D, new_len, scale=scale)       # tiny_gpt supports interpolation via scale
print("  tables with interpolation built:", tuple(cos_i.shape), "\n")

# =====================================================================================
# PART 5. Why RoPE plays well with the KV cache
# =====================================================================================
print("PART 5  keys are rotated ONCE with their absolute position and stored rotated; a new query is rotated")
print("  at its own position. Their dot product automatically becomes a function of the offset. No recompute.")

"""
ANSWERS
Q: Why do we need positional information?  Attention is a weighted average and ignores order; without it
   'dog bites man' = 'man bites dog'.
Q: Why RoPE over learned absolute embeddings?  Relative by construction (Part 1-2), no parameters,
   works with KV cache, and extends to longer context by rescaling angles.
Q: Why rotate q and k but not v?  Position should affect WHO attends to whom (the scores); values carry content.
Q: What is ALiBi?  Adds a linear penalty -m*|i-j| to scores per head instead of rotating; extrapolates well but is less common.
Q: PI vs NTK vs YaRN?  PI squeezes positions uniformly; NTK changes the base so high-frequency pairs are kept;
   YaRN interpolates per-frequency and adds an attention temperature fix.
"""
