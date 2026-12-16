"""
01_attention_kv_cache.py  --  attention, masks, multi-head, GQA, KV cache, FlashAttention trick.

Run:  python 01_attention_kv_cache.py
You will SEE: why we divide by sqrt(d_k), what the causal mask looks like, that the KV cache gives
IDENTICAL tokens but fewer FLOPs, the cache-size formula, and online softmax = exact softmax.

Format of the comments:  WHAT = what the line does, WHY = why we do it, EFFECT = how it changes the model.
"""
import math
import time
import torch
import torch.nn.functional as F
import common
from tiny_gpt import TinyGPT, Config, generate

torch.manual_seed(0)

# =====================================================================================
# PART 1. Scaled dot-product attention written by hand
# =====================================================================================
def attention(Q, K, V, causal=True):
    """
    Q,K,V: [T, d]. Returns [T, d].   Attention(Q,K,V) = softmax(Q K^T / sqrt(d) + mask) V
    """
    d = Q.shape[-1]                                   # WHAT: key size. WHY: needed for the scale below.
    scores = Q @ K.T / math.sqrt(d)                   # WHAT: similarity of every query with every key [T,T].
                                                      # WHY: dot product = "how well does what I look for match what you offer".
                                                      # EFFECT: /sqrt(d) keeps score variance ~1 (see Part 2).
    if causal:
        T = scores.shape[0]
        mask = torch.triu(torch.ones(T, T), diagonal=1).bool()   # True strictly above the diagonal = future positions
        scores = scores.masked_fill(mask, float("-inf"))         # WHAT: forbid looking at the future.
                                                                 # WHY: otherwise training could copy the answer.
                                                                 # EFFECT: softmax gives those positions weight exactly 0.
    w = scores.softmax(dim=-1)                        # WHAT: turn scores into positive weights summing to 1 per row.
                                                      # WHY: a weighted AVERAGE is a stable way to mix information.
    return w @ V, w                                   # WHAT: mix value vectors by the weights.


T, d = 5, 8
Q, K, V = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)
out, w = attention(Q, K, V)
print("PART 1  attention weights (rows = query position, cols = key position); upper triangle is 0:")
print(w.round(decimals=2))
print("row sums:", w.sum(-1))                         # all 1.0: each token's weights form a distribution
ref = F.scaled_dot_product_attention(Q[None], K[None], V[None], is_causal=True)[0]
print("matches PyTorch built-in:", torch.allclose(out, ref, atol=1e-5), "\n")

# =====================================================================================
# PART 2. Why divide by sqrt(d_k)?  Variance grows with d_k, softmax saturates, gradient dies.
# =====================================================================================
print("PART 2  why /sqrt(d_k)")
for dk in [16, 256, 4096]:
    q, k = torch.randn(10000, dk), torch.randn(10000, dk)     # components: mean 0, variance 1
    raw = (q * k).sum(-1)                                      # q.k for 10000 random pairs
    print(f"  d_k={dk:5d}  var(q.k)={raw.var():9.1f} (theory: {dk})   var(q.k/sqrt(dk))={(raw / math.sqrt(dk)).var():.2f}")

# saturation: with huge scores softmax is one-hot and its gradient vanishes
big = torch.tensor([30.0, 0.0, -30.0], requires_grad=True)    # unscaled scores of a large d_k
p = big.softmax(0)
p[0].backward()                                               # d p_0 / d scores
print("  softmax of large scores:", p.detach().numpy().round(4), " gradient:", big.grad.numpy().round(6),
      "-> ~0, learning stalls")
small = torch.tensor([3.0, 0.0, -3.0], requires_grad=True)    # same pattern after scaling
p = small.softmax(0)
p[0].backward()
print("  softmax of scaled scores:", p.detach().numpy().round(4), " gradient:", small.grad.numpy().round(4),
      "-> healthy\n")

# =====================================================================================
# PART 3. Multi-head attention by reshaping: heads are just a split of the width
# =====================================================================================
B, T, C, H = 2, 6, 32, 4
D = C // H
x = torch.randn(B, T, C)
Wq, Wk, Wv, Wo = [torch.randn(C, C) / math.sqrt(C) for _ in range(4)]   # random projection matrices
q = (x @ Wq).view(B, T, H, D).transpose(1, 2)    # WHAT: project then cut into H heads of size D -> [B,H,T,D].
k = (x @ Wk).view(B, T, H, D).transpose(1, 2)    # WHY: each head attends in its own subspace (syntax, copying ...)
v = (x @ Wv).view(B, T, H, D).transpose(1, 2)    # EFFECT: same FLOPs as one wide head, more varied patterns.
heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # all heads in parallel
mha = heads.transpose(1, 2).reshape(B, T, C) @ Wo                        # concat heads, mix with W_O
print("PART 3  multi-head output shape:", tuple(mha.shape), "(params in attention = 4*C^2 =", 4 * C * C, ")\n")

# =====================================================================================
# PART 4. KV cache: identical outputs, much less work
# =====================================================================================
print("PART 4  KV cache")
cfg = Config(vocab_size=common.VOCAB_SIZE, d_model=128, n_layers=4, n_heads=8, n_kv_heads=2, max_len=512)
model = TinyGPT(cfg).eval()
prompt = torch.randint(3, 13, (1, 200))                       # a long-ish prompt so the saving is visible
t0 = time.time(); a = generate(model, prompt, 100, temperature=0.0, use_cache=False); t_no = time.time() - t0
t0 = time.time(); b = generate(model, prompt, 100, temperature=0.0, use_cache=True);  t_c = time.time() - t0
print(f"  same tokens with and without cache: {torch.equal(a, b)}")
print(f"  time without cache {t_no:.2f}s   with cache {t_c:.2f}s   (cache recomputes nothing old)")

# memory: bytes per token = 2 (K and V) * layers * kv_heads * head_dim * bytes_per_element
cache = model.new_cache()
with torch.no_grad():
    model(prompt, cache)
actual = sum(layer["k"].numel() + layer["v"].numel() for layer in cache) * 4   # float32 = 4 bytes
formula = 2 * cfg.n_layers * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads) * 200 * 4
print(f"  cache bytes actual={actual}  formula={formula}  match={actual == formula}")


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_el=2):
    return 2 * layers * kv_heads * head_dim * bytes_el        # K and V, every layer, every KV head


mha_b = kv_bytes_per_token(32, 32, 128)                       # classic multi-head: 32 KV heads
gqa_b = kv_bytes_per_token(32, 8, 128)                        # GQA with 8 KV heads
mqa_b = kv_bytes_per_token(32, 1, 128)                        # MQA: one shared KV head
print(f"  Llama-style 32L, head 128, fp16: MHA {mha_b // 1024} KiB/token, GQA(8) {gqa_b // 1024} KiB/token, "
      f"MQA {mqa_b // 1024} KiB/token")
print(f"  8192-token request: MHA {mha_b * 8192 / 2**30:.1f} GiB vs GQA {gqa_b * 8192 / 2**30:.2f} GiB per sequence\n")

# =====================================================================================
# PART 5. FlashAttention idea: ONLINE softmax (never hold the whole row of scores)
# =====================================================================================
def online_softmax_attention(q, K, V, block=4):
    """
    One query vector q [d] against keys K [S,d], values V [S,d], processed in blocks.
    Keep running max m, denominator l, output o and RESCALE them when a bigger max shows up.
    """
    m = torch.tensor(float("-inf"))                  # running maximum of scores (for numerical safety)
    l = torch.tensor(0.0)                            # running sum of exp(score - m)
    o = torch.zeros_like(V[0])                       # running weighted sum of values (un-normalised)
    for s in range(0, K.shape[0], block):
        sc = K[s:s + block] @ q / math.sqrt(q.shape[0])        # scores of this block only
        m_new = torch.maximum(m, sc.max())                      # new running max
        scale = torch.exp(m - m_new)                            # factor that re-expresses old sums under the new max
        p = torch.exp(sc - m_new)                               # this block's un-normalised weights
        l = l * scale + p.sum()                                 # update denominator
        o = o * scale + p @ V[s:s + block]                      # update output
        m = m_new
    return o / l                                                # normalise once at the end


q, K, V = torch.randn(16), torch.randn(37, 16), torch.randn(37, 16)
exact = (((K @ q) / math.sqrt(16)).softmax(0)) @ V
print("PART 5  online softmax equals exact attention:", torch.allclose(online_softmax_attention(q, K, V), exact, atol=1e-5))
print("  WHY it matters: the n x n score matrix is never stored, so memory is linear in n and the GPU")
print("  avoids slow HBM reads/writes. FlashAttention = this trick + tiling in fast on-chip SRAM.\n")

# =====================================================================================
# PART 6. Cost model
# =====================================================================================
n, dm = 4096, 4096
proj = 8 * n * dm * dm                                         # Q,K,V,O projections: 4 matmuls * 2 FLOPs per MAC
quad = 4 * n * n * dm                                          # QK^T and (weights)V: 2 matmuls * 2 FLOPs
print(f"PART 6  FLOPs per layer at n={n}, d={dm}: projections {proj:.2e}, attention n^2 term {quad:.2e}")
print("  the quadratic term overtakes the projections once n > about 2*d (and the FFN adds more), so long context is costly.")

# =====================================================================================
# ANSWERS to the section questions (say these aloud)
# =====================================================================================
"""
Q: Why scale by sqrt(d_k)?     Var(q.k)=d_k so scores grow; softmax saturates; gradient ~0. Dividing restores variance 1 (Part 2).
Q: Why mask BEFORE softmax?     -inf -> weight 0 and rows still sum to 1; masking after would break normalisation.
Q: Why cache keys/values but not queries?  Old queries are never used again; old keys/values are needed by every new query.
Q: What does GQA change?        Fewer K/V heads -> cache shrinks by H/Hk (Part 4: 32 -> 8 heads = 4x smaller) with little quality loss.
Q: Cost of attention?           O(n^2 d) time, O(n^2) memory if scores are stored; FlashAttention keeps exactness and makes memory O(n).
Q: Why is decode memory-bound?  Each new token reads all weights + the whole cache but does ~1 token of math.
"""
