"""
13_inference_decoding.py  --  everything between "I have logits" and "the user sees text".

Run:  python 13_inference_decoding.py
Sections
  A  logit processors: temperature, top-k, top-p (nucleus), min-p, repetition penalty   (WHAT each does to the distribution)
  B  decoding strategies on the trained toy model: greedy, sampling, beam search, constrained decoding
  C  speculative decoding: the accept/reject rule, proof-by-simulation that it is EXACT, and the expected-speedup formula
  D  serving systems: static vs continuous batching, paged KV cache vs contiguous allocation
  E  hardware reasoning: KV-cache sizing, memory-bound decode, roofline, arithmetic intensity
"""
import math
import random
import torch
import common
from common import PROMPT_LEN, RESP_LEN, VOCAB_SIZE, make_dataset, reward_exact, itos, EOS
from tiny_gpt import generate

common.set_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)


# =====================================================================================================================
# A. LOGIT PROCESSORS.  Input: logits [V]. Output: a probability vector [V] that we then sample from.
#    Every processor is a deterministic transformation of the distribution BEFORE sampling. They only change WHICH tokens
#    can be drawn, never the model's weights.
# =====================================================================================================================
def temperature_probs(logits, T):
    """softmax(z / T).  T<1 sharpens (more greedy), T>1 flattens (more random), T->0 is argmax. Divides ALL logits by the same T,
    so the ORDER of tokens never changes - only how peaked the distribution is."""
    return (logits / T).softmax(-1)


def top_k_probs(logits, k):
    """Keep the k highest logits, set the rest to -inf, renormalise. Fixed-size cutoff: bad when the model is very sure
    (k tokens is too many) or very unsure (k tokens is too few)."""
    kth = logits.topk(k).values[-1]
    return logits.masked_fill(logits < kth, float("-inf")).softmax(-1)


def top_p_probs(logits, p):
    """Nucleus sampling: sort by probability, keep the SMALLEST set whose cumulative mass >= p. Adaptive cutoff: a confident
    step keeps 1-2 tokens, an uncertain step keeps many."""
    probs = logits.softmax(-1)
    sp, idx = probs.sort(descending=True)
    cum = sp.cumsum(0)
    keep = cum - sp < p                       # keep a token while the mass BEFORE it is still < p (so the boundary token stays)
    out = torch.zeros_like(probs)
    out[idx[keep]] = sp[keep]
    return out / out.sum()


def min_p_probs(logits, min_p):
    """min-p: keep tokens whose probability >= min_p * (probability of the top token). The threshold SCALES with confidence,
    which behaves better than top-p at high temperature."""
    probs = logits.softmax(-1)
    keep = probs >= min_p * probs.max()
    out = probs * keep
    return out / out.sum()


def repetition_penalty_logits(logits, seen_tokens, penalty):
    """CTRL-style: for tokens already generated, divide positive logits by `penalty` and multiply negative ones by it
    (both make the token LESS likely). penalty=1 means off. Reduces loops, but also punishes legitimate repeats (e.g. digits)."""
    out = logits.clone()
    for t in set(seen_tokens):
        out[t] = out[t] / penalty if out[t] > 0 else out[t] * penalty
    return out


print("=" * 100, "\nA. logit processors on a made-up 8-token distribution\n" + "=" * 100)
z = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.5, 0.0, -1.0, -2.0])
print("raw softmax          ", z.softmax(-1))
print("temperature 0.5      ", temperature_probs(z, 0.5), " <- sharper")
print("temperature 2.0      ", temperature_probs(z, 2.0), " <- flatter")
print("top-k (k=3)          ", top_k_probs(z, 3))
print("top-p (p=0.8)        ", top_p_probs(z, 0.8))
print("min-p (0.2)          ", min_p_probs(z, 0.2))
print("rep. penalty 1.5 on token 0", repetition_penalty_logits(z, [0], 1.5).softmax(-1))
print("EFFECT: all of these RESHAPE the distribution; none change the model. Greedy = T->0 = top-k with k=1.")
print("(top-k 3, top-p 0.8 and min-p 0.2 happen to keep the same 3 tokens on THIS distribution; on peaked/flat ones they diverge.)\n")


# =====================================================================================================================
# B. STRATEGIES on the trained toy model.
# =====================================================================================================================
model = common.get_base_model()
prompts, _, _ = make_dataset(500, 0.0, seed=77)


@torch.no_grad()
def acc_with(proc, n_new=RESP_LEN):
    """Autoregressive loop with a custom logit processor `proc(logits[B,V]) -> probs[B,V]`; returns exact-match accuracy."""
    ids = prompts.clone()
    for _ in range(n_new):
        logits = model(ids)[:, -1, :]
        probs = torch.stack([proc(l) for l in logits])
        nxt = torch.multinomial(probs, 1) if proc is not None else logits.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
    return reward_exact(prompts, ids[:, PROMPT_LEN:]).mean().item()


print("=" * 100, "\nB. decoding strategies on the trained toy model (accuracy on 500 addition prompts)\n" + "=" * 100)
for name, proc in [("pure sampling T=1.0", lambda l: temperature_probs(l, 1.0)),
                   ("temperature 0.7", lambda l: temperature_probs(l, 0.7)),
                   ("temperature 0.3", lambda l: temperature_probs(l, 0.3)),
                   ("temperature 1.5", lambda l: temperature_probs(l, 1.5)),
                   ("top-k 3", lambda l: top_k_probs(l, 3)),
                   ("top-p 0.9", lambda l: top_p_probs(l, 0.9)),
                   ("min-p 0.1", lambda l: min_p_probs(l, 0.1))]:
    print(f"  {name:22s} accuracy {acc_with(proc):.3f}")
print(f"  {'greedy (argmax)':22s} accuracy {common.accuracy(model):.3f}")
print("EFFECT: the model was trained on 30%-noisy data, so SAMPLING reproduces the noise (~64% right) while greedy picks the mode (~97%).")
print("        Lower temperature / truncation moves toward greedy. For tasks with ONE right answer use low T; for creative text use higher T.\n")


@torch.no_grad()
def beam_search(prompt, width=4, n_new=RESP_LEN):
    """
    Beam search: keep the `width` best PARTIAL sequences by total log-probability, expand each by every token, prune again.
      score(seq) = sum_t log p(token_t | prefix).   Greedy is beam width 1.
    Finds higher-probability sequences than greedy (greedy can pick a locally best token that leads to a poor continuation),
    but for open-ended generation beams tend to be repetitive/generic; used for translation, ASR, code.
    """
    beams = [(0.0, prompt.tolist())]
    for _ in range(n_new):
        cand = []
        for score, seq in beams:
            lp = model(torch.tensor([seq]))[0, -1].log_softmax(-1)
            top = lp.topk(width)
            for v, t in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((score + v, seq + [t]))
        beams = sorted(cand, key=lambda x: -x[0])[:width]                 # prune to the best `width`
    return beams


@torch.no_grad()
def seq_logprob(prompt, resp):
    seq = torch.cat([prompt, torch.tensor(resp)])
    lp = model(seq[:-1].unsqueeze(0))[0].log_softmax(-1)
    return sum(lp[PROMPT_LEN - 1 + i, resp[i]].item() for i in range(len(resp)))


gp, _, _ = make_dataset(200, 0.0, seed=5)
better = same = 0
g_ok = b_ok = 0
for i in range(200):
    g = generate(model, gp[i:i + 1], RESP_LEN, temperature=0)[0].tolist()
    b = beam_search(gp[i], 4)[0][1][PROMPT_LEN:]
    lg, lb = seq_logprob(gp[i], g), seq_logprob(gp[i], b)
    better += lb > lg + 1e-6
    same += abs(lb - lg) <= 1e-6
    g_ok += reward_exact(gp[i:i + 1], torch.tensor([g]))[0].item()
    b_ok += reward_exact(gp[i:i + 1], torch.tensor([b]))[0].item()
print(f"beam(4) found a strictly higher-probability sequence than greedy on {better}/200 prompts (identical on {same}/200).")
print(f"same 200 prompts: beam(4) accuracy {b_ok / 200:.3f}   greedy accuracy {g_ok / 200:.3f}   (a higher-PROBABILITY sequence is not guaranteed to be more CORRECT; here the gap is tiny / noise)\n")


@torch.no_grad()
def constrained_generate(prompts_):
    """
    CONSTRAINED DECODING: at each step set the logits of every token the grammar forbids to -inf, so the model CANNOT emit an
    invalid output. Format of our answer: digit, digit, <eos>.  Real systems (JSON schema, regex, function-call grammars) build the
    allowed set from a finite-state machine / pushdown automaton. It guarantees SYNTAX, never CORRECTNESS.
    """
    digits = [common.stoi[str(d)] for d in range(10)]
    allowed = [digits, digits, [EOS]]                                     # per-position allowed token ids
    ids = prompts_.clone()
    for pos in range(RESP_LEN):
        logits = model(ids)[:, -1, :]
        mask = torch.full_like(logits, float("-inf"))
        mask[:, allowed[pos]] = 0.0                                       # 0 keeps the logit, -inf removes it
        nxt = torch.multinomial((logits + mask).softmax(-1), 1)
        ids = torch.cat([ids, nxt], 1)
    return ids[:, PROMPT_LEN:]


def valid_format(resp):
    return ((resp[:, 0] >= 3) & (resp[:, 0] <= 12) & (resp[:, 1] >= 3) & (resp[:, 1] <= 12) & (resp[:, 2] == EOS)).float().mean().item()


free = generate(model, prompts, RESP_LEN, temperature=1.5)                # high temperature can break the format
con = constrained_generate(prompts)
print(f"format-valid answers: free sampling T=1.5 {valid_format(free):.3f}   constrained {valid_format(con):.3f}   (accuracy constrained {reward_exact(prompts, con).mean():.3f})")
print("EFFECT: grammar masks guarantee well-formed output (JSON/tool calls) at almost zero cost, but do not make the CONTENT right.\n")


# =====================================================================================================================
# C. SPECULATIVE DECODING (Leviathan et al. / Chen et al. 2023).
#    A cheap DRAFT model q proposes k tokens; the expensive TARGET model p scores all k in ONE forward pass and we accept a
#    prefix. The accept/reject rule below makes the final samples EXACTLY distributed as p (lossless).
# =====================================================================================================================
def speculative_step(p, q):
    """One token. p = target probs [V], q = draft probs [V].
       1. draft proposes x ~ q
       2. accept with probability min(1, p[x]/q[x])
       3. on reject, sample from the RESIDUAL  norm(max(0, p - q))  (this repairs the bias introduced by the draft)
       Returns (token, accepted?)."""
    x = torch.multinomial(q, 1).item()
    if random.random() < min(1.0, (p[x] / q[x]).item()):
        return x, True
    resid = (p - q).clamp(min=0)
    return torch.multinomial(resid / resid.sum(), 1).item(), False


print("=" * 100, "\nC. speculative decoding\n" + "=" * 100)
with torch.no_grad():
    pr = prompts[:1]
    p = model(pr)[0, -1].softmax(-1)                                       # TARGET next-token distribution
    q = (model(pr)[0, -1] / 2.5).softmax(-1)                               # a deliberately WORSE draft (too flat)
N = 100_000
counts = torch.zeros(VOCAB_SIZE)
acc = 0
for _ in range(N):
    tok, ok = speculative_step(p, q)
    counts[tok] += 1
    acc += ok
emp = counts / N
alpha_emp, alpha_theory = acc / N, torch.minimum(p, q).sum().item()        # alpha = sum_x min(p(x), q(x)) = 1 - TV(p,q)
print("target p        :", p)
print("empirical output:", emp)
print(f"total-variation distance(empirical, p) = {0.5 * (emp - p).abs().sum():.4f}   (about 0.003 is sampling noise: output matches p, NOT q)")
print(f"acceptance rate  measured {alpha_emp:.3f}  vs theory sum(min(p,q)) {alpha_theory:.3f}")

print("\nExpected tokens produced per target forward pass with k drafted tokens and acceptance rate alpha:")
print("      E[tokens] = (1 - alpha^(k+1)) / (1 - alpha)      (k accepted + 1 bonus token from the target)")
for alpha in (0.6, 0.8, 0.9):
    row = "  ".join(f"k={k}: {(1 - alpha ** (k + 1)) / (1 - alpha):.2f}" for k in (1, 2, 4, 8))
    print(f"  alpha={alpha}:  {row}")

# Monte-Carlo check of the formula with i.i.d. acceptance
def mc_tokens(alpha, k, trials=100_000):
    tot = 0
    for _ in range(trials):
        n = 0
        while n < k and random.random() < alpha:
            n += 1
        tot += n + 1
    return tot / trials
print(f"  Monte-Carlo check alpha=0.8,k=4: {mc_tokens(0.8, 4):.3f}  vs formula {(1 - 0.8 ** 5) / 0.2:.3f}")
print("""
EFFECT / WHEN IT HELPS: decode is MEMORY-bound, so verifying k tokens costs about the same time as generating one. Speedup is about
E[tokens] / (1 + k * cost_draft/cost_target). Needs a draft that matches the target well (high alpha); gains shrink at large batch
sizes, where the GPU is already compute-bound. Variants: Medusa/EAGLE heads, n-gram / prompt-lookup drafts, self-speculation.
""")


# =====================================================================================================================
# D. SERVING: continuous batching and paged attention
# =====================================================================================================================
print("=" * 100, "\nD. continuous batching and paged KV cache\n" + "=" * 100)
random.seed(1)
lens = [random.choice([8, 16, 32, 64, 128, 256]) for _ in range(64)]      # 64 requests, very different output lengths
B = 8                                                                      # batch slots


def static_batching(lens, B):
    """Take B requests, run until the LONGEST finishes (short ones sit idle holding their slot), then take the next B."""
    steps = 0
    for i in range(0, len(lens), B):
        steps += max(lens[i:i + B])
    return steps


def continuous_batching(lens, B):
    """Iteration-level scheduling: the moment a sequence finishes, its slot is refilled from the queue, every decode step."""
    queue, slots, steps = list(lens), [0] * B, 0
    while queue or any(slots):
        for i in range(B):
            if slots[i] == 0 and queue:
                slots[i] = queue.pop(0)                                    # admit a new request into a free slot
        steps += 1
        slots = [max(0, s - 1) if s else 0 for s in slots]                 # every active sequence emits one token
    return steps


total = sum(lens)
s_static, s_cont = static_batching(lens, B), continuous_batching(lens, B)
print(f"{len(lens)} requests, {total} tokens to generate, {B} slots")
print(f"  static batching     : {s_static} decode steps  -> slot utilisation {total / (s_static * B):.0%}")
print(f"  continuous batching : {s_cont} decode steps  -> slot utilisation {total / (s_cont * B):.0%}   ({s_static / s_cont:.2f}x faster)")
print("EFFECT: no GPU time wasted waiting for the longest request in a batch (Orca / vLLM). Also admits a new request's PREFILL between decode steps.\n")


def contiguous_waste(lens, max_len=512):
    """Naive KV allocation: reserve max_len slots per request up front. Memory used / reserved shows internal fragmentation."""
    return sum(lens) / (len(lens) * max_len)


def paged_waste(lens, block=16):
    """PagedAttention: KV cache is split into fixed blocks (like OS pages) allocated ON DEMAND via a block table; only the last
    block of each sequence is partly empty."""
    blocks = sum(math.ceil(l / block) for l in lens)
    return sum(lens) / (blocks * block)


print(f"KV memory actually used / reserved:  contiguous (max_len=512) {contiguous_waste(lens):.0%}   paged (16-token blocks) {paged_waste(lens):.0%}")
print("EFFECT: paging lets far more concurrent sequences fit in the same GPU memory, and enables prefix sharing (copy-on-write blocks)\n")


# =====================================================================================================================
# E. HARDWARE REASONING
# =====================================================================================================================
print("=" * 100, "\nE. KV-cache sizing, memory-bound decode, roofline\n" + "=" * 100)


def kv_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per=2):
    """2 (K and V) * layers * kv_heads * head_dim * bytes. This is why GQA/MQA exist: it divides by (n_heads / n_kv_heads)."""
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per


mha = kv_bytes_per_token(32, 32, 128)                                      # a 7B-class MHA model (Llama-2-7B shape), fp16
gqa = kv_bytes_per_token(32, 8, 128)                                       # an 8B-class GQA model (8 KV heads), fp16
print(f"7B-class MHA (32 layers, 32 KV heads, d=128), fp16: {mha / 1024:.0f} KiB per token  -> {mha * 4096 / 2 ** 30:.2f} GiB for ONE 4k-token sequence")
print(f"8B-class GQA (32 layers,  8 KV heads, d=128), fp16: {gqa / 1024:.0f} KiB per token  -> {gqa * 4096 / 2 ** 30:.2f} GiB for ONE 4k-token sequence")
print(f"   128 concurrent 4k-token users with the MHA shape need {mha * 4096 * 128 / 2 ** 30:.0f} GiB of KV cache alone.")

# Roofline numbers are APPROXIMATE public specs for an H100 SXM (check your own hardware): ~3.35 TB/s HBM bandwidth, ~990 TFLOP/s bf16 dense.
BW, FLOPS = 3.35e12, 990e12
P, wbytes = 7e9, 2                                                          # 7B parameters in bf16
t_weights = P * wbytes / BW
print(f"\nDECODE one token for batch 1: must stream all weights from HBM = {P * wbytes / 1e9:.0f} GB -> at least {t_weights * 1e3:.1f} ms -> at most {1 / t_weights:.0f} tokens/s per GPU")
print(f"  compute for that token is only 2*P = {2 * P / 1e9:.0f} GFLOP = {2 * P / FLOPS * 1e6:.0f} microseconds: the GPU is idle >99% of the time (MEMORY-BOUND)")
ai = 2 * P / (P * wbytes)                                                   # FLOPs per byte moved at batch 1  (= 1 for bf16)
ridge = FLOPS / BW                                                          # FLOPs/byte needed to saturate compute
print(f"  arithmetic intensity at batch B is about B FLOPs/byte (here {ai:.0f} at B=1); the hardware 'ridge point' is {ridge:.0f} FLOPs/byte")
print(f"  -> decode becomes compute-bound only at batch of roughly {ridge:.0f}; below that, BIGGER BATCHES ARE NEARLY FREE (same weight read serves all).")
print("  PREFILL processes thousands of prompt tokens per weight read -> compute-bound. That is why serving separates prefill and decode (and why")
print("  quantizing weights speeds up decode: fewer bytes to stream; int4 weights ~ 4x less traffic than bf16).")

"""
ANSWERS
Q: Temperature vs top-p?  Temperature rescales logits (peaked vs flat) for all tokens; top-p truncates the tail adaptively. They compose: apply T, then truncate.
Q: Why not always beam search?  Maximises sequence probability, which for open-ended text gives bland, repetitive output; needs width x compute and KV memory.
Q: Is speculative decoding lossless?  Yes - the min(1,p/q) accept plus residual resample makes outputs exactly p-distributed (shown above). Speed depends on acceptance rate alpha.
Q: Expected tokens per step?  (1-alpha^(k+1))/(1-alpha).  Larger k helps only if alpha is high; the draft's own cost caps the gain.
Q: Why is decode memory-bound?  Each step reads all weights (and KV) to do ~2 FLOPs per weight per token; intensity ~ batch size, far below the ridge point.
Q: Why does GQA matter for serving?  It shrinks KV bytes per token by n_heads/n_kv_heads, so more users / longer context fit and each step reads less memory.
Q: Continuous batching vs static?  Iteration-level scheduling refills finished slots immediately, raising utilisation and throughput without hurting latency much.
Q: What does PagedAttention solve?  KV fragmentation (internal and external) by allocating fixed-size blocks on demand; enables sharing prefixes between requests.
Q: Prefill vs decode?  Prefill: all prompt tokens in parallel, compute-bound, sets time-to-first-token. Decode: one token at a time, memory-bound, sets inter-token latency.
Q: What does constrained decoding guarantee?  Syntactically valid output (schema/grammar); not semantic correctness.
"""
