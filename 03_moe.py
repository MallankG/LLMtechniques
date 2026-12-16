"""
03_moe.py  --  Mixture of Experts: router, top-k, load-balancing loss, capacity, active vs total parameters.

Run:  python 03_moe.py
Idea: replace ONE big FFN by E smaller FFNs ("experts") and a ROUTER that sends each token to its top-k experts.
Total parameters grow with E, compute per token grows only with k.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


class Expert(nn.Module):
    """One expert = an ordinary small FFN (SwiGLU style)."""
    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    def __init__(self, d, h, n_experts=4, top_k=1, aux_alpha=0.0):
        super().__init__()
        self.E, self.k, self.alpha = n_experts, top_k, aux_alpha
        self.router = nn.Linear(d, n_experts, bias=False)         # WHAT: scores each expert for each token.
        self.experts = nn.ModuleList(Expert(d, h) for _ in range(n_experts))
        self.last_usage = None

    def forward(self, x):                                          # x: [N, d] (tokens flattened)
        probs = self.router(x).softmax(-1)                         # [N,E] router probabilities P
        top_p, top_i = probs.topk(self.k, dim=-1)                  # best k experts per token
        top_p = top_p / top_p.sum(-1, keepdim=True)                # renormalise the k weights to sum to 1
        out = torch.zeros_like(x)
        for e in range(self.E):                                    # dispatch: each expert only sees ITS tokens
            token_idx, slot = (top_i == e).nonzero(as_tuple=True)  # which tokens chose expert e (and in which slot)
            if token_idx.numel() == 0:
                continue                                           # unused expert: no compute, no gradient
            out[token_idx] += top_p[token_idx, slot].unsqueeze(-1) * self.experts[e](x[token_idx])
        # ---- load-balancing auxiliary loss:  alpha * E * sum_i f_i * P_i
        # f_i = FRACTION of tokens routed to expert i (hard counts, no gradient)
        # P_i = MEAN router probability of expert i (soft, carries gradient)
        # Minimum when routing is uniform (f_i = P_i = 1/E). Without it the router collapses onto a few experts
        # (rich get richer: favoured experts train more, so they get even better).
        f = F.one_hot(top_i[:, 0], self.E).float().mean(0)
        P = probs.mean(0)
        self.aux = self.alpha * self.E * (f * P).sum()
        self.last_usage = f.detach()
        return out


# ---------------------------------------------------------------------------- toy problem
# 4 clusters of inputs; each cluster has its OWN linear map. A good MoE should assign one expert per cluster.
d, E = 8, 4
centers = torch.randn(E, d) * 3
maps = torch.randn(E, d, d)


def batch(n=256):
    c = torch.randint(0, E, (n,))
    x = centers[c] + torch.randn(n, d) * 0.5
    y = torch.einsum("nij,nj->ni", maps[c], x)
    return x, y


def run(alpha):
    torch.manual_seed(1)
    moe = MoE(d, 16, n_experts=E, top_k=1, aux_alpha=alpha)
    opt = torch.optim.Adam(moe.parameters(), lr=3e-3)
    for step in range(1500):
        x, y = batch()
        loss_task = F.mse_loss(moe(x), y)                          # fit the targets
        loss = loss_task + moe.aux                                 # + balance penalty (0 when alpha=0)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss_task.item(), moe.last_usage.numpy().round(2)


for alpha in [0.0, 0.1]:
    l, u = run(alpha)
    print(f"aux alpha={alpha:<4}  final task loss {l:8.3f}   expert usage {u}")
print("  usage close to [0.25 0.25 0.25 0.25] means balanced; a lopsided vector means collapse (expert 0 got NO tokens above).")
print("  HONEST NOTE: on this tiny toy the balance penalty costs some task loss. At real scale balance matters for")
print("  hardware utilisation (no idle GPUs) and so every expert keeps training; it is a trade-off you tune with alpha.\n")

# ---------------------------------------------------------------------------- parameter accounting
d_model, d_ff, E_, k_ = 4096, 14336, 8, 2
ffn = 3 * d_model * d_ff                                          # one SwiGLU expert: W1, W2, W3
print("PARAMETERS (Mixtral-like layer): one expert =", f"{ffn / 1e6:.0f}M",
      f"| all {E_} experts = {E_ * ffn / 1e6:.0f}M (memory you must hold)",
      f"| active per token (k={k_}) = {k_ * ffn / 1e6:.0f}M (compute you pay)")

# ---------------------------------------------------------------------------- capacity factor
N, cap_factor = 64, 1.25
capacity = int(cap_factor * N * 1 / E)                            # max tokens one expert accepts
x = torch.randn(N, d)
moe = MoE(d, 16, n_experts=E, top_k=1)
top = moe.router(x).softmax(-1).argmax(-1)
counts = torch.bincount(top, minlength=E)
dropped = (counts - capacity).clamp(min=0).sum().item()
print(f"CAPACITY: {N} tokens, capacity {capacity}/expert, loads {counts.tolist()} -> {int(dropped)} tokens would be dropped/rerouted.")

"""
ANSWERS
Q: What is MoE?  FFN replaced by E experts + router; each token uses top-k -> more capacity at similar compute.
Q: Why a load-balancing loss?  Without it a few experts win every token and the rest never train (collapse).
Q: Memory vs compute?  Memory holds ALL experts (Mixtral 8x7B ~47B params), compute uses only k (~13B active).
Q: Problems in serving?  All experts must fit in memory; all-to-all communication when experts live on different GPUs;
   uneven load makes some GPUs wait; capacity limits drop tokens.
Q: Why renormalise the top-k weights?  So the mixture weights sum to 1 and the output scale stays stable.
Q: Router z-loss?  Penalises large router logits for numerical stability.
"""
