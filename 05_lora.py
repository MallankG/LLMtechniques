"""
05_lora.py  --  LoRA from scratch: inject, train only the adapters, merge, swap.

Run:  python 05_lora.py
Math:   h = W0 x + (alpha/r) * B A x        W0: d x k (FROZEN)   B: d x r (starts at ZERO)   A: r x k (random)
Params: d*k  ->  r*(d+k)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import PROMPT_LEN, VOCAB_SIZE, make_dataset, sample_accuracy


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8, dropout=0.0):
        super().__init__()
        self.base = base                                   # the pretrained linear layer
        for p in self.base.parameters():
            p.requires_grad = False                        # FREEZE: no gradients, no optimizer state -> big memory saving
        self.r, self.scale = r, alpha / r                  # scale = alpha/r keeps update size ~independent of rank r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))   # random down-projection
        self.B = nn.Parameter(torch.zeros(base.out_features, r))                                # ZERO up-projection
        # WHY B=0: the adapter output starts at exactly 0, so training begins AT the pretrained model (no damage at step 0).
        # WHY A is random and not also 0: if both were 0 every gradient would be 0 and nothing could ever move.
        self.drop = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        out = self.base(x)                                 # W0 x   (frozen path)
        if self.merged:
            return out                                     # after merge the update already lives inside W0
        return out + self.scale * (self.drop(x) @ self.A.T @ self.B.T)   # + (alpha/r) * B (A x)   low-rank path

    @torch.no_grad()
    def merge(self):
        """W <- W0 + (alpha/r) B A : serving cost becomes IDENTICAL to the base model (zero added latency)."""
        self.base.weight += self.scale * (self.B @ self.A)
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        self.base.weight -= self.scale * (self.B @ self.A)
        self.merged = False


def inject_lora(model, r=4, alpha=8, targets=("wq", "wv", "wo", "w1", "w2", "w3")):
    """Replace chosen nn.Linear layers by LoRALinear. Targets: attention projections and FFN matrices."""
    for p in model.parameters():
        p.requires_grad = False                            # freeze EVERYTHING first (embeddings, norms, ...)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, LoRALinear(child, r, alpha))   # swap the layer in place
    return model


def count(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def sft_loss(model, prompts, responses):
    seq = torch.cat([prompts, responses], dim=1)
    logits = model(seq[:, :-1])
    ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="none").view(seq.shape[0], -1)
    return ce[:, PROMPT_LEN - 1:].mean()                   # response-only loss (see 04_sft.py)


def train(model, steps=300, lr=2e-3):
    P, R, _ = make_dataset(400, 0.0, 7)
    params = [p for p in model.parameters() if p.requires_grad]     # ONLY adapters reach the optimizer
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, len(P), (64,))
        loss = sft_loss(model, P[idx], R[idx]); opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


if __name__ == "__main__":
    common.set_seed(0)

    # ---------------- 1. parameter accounting
    d = k = 4096
    for r in (4, 16, 64):
        print(f"  4096x4096 matrix: full {d * k:,} params | LoRA r={r}: {r * (d + k):,} ({100 * r * (d + k) / (d * k):.2f}%)")

    # ---------------- 2. inject and check "starts exactly at the base model"
    base = common.get_base_model()
    x = torch.randint(3, 13, (4, 10))
    with torch.no_grad():
        ref = base(x)
    model = inject_lora(common.get_base_model(), r=4, alpha=8)
    total, train_p = count(model)
    print(f"\nmodel params {total:,}, trainable {train_p:,} ({100 * train_p / total:.1f}%)")
    with torch.no_grad():
        print("output identical to base at init (B=0):", torch.allclose(model(x), ref, atol=1e-6))

    # ---------------- 3. gradient facts
    loss = sft_loss(model, *make_dataset(32, 0.0, 1)[:2]); loss.backward()
    lin = model.blocks[0].attn.wq
    print(f"first step: |grad A| = {lin.A.grad.abs().sum():.1e} (zero because B=0), |grad B| = {lin.B.grad.abs().sum():.3f} (B moves first)")
    print("frozen base weight has grad:", lin.base.weight.grad)

    # ---------------- 4. train for several ranks
    print(f"\nbase sampled acc {sample_accuracy(base):.3f}")
    for r in (1, 4, 16):
        m = inject_lora(common.get_base_model(), r=r, alpha=2 * r)
        loss = train(m)
        print(f"  LoRA r={r:2d}: trainable {count(m)[1]:6,}  final loss {loss:.4f}  sampled acc {sample_accuracy(m):.3f}")

    # ---------------- 5. merge: zero-latency serving, identical outputs
    m = inject_lora(common.get_base_model(), r=4, alpha=8); train(m)
    with torch.no_grad():
        before = m(x)
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.merge()
        print("\nmerged model gives identical logits:", torch.allclose(before, m(x), atol=1e-5))
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.unmerge()

    # ---------------- 6. adapter files are tiny; swap adapters on one base
    adapter = {n: p for n, p in m.state_dict().items() if n.endswith((".A", ".B"))}
    n_ad = sum(v.numel() for v in adapter.values())
    print(f"adapter-only checkpoint: {n_ad:,} numbers vs full model {total:,}  (store 1 base + many tiny adapters, one per task)")

"""
ANSWERS
Q: What is LoRA?  Freeze W0, learn a low-rank update BA. Trainable params fall from d*k to r(d+k).
Q: Why does it work?  The weight change needed for a new task has low intrinsic rank (and LoRA learns less but forgets less).
Q: Why B=0 and A random?  Training starts at exactly the base model; if both were zero no gradient could flow.
Q: Why alpha/r?  Keeps update magnitude roughly independent of r so LR needs no retuning when r changes.
Q: Where to put LoRA?  Attention projections at least; adding FFN matrices usually helps (FFN holds most parameters).
Q: Serving?  Merge BA into W (no latency), or keep separate to hot-swap many tasks on one base.
Q: Memory saving?  Frozen weights need no gradients or Adam states: training memory ~ weights + small adapters, not 16 bytes/param.
Q: When is full fine-tuning better?  Large domain shifts, new languages/knowledge, or when you can afford the compute.
"""
