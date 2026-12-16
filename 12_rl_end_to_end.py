"""
12_rl_end_to_end.py  --  the COMPLETE post-training pipeline on one toy task, in the order real labs do it.

Run:  python 12_rl_end_to_end.py        (about 5 minutes on a laptop CPU)

  Stage 0  PRETRAIN   next-token loss on a NOISY corpus (30% wrong sums)            [common.get_base_model]
  Stage 1  SFT        a few clean demonstrations, loss on the response only          [below]
  Stage 2  REWARD MODEL   Bradley-Terry on preference pairs                          [08_reward_model_bt.py]
  Stage 3a RLHF       PPO against the LEARNED reward model (+ KL leash)              [09_ppo.py]
  Stage 3b RLVR       GRPO against the EXACT checker, no reward model, no critic     [11_grpo.py]
  Side     DPO        preference optimisation without RL                              [10_dpo.py]
  Stage 4  EVALUATE   sampled accuracy, greedy accuracy, pass@k, drift from the base model
"""
import copy
import math
import torch
import torch.nn.functional as F
import common
from common import PROMPT_LEN, RESP_LEN, VOCAB_SIZE, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate, token_logprobs
from importlib import import_module

ppo = import_module("09_ppo")
grpo = import_module("11_grpo")
dpo = import_module("10_dpo")

common.set_seed(0)


# ---------------------------------------------------------------- evaluation helpers
@torch.no_grad()
def pass_at_k(model, k_list=(1, 4, 8), n=16, n_prompts=300):
    """
    UNBIASED pass@k (Chen et al.): sample n answers per prompt, c of them correct:
        pass@k = 1 - C(n-c, k) / C(n, k)   = chance that at least one of k random samples is right.
    pass@1 is plain sampled accuracy. A large pass@k with a small pass@1 means the ability exists but is not reliable yet;
    RL mostly converts pass@k into pass@1 ("sharpening").
    """
    prompts, _, _ = make_dataset(n_prompts, 0.0, 4242)
    rep = prompts.repeat_interleave(n, 0)
    resp = generate(model, rep, RESP_LEN, 1.0)
    c = reward_exact(rep, resp).view(n_prompts, n).sum(1)               # correct count per prompt
    out = {}
    for k in k_list:
        vals = [1.0 - math.comb(n - int(ci), k) / math.comb(n, k) if n - int(ci) >= k else 1.0 for ci in c]
        out[k] = sum(vals) / len(vals)
    return out


@torch.no_grad()
def drift(model, base, n=500):
    """Mean log-ratio log pi(y)/pi_base(y) over the model's OWN samples = a KL(pi || base) estimate (how far we moved)."""
    prompts, _, _ = make_dataset(n, 0.0, 99)
    y = generate(model, prompts, RESP_LEN, 1.0)
    seq = torch.cat([prompts, y], 1)
    return (token_logprobs(model, seq, PROMPT_LEN) - token_logprobs(base, seq, PROMPT_LEN)).sum(1).mean().item()


rows = []


def report(name, model, base):
    pk = pass_at_k(model)
    rows.append((name, sample_accuracy(model), common.accuracy(model), pk[4], pk[8], drift(model, base)))


# ---------------------------------------------------------------- Stage 0
print("=== Stage 0: PRETRAINED base (noisy corpus) ===")
base = common.get_base_model()
report("0 base (pretrained)", base, base)
print(f"  sampled acc {rows[-1][1]:.3f}  greedy acc {rows[-1][2]:.3f}  -> greedy hides that SAMPLING is unreliable\n")

# ---------------------------------------------------------------- Stage 1: light SFT
print("=== Stage 1: SFT on only 60 clean examples ===")
sft = copy.deepcopy(base)
P, R, _ = make_dataset(60, 0.0, 7)
opt = torch.optim.AdamW(sft.parameters(), lr=1e-3)
for step in range(60):
    idx = torch.randint(0, len(P), (32,))
    seq = torch.cat([P[idx], R[idx]], 1)
    ce = F.cross_entropy(sft(seq[:, :-1]).reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="none").view(32, -1)
    loss = ce[:, PROMPT_LEN - 1:].mean()                                # response-only loss
    opt.zero_grad(); loss.backward(); opt.step()
report("1 SFT (60 demos)", sft, base)
print(f"  sampled acc {rows[-1][1]:.3f}\n")

# ---------------------------------------------------------------- Stage 2/3a: RLHF with a learned reward model
print("=== Stage 2+3a: reward model, then PPO against it (beta=0.02, WEAK KL leash) ===")
m_rm_weak, h = ppo.run_ppo(reward="rm", iters=40, beta=0.02, start_model=copy.deepcopy(sft), verbose=False)
report("3a PPO + RM, beta=0.02", m_rm_weak, base)
print(f"  reward the policy sees: {h[0]['train_reward']:+.2f} -> {h[-1]['train_reward']:+.2f}   TRUE accuracy: {h[0]['true_acc']:.2f} -> {h[-1]['true_acc']:.2f}   KL {h[-1]['kl']:.1f}")
print("  The reward model's score went UP while real accuracy fell: REWARD HACKING (the policy found answers the proxy likes).\n")

print("=== same, but a STRONG KL leash (beta=0.5) ===")
m_rm_strong, h = ppo.run_ppo(reward="rm", iters=40, beta=0.5, start_model=copy.deepcopy(sft), verbose=False)
report("3a PPO + RM, beta=0.5", m_rm_strong, base)
print(f"  reward seen {h[0]['train_reward']:+.2f} -> {h[-1]['train_reward']:+.2f}   TRUE accuracy {h[0]['true_acc']:.2f} -> {h[-1]['true_acc']:.2f}   KL {h[-1]['kl']:.1f}")
print("  A bigger KL penalty limits how far the policy can drift into the reward model's blind spots.\n")

# ---------------------------------------------------------------- Stage 3b: verifiable rewards
print("=== Stage 3b: PPO with the EXACT checker ===")
m_ppo, _ = ppo.run_ppo(reward="exact", iters=40, start_model=copy.deepcopy(sft), verbose=False)
report("3b PPO + checker", m_ppo, base)
print("=== Stage 3b: GRPO with the EXACT checker (no critic) ===")
m_grpo, _ = grpo.run_grpo(iters=40, start_model=copy.deepcopy(sft), verbose=False)
report("3b GRPO + checker", m_grpo, base)

print("=== Side: DPO on preference pairs (offline) ===")
m_dpo = dpo.run_dpo(beta=0.5, steps=200, verbose=False)
report("DPO beta=0.5", m_dpo, base)

# ---------------------------------------------------------------- Stage 4: table
print("\n=== FINAL COMPARISON ===")
print(f"{'model':26s} {'sampled':>8s} {'greedy':>7s} {'pass@4':>7s} {'pass@8':>7s} {'drift(KL)':>10s}")
for name, s, g, p4, p8, d in rows:
    print(f"{name:26s} {s:8.3f} {g:7.3f} {p4:7.3f} {p8:7.3f} {d:10.2f}")
print("""
HOW TO READ IT
 * pass@8 of the base is already high, pass@1 is not: the knowledge is there, RL makes it RELIABLE (sharpening).
 * Checker-based RL (PPO/GRPO with exact reward) improves the true metric; the learned reward model can be exploited.
 * drift = how far the policy moved from the base; the KL leash trades improvement against safety from reward hacking.
 * HONEST CAVEATS: (1) the tiny 60-example SFT RAISED sampled accuracy but LOWERED greedy accuracy and pass@8 versus the base
   (the base already 'knew' the answer; SFT narrowed it) - SFT is not automatically a gain. (2) single seed, toy task: treat gaps of a
   few points between PPO / GRPO / DPO as noise, not a ranking of the methods. The robust findings are the big ones: checker-based RL
   helps, a weak-leash learned reward gets hacked, a stronger KL leash limits the damage.
""")

"""
ANSWERS (the whole story in interview form)
Q: Walk me through post-training an LLM.  Pretrain -> SFT on demonstrations -> collect preferences, train a reward model (Bradley-Terry)
   -> RL (PPO) against it with a KL penalty to the SFT model, or DPO on the pairs, or GRPO with a verifier when answers are checkable.
Q: Why not stop at SFT?  SFT imitates demonstrations (limited by their quality and coverage); RL optimises the outcome directly and can exceed
   the demonstrations. Preferences capture what is better, which is easier to give than a perfect answer.
Q: RLHF vs RLVR?  RLHF: learned reward from human preferences - flexible, hackable. RLVR: programmatic checker - precise, only for verifiable tasks.
Q: How do you detect reward hacking?  Train reward rises while an INDEPENDENT metric (held-out human eval, checker) falls or KL explodes;
   inspect samples; length / style drift. Fixes: KL penalty, reward ensembles, refresh the RM on new policy samples, early stopping.
Q: What do pass@1 and pass@k tell you?  pass@k >> pass@1 means latent ability; RL converts it into reliable first-try success.
Q: Which is cheapest?  DPO (2 models, offline) < GRPO (policy+ref, no critic) < PPO (policy, ref, critic, reward model).
"""
