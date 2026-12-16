"""
09_ppo.py  --  PPO for language models (the "RL" of RLHF), written out in full.

Run:  python 09_ppo.py
Four models take part:
  policy    pi_theta  the LM being trained                      (trainable)
  reference pi_ref    frozen copy of the starting model          (KL leash: keeps the policy from drifting/hacking)
  critic    V(s)      predicts expected reward from a state      (here: a value head on the policy's backbone)
  reward    r(x,y)    learned reward model (08) OR an exact checker (verifiable reward)

One PPO iteration:
  1. ROLLOUT   sample responses from the current policy
  2. SCORE     reward at the end of each response; KL-penalty at every token
  3. ADVANTAGE GAE from rewards and critic values
  4. UPDATE    several epochs of the CLIPPED objective on the same batch
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate
from importlib import import_module

rm_mod = import_module("08_reward_model_bt")


class PolicyWithValue(nn.Module):
    """LM + scalar value head sharing one backbone. logits -> the policy, values -> the critic."""
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.v_head = nn.Linear(lm.cfg.d_model, 1)
        nn.init.zeros_(self.v_head.weight); nn.init.zeros_(self.v_head.bias)   # critic starts by predicting 0

    def forward(self, seq):
        h = self.lm.features(seq)                              # hidden states [B,T,C]
        return self.lm.head(h), self.v_head(h).squeeze(-1)     # logits [B,T,V], values [B,T]


def response_logprobs(logits, seq):
    """log pi(token_t | prefix) for the RESPONSE tokens. Position t predicts token t+1, hence the shift."""
    lp = logits[:, :-1].log_softmax(-1).gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)   # [B,T-1]
    return lp[:, PROMPT_LEN - 1:]                              # [B,3]


def gae(rewards, values, gamma=1.0, lam=0.95):
    """Generalised advantage estimation over the 3 response steps (see 07). values: [B,3] state values."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B)
    next_v = torch.zeros(B)                                    # value after the final token = 0 (episode ends)
    for t in reversed(range(T)):
        delta = rewards[:, t] + gamma * next_v - values[:, t]  # TD error: what happened vs what the critic expected
        last = delta + gamma * lam * last
        adv[:, t] = last
        next_v = values[:, t]
    return adv


def run_ppo(reward="exact", iters=40, batch=256, epochs=4, minibatch=64, lr=5e-4, beta=0.02,
            clip=0.2, vf_coef=0.5, ent_coef=0.01, seed=0, verbose=True, start_model=None):
    common.set_seed(seed)
    lm = start_model if start_model is not None else common.get_base_model()
    policy = PolicyWithValue(lm)
    ref = copy.deepcopy(lm).eval()                              # REFERENCE: frozen copy of where we started
    for p in ref.parameters():
        p.requires_grad = False
    rm = rm_mod.load_reward_model().eval() if reward == "rm" else None
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []

    for it in range(iters):
        # ---------------- 1. ROLLOUT (no gradients: we only collect data)
        prompts, _, _ = make_dataset(batch, 0.0, seed=10_000 * (seed + 1) + it)
        with torch.no_grad():
            resp = generate(lm, prompts, RESP_LEN, temperature=1.0)           # sample from CURRENT policy
            seq = torch.cat([prompts, resp], dim=1)
            logits, values = policy(seq)
            old_lp = response_logprobs(logits, seq)                           # log pi_old of the sampled tokens
            ref_lp = response_logprobs(ref(seq), seq)                         # log pi_ref of the same tokens
            values = values[:, PROMPT_LEN - 1: PROMPT_LEN - 1 + RESP_LEN]     # V(state before each response token)
            true_r = reward_exact(prompts, resp)                              # ground truth, for monitoring (and training if reward="exact")
            terminal = rm(prompts, resp) if reward == "rm" else true_r        # the reward the policy is TRAINED on

            # ---------------- 2. SCORE: KL penalty at every token + task reward on the last token
            kl_tok = old_lp - ref_lp                                          # per-token estimate of KL(pi||pi_ref)
            rewards = -beta * kl_tok                                          # penalise moving away from the reference
            rewards[:, -1] += terminal                                        # reward arrives at the end of the answer

            # ---------------- 3. ADVANTAGE
            adv = gae(rewards, values)
            returns = adv + values                                            # regression target for the critic
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)                     # normalise: stable step sizes whatever the reward scale

        # ---------------- 4. UPDATE: several passes over the SAME data (this is why PPO needs the ratio + clipping)
        clipfrac = 0.0
        for _ in range(epochs):
            perm = torch.randperm(batch)
            for s in range(0, batch, minibatch):
                i = perm[s:s + minibatch]
                logits, v = policy(seq[i])
                new_lp = response_logprobs(logits, seq[i])
                v = v[:, PROMPT_LEN - 1: PROMPT_LEN - 1 + RESP_LEN]
                ratio = (new_lp - old_lp[i]).exp()                            # pi_new / pi_old per token
                s1 = ratio * adv[i]                                           # unclipped surrogate
                s2 = ratio.clamp(1 - clip, 1 + clip) * adv[i]                 # clipped: no incentive to move the ratio beyond 1+-eps
                pg_loss = -torch.min(s1, s2).mean()                           # pessimistic (min) bound -> trust region
                vf_loss = 0.5 * (v - returns[i]).pow(2).mean()                # critic regression
                probs = logits[:, PROMPT_LEN - 1:-1].softmax(-1)
                entropy = -(probs * probs.clamp_min(1e-9).log()).sum(-1).mean()  # keep exploring
                loss = pg_loss + vf_coef * vf_loss - ent_coef * entropy
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                clipfrac += ((ratio - 1).abs() > clip).float().mean().item()

        stats = dict(it=it, train_reward=terminal.mean().item(), true_acc=true_r.mean().item(),
                     kl=kl_tok.sum(1).mean().item(), clipfrac=clipfrac / (epochs * (batch // minibatch)))
        hist.append(stats)
        if verbose and (it % 10 == 0 or it == iters - 1):
            print(f"  it {it:3d} | reward used {stats['train_reward']:+.3f} | TRUE acc {stats['true_acc']:.3f} | "
                  f"KL to ref {stats['kl']:.3f} | clipfrac {stats['clipfrac']:.2f}")
    return lm, hist


if __name__ == "__main__":
    print("PPO with the EXACT checker as reward (verifiable reward):")
    lm, _ = run_ppo(reward="exact", iters=40)
    print(f"  final sampled accuracy {sample_accuracy(lm):.3f}  (base about 0.61)\n")

    print("PPO with the LEARNED reward model (classic RLHF); watch reward-used vs TRUE accuracy:")
    lm, _ = run_ppo(reward="rm", iters=40)
    print(f"  final sampled accuracy {sample_accuracy(lm):.3f}")

"""
ANSWERS
Q: Why PPO and not plain REINFORCE?  Reusing one rollout for several gradient steps is only safe if the policy does not move
   far; the ratio pi_new/pi_old with clipping enforces a trust region cheaply.
Q: What does the clip do?  min(r*A, clip(r,1-e,1+e)*A): for A>0 raising r above 1+e earns nothing; for A<0 lowering r below 1-e
   earns nothing. The objective is pessimistic, so big policy changes are not rewarded.
Q: Why the KL term?  The reward model is only reliable near the data it was trained on; the KL leash to the reference stops the
   policy drifting into regions where the reward is hacked, and keeps fluency/diversity.
Q: Why a critic?  It supplies the baseline V(s) for advantages (variance reduction) and credit assignment over tokens. It costs another
   model in memory, which is why GRPO removes it.
Q: Four models in memory?  policy, reference, reward model, critic (+ optimizer states for policy and critic).
Q: Why normalise advantages?  Keeps step size independent of reward scale; stabilises training.
Q: Failure modes?  Reward hacking, mode collapse (entropy falls), critic lag, KL blowing up, length exploitation. Watch KL, entropy,
   clipfrac, and TRUE quality, not only the training reward.
"""
