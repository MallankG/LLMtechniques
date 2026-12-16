"""
08_reward_model_bt.py  --  RLHF step 2: train a REWARD MODEL from pairwise preferences (Bradley-Terry).

Run:  python 08_reward_model_bt.py
Bradley-Terry:   P(y_w beats y_l | x) = sigmoid( r(x,y_w) - r(x,y_l) )
Loss:            L = - log sigmoid( r_w - r_l )
Humans find it easy to say "A is better than B", hard to give absolute scores, so we learn scores from comparisons.
"""
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate

RM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_rm.pt")


class RewardModel(nn.Module):
    """A transformer backbone (initialised from the pretrained model) + a scalar head on the LAST token's hidden state."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone                              # re-use language understanding learned in pretraining
        self.v_head = nn.Linear(backbone.cfg.d_model, 1)      # hidden vector -> one number (the reward)

    def forward(self, prompts, responses):
        seq = torch.cat([prompts, responses], dim=1)          # the reward model reads the WHOLE conversation
        h = self.backbone.features(seq)[:, -1]                # last position has attended to everything before it
        return self.v_head(h).squeeze(-1)                     # [B] one scalar per (prompt, response)


def build_preference_pairs(policy, n, flip_prob=0.1, seed=0):
    """
    For each prompt draw TWO samples from the policy; the CORRECT one is "chosen" (checker as a stand-in for a human).
    flip_prob: annotator noise - with this probability the human label is swapped (humans disagree / make mistakes).
    Pairs where both are right or both wrong carry no signal and are dropped.
    """
    prompts, _, _ = make_dataset(n, 0.0, seed)
    a = generate(policy, prompts, RESP_LEN, temperature=1.0)
    b = generate(policy, prompts, RESP_LEN, temperature=1.0)
    ra, rb = reward_exact(prompts, a), reward_exact(prompts, b)
    keep = ra != rb                                           # only informative pairs
    prompts, a, b, ra = prompts[keep], a[keep], b[keep], ra[keep]
    a_wins = ra == 1
    chosen = torch.where(a_wins.unsqueeze(1), a, b)
    rejected = torch.where(a_wins.unsqueeze(1), b, a)
    flip = torch.rand(len(prompts)) < flip_prob               # simulate label noise
    chosen, rejected = (torch.where(flip.unsqueeze(1), rejected, chosen), torch.where(flip.unsqueeze(1), chosen, rejected))
    return prompts, chosen, rejected


def bt_loss(rm, prompts, chosen, rejected):
    r_w = rm(prompts, chosen)                                 # score of the preferred answer
    r_l = rm(prompts, rejected)                               # score of the dispreferred answer
    loss = -F.logsigmoid(r_w - r_l).mean()                    # push r_w above r_l; sigmoid(gap) = P(correct ranking)
    acc = (r_w > r_l).float().mean()                          # how often the model ranks the pair like the label
    return loss, acc


def train_reward_model(steps=400, lr=1e-3, verbose=True):
    policy = common.get_base_model()
    rm = RewardModel(copy.deepcopy(policy))                   # start from the pretrained weights
    P, C, R = build_preference_pairs(policy, 6000, flip_prob=0.1, seed=11)
    Pv, Cv, Rv = build_preference_pairs(policy, 3000, flip_prob=0.0, seed=12)   # clean validation pairs
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)
    if verbose:
        print(f"preference pairs: train {len(P)} (10% label noise), validation {len(Pv)}")
    for step in range(steps):
        idx = torch.randint(0, len(P), (64,))
        loss, acc = bt_loss(rm, P[idx], C[idx], R[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (step % 100 == 0 or step == steps - 1):
            with torch.no_grad():
                _, vacc = bt_loss(rm, Pv, Cv, Rv)
            print(f"  step {step:4d} BT loss {loss.item():.3f}  train pair acc {acc.item():.2f}  VALIDATION pair acc {vacc.item():.3f}")
    torch.save(rm.state_dict(), RM_PATH)
    return rm


def load_reward_model():
    rm = RewardModel(copy.deepcopy(common.get_base_model()))
    if os.path.exists(RM_PATH):
        rm.load_state_dict(torch.load(RM_PATH))
    else:
        rm = train_reward_model(verbose=False)
    return rm


if __name__ == "__main__":
    common.set_seed(0)
    rm = train_reward_model()
    policy = common.get_base_model()

    # ---- what does the reward model think of right vs wrong answers?
    prompts, _, _ = make_dataset(1000, 0.0, 77)
    good = common.correct_response(prompts)
    bad = good.clone()
    bad[:, 1] = (bad[:, 1] - 3 + torch.randint(1, 10, (1000,))) % 10 + 3          # change the last digit -> wrong sum
    with torch.no_grad():
        print(f"\nmean reward: correct answers {rm(prompts, good).mean():+.2f} | wrong answers {rm(prompts, bad).mean():+.2f}")

    # ---- Best-of-n: sample n answers, keep the one the reward model likes best.
    print("\nBEST-OF-n using the reward model (no RL, just reranking):")
    prompts, _, _ = make_dataset(500, 0.0, 78)
    for n in (1, 2, 4, 8, 16):
        cands = torch.stack([generate(policy, prompts, RESP_LEN, 1.0) for _ in range(n)])   # [n,B,3]
        with torch.no_grad():
            scores = torch.stack([rm(prompts, cands[i]) for i in range(n)])                  # [n,B]
        best = scores.argmax(0)
        chosen = cands[best, torch.arange(len(prompts))]
        print(f"  n={n:2d}  true accuracy of the selected answer {reward_exact(prompts, chosen).mean():.3f}")
    print("  Accuracy rises with n because the reward model ranks well. BUT the reward model is a PROXY: push n (or RL steps)")
    print("  too far and you start exploiting its mistakes (reward hacking / over-optimisation, Gao et al.).")

"""
ANSWERS
Q: Why learn rewards from comparisons?  People rank answers consistently but cannot score them on an absolute scale.
Q: Bradley-Terry?  P(w beats l)=sigmoid(r_w - r_l); maximising its log-likelihood gives the loss -log sigmoid(r_w - r_l).
Q: Why initialise the RM from the pretrained/SFT model?  It already understands language, so a small preference set is enough.
Q: Why the last token?  With a causal model only the final position has seen the whole prompt+response.
Q: What can go wrong?  Noisy/disagreeing labels, length and style bias, distribution shift once the policy moves away from the
   data the RM was trained on -> reward hacking. Fixes: KL penalty, reward ensembles, refreshing the RM, length control.
Q: RM vs verifier?  A verifier (tests, exact match) cannot be fooled the same way, but only exists for checkable tasks.
"""
