"""
10_dpo.py  --  Direct Preference Optimization: RLHF without a reward model or an RL loop.

Run:  python 10_dpo.py
DERIVATION (say it on a whiteboard)
  RLHF objective:      max_pi  E[r(x,y)] - beta * KL(pi || pi_ref)
  Closed-form optimum: pi*(y|x) = pi_ref(y|x) * exp(r(x,y)/beta) / Z(x)
  Solve for the reward: r(x,y) = beta * log( pi*(y|x) / pi_ref(y|x) ) + beta * log Z(x)
  Put it in Bradley-Terry: Z(x) is the same for both answers, so it CANCELS:
      P(y_w beats y_l) = sigmoid( beta*[ log pi/pi_ref (y_w) - log pi/pi_ref (y_l) ] )
  Loss = - log of that.  => a plain classification loss on log-ratios.
"""
import copy
import torch
import torch.nn.functional as F
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate, token_logprobs


def build_pairs(model, n, seed):
    """Sample two answers per prompt from the REFERENCE policy, mark the correct one as chosen, drop ties."""
    prompts, _, _ = make_dataset(n, 0.0, seed)
    a = generate(model, prompts, RESP_LEN, 1.0)
    b = generate(model, prompts, RESP_LEN, 1.0)
    ra, rb = reward_exact(prompts, a), reward_exact(prompts, b)
    keep = ra != rb
    prompts, a, b, ra = prompts[keep], a[keep], b[keep], ra[keep]
    w = (ra == 1).unsqueeze(1)
    return prompts, torch.where(w, a, b), torch.where(w, b, a)          # prompts, chosen, rejected


def seq_logp(model, prompts, resp):
    """log pi(response | prompt) = sum of token log-probs (the probability of the WHOLE answer)."""
    return token_logprobs(model, torch.cat([prompts, resp], 1), PROMPT_LEN).sum(1)


def dpo_loss(policy, ref_w, ref_l, prompts, chosen, rejected, beta):
    pi_w = seq_logp(policy, prompts, chosen)                 # log pi_theta(y_w | x)
    pi_l = seq_logp(policy, prompts, rejected)               # log pi_theta(y_l | x)
    # implicit rewards: how much MORE likely than the reference each answer has become, scaled by beta
    r_w = beta * (pi_w - ref_w)
    r_l = beta * (pi_l - ref_l)
    loss = -F.logsigmoid(r_w - r_l).mean()                   # raise chosen's ratio, lower rejected's
    return loss, dict(acc=(r_w > r_l).float().mean().item(), margin=(r_w - r_l).mean().item(),
                      chosen_logp=pi_w.mean().item(), rejected_logp=pi_l.mean().item())


def run_dpo(beta=0.1, steps=200, lr=3e-4, bs=64, verbose=True):
    common.set_seed(0)
    ref = common.get_base_model().eval()                     # frozen reference (never updated)
    for p in ref.parameters():
        p.requires_grad = False
    policy = common.get_base_model()                         # starts identical to the reference
    P, C, R = build_pairs(ref, 8000, seed=5)
    with torch.no_grad():                                    # reference log-probs never change: compute ONCE
        ref_w, ref_l = seq_logp(ref, P, C), seq_logp(ref, P, R)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    if verbose:
        print(f"beta={beta}: {len(P)} preference pairs; start: chosen logp {ref_w.mean():.2f}, rejected logp {ref_l.mean():.2f}")
    for step in range(steps):
        i = torch.randint(0, len(P), (bs,))
        loss, m = dpo_loss(policy, ref_w[i], ref_l[i], P[i], C[i], R[i], beta)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (step % 50 == 0 or step == steps - 1):
            print(f"  step {step:3d} loss {loss.item():.3f}  pref-acc {m['acc']:.2f}  margin {m['margin']:+.2f}  "
                  f"chosen logp {m['chosen_logp']:.2f}  rejected logp {m['rejected_logp']:.2f}")
    return policy


if __name__ == "__main__":
    base = common.get_base_model()
    print(f"base sampled accuracy {sample_accuracy(base):.3f}\n")
    for beta in (0.02, 0.1, 0.5):
        pol = run_dpo(beta=beta)
        # KL-ish drift from the reference on fresh prompts: mean log-ratio of the policy's own samples
        prompts, _, _ = make_dataset(500, 0.0, 99)
        with torch.no_grad():
            y = generate(pol, prompts, RESP_LEN, 1.0)
            drift = (seq_logp(pol, prompts, y) - seq_logp(base, prompts, y)).mean().item()
        print(f"  => sampled accuracy {sample_accuracy(pol):.3f} | drift from reference (KL estimate) {drift:.2f}\n")
    print("READ THIS HONESTLY: results are NOT monotone in beta. Beta also scales the gradient, so with one fixed learning rate each")
    print("beta takes a different effective step. In the beta=0.1 run the CHOSEN log-prob (a noisy per-batch reading) was -0.82 and -0.83 at steps 100 and 199, BELOW its start of -0.49,")
    print("while the rejected one fell much more (-5.3 -> -25): likelihood displacement. Preference accuracy looks near-perfect (0.98) yet sampled accuracy is the worst of the three.")
    print("Lesson: tune beta and LR together, and always monitor chosen log-prob, drift from the reference and real task accuracy.")
    print("Rule of thumb: larger beta = tighter leash to the reference (less drift); smaller beta = freer but less stable.")

"""
ANSWERS
Q: Derive DPO.  See the docstring: closed-form optimum of the KL-regularised objective -> reward expressed by the policy -> Z(x) cancels
   inside Bradley-Terry -> classification loss on log-ratios.
Q: What does beta do?  Strength of the KL leash. Large beta: stay close to the reference. Small beta: follow preferences aggressively.
Q: DPO vs PPO?  DPO: 2 models (policy + frozen reference), offline fixed preference data, simple/stable, cannot explore beyond the data.
   PPO: 4 models, online sampling and a reward model, can improve beyond the dataset, but expensive and finicky.
Q: Known DPO issue?  Likelihood displacement: log p(chosen) can FALL as long as it falls less than log p(rejected) - it showed up in our
   beta=0.1 run (chosen logp -0.49 -> about -0.8 at the end) with near-perfect preference accuracy. Monitor chosen logp and real accuracy.
Q: DPO variants?  IPO (bounded loss), KTO (single thumbs-up/down labels), ORPO (SFT + odds-ratio, no reference), SimPO (length-normalised, no reference).
Q: Why compute reference log-probs once?  The reference is frozen, so its numbers never change; caching saves a forward pass per step.
Q: When prefer RL with verifiable rewards over DPO?  When answers can be checked (math, code): the checker gives exact signal and RL can exceed the data.
"""
