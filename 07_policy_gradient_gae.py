"""
07_policy_gradient_gae.py  --  the foundations of RL for LLMs: policy gradient, baselines, advantage, GAE.

Run:  python 07_policy_gradient_gae.py
Everything in PPO / GRPO is built from these four facts:
  (1) policy gradient:  grad J = E[ grad log pi(a|s) * A ]      -> raise log-prob of actions with positive advantage
  (2) a baseline does NOT change the expected gradient but cuts variance
  (3) advantage = how much better than expected;  value V(s) = expected return from s
  (4) GAE(lambda) trades bias against variance when estimating advantages
"""
import torch
import torch.nn.functional as F
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate, token_logprobs

torch.manual_seed(0)

# =====================================================================================
# PART 1. REINFORCE on a 3-armed bandit  (an "LLM" that emits ONE token)
# =====================================================================================
true_reward = torch.tensor([0.2, 0.5, 0.8])              # expected reward of each arm (unknown to the learner)
logits = torch.zeros(3, requires_grad=True)             # the policy: softmax(logits) = probability of each arm
opt = torch.optim.SGD([logits], lr=0.5)
for step in range(300):
    probs = logits.softmax(0)
    a = torch.multinomial(probs, 1).item()              # SAMPLE an action from the current policy (exploration)
    r = float(torch.rand(1) < true_reward[a])           # noisy 0/1 reward from the environment
    loss = -torch.log(probs[a]) * r                     # WHAT: -log pi(a) * reward. Minimising it RAISES log pi(a) when r=1.
                                                        # EFFECT: actions that earned reward become more likely.
    opt.zero_grad(); loss.backward(); opt.step()
print("PART 1  REINFORCE learned policy:", logits.softmax(0).detach().numpy().round(3), "(arm 2, the best, should dominate)\n")

# =====================================================================================
# PART 2. Baseline: unbiased but lower variance
# =====================================================================================
def grad_estimates(use_baseline, n=20000):
    """Return per-sample policy-gradient estimates for logit 0 of a FIXED policy."""
    probs = torch.tensor([0.4, 0.3, 0.3])
    R = torch.tensor([10.0, 11.0, 9.0])                  # rewards with a big constant offset (typical: all rewards positive)
    a = torch.multinomial(probs, n, replacement=True)    # n samples of actions
    base = (probs * R).sum() if use_baseline else 0.0    # baseline b = expected reward = V(s)
    adv = R[a] - base                                    # advantage = reward - baseline
    onehot = F.one_hot(a, 3).float()
    grad_logp = onehot - probs                           # d log pi(a) / d logits for a softmax policy
    return (adv.unsqueeze(1) * grad_logp)[:, 0]          # estimate of dJ/dlogit_0 per sample


for flag in (False, True):
    g = grad_estimates(flag)
    print(f"PART 2  baseline={flag!s:5}  mean gradient {g.mean():+.3f}  std of estimate {g.std():.3f}")
print("  Same mean (baseline adds NO bias because E[grad log pi]=0) but far smaller std -> faster, steadier learning.")
print("  GRPO's trick: use the GROUP MEAN reward as the baseline (no critic network needed).\n")

# =====================================================================================
# PART 3. Returns, value, advantage, and GAE
# =====================================================================================
def gae(rewards, values, gamma=1.0, lam=0.95):
    """
    rewards [T], values [T+1] (value of the state AFTER the last step = 0 at episode end).
    delta_t = r_t + gamma V(s_{t+1}) - V(s_t)            (one-step TD error = "surprise")
    A_t = sum_l (gamma*lam)^l * delta_{t+l}               (exponentially weighted sum of future surprises)
    lam=0 -> only the next surprise: low variance, biased by V.   lam=1 -> full return minus V: unbiased, high variance.
    """
    T = len(rewards)
    adv = torch.zeros(T)
    running = 0.0
    for t in reversed(range(T)):                          # accumulate from the END backwards
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv


rewards = torch.tensor([0.0, 0.0, 1.0])                  # LLM style: reward only at the last token (correct answer)
values = torch.tensor([0.4, 0.5, 0.6, 0.0])              # critic's guesses for the 3 states + terminal 0
for lam in (0.0, 0.5, 0.95, 1.0):
    print(f"PART 3  lambda={lam:<4}  advantages {gae(rewards, values, 1.0, lam).numpy().round(3)}")
print("  lambda=1: A = (return) - V; lambda=0: only the last delta carries the reward back one step.\n")

# bias/variance measurement: noisy rewards, imperfect critic
def simulate(lam, n=4000):
    out = []
    for _ in range(n):
        r = torch.tensor([float(torch.rand(1) < 0.3), float(torch.rand(1) < 0.3), float(torch.rand(1) < 0.5)])
        v = torch.tensor([0.9, 0.2, 0.7, 0.0])           # deliberately WRONG critic: V(s1) says 0.2, truth is 0.8
        out.append(gae(r, v, 1.0, lam)[0])
    t = torch.stack(out)
    return t.mean().item(), t.std().item()


print("  target for step 0 = E[return] - V(s0) = 1.1 - 0.9 = 0.2 ; the critic is badly wrong at step 1 (0.2 vs true 0.8)")
for lam in (0.0, 0.5, 1.0):
    m, s = simulate(lam)
    print(f"  lambda={lam:<3} mean {m:+.3f} (bias {m - 0.2:+.3f})   std {s:.3f}")
print("  small lambda trusts the (wrong) critic V(s1) = bias; lambda=1 uses real rewards instead = unbiased but noisier.\n")

# =====================================================================================
# PART 4. REINFORCE on the real (tiny) language model with a verifiable reward
# =====================================================================================
def reinforce_lm(steps=120, bs=128, lr=5e-4, use_baseline=True):
    model = common.get_base_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for step in range(steps):
        prompts, _, _ = make_dataset(bs, 0.0, seed=1000 + step)
        resp = generate(model, prompts, RESP_LEN, temperature=1.0)        # SAMPLE responses from the current policy
        seq = torch.cat([prompts, resp], dim=1)
        reward = reward_exact(prompts, resp)                              # verifiable reward in {0,1}
        adv = reward - (reward.mean() if use_baseline else 0.0)           # baseline = batch mean reward
        logp = token_logprobs(model, seq, PROMPT_LEN).sum(1)              # log pi(response | prompt) summed over tokens
        loss = -(adv.detach() * logp).mean()                              # policy-gradient loss (advantage is a constant weight)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(reward.mean().item())
        if step % 30 == 0 or step == steps - 1:
            print(f"  step {step:3d}  mean reward {reward.mean():.3f}")
    return model


print("PART 4  REINFORCE with baseline on the arithmetic LM (reward 1 only for the exact right answer)")
m = reinforce_lm()
print(f"  sampled accuracy after REINFORCE: {sample_accuracy(m):.3f} (base was about 0.61)")

"""
ANSWERS
Q: Derive the policy gradient.   J = E_pi[R]. grad J = E[R * grad log pi] via the log-derivative trick grad p = p grad log p.
Q: Why a baseline?  E[grad log pi]=0, so subtracting any b(s) leaves the expectation unchanged but removes variance (Part 2).
Q: Advantage vs value?  V(s)=expected return from s; A(s,a)=Q(s,a)-V(s) = how much better action a was than average.
Q: GAE lambda?  Interpolates between 1-step TD (low variance, biased) and Monte Carlo (unbiased, high variance) (Part 3).
Q: On-policy vs off-policy?  On-policy learns from the CURRENT policy's samples (REINFORCE, PPO); off-policy reuses old data (needs corrections).
Q: Why only a terminal reward in LLM RL?  The checker scores the finished answer; credit assignment to earlier tokens comes from the
   advantage/critic or from the group baseline.
"""
