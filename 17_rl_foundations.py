"""
17_rl_foundations.py -- the RL building blocks behind PPO / GRPO / RLHF, each checked numerically.

Run:  python 17_rl_foundations.py      (numpy only, a few seconds)

Why this file exists: interview questions on RL ask for derivations and for "what would happen if". Each section below
turns one claim into a number you can see, so you can say it with confidence.

  A. Bellman / value iteration vs tabular Q-learning     (what a value function is; TD learning)
  B. Policy gradient variance with and without baseline  (why a baseline matters, and that it stays unbiased)
  C. Importance sampling and effective sample size       (why PPO must limit how far the policy moves)
  D. The three KL estimators k1, k2, k3                   (why GRPO uses k3)
  E. PPO clipped objective, case by case                  (what clipping does for A>0 and A<0)
  F. GRPO vs RLOO advantages                              (group baseline, std normalisation)
"""
import numpy as np

rng = np.random.default_rng(0)

# ============================================================================ A. Value iteration vs Q-learning
print("=" * 70, "\nA. Chain of 5 states, move left/right, +1 reward at the right end, gamma=0.9\n")
nS, gamma = 5, 0.9
# actions: 0 = left, 1 = right. Terminal at state 4 (reward 1 on arrival). Deterministic transitions.
def step(s, a):
    s2 = max(0, s - 1) if a == 0 else min(nS - 1, s + 1)   # move, clipped at the left wall
    r = 1.0 if s2 == nS - 1 else 0.0                        # reward only for reaching the goal
    return s2, r, s2 == nS - 1                              # next state, reward, done

# Value iteration applies the Bellman optimality equation  V(s) = max_a [ r + gamma * V(s') ]  until it stops changing.
V = np.zeros(nS)
for _ in range(100):
    for s in range(nS - 1):                                 # the terminal state keeps V = 0
        V[s] = max(step(s, a)[1] + gamma * V[step(s, a)[0]] * (not step(s, a)[2]) for a in (0, 1))
print("value iteration V*:", np.round(V, 3), "  (each step from the goal multiplies by gamma=0.9)")

# Q-learning learns the same thing from sampled experience only (no model):  Q(s,a) += alpha*(target - Q(s,a)),
# target = r + gamma * max_a' Q(s',a')   -- a bootstrapped (TD) target, so it is biased early but low variance.
Q = np.zeros((nS, 2))
alpha, eps = 0.2, 0.2
for ep in range(3000):
    s = 0
    for _ in range(50):
        a = rng.integers(2) if rng.random() < eps else int(Q[s].argmax())   # epsilon-greedy = exploration
        s2, r, done = step(s, a)
        target = r + (0 if done else gamma * Q[s2].max())
        Q[s, a] += alpha * (target - Q[s, a])
        s = s2
        if done:
            break
print("Q-learning max_a Q:", np.round(Q.max(1)[:-1], 3), " vs V*[:-1]:", np.round(V[:-1], 3))

# ============================================================================ B. Baseline: same mean gradient, less variance
print("=" * 70, "\nB. 3-armed bandit, softmax policy. Gradient estimate  g = grad log pi(a) * (R - b)\n")
theta = np.zeros(3)
true_mean = np.array([1.0, 2.0, 3.0])                        # arm 3 is best; rewards are noisy (std 1)
def pi(th):
    e = np.exp(th - th.max()); return e / e.sum()
p = pi(theta)
def grad_logp(a):                                           # for softmax: d log pi(a) / d theta = onehot(a) - pi
    g = -p.copy(); g[a] += 1; return g
def sample_grads(b, n=200000):
    a = rng.choice(3, size=n, p=p)
    R = true_mean[a] + rng.normal(size=n)
    G = np.stack([grad_logp(x) for x in a[:20000]]) * (R[:20000, None] - b)   # 20k samples is plenty
    return G
for name, b in (("no baseline (b=0)", 0.0), ("baseline b = E[R] = 2.0", true_mean @ p)):
    G = sample_grads(b)
    print(f"{name:26s} mean grad {np.round(G.mean(0), 3)}   total variance {G.var(0).sum():.2f}")
print("-> the mean gradient is the same (unbiased); the baseline cuts the variance a lot.")

# ============================================================================ C. Importance sampling
print("=" * 70, "\nC. Importance sampling when the policy that generated the data (old) differs from the new one\n")
old = np.array([0.5, 0.3, 0.2])
for shift in (0.0, 0.1, 0.3, 0.6):
    new = old * np.exp(shift * np.array([-1, 0, 1]))        # push probability towards the 3rd action
    new /= new.sum()
    a = rng.choice(3, size=100000, p=old)                   # data comes from the OLD policy
    w = new[a] / old[a]                                     # importance ratio rho = pi_new / pi_old
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)            # effective sample size as a fraction of the batch
    print(f"shift {shift:.1f}: KL(old||new)={np.sum(old*np.log(old/new)):.3f}  max ratio {w.max():5.2f}  ESS {ess:.2f}")
print("-> the further the policy moves, the fewer useful samples. PPO's clip keeps the ratio near 1 for this reason.")

# ============================================================================ D. KL estimators
print("=" * 70, "\nD. Estimating KL(pi || ref) from samples of pi\n")
pi_ = np.array([0.6, 0.3, 0.1]); ref = np.array([0.4, 0.4, 0.2])
true_kl = np.sum(pi_ * np.log(pi_ / ref))
a = rng.choice(3, size=200000, p=pi_)                       # samples come from the policy pi
logr = np.log(ref[a] / pi_[a])                              # log (ref/pi)
k1 = -logr                                                  # k1 = log(pi/ref): unbiased, high variance, can be negative
k2 = 0.5 * logr ** 2                                        # k2 = (1/2) (log ref/pi)^2: low variance, biased
k3 = np.exp(logr) - 1 - logr                                # k3 = r - 1 - log r, r = ref/pi: unbiased, low variance, >= 0
print(f"true KL {true_kl:.4f}")
for n, k in (("k1", k1), ("k2", k2), ("k3", k3)):
    print(f"{n}: mean {k.mean():.4f}  std {k.std():.3f}  min {k.min():.3f}")
print("-> k3 (used by GRPO) is unbiased, never negative, and has lower variance than k1.")

# ============================================================================ E. PPO clip
print("=" * 70, "\nE. PPO clipped objective  min(rho*A, clip(rho,1-e,1+e)*A), e=0.2\n")
e = 0.2
print("   A     rho   objective  gradient flows?")
for A in (1.0, -1.0):
    for rho in (0.5, 0.9, 1.1, 1.5):
        obj = min(rho * A, np.clip(rho, 1 - e, 1 + e) * A)
        flows = (rho * A) <= (np.clip(rho, 1 - e, 1 + e) * A)   # the unclipped term is the active (smaller) one
        print(f"{A:+.0f}   {rho:.1f}   {obj:+.2f}      {'yes' if flows else 'no (clipped)'}")
print("-> A>0: stop pushing the ratio above 1.2. A<0: stop pushing it below 0.8.")
print("   Note A<0, rho=1.5: the min picks the UNclipped rho*A, so a bad action that became more likely is still penalised.")

# ============================================================================ F. GRPO vs RLOO advantages
print("=" * 70, "\nF. Advantages for G=4 responses to one prompt (rewards 1,0,0,1)\n")
r = np.array([1.0, 0.0, 0.0, 1.0]); G = len(r)
grpo = (r - r.mean()) / (r.std() + 1e-6)                    # group mean baseline, divided by the group std
dr_grpo = r - r.mean()                                      # Dr.GRPO: no std division
rloo = np.array([r[i] - np.delete(r, i).mean() for i in range(G)])   # leave-one-out baseline
print("GRPO  :", np.round(grpo, 3))
print("no-std:", np.round(dr_grpo, 3))
print("RLOO  :", np.round(rloo, 3), f"  (= no-std * G/(G-1) = {G/(G-1):.2f}x)")
print("all-equal group:", np.round((np.ones(4) - 1.0) / (0 + 1e-6), 3), "-> zero advantage, no learning signal from that prompt")
