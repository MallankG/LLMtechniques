"""
02_noise_and_features.py -- two more checks on the reward model.

  Q5  Label noise: if a share of human labels is wrong (annotator error, vague guidelines), how fast does accuracy drop?
  Q6  What did the model actually learn? Top-weighted words for each domain, and how much of the reward is length.

Run:  python 02_noise_and_features.py     (about 2 minutes)
"""
import json

import numpy as np

from common import RewardModel, boot_ci, fmt, load_pairs

rng = np.random.default_rng(0)
train = load_pairs("helpful-base", "train")
test = load_pairs("helpful-base", "test")
out = {}

# ---------------------------------------------------------------- Q5: label noise
print("== Label noise on helpful-base (tfidf reward model; flipped labels swap winner and loser) ==")
for p in (0.0, 0.1, 0.2, 0.3, 0.4):
    labels = (rng.random(len(train)) >= p).astype(float)        # 1 keep, 0 flip
    rm = RewardModel("tfidf").fit(train, labels)
    cell = fmt(boot_ci(rm.pair_correct(test)))
    print(f"  {int(p*100):2d}% labels flipped -> test accuracy {cell}")
    out[f"noise/{p}"] = cell

# ---------------------------------------------------------------- Q6: what was learned
print("\n== What the reward models learned (largest weights, tfidf only) ==")
for dom in ("helpful-base", "harmless-base"):
    tr = load_pairs(dom, "train")
    rm = RewardModel("tfidf").fit(tr)
    names = np.array(rm.vec.get_feature_names_out())
    w = rm.clf.coef_.ravel()
    top, bot = np.argsort(-w)[:12], np.argsort(w)[:12]
    print(f"\n  {dom}")
    print("    raises reward :", ", ".join(names[top]))
    print("    lowers reward :", ", ".join(names[bot]))
    out[f"words/{dom}"] = {"up": names[top].tolist(), "down": names[bot].tolist()}

# how much does the full model's score move with length?
rm = RewardModel("tfidf").fit(train)
sc = rm.score([c for c, _ in test] + [r for _, r in test])
ln = np.array([len(t) for t in [c for c, _ in test] + [r for _, r in test]])
rho = np.corrcoef(sc, np.log1p(ln))[0, 1]
print(f"\ncorrelation of helpful reward with log(length): {rho:.2f}")
out["corr_len"] = float(rho)

json.dump(out, open("results_02.json", "w"), indent=2)
