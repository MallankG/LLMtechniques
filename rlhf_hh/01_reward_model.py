"""
01_reward_model.py -- train reward models on real human preference pairs and evaluate them honestly.

Run:  python 01_reward_model.py        (downloads about 30 MB the first time; a few minutes on a laptop CPU)

Questions this answers
  Q1  How well does a simple reward model predict which reply a human preferred?        (in-domain accuracy + 95% CI)
  Q2  Is that beat by "the longer reply wins", which needs no learning?                  (length baseline)
  Q3  What happens when the training data comes from a different domain?                (helpful <-> harmless transfer)
  Q4  How much does more human data help?                                                (learning curve)
"""
import json
import time

import numpy as np

from common import RewardModel, boot_ci, fmt, load_pairs, longer_wins

SEED = 0
rng = np.random.default_rng(SEED)
data = {d: {s: load_pairs(d, s) for s in ("train", "test")} for d in ("helpful-base", "harmless-base")}
for d in data:
    print(f"{d}: {len(data[d]['train'])} train pairs, {len(data[d]['test'])} test pairs")
out = {}

# ---------------------------------------------------------------- Q2: baseline with no learning
print("\n== Baselines on the test sets (chance is 0.500) ==")
for d in data:
    acc = fmt(boot_ci(longer_wins(data[d]["test"])))
    print(f"  {d:14s} 'longer reply wins': {acc}")
    out[f"longer_wins/{d}"] = acc

# ---------------------------------------------------------------- Q1 + Q3: in-domain and cross-domain
print("\n== Reward model accuracy on held-out human preferences (train row -> test column) ==")
tests = {d: data[d]["test"] for d in data}
both_train = data["helpful-base"]["train"] + data["harmless-base"]["train"]
trainsets = {"helpful-base": data["helpful-base"]["train"], "harmless-base": data["harmless-base"]["train"], "both": both_train}
for feats in ("length", "tfidf", "tfidf+length"):
    print(f"\n  features = {feats}")
    for tname, tr in trainsets.items():
        t0 = time.time()
        rm = RewardModel(feats).fit(tr)
        cells = [fmt(boot_ci(rm.pair_correct(tests[d]))) for d in tests]
        print(f"    train {tname:14s} -> test helpful {cells[0]}   test harmless {cells[1]}   ({time.time()-t0:.0f}s)")
        out[f"rm/{feats}/{tname}"] = {"helpful": cells[0], "harmless": cells[1]}

# ---------------------------------------------------------------- Q4: learning curve
print("\n== Learning curve: tfidf reward model, helpful-base, more human labels ==")
tr = data["helpful-base"]["train"]
idx = rng.permutation(len(tr))
for n in (500, 2000, 8000, len(tr)):
    sub = [tr[i] for i in idx[:n]]
    rm = RewardModel("tfidf").fit(sub)
    cell = fmt(boot_ci(rm.pair_correct(tests["helpful-base"])))
    print(f"  {n:6d} pairs -> test accuracy {cell}")
    out[f"curve/{n}"] = cell

json.dump(out, open("results_01.json", "w"), indent=2)
print("\nsaved results_01.json")
