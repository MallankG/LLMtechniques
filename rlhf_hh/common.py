"""
common.py -- shared code for the small RLHF reward-modelling study on Anthropic's HH-RLHF human preference data.

What the data is: each row is one conversation with two candidate assistant replies. A human crowdworker marked one
"chosen" and one "rejected". This is the same kind of data a human-data vendor (like Scale) produces for RLHF.
  helpful-base : which reply is more helpful
  harmless-base: which reply is less harmful (red-team style conversations)

What this file does: download and parse the pairs, fit a Bradley-Terry reward model, and score it with a bootstrap CI.
"""
import gzip
import json
import os
import urllib.request

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
# The .gz files are stored with git-lfs, so they must come from the "media" host, not raw.githubusercontent.com.
BASE = "https://media.githubusercontent.com/media/anthropics/hh-rlhf/master"
MARK = "\n\nAssistant:"


def last_reply(text):
    """The final assistant turn. In HH-RLHF the two candidates share the conversation and differ in this last turn."""
    i = text.rfind(MARK)
    return text[i + len(MARK):].strip() if i >= 0 else ""


def load_pairs(domain, split):
    """Return a list of (chosen_reply, rejected_reply). domain in {'helpful-base', 'harmless-base'}."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"{domain}_{split}.jsonl.gz")
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"{BASE}/{domain}/{split}.jsonl.gz", path)
    pairs = []
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        c, j = last_reply(r["chosen"]), last_reply(r["rejected"])
        if c and j and c != j:            # drop empty replies and ties: they carry no preference signal
            pairs.append((c, j))
    return pairs


def n_words(s):
    return len(s.split())


class RewardModel:
    """
    Bradley-Terry reward model with a linear scorer r(y) = w . phi(y).
        P(chosen beats rejected) = sigmoid( r(chosen) - r(rejected) )
    That is logistic regression on the DIFFERENCE of the two feature vectors, with no intercept.
    features: 'tfidf' (words and word pairs), 'length' (log length only), or 'tfidf+length'.
    This is a deliberately small stand-in for a neural reward model: same loss, far fewer moving parts to explain.
    """

    def __init__(self, features="tfidf", C=0.5, max_features=30000):
        self.features, self.C, self.max_features = features, C, max_features

    def _len(self, texts):
        x = np.log1p(np.array([[len(t), n_words(t)] for t in texts], dtype=float))
        return (x - self.mu) / self.sd

    def _phi(self, texts):
        parts = []
        if "tfidf" in self.features:
            parts.append(self.vec.transform(texts))
        if "length" in self.features:
            parts.append(sp.csr_matrix(self._len(texts)))
        return sp.hstack(parts).tocsr()

    def fit(self, pairs, labels=None):
        """labels[i]=1 means pairs[i][0] really is preferred; 0 flips the pair (used to simulate annotator noise)."""
        chosen = [p[0] for p in pairs]
        rejected = [p[1] for p in pairs]
        allt = chosen + rejected
        if "tfidf" in self.features:
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=self.max_features, sublinear_tf=True)
            self.vec.fit(allt)
        x = np.log1p(np.array([[len(t), n_words(t)] for t in allt], dtype=float))
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        d = self._phi(chosen) - self._phi(rejected)          # feature difference: winner minus loser
        y = np.ones(d.shape[0]) if labels is None else np.asarray(labels, dtype=float)
        sign = np.where(y > 0.5, 1.0, -1.0)[:, None]
        d = sp.csr_matrix(d.multiply(sign))                     # a flipped label swaps winner and loser
        X = sp.vstack([d, -d])                                  # symmetrise so there is no bias towards 'first'
        Y = np.r_[np.ones(d.shape[0]), np.zeros(d.shape[0])]
        self.clf = LogisticRegression(C=self.C, fit_intercept=False, max_iter=400)
        self.clf.fit(X, Y)
        return self

    def score(self, texts):
        return self._phi(texts) @ self.clf.coef_.ravel()

    def pair_correct(self, pairs):
        c = self.score([p[0] for p in pairs])
        r = self.score([p[1] for p in pairs])
        return (c > r).astype(float)


def boot_ci(correct, n_boot=1000, seed=0):
    """Mean accuracy with a 95% bootstrap interval over the test pairs."""
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = [correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return correct.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(acc_ci):
    m, lo, hi = acc_ci
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def longer_wins(pairs):
    """Baseline with no learning at all: predict that the longer reply was preferred."""
    return np.array([float(len(c) > len(r)) + 0.5 * float(len(c) == len(r)) for c, r in pairs])
