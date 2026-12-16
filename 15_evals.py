"""
15_evals.py  --  the metrics and statistics you need to evaluate LLMs, implemented from scratch.

Run:  python 15_evals.py
Sections
  1  text-match metrics: exact match, token F1, BLEU, ROUGE-L          (and why each can mislead)
  2  perplexity from log-probs (and bits-per-char)                       -> using the REAL toy model
  3  pass@k: the unbiased estimator vs the naive one                     (code / math sampling evals)
  4  calibration: reliability bins and Expected Calibration Error (ECE) -> using the toy model's own confidence
  5  statistics: bootstrap confidence intervals, paired comparison, how many examples do I need?
  6  human / judge agreement: Cohen's kappa, and position bias of LLM judges
  7  pairwise preferences: Elo and Bradley-Terry ratings
"""
import math
import random
from collections import Counter
import torch
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact
from tiny_gpt import generate, token_logprobs

random.seed(0)
torch.manual_seed(0)


# =====================================================================================================================
# 1. TEXT-MATCH METRICS
# =====================================================================================================================
def normalize(s):
    """Lowercase, strip punctuation/extra spaces. SQuAD-style normalisation: decides whether 'The Eiffel Tower.' equals 'eiffel tower'."""
    return " ".join("".join(c for c in s.lower() if c.isalnum() or c == " ").split())


def exact_match(pred, ref):
    """1 if the normalised strings are identical else 0. Strict, cheap, perfect for single-answer facts, harsh on paraphrases."""
    return float(normalize(pred) == normalize(ref))


def token_f1(pred, ref):
    """Bag-of-words overlap: precision = overlap/|pred|, recall = overlap/|ref|, F1 = harmonic mean. Gives partial credit; ignores word order."""
    p, r = normalize(pred).split(), normalize(ref).split()
    common_ = sum((Counter(p) & Counter(r)).values())
    if common_ == 0:
        return 0.0
    prec, rec = common_ / len(p), common_ / len(r)
    return 2 * prec * rec / (prec + rec)


def ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu(pred, ref, max_n=4):
    """
    BLEU = brevity_penalty * exp( mean_n log p_n ),  p_n = clipped n-gram precision of the candidate against the reference.
    CLIPPING stops a candidate from scoring by repeating one matching word. BP = min(1, exp(1 - |ref|/|pred|)) punishes too-short output.
    Precision-oriented (does the output contain correct n-grams?); needs smoothing for short texts; poor at judging meaning/fluency.
    """
    p, r = normalize(pred).split(), normalize(ref).split()
    logs = []
    for n in range(1, max_n + 1):
        pg, rg = ngrams(p, n), ngrams(r, n)
        match = sum(min(c, rg[g]) for g, c in pg.items())             # clipped counts
        total = max(1, sum(pg.values()))
        logs.append(math.log((match + 1) / (total + 1)))              # +1 smoothing so a missing n-gram doesn't zero the score
    bp = min(1.0, math.exp(1 - len(r) / max(1, len(p))))
    return bp * math.exp(sum(logs) / max_n)


def lcs_len(a, b):
    """Longest common SUBSEQUENCE length by dynamic programming (words in order, gaps allowed)."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def rouge_l(pred, ref):
    """ROUGE-L F1 from the LCS: recall-oriented summarisation metric that respects word ORDER but allows gaps."""
    p, r = normalize(pred).split(), normalize(ref).split()
    l = lcs_len(p, r)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)


print("=" * 100, "\n1. text-match metrics (and their blind spots)\n" + "=" * 100)
ref = "The capital of France is Paris"
cases = [("exact copy", "The capital of France is Paris"),
         ("paraphrase, same meaning", "Paris is France's capital city"),
         ("one wrong word, same shape", "The capital of France is Berlin"),
         ("negation (opposite meaning)", "The capital of France is not Paris"),
         ("repeated word trick", "the the the the the the")]
print(f"{'candidate':34s} {'EM':>4s} {'F1':>5s} {'BLEU':>5s} {'RL':>5s}")
for name, c in cases:
    print(f"{name:34s} {exact_match(c, ref):4.0f} {token_f1(c, ref):5.2f} {bleu(c, ref):5.2f} {rouge_l(c, ref):5.2f}")
print("LESSONS: a correct PARAPHRASE scores low; a one-word FACTUAL error and a NEGATION still score high. Overlap metrics measure surface")
print("similarity, not truth. Use EM for closed-form answers, execution/unit tests for code, a checker or calibrated judge for open-ended.\n")


# =====================================================================================================================
# 2. PERPLEXITY on the real toy model
# =====================================================================================================================
model = common.get_base_model()
P, R, _ = make_dataset(1000, 0.0, seed=2024)                          # CORRECT equations only
seq = torch.cat([P, R], 1)
with torch.no_grad():
    lp = token_logprobs(model, seq, PROMPT_LEN)                       # log p(response token | prefix), shape [N, 3]
nll = -lp.mean().item()                                               # average negative log-likelihood per token (nats)
print("=" * 100, "\n2. perplexity\n" + "=" * 100)
print(f"mean NLL {nll:.3f} nats/token  ->  perplexity = exp(NLL) = {math.exp(nll):.3f}  (= 'effective number of equally likely tokens')")
print(f"bits per token = NLL/ln2 = {nll / math.log(2):.3f}")
print(f"per answer position NLL: {[round(v, 4) for v in (-lp.mean(0)).tolist()]}   (position 3 is <eos>: trivially predictable)")
print("PERPLEXITY LESSONS: lower is better; it is only comparable for the SAME tokenizer and test set (a bigger vocabulary changes it);")
print("it measures how well the model predicts text, not whether answers are correct - note ppl > 1 here although greedy is 97% right,")
print("because the model learned the 30% noise in its training data and spreads probability over wrong sums.\n")


# =====================================================================================================================
# 3. pass@k
# =====================================================================================================================
def pass_at_k(n, c, k):
    """
    UNBIASED estimator (Chen et al. 2021): sample n >= k solutions, c are correct.
        pass@k = 1 - C(n-c, k) / C(n, k)
    i.e. the probability that a random subset of k of your n samples contains at least one correct one.
    NAIVE alternative '1-(1-c/n)^k' is biased (it treats samples as with-replacement).
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


print("=" * 100, "\n3. pass@k\n" + "=" * 100)
n_p, n_s = 300, 20
pp, _, _ = make_dataset(n_p, 0.0, seed=11)
with torch.no_grad():
    resp = generate(model, pp.repeat_interleave(n_s, 0), RESP_LEN, 1.0)
c = reward_exact(pp.repeat_interleave(n_s, 0), resp).view(n_p, n_s).sum(1).tolist()
for k in (1, 2, 5, 10, 20):
    unb = sum(pass_at_k(n_s, int(ci), k) for ci in c) / n_p
    naive = sum(1 - (1 - ci / n_s) ** k for ci in c) / n_p
    print(f"  k={k:2d}  unbiased pass@k {unb:.3f}   naive {naive:.3f}")
print("EFFECT: pass@k answers 'if I can try k times and a verifier picks the right one, how often do I succeed?' (best-of-k with a checker).")
print("pass@1 = average accuracy. Large pass@k with small pass@1 = RL/reranking headroom. Not meaningful without a reliable checker.\n")


# =====================================================================================================================
# 4. CALIBRATION
# =====================================================================================================================
def ece(conf, correct, bins=10):
    """
    Expected Calibration Error: bucket predictions by confidence, compare each bucket's mean confidence with its actual accuracy,
    weight by bucket size:  ECE = sum_b (n_b/N) * | acc_b - conf_b |.   Perfectly calibrated => 0 (e.g. things said with 80% confidence are right 80%).
    Also returns the table for a reliability diagram.
    """
    rows, total = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, cf in enumerate(conf) if lo < cf <= hi or (b == 0 and cf == 0)]
        if not idx:
            continue
        a = sum(correct[i] for i in idx) / len(idx)
        cf = sum(conf[i] for i in idx) / len(idx)
        total += len(idx) / len(conf) * abs(a - cf)
        rows.append((lo, hi, len(idx), cf, a))
    return total, rows


tp, _, _ = make_dataset(2000, 0.0, seed=555)
with torch.no_grad():
    y = generate(model, tp, RESP_LEN, temperature=0)                            # the model's committed (greedy) answer
    lps = token_logprobs(model, torch.cat([tp, y], 1), PROMPT_LEN).sum(1)       # log-prob it assigns to that answer
conf = lps.exp().tolist()                                                       # model's own stated confidence in its answer
corr = reward_exact(tp, y).tolist()
e, rows = ece(conf, corr)
print("=" * 100, "\n4. calibration (confidence in the greedy answer vs how often that answer is right)\n" + "=" * 100)
print(f"{'conf bin':>12s} {'n':>5s} {'mean conf':>10s} {'accuracy':>9s}")
for lo, hi, n, cf, a in rows:
    print(f"{lo:5.1f}-{hi:4.1f} {n:5d} {cf:10.2f} {a:9.2f}")
print(f"ECE = {e:.3f}")
print("READ IT: the model says ~0.7 but is right ~97% of the time -> UNDER-confident. Why: its training data were 30% wrong, so it learned")
print("'about 70% of the mass on the best sum', which was calibrated to the NOISY training distribution but not to our CLEAN test set.")
print("NOTE the split: confidence still RANKS answers well (the low-confidence bins are the wrong ones) = good DISCRIMINATION, bad CALIBRATION.")
print("LESSON: calibration is always relative to a data distribution; a shift between train and test breaks it.")
print("In practice: base LMs are often reasonably calibrated, while instruction tuning/RLHF typically makes models over-confident.")
print("Fixes: temperature scaling fitted on a held-out validation set; calibrate verbalised confidence against held-out outcomes.\n")


# =====================================================================================================================
# 5. STATISTICS
# =====================================================================================================================
def bootstrap_ci(values, stat=lambda v: sum(v) / len(v), B=2000, alpha=0.05):
    """Resample the test set WITH replacement B times, compute the statistic each time, take the 2.5% / 97.5% quantiles.
    Honest error bars on a benchmark score without distributional assumptions."""
    n = len(values)
    stats = sorted(stat([values[random.randrange(n)] for _ in range(n)]) for _ in range(B))
    return stats[int(B * alpha / 2)], stats[int(B * (1 - alpha / 2))]


print("=" * 100, "\n5. confidence intervals and paired comparison\n" + "=" * 100)
a_corr = reward_exact(tp, generate(model, tp, RESP_LEN, 1.0))[:300].tolist()                 # model A, 300 test items
print(f"accuracy {sum(a_corr) / 300:.3f},  95% bootstrap CI {tuple(round(x, 3) for x in bootstrap_ci(a_corr))}")
print(f"binomial standard error sqrt(p(1-p)/n) = {math.sqrt(0.6 * 0.4 / 300):.3f}  -> 95% interval is about +-{1.96 * math.sqrt(0.6 * 0.4 / 300):.3f}")
print("RULE OF THUMB: with n items and accuracy ~p, the 95% half-width is about 1.96*sqrt(p(1-p)/n): n=100 -> +-10 points, n=1000 -> +-3 points.")
for n_ in (100, 300, 1000, 5000):
    print(f"   n={n_:5d}: +-{1.96 * math.sqrt(0.25 / n_) * 100:.1f} points (worst case p=0.5)")
# paired comparison: same questions, two models; differences are far less noisy than comparing two separate CIs
b_corr = [1.0 if random.random() < 0.67 else 0.0 for _ in range(300)]
diff = [x - y for x, y in zip(b_corr, a_corr)]
print(f"\npaired difference B-A on the SAME items: mean {sum(diff) / 300:+.3f}, 95% CI {tuple(round(x, 3) for x in bootstrap_ci(diff))}  (model B here is a made-up 67% coin)")
print("EFFECT: if the CI of the paired difference contains 0 you cannot claim B beats A. Report CIs, use the same prompts/seeds, run multiple seeds for stochastic decoding.\n")


# =====================================================================================================================
# 6. AGREEMENT
# =====================================================================================================================
def cohens_kappa(a, b):
    """
    kappa = (p_o - p_e) / (1 - p_e):  p_o = observed agreement, p_e = agreement expected by CHANCE given each rater's label frequencies.
    0 = no better than chance, 1 = perfect.  Raw agreement is misleading when one label dominates.
    """
    labels = set(a) | set(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


print("=" * 100, "\n6. inter-annotator agreement\n" + "=" * 100)
# two annotators labelling 100 answers as good/bad, 90% of items are 'good'
A = ["good"] * 90 + ["bad"] * 10
B = ["good"] * 88 + ["bad"] * 2 + ["good"] * 5 + ["bad"] * 5      # B agrees on 93% but disagrees on most of the rare 'bad' items
print(f"raw agreement {sum(x == y for x, y in zip(A, B)) / 100:.2f}   but Cohen's kappa = {cohens_kappa(A, B):.2f}   (imbalanced labels inflate raw agreement)")
print("INTERPRETATION (Landis-Koch rule of thumb): <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial, >0.8 almost perfect.")
print("For >2 raters use Krippendorff's alpha / Fleiss' kappa. Low kappa => the guideline is ambiguous: fix the RUBRIC before collecting more labels.")
print("LLM-as-judge biases to test for: POSITION bias (prefers answer A/first), LENGTH bias (prefers longer), SELF-preference (prefers its own family).")
print("Mitigation: swap order and keep only consistent verdicts, length-control, rubric + reference, validate the judge against human labels (report kappa).\n")


# =====================================================================================================================
# 7. ELO / BRADLEY-TERRY
# =====================================================================================================================
def elo_update(ra, rb, score_a, K=16):
    """Expected score of A: E_A = 1/(1+10^((rb-ra)/400)).  Update: ra += K*(score_a - E_A).  Online, order-dependent, K sets how fast it moves."""
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    return ra + K * (score_a - ea), rb + K * ((1 - score_a) - (1 - ea))


def bradley_terry(wins, n_models, iters=200):
    """
    Maximum-likelihood strengths s_i with P(i beats j) = s_i/(s_i+s_j) via the classic MM iteration:
        s_i <- W_i / sum_j [ n_ij / (s_i + s_j) ]      (W_i = total wins of i, n_ij = games between i and j)
    Order-independent and gives confidence intervals by bootstrap; this is how Chatbot Arena style leaderboards are fit today.
    """
    s = [1.0] * n_models
    for _ in range(iters):
        new = []
        for i in range(n_models):
            W = sum(wins[i][j] for j in range(n_models) if j != i)
            den = sum((wins[i][j] + wins[j][i]) / (s[i] + s[j]) for j in range(n_models) if j != i)
            new.append(W / den if den > 0 else s[i])
        g = math.exp(sum(math.log(x) for x in new) / n_models)
        s = [x / g for x in new]                                       # normalise (strengths are only defined up to scale)
    return s


print("=" * 100, "\n7. Elo and Bradley-Terry from simulated head-to-head votes\n" + "=" * 100)
true_s = [3.0, 2.0, 1.0]                                             # hidden true strengths of 3 models
names = ["model-A", "model-B", "model-C"]
wins = [[0] * 3 for _ in range(3)]
rating = [1000.0] * 3
games = [(i, j) for i in range(3) for j in range(3) if i < j] * 400
random.shuffle(games)
for i, j in games:
    a_wins = random.random() < true_s[i] / (true_s[i] + true_s[j])
    wins[i][j] += a_wins
    wins[j][i] += not a_wins
    rating[i], rating[j] = elo_update(rating[i], rating[j], 1.0 if a_wins else 0.0)
bt = bradley_terry(wins, 3)
print(f"true strengths (normalised) : {[round(x / math.exp(sum(math.log(t) for t in true_s) / 3), 2) for x in true_s]}")
print(f"Bradley-Terry fit            : {[round(x, 2) for x in bt]}")
print(f"online Elo ratings           : {[round(r) for r in rating]}   (a 400-point gap = 10:1 expected odds)")
print("EFFECT: ratings from pairwise votes rank models without needing absolute scores; they need many comparisons and balanced matchups.")

"""
ANSWERS
Q: Why not use BLEU/ROUGE to evaluate chat models?  They reward n-gram overlap with ONE reference: paraphrases score low, factual errors and negations score high.
Q: EM vs F1?  EM is all-or-nothing on the normalised string; F1 gives partial credit by token overlap. Both ignore meaning beyond tokens.
Q: What is perplexity and when is it misleading?  exp(mean NLL per token). Comparable only for the same tokenizer/data; says nothing about task correctness.
Q: Why is pass@k estimated with C(n-c,k)/C(n,k)?  It is the exact probability a random k-subset of n samples contains a correct one; the naive formula is biased.
Q: How do you know a benchmark difference is real?  Paired bootstrap CI of the difference on the same items; enough items (n=1000 gives +-3 points); multiple seeds.
Q: What is ECE?  Weighted gap between confidence and accuracy across confidence bins; 0 = calibrated. Instruction tuning/RLHF usually worsens calibration.
Q: Cohen's kappa vs agreement?  Kappa subtracts chance agreement, so imbalanced labels cannot fake high agreement.
Q: LLM-judge pitfalls?  Position, length and self-preference bias, prompt sensitivity, rubric drift; validate against human labels and swap positions.
Q: Elo vs Bradley-Terry?  Elo is an online update that depends on game order; BT fits all comparisons at once by maximum likelihood (same model, better estimator).
Q: Contamination?  Test items leaking into training data inflate scores; detect with n-gram overlap / canary strings / held-out fresh tests, report decontamination.
"""
