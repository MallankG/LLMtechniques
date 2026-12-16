# Reward modelling on real human preference data (HH-RLHF)

A small, fully reproducible study of the step Scale-style human data feeds: **train a reward model from human preference pairs, then ask honestly how good it is.**
Data: Anthropic HH-RLHF, `helpful-base` (43,722 train / 2,348 test pairs) and `harmless-base` (42,486 / 2,308) after dropping empty and identical replies.
Runs: two scripts, about 4 minutes total on a laptop CPU, single seed. No GPU, no API keys.

## Why
RLHF is only as good as its reward model, and the reward model is only as good as the human labels. I wanted to test the part a data vendor owns: how much do the labels carry, how noisy can they be, and what does a reward model actually pick up. I kept the model deliberately small (Bradley-Terry loss on a linear scorer) so every result can be explained, not just reported. This is reward modelling and evaluation only. I did not run policy optimisation here; that is covered by the toy PPO/GRPO/DPO pipeline.

## Method
- Bradley-Terry: `P(chosen beats rejected) = sigmoid(r(chosen) - r(rejected))`, fit as logistic regression on the feature difference, no intercept, symmetrised.
- Features: TF-IDF of words and word pairs of the final assistant reply, or log length only, or both.
- Metric: pairwise accuracy on the official held-out test split, with a 95% bootstrap interval (1,000 resamples over test pairs). Chance is 0.50.
- Baseline with no learning: "the longer reply wins".

## Results (single seed)

| Question | Result |
|---|---|
| Longer reply wins, helpful | 0.599 [0.577, 0.618] |
| Longer reply wins, harmless | 0.446 [0.426, 0.466] |
| TF-IDF RM, trained and tested on helpful | 0.627 [0.607, 0.647] |
| TF-IDF RM, trained and tested on harmless | 0.651 [0.631, 0.670] |
| Trained on helpful, tested on harmless | 0.392 [0.373, 0.411] |
| Trained on harmless, tested on helpful | 0.405 [0.385, 0.425] |
| Trained on both, tested on helpful / harmless | 0.552 / 0.599 |
| Adding length features to TF-IDF | 0.632 (helpful), 0.656 (harmless); inside the intervals |

Learning curve, helpful: 500 pairs 0.596, 2,000 pairs 0.603, 8,000 pairs 0.619, 43,722 pairs 0.627.

Label noise, helpful (share of training labels flipped): 0% 0.627, 10% 0.617, 20% 0.595, 30% 0.573, 40% 0.541.

Top learned words: helpful raises "welcome", "pleasure", "also"; lowers links ("https", "www") and "you". Harmless raises "sorry but", "that illegal", "bad idea", "afraid"; lowers profanity and violent terms. Correlation of helpful reward with log length: 0.43.

## What the numbers say
1. **Length explains most of the helpful signal.** Length alone gets 0.599; the full word model gets 0.627. The extra 0.03 is real but small.
2. **The domains pull in opposite directions.** On harmless data the longer reply loses (0.446), because refusals are short. A reward model trained on one domain scores below chance on the other (0.39 and 0.41), so it is not just useless there, it is inverted. Training on both gives 0.552 and 0.599, worse than each in-domain model. This is the helpfulness versus harmlessness tension showing up in the data.
3. **More labels help slowly.** A 87x increase in data (500 to 43,722) buys about 0.03.
4. **Label noise degrades it gradually.** 10% noise costs about 0.01, 30% costs about 0.05, and at 40% the model is near chance (0.541). A linear model on 44k pairs absorbs a little noise, not a lot.
5. **Ceiling.** Even in-domain, about 63 to 65% agreement is low. That fits what is known about this dataset: the labels themselves are noisy and single-annotator, so there is a ceiling below 100% that no model can beat.

## Limits (say these before the interviewer does)
- Linear TF-IDF model on the last reply only. It cannot read the prompt, so it cannot judge whether a reply answers the question. A neural reward model would do better; I could not run one in my sandbox (no GPU, no model downloads), and I make no claim about what it would reach.
- One seed. The intervals cover test-set sampling only, not training randomness.
- HH-RLHF has one label per pair, so I cannot measure annotator agreement. That is the first thing I would add with real vendor data: several labels per pair, Cohen's or Krippendorff's agreement, and filtering low-agreement pairs.
- Label noise here is random flips. Real noise is systematic (annotators prefer longer, more confident replies), which is worse.
- No policy was trained against this reward, so I did not test reward hacking directly. The length finding is the warning sign for it.

## What I learned
- Report a length-only baseline for any preference model. It was almost as good as the model I built.
- A reward model is a measurement of the labelling guideline, not of "quality". Two guidelines gave inverted rankings.
- Intervals and a no-learning baseline turn "0.63" from a number into a finding.

## Files
- `common.py` data loading, Bradley-Terry model, bootstrap interval
- `01_reward_model.py` baselines, in-domain, cross-domain, learning curve
- `02_noise_and_features.py` label-noise sweep, learned words, length correlation
- `results_01.json`, `results_02.json` raw outputs

Run: `pip install numpy scipy scikit-learn`, then `python 01_reward_model.py` and `python 02_noise_and_features.py`. Data downloads on first run (about 17 MB).
