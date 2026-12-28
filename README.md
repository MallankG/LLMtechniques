# LLM from scratch: SFT, KV cache, RoPE, MoE, LoRA, QLoRA, PPO, DPO, GRPO, end-to-end RL, inference, evals

Small, runnable Python scripts that rebuild the main ideas behind training and serving large language models, on a laptop CPU.

One tiny transformer (about 100k parameters) learns 2-digit addition from a noisy corpus (30% of training sums are wrong). Because a sum is either right or wrong, a simple checker gives an exact reward, which makes the reinforcement learning (RL) parts easy to measure.
Every file is commented line by line with WHAT it does, WHY, and its EFFECT on the model, and ends with an ANSWERS docstring of interview questions.

Real output from the first half of `17_rl_foundations.py`:

![Terminal output: value iteration matching Q-learning, a baseline cutting gradient variance from 3.61 to 0.88, and importance sampling losing useful samples as the policy moves](docs/images/rl-foundations-output.png)

## Setup
```bash
git clone https://github.com/MallankG/LLMtechniques.git
cd LLMtechniques
pip install torch numpy
python 04_sft.py    # the first run trains the base model (about 1 minute) and caches ckpt_base.pt
```
Each script runs on its own: `python <file>.py`. Checkpoints (`ckpt_*.pt`) are saved next to the scripts and reused by later ones.

## Map: topic -> file
| File | Topic |
|---|---|
| common.py, tiny_gpt.py | shared toy task, reward checker, the model (RMSNorm, RoPE, GQA, KV cache, SwiGLU) |
| 00_bpe_tokenizer.py | byte-pair-encoding tokenizer |
| 01_attention_kv_cache.py | attention math, sqrt(d_k), causal mask, KV cache speed and equivalence |
| 02_rope.py | RoPE, relative-position proof, context extension (interpolation / NTK) |
| 03_moe.py | mixture of experts: router, top-k, load-balancing loss |
| 04_sft.py | supervised fine-tuning: response-only loss, LR schedule, accumulation |
| 05_lora.py | LoRA: B=0 init, alpha/r, merging |
| 06_qlora.py | NF4 quantization, double quantization, QLoRA |
| 07_policy_gradient_gae.py | REINFORCE, baselines, GAE bias-variance |
| 08_reward_model_bt.py | Bradley-Terry reward model |
| 09_ppo.py | PPO (clip, critic, GAE, KL to reference), exact vs learned reward |
| 10_dpo.py | DPO and the effect of beta |
| 11_grpo.py | GRPO: group-normalised advantage, no critic |
| 12_rl_end_to_end.py | full pipeline pretrain -> SFT -> RM -> PPO / GRPO / DPO, reward hacking, comparison table |
| 13_inference_decoding.py | temperature, top-k/p, min-p, beam, constrained, speculative decoding, batching, paged KV, roofline |
| 14_quantization_methods.py | absmax/asymmetric, per-group, LLM.int8, SmoothQuant, GPTQ, AWQ |
| 15_evals.py | EM, F1, BLEU, ROUGE-L, perplexity, pass@k, ECE, bootstrap CI, kappa, Elo / Bradley-Terry |
| 16_rag_retrieval.py | chunking, BM25, dense, RRF, recall@k / MRR / nDCG, reranking |
| 17_rl_foundations.py | Bellman and Q-learning, policy-gradient baseline variance, importance sampling, KL estimators k1/k2/k3, PPO clip cases, GRPO vs RLOO advantages |
| rlhf_hh/ | a reward model trained on real human preference data (Anthropic HH-RLHF). Own README and setup, see [rlhf_hh/README.md](rlhf_hh/README.md) |

## Suggested order
1. 01, 02, 04, 05 (core mechanics, about 10 minutes of reading and running)
2. 07, 09, 11 then 12 (the RL story end to end; 12 takes about 5 minutes)
3. 13 and 14 (inference and quantization), 15 (evals)

## Honest notes
- The task is a toy and each experiment uses one seed. Small gaps between methods are noise; the large effects (RL helps, a weak-KL learned reward gets hacked, SFT can narrow a model) are the lessons.
- The dense retriever in 16 is an SVD stand-in, not a real embedding model.
- Hardware numbers in 13 are approximate public specs; check your own.

## Why
To be able to explain and re-derive every post-training and serving idea from memory, with runnable evidence instead of slides.

## What I learned
- A KV cache (saving the attention keys and values of earlier tokens) gives the same output as recomputing everything, just faster, and I can check that equality in code.
- LoRA starts its B matrix at zero, so the adapted model begins exactly equal to the base model, and the adapter can be merged back into the weights after training.
- In RL fine-tuning, the KL penalty (how far the model may drift from a reference copy) is what stops a model from gaming a learned reward model.
- GRPO drops PPO's critic network by comparing each answer with the other answers sampled for the same prompt.
- A toy task with an exact checker makes every method measurable, and one seed means small differences are noise, not results.

## License
MIT. See [LICENSE](LICENSE).
