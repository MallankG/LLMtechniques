# LLM from scratch: SFT, KV cache, RoPE, MoE, LoRA, QLoRA, PPO, DPO, GRPO, end-to-end RL, inference, evals

Everything runs on a laptop CPU. One tiny transformer (about 100k parameters) learns 2-digit addition from a noisy corpus
(30% of training sums are wrong), so a simple checker gives an exact reward for RL.
Every file is commented line by line with WHAT it does, WHY, and its EFFECT on the model, and ends with an ANSWERS docstring of interview questions.

## Setup
    pip install torch numpy
    cd ~/Developer/LLM
    python 04_sft.py          # the first run trains the base model (about 1 minute) and caches ckpt_base.pt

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

## Suggested order for the night before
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
Run the scripts and fill this in: which result surprised you, and which explanation you could now give without notes.
