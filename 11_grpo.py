"""
11_grpo.py  --  Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1 style RL with verifiable rewards).

Run:  python 11_grpo.py
GRPO = PPO WITHOUT the critic. For each prompt sample a GROUP of G answers, score each with the checker, and use
how an answer compares with its own group as the advantage:
      A_i = ( r_i - mean(r_1..r_G) ) / ( std(r_1..r_G) + eps )
The group mean is the baseline (variance reduction), the group std rescales it. No value network, so far less memory.
Objective per token (PPO-clip) plus a KL penalty to the reference using the unbiased k3 estimator:
      J = E[ min(rho*A, clip(rho,1-e,1+e)*A) ] - beta * KL(pi || pi_ref),   rho = pi_new/pi_old
"""
import copy
import torch
import common
from common import PROMPT_LEN, RESP_LEN, make_dataset, reward_exact, sample_accuracy
from tiny_gpt import generate, token_logprobs


def group_advantages(rewards, G, eps=1e-4):
    """rewards [P*G] arranged group by group -> normalised advantages, same shape.
    Groups where every answer got the same reward have std=0 -> advantage 0 -> NO learning signal (nothing to compare)."""
    r = rewards.view(-1, G)                                   # [prompts, G]
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)
    adv = (r - mean) / (std + eps)                            # z-score inside each group
    return adv.view(-1), (std.squeeze(1) > 0)                 # also report which groups were informative


def run_grpo(iters=40, prompts_per_iter=32, G=8, epochs=2, lr=5e-4, beta=0.02, clip=0.2, seed=0,
             verbose=True, start_model=None, ref_model=None):
    common.set_seed(seed)
    policy = start_model if start_model is not None else common.get_base_model()
    ref = copy.deepcopy(ref_model if ref_model is not None else policy).eval()     # frozen reference
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []
    for it in range(iters):
        # ---------------- 1. ROLLOUT: G samples per prompt (repeat each prompt G times)
        prompts, _, _ = make_dataset(prompts_per_iter, 0.0, seed=50_000 * (seed + 1) + it)
        prompts_g = prompts.repeat_interleave(G, dim=0)                           # [P*G, 7]
        with torch.no_grad():
            resp = generate(policy, prompts_g, RESP_LEN, temperature=1.0)
            seq = torch.cat([prompts_g, resp], dim=1)
            old_lp = token_logprobs(policy, seq, PROMPT_LEN)                      # [P*G, 3] log pi_old
            ref_lp = token_logprobs(ref, seq, PROMPT_LEN)                         # log pi_ref
            reward = reward_exact(prompts_g, resp)                                # verifiable reward in {0,1}
            adv, informative = group_advantages(reward, G)                        # group-relative advantage
        adv_tok = adv.unsqueeze(1).expand(-1, RESP_LEN)                           # same advantage for EVERY token of an answer
        # ---------------- 2. UPDATE (a couple of epochs on this batch)
        for _ in range(epochs):
            new_lp = token_logprobs(policy, seq, PROMPT_LEN)
            ratio = (new_lp - old_lp).exp()
            surrogate = torch.min(ratio * adv_tok, ratio.clamp(1 - clip, 1 + clip) * adv_tok)
            # k3 KL estimator: exp(ref-new) - (ref-new) - 1  (>= 0, unbiased, low variance)
            d = ref_lp - new_lp
            kl = d.exp() - d - 1
            loss = -(surrogate - beta * kl).mean()                                # mean over answers and tokens
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        s = dict(it=it, reward=reward.mean().item(), informative=informative.float().mean().item(), kl=kl.mean().item() * RESP_LEN)
        hist.append(s)
        if verbose and (it % 10 == 0 or it == iters - 1):
            print(f"  it {it:3d} | mean reward {s['reward']:.3f} | groups with signal {s['informative']:.2f} | KL(k3, measured after the update) {s['kl']:.3f}")
    return policy, hist


if __name__ == "__main__":
    print("GRPO, G=8 answers per prompt, verifiable reward:")
    pol, _ = run_grpo()
    print(f"  final sampled accuracy {sample_accuracy(pol):.3f} (base about 0.61)\n")

    print("Effect of GROUP SIZE (more samples = better baseline and more chance a group has both right and wrong answers):")
    for G in (2, 4, 16):
        p, h = run_grpo(iters=25, G=G, verbose=False, prompts_per_iter=max(8, 256 // G))
        print(f"  G={G:2d}  sampled accuracy {sample_accuracy(p):.3f}  (same ~256 samples per iteration)")
    print("  HONEST NOTE: on this easy toy all three land close together (differences are within run-to-run noise). In theory larger G")
    print("  gives a better baseline and more chance of a mixed group, but with a fixed sample budget it means fewer different prompts.")

"""
ANSWERS
Q: What is GRPO?  PPO-style clipped policy gradient where the advantage is the reward z-scored within a group of G answers to the same
   prompt; no critic, so about half the memory of PPO.
Q: Why is the group mean a valid baseline?  It does not depend on the particular answer being scored (to first order), so it reduces
   variance without biasing the gradient; dividing by std makes the step size scale-free.
Q: When does a prompt give no signal?  All G rewards equal (all correct or all wrong): std=0 -> advantage 0. Too-easy and too-hard prompts
   are wasted; curricula / dynamic filtering (DAPO) address it.
Q: Why a KL term?  Keep the policy near the reference so outputs stay fluent and the policy cannot drift into reward hacks.
   (Some recent recipes drop it for verifiable rewards.)
Q: Known length bias?  Dividing a sequence's loss by its length and the std-normalisation can bias toward long wrong answers or easy prompts;
   Dr.GRPO removes these terms.
Q: GRPO vs DPO?  GRPO is ONLINE (samples from the current policy, gets exact rewards) and can discover better answers; DPO is offline on
   fixed pairs.
Q: Where do the rewards come from?  A verifier (exact match, unit tests, math checker) - RLVR - or a rubric-based judge; learned reward models
   can be hacked, checkers much less so.
"""
