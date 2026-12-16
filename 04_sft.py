"""
04_sft.py  --  Supervised fine-tuning (SFT) end to end: masking, LR schedule, clipping, accumulation, evaluation.

Run:  python 04_sft.py
Story: the "pretrained" base model learned from a NOISY corpus (30% wrong sums). SFT shows it a small CLEAN set of
(prompt, ideal response) pairs and trains ONLY on the response tokens.
"""
import math
import torch
import torch.nn.functional as F
import common
from common import PROMPT_LEN, VOCAB_SIZE, make_dataset, sample_accuracy

common.set_seed(0)
model = common.get_base_model()                           # starting point = pretrained model (cached after first run)
print(f"BASE   greedy acc {common.accuracy(model):.3f}   sampled(T=1) acc {sample_accuracy(model):.3f}\n")


# ---------------------------------------------------------------------------- the SFT loss
def sft_loss(model, prompts, responses):
    """
    SFT loss = next-token cross-entropy on RESPONSE tokens only.
        L = -(1/|R|) * sum over response positions t of log p(y_t | prompt, y_<t)
    """
    seq = torch.cat([prompts, responses], dim=1)         # WHAT: full training sequence [B,10]. WHY: model reads prompt+answer.
    logits = model(seq[:, :-1])                           # WHAT: logits at position t predict token t+1 (teacher forcing:
                                                          #   the TRUE previous tokens are inputs). EFFECT: one pass = 9 training signals.
    targets = seq[:, 1:]                                  # WHAT: the tokens to predict, shifted left by one.
    loss_per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none")
    loss_per_tok = loss_per_tok.view(targets.shape)       # back to [B,9] so we can mask by position
    mask = torch.zeros_like(loss_per_tok)                 # WHAT: 1 where the target is a RESPONSE token.
    mask[:, PROMPT_LEN - 1:] = 1.0                        # WHY: do not train the model to WRITE prompts, only to ANSWER them.
                                                          # EFFECT: gradients come only from the answer; prompt tokens still
                                                          #   influence the answer through attention (they are inputs).
    return (loss_per_tok * mask).sum() / mask.sum()       # average over response tokens only


def cosine_lr(step, total, peak, warmup=20):
    """Linear warmup then cosine decay to 10% of peak.
    WHY warmup: Adam's variance estimates are unreliable at step 0, big early steps can wreck the model.
    WHY decay: small steps at the end settle into a minimum instead of bouncing around it."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------- data: small CLEAN set + validation
P, R, _ = make_dataset(400, p_wrong=0.0, seed=7)          # 400 clean demonstrations (small, high quality: LIMA idea)
Pv, Rv, _ = make_dataset(400, p_wrong=0.0, seed=8)        # held-out clean validation set (never trained on)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)   # AdamW = Adam + DECOUPLED weight decay
total_steps, accum, bs = 300, 2, 32                       # accum=2 -> effective batch 64
print("SFT training  (step | lr | train loss | val loss | sampled acc)")
for step in range(total_steps):
    lr = cosine_lr(step, total_steps, 1e-3)
    for g in opt.param_groups:
        g["lr"] = lr                                      # WHAT: set this step's learning rate. EFFECT: schedule shape above.
    opt.zero_grad()
    for _ in range(accum):                                # GRADIENT ACCUMULATION: simulate a bigger batch with less memory
        idx = torch.randint(0, len(P), (bs,))
        loss = sft_loss(model, P[idx], R[idx]) / accum    # divide so the summed gradient equals the average gradient
        loss.backward()                                   # gradients ADD up in .grad across the accum micro-batches
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # clip global grad norm to 1: a bad batch
                                                          #   cannot throw the weights far (guards against loss spikes)
    opt.step()                                            # WHAT: update weights with Adam. EFFECT: this is the learning.
    if step % 60 == 0 or step == total_steps - 1:
        with torch.no_grad():
            vl = sft_loss(model, Pv, Rv).item()           # validation loss: rising val loss with falling train loss = overfitting
        print(f"  {step:4d} | {lr:.5f} | {loss.item() * accum:.3f} | {vl:.3f} | {sample_accuracy(model, 500):.3f}   (grad norm {gnorm:.2f})")

print(f"\nAFTER SFT  greedy acc {common.accuracy(model):.3f}   sampled(T=1) acc {sample_accuracy(model):.3f}")
torch.save(model.state_dict(), "ckpt_sft.pt")             # other scripts (RL, LoRA) can start from this

# ---------------------------------------------------------------------------- why the END token matters
with torch.no_grad():
    prompts, _, _ = make_dataset(200, 0.0, 99)
    seq = torch.cat([prompts, common.correct_response(prompts)[:, :2]], dim=1)   # prompt + 2 answer digits
    p_eos = model(seq)[:, -1].softmax(-1)[:, common.EOS].mean().item()
print(f"P(<eos> right after the two digits) = {p_eos:.3f}  -> the model learned WHEN TO STOP because <eos> was in the targets.")
print("If the end token were missing from training targets this would stay near 0 and generation would never stop.")

# ---------------------------------------------------------------------------- fine-tuning too hard: forgetting / overfit
print("\nOVERFIT DEMO: continue training on only 16 examples for 300 steps at high LR")
over = common.get_base_model()
opt = torch.optim.AdamW(over.parameters(), lr=3e-3)
for _ in range(300):
    loss = sft_loss(over, P[:16], R[:16]); opt.zero_grad(); loss.backward(); opt.step()
print(f"  train loss {loss.item():.4f} (memorised) | val loss {sft_loss(over, Pv, Rv).item():.3f} | sampled acc {sample_accuracy(over, 500):.3f}")
print("  Tiny data + big LR + many epochs = memorisation; use more data, fewer epochs, lower LR, or LoRA.")

"""
ANSWERS
Q: Why mask the prompt?  We want the model to learn to produce answers, not to predict the question. Masked tokens give
   no loss, but they remain as context so the answer still depends on them.
Q: What is teacher forcing?  Feeding the TRUE previous tokens during training, so all positions train in parallel in one pass.
Q: Why is training parallel but generation sequential?  Training knows every token already; generation needs each output as the next input.
Q: What LR for SFT?  Small (about 1e-5 for full fine-tuning of big models, 1e-4 for LoRA), 1-3 epochs, warmup + cosine decay.
Q: Why gradient accumulation?  Larger effective batch without more memory: sum gradients of several micro-batches, then step once.
Q: Why clip gradients?  A single bad batch yields a huge gradient; clipping bounds the update, preventing loss spikes.
Q: Loss goes to ~0 very fast?  Leakage, duplicates, or tiny dataset; check val loss and data overlap.
Q: Good loss but bad chat?  Chat template / end-token mismatch between training and inference.
Q: Catastrophic forgetting fix?  Lower LR, mix in general data, fewer epochs, LoRA, regularise towards the base model.
"""
