"""
common.py  --  shared toy world used by every script in this folder.

THE TOY TASK
    Prompt   :  "<bos>07+23="      (7 tokens, fixed length)
    Response :  "30<eos>"          (3 tokens, fixed length)
    i.e. 2-digit addition with operands in [0, 50).

WHY A TOY TASK?
    * A tiny transformer (about 100k parameters) trains on a laptop CPU in seconds.
    * The answer is CHECKABLE by code, so it doubles as a verifiable reward for RL (RLVR).
    * Fixed lengths remove padding / variable-length bookkeeping, so the scripts show the
      ideas (KV cache, PPO, GRPO ...) without noise. Real systems add padding and masks.

NOISY "PRETRAINING" DATA
    Real pretraining text contains mistakes. We imitate that: 30% of training equations
    have a WRONG sum. The pretrained model therefore learns "usually right, sometimes wrong".
    RL with a verifiable reward (correct = 1) can then SHARPEN it towards the right answer.
"""
import os
import random
import torch

# ---------------------------------------------------------------- tokenizer
# WHAT: the vocabulary, one token per character. WHY: character-level keeps the demo simple
# (see 00_bpe_tokenizer.py for the real subword idea). EFFECT: vocab size 15 -> tiny embedding table.
TOKENS = ["<pad>", "<bos>", "<eos>"] + list("0123456789") + ["+", "="]
stoi = {t: i for i, t in enumerate(TOKENS)}      # token string -> integer id
itos = {i: t for t, i in stoi.items()}            # integer id -> token string
PAD, BOS, EOS = stoi["<pad>"], stoi["<bos>"], stoi["<eos>"]
VOCAB_SIZE = len(TOKENS)
PROMPT_LEN, RESP_LEN = 7, 3                       # fixed lengths (see docstring)
SEQ_LEN = PROMPT_LEN + RESP_LEN                   # 10 tokens per full example
N_MAX = 50                                        # operands are in [0, 50)


def set_seed(seed: int = 0):
    """WHAT: fix every random number generator. WHY: reproducible runs, so you can debug.
    EFFECT: none on the model's maths, only on which random numbers are drawn."""
    random.seed(seed)
    torch.manual_seed(seed)


def decode(ids):
    """WHAT: ids -> readable string. WHY: print and inspect model outputs."""
    return "".join(itos[int(i)] for i in ids if int(i) != PAD)


def encode_prompt(a: int, b: int):
    """WHAT: build the 7 prompt tokens for a+b. Layout: <bos> d d + d d =."""
    s = f"{a:02d}+{b:02d}="
    return [BOS] + [stoi[c] for c in s]


def encode_answer(total: int):
    """WHAT: build the 3 response tokens: two digits then <eos>."""
    return [stoi[c] for c in f"{total:02d}"] + [EOS]


def make_dataset(n: int, p_wrong: float = 0.0, seed: int = 0):
    """
    Create n examples.
    returns prompts [n,7], responses [n,3] (possibly wrong), correct [n,3] (always right).
    p_wrong: probability that the stored response is a wrong sum (noisy corpus).
    """
    rng = random.Random(seed)
    P, R, C = [], [], []
    for _ in range(n):
        a, b = rng.randrange(N_MAX), rng.randrange(N_MAX)
        true = a + b
        shown = true
        if rng.random() < p_wrong:                 # corrupt the label with some probability
            while shown == true:                   # pick any different sum in the valid range
                shown = rng.randrange(0, 2 * N_MAX - 1)
        P.append(encode_prompt(a, b))
        R.append(encode_answer(shown))
        C.append(encode_answer(true))
    return torch.tensor(P), torch.tensor(R), torch.tensor(C)


def correct_response(prompts):
    """
    WHAT: compute the right 3-token answer from prompt tokens (this IS the verifier).
    WHY: RL needs a reward the model cannot fool; here the checker is exact arithmetic.
    """
    d = prompts - 3                                # digit tokens start at id 3, so id-3 = digit value
    a = d[:, 1] * 10 + d[:, 2]                     # first operand from its two digits
    b = d[:, 4] * 10 + d[:, 5]                     # second operand (index 3 is the '+' token)
    total = a + b
    tens, ones = total // 10, total % 10
    eos = torch.full_like(tens, EOS)
    return torch.stack([tens + 3, ones + 3, eos], dim=1)


def reward_exact(prompts, responses):
    """WHAT: reward 1.0 if the response equals the correct answer exactly, else 0.0.
    EFFECT: this is the ONLY learning signal in RLVR / GRPO runs."""
    return (responses == correct_response(prompts)).all(dim=1).float()


@torch.no_grad()
def accuracy(model, n=500, seed=123):
    """Greedy-decode n fresh prompts and report exact-match accuracy of the model."""
    from tiny_gpt import generate
    prompts, _, _ = make_dataset(n, 0.0, seed)
    out = generate(model, prompts, RESP_LEN, temperature=0.0)
    return reward_exact(prompts, out).mean().item()


# ---------------------------------------------------------------- base model
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_base.pt")


def get_base_model(steps: int = 2500, force: bool = False):
    """
    WHAT: return a "pretrained" model, training it once and caching it on disk.
    WHY: every RL / LoRA / eval script needs the same starting model.
    HOW: plain next-token loss over the WHOLE sequence on the NOISY corpus (30% wrong sums).
    """
    from tiny_gpt import TinyGPT, Config
    set_seed(0)
    model = TinyGPT(Config(vocab_size=VOCAB_SIZE))
    if os.path.exists(CKPT) and not force:
        model.load_state_dict(torch.load(CKPT))
        return model
    P, R, _ = make_dataset(20000, p_wrong=0.30, seed=1)
    data = torch.cat([P, R], dim=1)                # full sequences [N,10]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for step in range(steps):
        idx = torch.randint(0, len(data), (128,))  # random minibatch
        x = data[idx]
        logits = model(x[:, :-1])                  # predict token t+1 from tokens <= t
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"  [pretrain] step {step:5d}  loss {loss.item():.3f}")
    torch.save(model.state_dict(), CKPT)
    return model


@torch.no_grad()
def sample_accuracy(model, n=1000, seed=321, temperature=1.0):
    """
    Accuracy when SAMPLING at temperature 1 (what RL actually optimises: the expected reward
    of the stochastic policy). Greedy accuracy can be high while sampled accuracy is low,
    because the noisy corpus taught the model a spread-out distribution over answers.
    """
    from tiny_gpt import generate
    prompts, _, _ = make_dataset(n, 0.0, seed)
    out = generate(model, prompts, RESP_LEN, temperature=temperature)
    return reward_exact(prompts, out).mean().item()
