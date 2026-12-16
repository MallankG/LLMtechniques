"""
tiny_gpt.py  --  a complete decoder-only transformer in about 150 lines.

Everything an interviewer asks about is here, each in a few lines:
    RMSNorm            normalisation (cheaper than LayerNorm, no mean subtraction)
    RoPE               rotary positional encoding applied to queries and keys
    GQA                grouped-query attention (fewer K/V heads than Q heads)
    KV cache           reuse of past keys/values while generating
    causal mask        a token cannot look at the future
    SwiGLU FFN         gated feed-forward network
    pre-norm residual  x = x + f(norm(x))
    weight tying       output matrix shares the embedding matrix

Shapes: B = batch, T = tokens now, S = tokens in cache + now, H = query heads,
        Hk = key/value heads, D = head size, C = model width (d_model).
"""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 15
    d_model: int = 64          # C: width of the residual stream
    n_layers: int = 2          # L: number of transformer blocks
    n_heads: int = 4           # H: query heads
    n_kv_heads: int = 2        # Hk: key/value heads (GQA when Hk < H)
    max_len: int = 64          # longest sequence the RoPE table covers
    ffn_hidden: int = 128      # width inside the FFN
    rope_base: float = 10000.0 # theta base of RoPE frequencies


class RMSNorm(nn.Module):
    """y = x / rms(x) * g.   WHY: keeps activation scale steady so deep stacks train.
    EFFECT: fewer ops than LayerNorm (no mean, no bias) with similar quality."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))     # learned per-channel gain
        self.eps = eps                             # avoids division by zero

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()  # 1/sqrt(mean(x^2)+eps)
        return x * rms * self.g


def rope_tables(head_dim, max_len, base=10000.0, scale=1.0):
    """
    Precompute cos/sin of the rotation angle  pos * theta_i  for every position and pair i.
    theta_i = base^(-2i/D): early pairs rotate fast (local detail), late pairs slowly (long range).
    scale > 1 implements position INTERPOLATION (positions are divided by scale) for longer context.
    """
    i = torch.arange(0, head_dim, 2).float()                    # pair indices 0,2,4,...
    theta = base ** (-i / head_dim)                             # [D/2] frequencies
    pos = torch.arange(max_len).float() / scale                 # [max_len] (optionally compressed)
    ang = torch.outer(pos, theta)                               # [max_len, D/2] angle = m * theta_i
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """
    Rotate each (x1, x2) pair by its angle.  x: [B, heads, T, D]; cos/sin: [T, D/2].
    [x1']   [cos -sin][x1]
    [x2'] = [sin  cos][x2]
    WHY: the dot product of a rotated query (pos m) and rotated key (pos n) depends only on m-n,
    so attention sees RELATIVE position with zero learned parameters.
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]                              # split the head into two halves
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.H, self.Hk = cfg.n_heads, cfg.n_kv_heads
        self.D = cfg.d_model // cfg.n_heads                      # head size
        self.wq = nn.Linear(cfg.d_model, self.H * self.D, bias=False)   # queries: what I look for
        self.wk = nn.Linear(cfg.d_model, self.Hk * self.D, bias=False)  # keys: what I offer
        self.wv = nn.Linear(cfg.d_model, self.Hk * self.D, bias=False)  # values: what I send
        self.wo = nn.Linear(self.H * self.D, cfg.d_model, bias=False)   # mixes the heads back

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        # project and split into heads: [B,T,H*D] -> [B,H,T,D]
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.wk(x).view(B, T, self.Hk, self.D).transpose(1, 2)
        v = self.wv(x).view(B, T, self.Hk, self.D).transpose(1, 2)

        start = 0 if cache is None or "k" not in cache else cache["k"].shape[2]  # tokens already cached
        q = apply_rope(q, cos[start:start + T], sin[start:start + T])  # rotate by ABSOLUTE position
        k = apply_rope(k, cos[start:start + T], sin[start:start + T])  # keys rotated once, stored rotated

        if cache is not None:                                    # KV CACHE: append new k,v to stored ones
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v                        # remember for the next step
        S = k.shape[2]                                           # total keys = cached + new

        rep = self.H // self.Hk                                  # GQA: each K/V head serves `rep` query heads
        k = k.repeat_interleave(rep, dim=1)                      # [B,H,S,D]
        v = v.repeat_interleave(rep, dim=1)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.D)     # [B,H,T,S]; /sqrt(D) keeps variance ~1
        # causal mask: query i (absolute position start+i) may see keys j <= start+i
        qi = torch.arange(start, start + T).unsqueeze(1)         # [T,1]
        kj = torch.arange(S).unsqueeze(0)                        # [1,S]
        scores = scores.masked_fill(kj > qi, float("-inf"))      # -inf BEFORE softmax -> weight exactly 0
        w = scores.softmax(dim=-1)                               # each row sums to 1
        out = (w @ v).transpose(1, 2).reshape(B, T, self.H * self.D)  # weighted average of values
        return self.wo(out)


class SwiGLU(nn.Module):
    """FFN(x) = W2( silu(W1 x) * W3 x ).  The silu branch GATES the linear branch per channel."""
    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn, self.ffn = Attention(cfg), SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)   # pre-norm + residual: tokens exchange information
        x = x + self.ffn(self.n2(x))                      # pre-norm + residual: per-token transformation
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)       # token id -> vector
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight                          # weight tying: saves V*d params
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_len, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)            # tables are not trained
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):                  # small normal init keeps logits modest
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def new_cache(self):
        return [dict() for _ in self.blocks]                          # one empty {k,v} store per layer

    def features(self, ids, cache=None):
        """Final hidden states [B,T,C] (after the last norm). Reward models and value heads read these."""
        x = self.embed(ids)                                           # [B,T,C]
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.cos, self.sin, None if cache is None else cache[i])
        return self.norm(x)

    def forward(self, ids, cache=None):
        return self.head(self.features(ids, cache))                   # logits [B,T,V]


@torch.no_grad()
def generate(model, prompts, n_new, temperature=1.0, top_k=None, use_cache=True):
    """
    Autoregressive generation of n_new tokens.
    temperature 0 -> greedy (argmax). >0 -> sample from softmax(logits/T).
    use_cache=True : PREFILL the prompt once, then feed ONE token per step (O(n) per step).
    use_cache=False: recompute the whole sequence every step (O(n^2) per step) - same answers, slower.
    """
    ids = prompts.clone()
    cache = model.new_cache() if use_cache else None
    inp = ids                                                        # first pass = whole prompt (prefill)
    for _ in range(n_new):
        logits = model(inp, cache)[:, -1, :] if use_cache else model(ids)[:, -1, :]
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)                    # greedy
        else:
            logits = logits / temperature                            # <1 sharpens, >1 flattens
            if top_k is not None:                                    # keep only k best tokens
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1)           # sample one token
        ids = torch.cat([ids, nxt], dim=1)
        inp = nxt                                                    # decode step: only the new token
    return ids[:, prompts.shape[1]:]                                 # return just the response


def token_logprobs(model, seq, resp_start):
    """
    log pi(token | prefix) for every RESPONSE token, in one forward pass (teacher forcing).
    seq: [B, T] full sequence (prompt+response). Returns [B, T-resp_start].
    Used by PPO / DPO / GRPO to compare new vs old vs reference policies.
    """
    logits = model(seq[:, :-1])                                      # position t predicts token t+1
    lp = logits.log_softmax(-1)                                      # log-probabilities over vocab
    tgt = seq[:, 1:].unsqueeze(-1)                                   # the tokens that actually occurred
    lp = lp.gather(-1, tgt).squeeze(-1)                              # pick log p(actual token)
    return lp[:, resp_start - 1:]                                    # keep response positions only
