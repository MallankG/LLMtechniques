"""
00_bpe_tokenizer.py  --  Byte-Pair Encoding from scratch (training, encoding, decoding).

Run:  python 00_bpe_tokenizer.py
Idea: start from bytes, repeatedly merge the MOST FREQUENT adjacent pair into a new token.
Frequent strings become single tokens, rare strings stay as pieces, nothing is ever "unknown".
"""
from collections import Counter


def get_pair_counts(seqs):
    """WHAT: count every adjacent pair across all words (weighted by word frequency).
    WHY: the most frequent pair is the best merge. EFFECT: decides which strings become tokens."""
    c = Counter()
    for seq, freq in seqs.items():
        for a, b in zip(seq, seq[1:]):
            c[(a, b)] += freq
    return c


def merge_pair(seqs, pair, new_tok):
    """WHAT: replace every occurrence of `pair` by the single token `new_tok`."""
    out = {}
    for seq, freq in seqs.items():
        s, i = [], 0
        while i < len(seq):
            if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                s.append(new_tok); i += 2          # merged: consumed two symbols
            else:
                s.append(seq[i]); i += 1
        out[tuple(s)] = freq
    return out


def train_bpe(text, n_merges):
    words = Counter(text.split())                                  # word -> frequency
    seqs = {tuple(bytes([b]) for b in w.encode("utf-8")): f for w, f in words.items()}  # word -> tuple of single bytes
    # BYTE-LEVEL start: every string is a sequence of bytes, so ANY text can be encoded (no <unk>).
    merges = []                                                    # ordered list: the merge ORDER is the tokenizer
    for _ in range(n_merges):
        counts = get_pair_counts(seqs)
        if not counts:
            break
        best = counts.most_common(1)[0][0]                         # most frequent adjacent pair
        merges.append(best)
        seqs = merge_pair(seqs, best, best[0] + best[1])           # new token = concatenation of the two
    return merges


def encode(word, merges):
    """Apply the learned merges IN ORDER. Order matters: earlier merges are more frequent patterns."""
    seq = tuple(bytes([b]) for b in word.encode("utf-8"))
    for pair in merges:
        seq = merge_pair({seq: 1}, pair, pair[0] + pair[1]).popitem()[0]
    return list(seq)


corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
merges = train_bpe(corpus, 12)
print("learned merges (in order):")
for i, (a, b) in enumerate(merges):
    print(f"  {i:2d}: {a.decode()!r} + {b.decode()!r} -> {(a + b).decode()!r}")
print("\nencode 'lowest'  :", [t.decode() for t in encode("lowest", merges)], " (never seen as a word, still representable)")
print("encode 'newest'  :", [t.decode() for t in encode("newest", merges)])
print("encode 'zzz'     :", [t.decode() for t in encode("zzz", merges)], " (unseen letters stay as bytes: no unknown token)")

"""
ANSWERS
Q: Why subwords?  Words -> unknown tokens + huge vocab. Characters -> very long sequences. Subwords balance both.
Q: Why byte-level? Every string is representable, so there is no <unk>.
Q: Effect of vocab size? Bigger: shorter sequences (cheaper attention), bigger embedding/output matrices
   (V*d params), more rare under-trained tokens. Smaller: longer sequences, more compute per text.
Q: Why do LLMs miscount letters? They see tokens like 'straw'+'berry', not individual characters.
Q: Why poor performance on Hindi/Arabic? A tokenizer trained mostly on English splits those scripts into many
   byte pieces (high 'fertility' = tokens per word): long sequences, weak per-token information, less context.
   Fix: add tokens for the language, resize embeddings, continue pretraining.
"""
