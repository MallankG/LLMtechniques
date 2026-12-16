"""
16_rag_retrieval.py  --  Retrieval-Augmented Generation: the retrieval half, built from scratch.

Run:  python 16_rag_retrieval.py       (numpy-free, only torch for the dense part)
RAG = retrieve the k most relevant chunks for a question, paste them into the prompt, let the LLM answer from them.
Quality is capped by retrieval: if the right chunk is not in the top-k, the generator cannot use it.
Sections
  1  chunking (fixed windows with overlap) and why chunk size matters
  2  BM25 sparse retrieval (lexical)            3  dense retrieval (cosine similarity of embeddings)
  4  hybrid fusion with Reciprocal Rank Fusion  5  metrics: recall@k, MRR, nDCG
  6  failure modes: lexical gap, hubness, lost-in-the-middle, and what a reranker adds
"""
import math
import random
import re
from collections import Counter, defaultdict
import torch

random.seed(0)
torch.manual_seed(0)

# ---------------------------------------------------------------------------------------------------------------------
# A tiny corpus (each doc is one "chunk"). Queries are written so some share WORDS with the answer chunk (BM25 wins) and
# some only share MEANING (dense wins) - the reason hybrid retrieval exists.
# ---------------------------------------------------------------------------------------------------------------------
DOCS = {
    "kv":     "The KV cache stores attention keys and values of past tokens so decoding does not recompute them at every step.",
    "rope":   "Rotary position embeddings rotate query and key vectors by an angle proportional to position, encoding relative distance.",
    "lora":   "LoRA freezes the pretrained weights and trains two small low rank matrices whose product is added to the layer output.",
    "qlora":  "QLoRA keeps the base model in four bit NormalFloat precision and trains LoRA adapters on top with paged optimizers.",
    "ppo":    "PPO clips the probability ratio between the new and old policy so a single update cannot move the policy too far.",
    "dpo":    "DPO optimizes the policy directly on preference pairs, using the log ratio against a frozen reference model, with no reward model.",
    "grpo":   "GRPO samples a group of answers per prompt and normalizes each reward by the group mean and standard deviation, so no critic is needed.",
    "moe":    "A mixture of experts router sends each token to a few expert feed forward networks, adding parameters without adding compute per token.",
    "flash":  "FlashAttention tiles the computation and uses an online softmax so the full attention matrix is never written to slow GPU memory.",
    "quant":  "Quantization stores weights in fewer bits such as int8 or int4, reducing memory and the bytes streamed during decoding.",
    "spec":   "Speculative decoding lets a small draft model propose several tokens that the large model verifies in a single forward pass.",
    "bm25":   "BM25 ranks documents by term frequency and inverse document frequency with length normalization, a classic lexical search method.",
    "paged":  "PagedAttention stores the KV cache in fixed size blocks allocated on demand, which removes memory fragmentation in serving.",
    "tok":    "Byte pair encoding builds a subword vocabulary by repeatedly merging the most frequent adjacent pair of symbols.",
}
# (query, id of the relevant doc).  Comments say which retriever should find it and why.
QUERIES = [
    ("how does the KV cache avoid recompute during decoding", "kv"),                          # shares many words -> lexical wins
    ("what is a low rank adapter fine tuning", "lora"),                                      # words overlap
    ("ppo clipping ratio", "ppo"),
    ("method that needs no critic network and uses groups of samples", "grpo"),              # paraphrase of GRPO doc
    ("train the policy straight from chosen versus rejected responses", "dpo"),              # meaning only: no shared keywords
    ("speed up generation with a cheaper helper model", "spec"),                             # meaning only
    ("reduce the memory used by model numbers by using fewer bits", "quant"),                # meaning only
    ("why is the whole attention matrix never stored in HBM", "flash"),
    ("how to split words into subword units", "tok"),                                        # meaning ~ BPE
    ("avoid wasted gpu memory when serving many requests", "paged"),
]


# =====================================================================================================================
# 1. CHUNKING
# =====================================================================================================================
def chunk_words(text, size=40, overlap=10):
    """
    Slide a window of `size` words with `overlap` shared words.
    WHY overlap: a fact that straddles a boundary still appears whole in one chunk.
    TRADE-OFF: small chunks = precise retrieval but lose context (and more of them to index); big chunks = more context but diluted
    embeddings, more tokens spent in the prompt, and more chance of mixing topics. Better systems chunk on STRUCTURE (headings,
    paragraphs, code functions) and often attach the parent section title as metadata.
    """
    w = text.split()
    step = size - overlap
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - overlap), step)]


long_text = " ".join(DOCS.values())
for size, ov in ((20, 5), (40, 10), (80, 20)):
    ch = chunk_words(long_text, size, ov)
    print(f"chunk size {size:3d} words, overlap {ov:2d} -> {len(ch):2d} chunks (avg {sum(len(c.split()) for c in ch) / len(ch):.0f} words)")
print()


# =====================================================================================================================
# 2. BM25
# =====================================================================================================================
def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


STOP = set("the a an of to and in is are it its so by on for with that this be as at or from how what why".split())


class BM25:
    """
    score(q, d) = sum over query terms t of   IDF(t) * ( f(t,d) * (k1+1) ) / ( f(t,d) + k1 * (1 - b + b * |d|/avgdl) )
      IDF(t) = ln( (N - n_t + 0.5)/(n_t + 0.5) + 1 )        rare words count more than common ones
      k1 (~1.2): how quickly repeated occurrences saturate (the 5th "cache" adds much less than the 1st)
      b  (~0.75): strength of document-length normalisation (long docs mention words by chance)
    EFFECT: exact-keyword matching - great for names, IDs, rare terms, code symbols; blind to synonyms ("fewer bits" vs "quantization").
    """

    def __init__(self, docs, k1=1.2, b=0.75):
        self.ids = list(docs)
        self.toks = {i: [t for t in tokenize(docs[i]) if t not in STOP] for i in self.ids}
        self.tf = {i: Counter(self.toks[i]) for i in self.ids}
        self.N = len(self.ids)
        self.avgdl = sum(len(t) for t in self.toks.values()) / self.N
        df = Counter(t for i in self.ids for t in set(self.toks[i]))
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        out = {}
        for i in self.ids:
            s, dl = 0.0, len(self.toks[i])
            for t in set(tokenize(q)) - STOP:
                f = self.tf[i].get(t, 0)
                if f:
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


def rank(scores):
    return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])]


bm25 = BM25(DOCS)

# =====================================================================================================================
# 3. DENSE RETRIEVAL.  A real system uses a trained embedding model (a bi-encoder: text -> vector, trained contrastively so
#    matching pairs are close).  We have no pretrained model offline, so we build a SMALL, HONEST stand-in: latent-semantic
#    embeddings via SVD of the TF-IDF matrix over a larger background text.  It captures co-occurrence ("fewer bits" ~ "int4")
#    only to the extent the corpus teaches it, so expect it to be weaker than a real embedding model.
# =====================================================================================================================
BACKGROUND = list(DOCS.values()) + [
    "fewer bits per number means smaller models and less memory traffic, which is quantization",
    "a draft helper model that is cheaper proposes tokens and the big model checks them, speculative generation is faster",
    "training on chosen versus rejected responses directly is preference optimization without a reward model or critic",
    "groups of samples per prompt with no critic network is group relative optimization",
    "splitting words into subword units is tokenization such as byte pair encoding",
    "wasted gpu memory when serving many requests is fragmentation, fixed blocks and paging fix it",
    "low rank adapter fine tuning trains small matrices instead of all weights",
    "the attention matrix is never stored in high bandwidth memory because tiles and online softmax are used",
]
vocab = sorted({t for d in BACKGROUND for t in tokenize(d) if t not in STOP})
vidx = {t: i for i, t in enumerate(vocab)}
dfv = Counter(t for d in BACKGROUND for t in set(tokenize(d)) if t not in STOP)


def tfidf(text):
    v = torch.zeros(len(vocab))
    for t, c in Counter(tokenize(text)).items():
        if t in vidx:
            v[vidx[t]] = (1 + math.log(c)) * math.log(len(BACKGROUND) / dfv[t])
    return v


M = torch.stack([tfidf(d) for d in BACKGROUND])                      # [docs, vocab]
U, S, Vt = torch.linalg.svd(M, full_matrices=False)
K = 12
proj = Vt[:K].T                                                      # [vocab, K]  projection to a K-dim "semantic" space


def embed(text):
    """text -> unit vector in the K-dim space. Normalising makes the dot product equal COSINE similarity (angle, not length)."""
    v = tfidf(text) @ proj
    return v / (v.norm() + 1e-9)


doc_ids = list(DOCS)
E = torch.stack([embed(DOCS[i]) for i in doc_ids])                   # [N, K] document embeddings, computed once (the "index")


def dense_scores(q):
    sims = E @ embed(q)                                              # cosine similarity to every doc (a vector DB does this with ANN)
    return {i: s.item() for i, s in zip(doc_ids, sims)}


# =====================================================================================================================
# 4. RECIPROCAL RANK FUSION
# =====================================================================================================================
def rrf(rank_lists, k=60):
    """
    score(d) = sum over retrievers of 1 / (k + rank_r(d)).   Uses RANKS only, so no need to normalise BM25 scores (unbounded) against
    cosine (in [-1,1]).  k=60 flattens the head so no single retriever dominates.  The standard way to build hybrid search.
    """
    s = defaultdict(float)
    for rl in rank_lists:
        for r, d in enumerate(rl, 1):
            s[d] += 1.0 / (k + r)
    return rank(s)


# =====================================================================================================================
# 5. METRICS  (single relevant doc per query here, so these are simple; they generalise to many relevant docs)
# =====================================================================================================================
def recall_at_k(ranked, rel, k):
    """Fraction of relevant docs that appear in the top k. For one relevant doc: 1 if it is in the top k else 0. This is what RAG needs: is the evidence IN the prompt?"""
    return float(rel in ranked[:k])


def mrr(ranked, rel):
    """Reciprocal rank of the first relevant doc: 1/rank. Averaged over queries = Mean Reciprocal Rank. Rewards putting the answer FIRST."""
    return 1.0 / (ranked.index(rel) + 1)


def ndcg_at_k(ranked, rel_gain, k):
    """
    nDCG@k = DCG/IDCG,  DCG = sum_i gain_i / log2(i+1) (rank i from 1).  Handles GRADED relevance and discounts lower ranks;
    divides by the best possible ordering so scores are in [0,1].
    """
    dcg = sum(rel_gain.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel_gain.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def evaluate(fn, name):
    r1 = r3 = m = n = 0.0
    for q, rel in QUERIES:
        ranked = fn(q)
        r1 += recall_at_k(ranked, rel, 1)
        r3 += recall_at_k(ranked, rel, 3)
        m += mrr(ranked, rel)
        n += ndcg_at_k(ranked, {rel: 1}, 5)
    N = len(QUERIES)
    print(f"{name:22s} recall@1 {r1 / N:.2f}   recall@3 {r3 / N:.2f}   MRR {m / N:.2f}   nDCG@5 {n / N:.2f}")


print("=" * 100, "\nretrieval quality on 10 queries (5 keyword-ish, 5 paraphrase-only)\n" + "=" * 100)
evaluate(lambda q: rank(bm25.scores(q)), "BM25 (lexical)")
evaluate(lambda q: rank(dense_scores(q)), "dense (LSA stand-in)")
evaluate(lambda q: rrf([rank(bm25.scores(q)), rank(dense_scores(q))]), "hybrid RRF")

print("\nper-query rank of the correct chunk (lower is better):")
print(f"{'query':64s} {'BM25':>5s} {'dense':>6s} {'RRF':>4s}")
for q, rel in QUERIES:
    rb, rd = rank(bm25.scores(q)), rank(dense_scores(q))
    rf = rrf([rb, rd])
    print(f"{q[:62]:64s} {rb.index(rel) + 1:5d} {rd.index(rel) + 1:6d} {rf.index(rel) + 1:4d}")
print("""
HOW TO READ IT (honest version)
 * On THIS tiny corpus all three retrievers are already good, because most queries reuse words from the target chunk, so BM25 does well and
   fusion gives no gain. 10 queries is far too few to rank retrievers; a difference of one query is 0.1 recall.
 * The dense stand-in is NOT a real embedding model, and its background text was written by me to include paraphrases of the queries (a form of
   leakage), so its numbers are optimistic. Do not read 'dense >= BM25' as a general result.
 * The general facts (from the literature and practice): BM25 is a very strong baseline, especially for rare terms/IDs/code; dense models win on
   paraphrase and cross-language queries; hybrid + reranking is the usual production recipe. Always measure on YOUR corpus with a labelled query set.
""")

# The lexical gap, shown directly: a query that shares NO content words with the relevant chunk gets BM25 score 0 for every document.
gap_q = "how can I shrink the footprint of a network"
sc = bm25.scores(gap_q)
print(f"LEXICAL GAP demo: query = '{gap_q}'  (relevant chunk: quant)")
print(f"  BM25 scores: max {max(sc.values()):.2f}, min {min(sc.values()):.2f}  -> every chunk scores the same, so BM25 has NO signal. A dense model (or query rewriting) is needed.\n")


# =====================================================================================================================
# 6. FAILURE MODES: chunk position and lost-in-the-middle, and the reranker idea
# =====================================================================================================================
print("=" * 100, "\nwhat happens AFTER retrieval\n" + "=" * 100)
print("""
 * RERANKING: retrieve top-50 cheaply (bi-encoder: query and doc encoded separately, vectors precomputed), then rescore the 50 with a
   CROSS-ENCODER that reads query+doc together (far more accurate, too slow for the whole corpus). Keep the best 3-5 for the prompt.
 * LOST IN THE MIDDLE (Liu et al. 2023): LLMs use evidence at the START and END of a long context better than the middle, so put the best
   chunks first/last, retrieve fewer but better chunks, and avoid stuffing the prompt.
 * QUERY REWRITING / HyDE: rewrite a chatty question into a search query, or embed a hypothetical answer, to close the vocabulary gap.
 * CITATIONS and GROUNDING: ask the model to quote the chunk id it used, and evaluate faithfulness (is every claim supported by the retrieved text?)
   separately from retrieval quality - the two failure modes need different fixes.
 * END-TO-END EVAL: report retrieval metrics (recall@k, MRR, nDCG) AND answer metrics (exact match / judged correctness / faithfulness) on a fixed
   question set; when the answer is wrong, first check whether the gold chunk was retrieved.
""")

"""
ANSWERS
Q: How does BM25 work and where does it fail?  TF-IDF with saturation (k1) and length normalisation (b); fails on synonyms/paraphrase, no semantics.
Q: Dense vs sparse retrieval?  Dense embeds meaning (handles paraphrase, multilingual) but can miss exact rare strings; sparse is exact-match and interpretable. Hybrid fuses both.
Q: What does RRF do and why use ranks?  sum 1/(k+rank) across retrievers; score scales of BM25 and cosine are incomparable, ranks are.
Q: Bi-encoder vs cross-encoder?  Bi-encoder: separate encodings, precomputed, fast, coarse. Cross-encoder: joint encoding, accurate, slow - use as a reranker on the top-N.
Q: How do you choose chunk size?  Tune on retrieval metrics: smaller = precise but context-poor; larger = context but diluted. Use overlap and structural boundaries.
Q: recall@k vs MRR vs nDCG?  Recall: is the evidence in the top-k. MRR: how early is the first relevant hit. nDCG: graded relevance with rank discount.
Q: RAG vs fine-tuning?  RAG injects fresh/private knowledge at inference with citations and easy updates; fine-tuning changes behaviour/format/style, not a reliable way to add facts.
Q: How do you debug a bad RAG answer?  Was the gold chunk retrieved (retrieval)? Was it in the prompt and used (context/position)? Did the model stay faithful (generation)?
Q: Approximate nearest neighbour?  HNSW / IVF-PQ trade a little recall for orders of magnitude speed; tune ef/nprobe against recall@k.
"""
