"""Small retrieval toolkit for checking a RAG pipeline before the LLM ever sees it.

BM25 search, a few chunking strategies, and the usual retrieval metrics. Standard library only.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _WORD.findall(text.lower())


def chunk_words(text, size=80, overlap=20):
    """Fixed-size word windows with overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def chunk_sentences(text, per_chunk=3):
    """Groups of whole sentences, so an answer is not cut in the middle."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return [" ".join(sents[i:i + per_chunk]) for i in range(0, len(sents), per_chunk)]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def score(self, query, i):
        s = 0.0
        for w in tokenize(query):
            f = self.tf[i].get(w, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s += self.idf[w] * f * (self.k1 + 1) / denom
        return s

    def search(self, query, k=5):
        ranked = sorted(range(len(self.docs)), key=lambda i: -self.score(query, i))
        return ranked[:k]


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked, relevant):
    for pos, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / pos
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(1 / math.log2(p + 1) for p, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(p + 1) for p in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(index, cases, k=5):
    """cases: list of (query, set_of_relevant_doc_ids). Returns averaged metrics."""
    rec = rr = nd = 0.0
    for q, rel in cases:
        ranked = index.search(q, k)
        rec += recall_at_k(ranked, rel, k)
        rr += reciprocal_rank(ranked, rel)
        nd += ndcg_at_k(ranked, rel, k)
    n = len(cases)
    return {"recall@k": rec / n, "mrr": rr / n, "ndcg@k": nd / n}
