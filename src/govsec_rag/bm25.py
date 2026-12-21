"""Okapi BM25 的纯 Python 实现（不依赖 rank_bm25）。

公式（k1=1.5, b=0.75）：
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(q, d) = Σ_t idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))

自实现的两个理由：
1. 能在面试里讲清每条公式的物理含义，而不是调包；
2. 方便做「idf 下限 / 停用词」之类的消融，不依赖第三方版本差异。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .tokenizer import tokenize


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        if not corpus_tokens:
            raise ValueError("corpus is empty")
        self.k1 = k1
        self.b = b
        self.N = len(corpus_tokens)
        self.doc_len = [len(t) for t in corpus_tokens]
        self.avgdl = sum(self.doc_len) / self.N
        self.doc_freqs: list[Counter] = [Counter(t) for t in corpus_tokens]

        df: Counter = Counter()
        for tf in self.doc_freqs:
            df.update(tf.keys())
        self.df = df
        self.idf = {
            term: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

        # 倒排表：term -> 出现过该词的文档下标，只对 query 命中的候选文档算分
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self.doc_freqs):
            for term in tf:
                self.postings[term].append(i)

    def score(self, query: str, doc_idx: int) -> float:
        tf = self.doc_freqs[doc_idx]
        dl = self.doc_len[doc_idx]
        s = 0.0
        for t in tokenize(query):
            f = tf.get(t, 0)
            if not f:
                continue
            s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )
        return s

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 [(doc_idx, score)]，按分数降序。"""
        cand: set[int] = set()
        for t in tokenize(query):
            cand.update(self.postings.get(t, ()))
        if not cand:
            return []
        scores = [(i, self.score(query, i)) for i in cand]
        scores = [x for x in scores if x[1] > 0]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def get_scores(self, query: str) -> list[float]:
        return [self.score(query, i) for i in range(self.N)]
