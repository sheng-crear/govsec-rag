"""多路召回融合（Reciprocal Rank Fusion）。

RRF 的好处：只用排名不用分数，BM25 与余弦相似度量纲不同也能直接融合。
    rrf(d) = Σ_i  w_i / (k + rank_i(d))     k 默认 60
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """融合多路召回结果。

    参数
    ----
    ranked_lists : 每路召回按相关度降序的 id 列表
    k            : RRF 平滑常数，常用 60
    weights      : 每路权重，默认等权
    top_k        : 截断长度
    """
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights 长度需与召回路数一致")

    scores: dict[str, float] = defaultdict(float)
    for ranks, w in zip(ranked_lists, weights):
        for r, doc_id in enumerate(ranks, start=1):
            scores[doc_id] += w / (k + r)

    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused if top_k is None else fused[:top_k]


def dedupe_keep_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
