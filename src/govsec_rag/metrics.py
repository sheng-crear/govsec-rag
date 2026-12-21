"""评测指标。

检索侧（全部离线可算，不依赖 LLM）:
* Recall@k  —— 相关块召回比例
* Hit@k     —— Top-k 是否命中至少一个相关块
* MRR       —— 第一个相关块排名的倒数均值
* nDCG@k    —— 二值相关性下的折扣累计增益

生成侧:
* refusal_accuracy —— 不可答题应拒答、可答题不应拒答的比例
* citation_precision —— 生成答案引用块中落在 gold 里的比例
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    gold = set(gold)
    if not gold:
        return 0.0
    hit = sum(1 for x in retrieved[:k] if x in gold)
    return hit / len(gold)


def hit_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    gold = set(gold)
    return 1.0 if any(x in gold for x in retrieved[:k]) else 0.0


def mrr(retrieved: Sequence[str], gold: Iterable[str]) -> float:
    gold = set(gold)
    for i, x in enumerate(retrieved, start=1):
        if x in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    gold = set(gold)
    if not gold:
        return 0.0
    dcg = 0.0
    for i, x in enumerate(retrieved[:k], start=1):
        if x in gold:
            dcg += 1.0 / math.log2(i + 1)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg if idcg else 0.0


def aggregate(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def refusal_accuracy(pairs: Iterable[tuple[bool, bool]]) -> float:
    """pairs: (predicted_refused, is_unanswerable)"""
    pairs = list(pairs)
    if not pairs:
        return 0.0
    ok = sum(1 for pred, unans in pairs if pred == unans)
    return ok / len(pairs)


def citation_precision(cited_ids: Sequence[str], gold: Iterable[str]) -> float:
    if not cited_ids:
        return 0.0
    gold = set(gold)
    return sum(1 for c in cited_ids if c in gold) / len(cited_ids)
