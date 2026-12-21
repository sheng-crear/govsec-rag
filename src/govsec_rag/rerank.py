"""精排（可选）：bge-reranker CrossEncoder 对融合后的 Top-N 重新打分。

流程收益（应写进 README 消融表）：
    混合召回 Top20  ->  rerank  ->  Top5 送进 LLM
延迟约增加 50–150ms/query（CPU），换来的是引用准确率提升。
"""
from __future__ import annotations

from typing import Sequence


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None):
        from sentence_transformers import CrossEncoder  # 延迟导入

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[str, str]],
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """candidates: [(chunk_id, text)] -> 按精排分降序的 [(chunk_id, score)]。"""
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            ((cid, float(s)) for (cid, _), s in zip(candidates, scores)),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]
