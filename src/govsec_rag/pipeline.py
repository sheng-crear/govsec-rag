"""端到端 RAG：召回（BM25 / 向量 / 混合）→ 精排 → 生成。"""
from __future__ import annotations

import json
from pathlib import Path

from .bm25 import BM25
from .embedder import Embedder, get_embedder
from .hybrid import rrf_fuse
from .llm import AnswerGenerator, GenerationResult, MockLLM
from .tokenizer import tokenize
from .vector_store import VectorStore


class RAGPipeline:
    def __init__(
        self,
        chunks: list[dict],
        embedder: Embedder,
        store: VectorStore,
        bm25: BM25 | None = None,
        reranker=None,
        generator: AnswerGenerator | None = None,
    ):
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.bm25_ids = [c["chunk_id"] for c in chunks]
        self.reranker = reranker
        self.generator = generator

    # ---------- 构建 / 加载 ----------
    @classmethod
    def from_parts(
        cls,
        chunks: list[dict],
        embedder: Embedder,
        store: VectorStore,
        reranker=None,
        llm_client=None,
    ) -> "RAGPipeline":
        bm25 = BM25([tokenize(c["text"]) for c in chunks])
        gen = AnswerGenerator(llm_client) if llm_client is not None else AnswerGenerator(MockLLM())
        return cls(chunks, embedder, store, bm25=bm25, reranker=reranker, generator=gen)

    @classmethod
    def load(cls, index_dir: str | Path, embedder: Embedder, backend: str = "numpy", **kw) -> "RAGPipeline":
        d = Path(index_dir)
        chunks = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        store = VectorStore.load(d, backend=backend)
        return cls.from_parts(chunks, embedder, store, **kw)

    # ---------- 检索 ----------
    def _chunk(self, cid: str, score: float, stage: str) -> dict:
        c = self.by_id[cid]
        return {
            "chunk_id": cid,
            "text": c["text"],
            "title": c.get("title", ""),
            "source": c.get("source", ""),
            "score": round(float(score), 4),
            "stage": stage,
        }

    def retrieve_bm25(self, query: str, top_k: int = 20) -> list[dict]:
        if self.bm25 is None:
            return []
        hits = self.bm25.search(query, top_k=top_k)
        return [self._chunk(self.bm25_ids[i], s, "bm25") for i, s in hits]

    def retrieve_vector(self, query: str, top_k: int = 20) -> list[dict]:
        qv = self.embedder.encode([query], is_query=True)[0]
        hits = self.store.search(qv, top_k=top_k)
        return [self._chunk(cid, s, "vector") for cid, s in hits]

    def retrieve_hybrid(self, query: str, candidates: int = 20, top_k: int = 20, k: int = 60) -> list[dict]:
        lex = self.retrieve_bm25(query, top_k=candidates)
        vec = self.retrieve_vector(query, top_k=candidates)
        fused = rrf_fuse(
            [[x["chunk_id"] for x in lex], [x["chunk_id"] for x in vec]],
            k=k,
            top_k=top_k,
        )
        return [self._chunk(cid, s, "hybrid") for cid, s in fused]

    def _coarse(self, query: str, mode: str, top_k: int, candidates: int) -> list[dict]:
        if mode == "bm25":
            return self.retrieve_bm25(query, top_k=top_k)
        if mode == "vector":
            return self.retrieve_vector(query, top_k=top_k)
        if mode == "hybrid":
            return self.retrieve_hybrid(query, candidates=candidates, top_k=top_k)
        raise ValueError(f"unknown mode: {mode}")

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 5, candidates: int = 20) -> list[dict]:
        """召回 →（可选）精排 → 截断到 top_k。"""
        if self.reranker is None:
            return self._coarse(query, mode, top_k, candidates)

        # 有精排时，粗排多召回 candidates 个，精排后再截断到 top_k
        coarse = self._coarse(query, mode, top_k=candidates, candidates=candidates)
        pairs = [(h["chunk_id"], self.by_id[h["chunk_id"]]["text"]) for h in coarse]
        reranked = self.reranker.rerank(query, pairs, top_k=top_k)
        return [self._chunk(cid, s, "rerank") for cid, s in reranked]

    # ---------- 生成 ----------
    def answer(self, query: str, mode: str = "hybrid", top_k: int = 5) -> dict:
        hits = self.retrieve(query, mode=mode, top_k=top_k)
        res: GenerationResult = self.generator.answer(query, hits) if self.generator else GenerationResult(
            "未配置生成器", refused=True
        )
        return {
            "question": query,
            "answer": res.answer,
            "citations": res.citations,
            "refused": res.refused,
            "contexts": hits,
        }
