"""向量索引：NumPy 暴力检索 / FAISS IndexFlatIP，向量已 L2 归一化，内积=余弦。

索引持久化用 npz + json，不依赖 FAISS 的序列化格式，
这样同一份索引文件可以在有/无 faiss 的环境里通用。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


class VectorStore:
    def __init__(self, chunk_ids: list[str], vectors: np.ndarray, backend: str = "numpy"):
        if len(chunk_ids) != vectors.shape[0]:
            raise ValueError("chunk_ids 与 vectors 数量不一致")
        self.chunk_ids = chunk_ids
        self.vectors = vectors.astype(np.float32)
        self.backend = backend
        self._index = None
        if backend == "faiss":
            import faiss  # 延迟导入

            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        k = min(top_k, len(self.chunk_ids))
        if self._index is not None:
            scores, idx = self._index.search(q, k)
            return [(self.chunk_ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]
        sims = (self.vectors @ q.T).ravel()
        order = np.argsort(-sims)[:k]
        return [(self.chunk_ids[i], float(sims[i])) for i in order]

    # ---------- 持久化 ----------
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        (out / "vector_ids.json").write_text(
            json.dumps(self.chunk_ids, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, in_dir: str | Path, backend: str = "numpy") -> "VectorStore":
        d = Path(in_dir)
        vectors = np.load(d / "vectors.npy")
        chunk_ids = json.loads((d / "vector_ids.json").read_text(encoding="utf-8"))
        return cls(chunk_ids, vectors, backend=backend)
