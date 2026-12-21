"""向量化后端。

两个实现：
* HashingEmbedder       —— 纯 numpy 的词面哈希向量，离线 / CI 用，无需下载模型
* SentenceTransformer  —— 生产用 bge-small-zh-v1.5 / bge-base-zh-v1.5，延迟导入

向量统一做 L2 归一化，内积即余弦相似度，便于 FAISS IndexFlatIP。
"""
from __future__ import annotations

import hashlib
from typing import Protocol, Sequence

import numpy as np

from .tokenizer import tokenize


class Embedder(Protocol):
    dim: int

    def encode(self, texts: Sequence[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray: ...


class HashingEmbedder:
    """把 token 哈希到固定维度并累加，L2 归一化。

    只保留词面相似度，不具语义能力；用于单元测试 / CI 冒烟，不用于正式实验。
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: Sequence[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return out / norm


class SentenceTransformerEmbedder:
    """基于 sentence-transformers 的语义向量（bge 系列）。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # 延迟导入

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        # bge 官方建议：检索场景查询侧加指令前缀
        self.query_prefix = "为这个句子生成表示以用于检索相关文章："

    def encode(self, texts: Sequence[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(name: str = "BAAI/bge-small-zh-v1.5") -> Embedder:
    """工厂：name 为 'hashing' 时返回离线后端，否则当模型名处理。"""
    if name.lower() == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name)
