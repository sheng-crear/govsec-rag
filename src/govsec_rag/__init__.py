"""govsec-rag: 政务 / 安全领域可评测 RAG 链路。

模块划分
--------
tokenizer   中英混合切词（中文 bigram + 英文词），无第三方分词依赖
chunking    三种切块策略：fixed / sentence / recursive
bm25        纯 Python 实现的 Okapi BM25
embedder    向量化：HashingEmbedder（离线可测）/ SentenceTransformerEmbedder
vector_store  向量索引：NumPy 暴力检索 / FAISS IndexFlatIP
hybrid       RRF 融合（BM25 + 向量）
rerank       bge-reranker 精排（可选）
llm         OpenAI 兼容接口调用（DeepSeek / 智谱 / 星火）
pipeline    端到端 RAG：召回 → 融合 → 精排 → 生成
metrics     检索与生成评测指标
"""

__version__ = "0.1.0"
