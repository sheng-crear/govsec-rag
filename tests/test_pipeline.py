from govsec_rag.chunking import make_chunks
from govsec_rag.embedder import HashingEmbedder
from govsec_rag.pipeline import RAGPipeline
from govsec_rag.vector_store import VectorStore

DOCS = [
    {
        "id": "d1",
        "title": "等保示例",
        "text": "第三级及以上系统每年至少开展一次等级测评。测评报告有效期为一年。",
    },
    {
        "id": "d2",
        "title": "数据共享示例",
        "text": "政务数据按共享属性分为 A、B、C 三级。B 级数据需经数据提供方审核同意后获取。",
    },
]


def _build_pipeline():
    chunks = [c.to_dict() for c in make_chunks(DOCS, strategy="recursive", size=60)]
    emb = HashingEmbedder()
    vecs = emb.encode([c["text"] for c in chunks])
    store = VectorStore([c["chunk_id"] for c in chunks], vecs)
    return RAGPipeline.from_parts(chunks, emb, store)


def test_end_to_end_retrieve_and_answer():
    pipe = _build_pipeline()
    for mode in ("bm25", "vector", "hybrid"):
        hits = pipe.retrieve("等保三级每年测评几次", mode=mode, top_k=2)
        assert hits, f"{mode} 无召回"
        assert {h["chunk_id"] for h in hits} & {"d1::c0"}

    res = pipe.answer("等保三级每年测评几次", mode="hybrid", top_k=2)
    assert res["refused"] is False
    assert res["citations"], "MockLLM 应返回引用"
    assert res["contexts"]


def test_save_and_load_roundtrip(tmp_path):
    pipe = _build_pipeline()
    out = tmp_path / "idx"
    pipe.store.save(out)
    import json

    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in pipe.chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    loaded = RAGPipeline.load(out, HashingEmbedder())
    assert len(loaded.chunks) == len(pipe.chunks)
    assert loaded.retrieve("等保测评", mode="bm25", top_k=1)
