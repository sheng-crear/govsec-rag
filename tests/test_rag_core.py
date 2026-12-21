import pytest

from govsec_rag.bm25 import BM25
from govsec_rag.chunking import chunk_fixed, chunk_recursive, chunk_sentence, make_chunks
from govsec_rag.hybrid import rrf_fuse
from govsec_rag.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, refusal_accuracy
from govsec_rag.tokenizer import tokenize


# ---------- tokenizer ----------
def test_tokenizer_cjk_bigram_and_ascii():
    toks = tokenize("等保2.0 三级系统")
    assert "等保" in toks
    assert "2" in toks and "0" in toks
    assert "三级" in toks


# ---------- chunking ----------
def test_chunk_fixed_overlap_and_cover():
    text = "字" * 1000
    chunks = chunk_fixed(text, size=100, overlap=20)
    assert len(chunks) == len(range(0, 1000, 80))
    assert chunks[0][0] == 0 and chunks[-1][1] == 1000


def test_chunk_sentence_keeps_boundary():
    text = "第一句。第二句。第三句。"
    chunks = chunk_sentence(text, size=10, overlap_sentences=0)
    assert all(c[1] > c[0] for c in chunks)
    assert "".join(c[2] for c in chunks) == text


def test_chunk_sentence_overlap_duplicates_boundary_sentence():
    text = "第一句。第二句。第三句。第四句。"
    chunks = chunk_sentence(text, size=10, overlap_sentences=1)
    assert "第二句。" in chunks[1][2]  # 上一块尾句被带入下一块


def test_chunk_recursive_respects_size():
    text = ("段落一。" * 40) + "\n\n" + ("段落二。" * 40)
    chunks = chunk_recursive(text, size=200)
    assert chunks
    assert max(len(c[2]) for c in chunks) <= 200


def test_make_chunks_ids_are_unique_and_stable():
    docs = [{"id": "d1", "text": "甲。乙。丙。" * 30, "title": "t"}]
    a = make_chunks(docs, strategy="recursive", size=100)
    b = make_chunks(docs, strategy="recursive", size=100)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)


# ---------- bm25 ----------
def test_bm25_ranks_relevant_first():
    corpus = [
        "等保三级系统每年测评一次",
        "政务数据共享需要审批",
        "个人信息保存期限应最短",
    ]
    bm25 = BM25([tokenize(t) for t in corpus])
    hits = bm25.search("等保三级多久测评", top_k=2)
    assert hits and hits[0][0] == 0


def test_bm25_no_match_returns_empty():
    bm25 = BM25([tokenize("完全无关的文本"), tokenize("另一段文本")])
    assert bm25.search("量子纠缠") == []


# ---------- hybrid ----------
def test_rrf_fuse_prefers_both_lists():
    fused = dict(rrf_fuse([["a", "b"], ["b", "c"]], k=60, top_k=3))
    assert list(fused)[0] == "b"
    assert fused["b"] > fused["a"] > fused["c"]


def test_rrf_weights_change_ranking():
    fused = rrf_fuse([["a", "b"], ["b", "a"]], weights=[10.0, 1.0], top_k=2)
    assert fused[0][0] == "a"


# ---------- metrics ----------
def test_retrieval_metrics():
    assert recall_at_k(["x", "a"], ["a", "b"], 2) == 0.5
    assert hit_at_k(["x", "a"], ["a"], 2) == 1.0
    assert mrr(["x", "a"], ["a"]) == 0.5
    assert 0 < ndcg_at_k(["a"], ["a", "b"], 2) < 1.0
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == pytest.approx(1.0)


def test_refusal_accuracy():
    assert refusal_accuracy([(True, True), (False, True), (False, False)]) == pytest.approx(2 / 3)
