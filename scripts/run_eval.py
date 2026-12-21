"""检索评测：跑评测集，输出指标表。

用法
----
python scripts/run_eval.py \
    --index data/index \
    --eval data/eval/eval_set.jsonl \
    --modes bm25 vector hybrid \
    --out results

评测集每行:
    {"qid":"q001","question":"...","gold_chunk_ids":["doc1::c0"],"answerable":true,"type":"single"}
不可答题 answerable=false，gold 留空，只统计拒答，不计入检索指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from govsec_rag.embedder import get_embedder  # noqa: E402
from govsec_rag.metrics import aggregate, hit_at_k, mrr, ndcg_at_k, recall_at_k  # noqa: E402
from govsec_rag.pipeline import RAGPipeline  # noqa: E402


def load_eval(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--eval", default="data/eval/eval_set.jsonl")
    ap.add_argument("--modes", nargs="+", default=["bm25", "vector", "hybrid"])
    ap.add_argument("--embedder", default=None, help="默认读取 index/meta.json 里的 embedder")
    ap.add_argument("--rerank", action="store_true", help="启用 bge-reranker 精排")
    ap.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    ap.add_argument("--candidates", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    meta = json.loads((Path(args.index) / "meta.json").read_text(encoding="utf-8"))
    embedder_name = args.embedder or meta.get("embedder", "hashing")
    embedder = get_embedder(embedder_name)

    reranker = None
    if args.rerank:
        from govsec_rag.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(args.rerank_model)

    pipe = RAGPipeline.load(args.index, embedder, reranker=reranker)
    items = load_eval(args.eval)
    answerable = [x for x in items if x.get("answerable", True) and x.get("gold_chunk_ids")]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in args.modes:
        r5, h5, mr, n5 = [], [], [], []
        for it in answerable:
            hits = pipe.retrieve(it["question"], mode=mode, top_k=args.top_k, candidates=args.candidates)
            ids = [h["chunk_id"] for h in hits]
            gold = it["gold_chunk_ids"]
            r5.append(recall_at_k(ids, gold, args.top_k))
            h5.append(hit_at_k(ids, gold, args.top_k))
            mr.append(mrr(ids, gold))
            n5.append(ndcg_at_k(ids, gold, args.top_k))
        row = {
            "mode": mode + ("+rerank" if args.rerank else ""),
            "n": len(answerable),
            f"Recall@{args.top_k}": aggregate(r5),
            f"Hit@{args.top_k}": aggregate(h5),
            "MRR": aggregate(mr),
            f"nDCG@{args.top_k}": aggregate(n5),
        }
        rows.append(row)
        print(row)

    # 写 JSON + Markdown 表
    tag = "_".join(args.modes) + ("_rerank" if args.rerank else "")
    (out_dir / f"eval_{tag}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n结果已写入 {out_dir}")


if __name__ == "__main__":
    main()
