"""构建索引：文档 -> 切块 -> 向量化 -> 落盘。

用法
----
python scripts/build_index.py \
    --data data/sample \
    --out data/index \
    --strategy recursive \
    --size 400 \
    --embedder BAAI/bge-small-zh-v1.5 \
    --backend faiss

产出（均写入 --out）:
    chunks.jsonl      切块结果（含元数据，供回溯引用）
    vectors.npy       向量矩阵
    vector_ids.json   向量对应的 chunk_id
    meta.json         构建参数（可复现）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from govsec_rag.chunking import make_chunks  # noqa: E402
from govsec_rag.embedder import get_embedder  # noqa: E402
from govsec_rag.vector_store import VectorStore  # noqa: E402


def load_docs(data_dirs: list[str]) -> list[dict]:
    docs: list[dict] = []
    for d in data_dirs:
        p = Path(d)
        files = sorted(p.glob("*.jsonl")) + sorted(p.glob("*.json"))
        for f in files:
            if f.suffix == ".jsonl":
                for line in f.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        docs.append(json.loads(line))
            else:
                obj = json.loads(f.read_text(encoding="utf-8"))
                docs.extend(obj if isinstance(obj, list) else [obj])
    # 按内容去重，保留首次出现
    seen: set[str] = set()
    unique: list[dict] = []
    for d in docs:
        key = d["text"].strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(d)
    return unique


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/sample"], help="语料目录，可多个")
    ap.add_argument("--out", default="data/index")
    ap.add_argument("--strategy", default="recursive", choices=["fixed", "sentence", "recursive"])
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--embedder", default="BAAI/bge-small-zh-v1.5", help="模型名，或 hashing（离线冒烟）")
    ap.add_argument("--backend", default="numpy", choices=["numpy", "faiss"])
    args = ap.parse_args()

    docs = load_docs(args.data)
    if not docs:
        raise SystemExit(f"未在 {args.data} 下找到 .jsonl / .json 语料")
    chunks = make_chunks(docs, strategy=args.strategy, size=args.size, overlap=args.overlap)
    if not chunks:
        raise SystemExit("切块结果为空，请检查语料内容")

    embedder = get_embedder(args.embedder)
    vectors = embedder.encode([c.text for c in chunks])

    store = VectorStore([c.chunk_id for c in chunks], vectors, backend=args.backend)
    store.save(args.out)

    out = Path(args.out)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    meta = {
        "num_docs": len(docs),
        "num_chunks": len(chunks),
        "strategy": args.strategy,
        "size": args.size,
        "overlap": args.overlap,
        "embedder": args.embedder,
        "dim": int(vectors.shape[1]),
        "backend": args.backend,
        "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks), 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"docs={meta['num_docs']} chunks={meta['num_chunks']} dim={meta['dim']} -> {out}")


if __name__ == "__main__":
    main()
