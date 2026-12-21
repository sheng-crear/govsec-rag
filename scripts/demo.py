"""Gradio 演示：输入问题 -> 显示答案、引用与命中片段。

用法
----
export DEEPSEEK_API_KEY=sk-xxx        # 或智谱 / 星火，改 LLM_BASE_URL 与 LLM_MODEL 即可
python scripts/demo.py --index data/index
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from govsec_rag.embedder import get_embedder  # noqa: E402
from govsec_rag.pipeline import RAGPipeline  # noqa: E402


def make_llm():
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY")
    if not key:
        return None
    from govsec_rag.llm import LLMClient

    return LLMClient(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        api_key=key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    import json

    import gradio as gr

    meta = json.loads((Path(args.index) / "meta.json").read_text(encoding="utf-8"))
    pipe = RAGPipeline.load(args.index, get_embedder(args.embedder or meta["embedder"]), llm_client=make_llm())

    def ask(question: str, mode: str, top_k: int):
        res = pipe.answer(question, mode=mode, top_k=int(top_k))
        ctx = "\n\n".join(
            f"[{c['chunk_id']}] (score={c['score']}) {c['text'][:200]}" for c in res["contexts"]
        )
        meta_line = f"refused={res['refused']} | citations={res['citations']}"
        return res["answer"], meta_line, ctx

    demo = gr.Interface(
        fn=ask,
        inputs=[
            gr.Textbox(label="问题", lines=2, placeholder="例如：第三级系统多久做一次等级测评？"),
            gr.Radio(["hybrid", "bm25", "vector"], value="hybrid", label="检索模式"),
            gr.Slider(1, 10, value=5, step=1, label="Top-K"),
        ],
        outputs=[
            gr.Textbox(label="答案", lines=5),
            gr.Textbox(label="元信息"),
            gr.Textbox(label="召回片段", lines=12),
        ],
        title="govsec-rag · 政务安全领域 RAG",
        description="只依据资料回答；资料不足时拒答。",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
