"""切块策略：fixed / sentence / recursive 三种，对应消融实验里的「切块策略」变量。

每个 Chunk 保留 doc_id / title / source / 起止位置，便于回溯引用与做引用标注。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict, field
from typing import Iterable

_SENT_END = re.compile(r"(?<=[。！？；!?;\n])")


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    title: str = ""
    source: str = ""
    start: int = 0
    end: int = 0
    strategy: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    """按中英文句末标点切句，保留标点，去除空串。"""
    parts = [p.strip() for p in _SENT_END.split(text)]
    return [p for p in parts if p]


def chunk_fixed(text: str, size: int = 400, overlap: int = 80) -> list[tuple[int, int, str]]:
    """固定窗口切块，带 overlap。返回 (start, end, text)。"""
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap >= size:
        raise ValueError("overlap must be < size")
    text = text.strip()
    if not text:
        return []
    out: list[tuple[int, int, str]] = []
    step = size - overlap
    for start in range(0, len(text), step):
        end = min(start + size, len(text))
        seg = text[start:end].strip()
        if seg:
            out.append((start, end, seg))
        if end == len(text):
            break
    return out


def chunk_sentence(text: str, size: int = 400, overlap_sentences: int = 1) -> list[tuple[int, int, str]]:
    """按句聚合到不超过 size 字符，相邻块重叠 overlap_sentences 句。"""
    sents = split_sentences(text.strip())
    if not sents:
        return []
    out: list[tuple[int, int, str]] = []
    buf: list[str] = []
    buf_len = 0
    cursor = 0
    for sent in sents:
        if buf and buf_len + len(sent) > size:
            seg = "".join(buf)
            out.append((cursor, cursor + len(seg), seg))
            # 保留尾部 overlap 句作为下一块开头
            keep = buf[-overlap_sentences:] if overlap_sentences > 0 else []
            cursor = cursor + len(seg) - len("".join(keep))
            buf = list(keep)
            buf_len = sum(len(s) for s in buf)
        buf.append(sent)
        buf_len += len(sent)
    if buf:
        seg = "".join(buf)
        out.append((cursor, cursor + len(seg), seg))
    return out


def _recursive_split(text: str, seps: list[str], size: int) -> list[str]:
    if len(text) <= size or not seps:
        if len(text) <= size:
            return [text]
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep = seps[0]
    pieces = text.split(sep)
    merged: list[str] = []
    cur = ""
    for p in pieces:
        cand = (cur + sep + p) if cur else p
        if len(cand) <= size:
            cur = cand
        else:
            if cur:
                merged.append(cur)
            if len(p) > size:
                merged.extend(_recursive_split(p, seps[1:], size))
                cur = ""
            else:
                cur = p
    if cur:
        merged.append(cur)
    return [m.strip() for m in merged if m.strip()]


def chunk_recursive(text: str, size: int = 400) -> list[tuple[int, int, str]]:
    """递归字符切分：段落 -> 换行 -> 句末 -> 硬切。"""
    body = text.strip()
    if not body:
        return []
    seps = ["\n\n", "\n", "。", "；", "，", ""]
    pieces = _recursive_split(body, seps, size)
    out: list[tuple[int, int, str]] = []
    pos = 0
    for p in pieces:
        idx = body.find(p, pos)
        if idx == -1:
            idx = pos
        out.append((idx, idx + len(p), p))
        pos = idx + len(p)
    return out


STRATEGIES = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "recursive": chunk_recursive,
}


def make_chunks(
    docs: Iterable[dict],
    strategy: str = "recursive",
    size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """把文档列表切成 Chunk 列表。

    docs 元素需含: id, text, 可选 title / source
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}, choose from {list(STRATEGIES)}")
    fn = STRATEGIES[strategy]
    chunks: list[Chunk] = []
    for d in docs:
        text = d.get("text", "")
        if strategy == "fixed":
            spans = fn(text, size=size, overlap=overlap)
        elif strategy == "sentence":
            spans = fn(text, size=size)
        else:
            spans = fn(text, size=size)
        for i, (s, e, seg) in enumerate(spans):
            cid = f"{d['id']}::c{i}"
            chunks.append(
                Chunk(
                    doc_id=str(d["id"]),
                    chunk_id=cid,
                    text=seg,
                    title=d.get("title", ""),
                    source=d.get("source", ""),
                    start=s,
                    end=e,
                    strategy=strategy,
                    meta={k: v for k, v in d.items() if k not in {"id", "text", "title", "source"}},
                )
            )
    return chunks


def stable_id(text: str, n: int = 12) -> str:
    """按内容生成稳定短 id（用于文档去重与引用锚点）。"""
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:n]
