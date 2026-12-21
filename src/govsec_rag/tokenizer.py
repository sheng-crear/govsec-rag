"""中英混合切词。

设计取舍
--------
中文检索场景通常用 jieba 分词，但 jieba 会引入额外依赖与词典维护成本。
这里采用「中文单字 + 双字 bigram + 英文/数字整词」的混合切法：

* 中文 bigram 对检索召回接近分词效果，且对未登录词（专有名词、法规名）更鲁棒；
* 英文 / 数字保留整词，避免 "AES" "2026" 被切碎；
* 纯标准库实现，可在 CI 与无网环境中复现。

代价是索引体积约为分词方案的 1.5–2 倍，对万级文档可接受。
"""
from __future__ import annotations

import re

_CJK = r"\u4e00-\u9fff"
_TOKEN_RE = re.compile(rf"[a-zA-Z0-9]+|[{_CJK}]+")
# 常见中文虚词，在 bigram 之外保留 unigram 时用于降噪（仅过滤单字）
_STOP = set("的了和是在有为与及或其之而等被将对从以于上中下个这那")


def tokenize(text: str) -> list[str]:
    """把文本切成检索词列表。

    中文连续片段 -> 单字(unigram, 去虚词) + 双字(bigram)
    英文/数字 -> 整词小写
    """
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text):
        if seg[0].isascii():
            tokens.append(seg.lower())
            continue
        # 中文片段：bigram 为主
        chars = [c for c in seg]
        for i in range(len(chars) - 1):
            tokens.append(chars[i] + chars[i + 1])
        # 单字兜底，保证单字查询也能命中
        for c in chars:
            if c not in _STOP:
                tokens.append(c)
    return tokens
