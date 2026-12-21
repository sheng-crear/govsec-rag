"""生成模块：OpenAI 兼容接口（DeepSeek / 智谱 GLM / 讯飞星火均可）。

要点
----
1. 严格 JSON 输出（answer / citations / refused），方便自动评测与拒答统计；
2. 系统提示词强制「只依据给定资料」，越界即拒答；
3. 解析失败有兜底，不让评测脚本因一次格式漂移崩掉整轮；
4. MockLLM 用于无 API key 的离线冒烟，CI 里跑通生成→解析→打分的全链路。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Sequence

SYSTEM_PROMPT = """你是政务数据与网络安全领域的问答助手，服务对象是政务信息化与数据安全从业人员。

必须遵守的规则：
1. 只能依据【资料】中的内容回答，不得使用资料之外的知识，不得推测。
2. 每个事实性表述后用 [chunk_id] 标注来源，例如：需在定级后 30 日内备案 [doc2::c0]。
3. 如果资料不足以回答问题，回答"根据现有资料无法回答该问题"，并把 refused 置为 true。
4. 如果问题与政务数据、网络安全、个人信息保护无关，同样拒答。
5. 只输出一个 JSON 对象，不要输出 markdown 代码块或额外解释。

输出格式：
{"answer": "……", "citations": ["chunk_id1", "chunk_id2"], "refused": false}"""

USER_TEMPLATE = """【资料】
{context_block}

【问题】
{question}"""


@dataclass
class GenerationResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    raw: str = ""


class LLMClient:
    """OpenAI 兼容 Chat Completions 封装。"""

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 60,
        max_retries: int = 2,
    ):
        from openai import OpenAI  # 延迟导入

        self.model = model
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat(self, messages: Sequence[dict], temperature: float = 0.0, max_tokens: int = 800) -> str:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败: {last_err}")


def parse_answer(text: str) -> GenerationResult:
    """解析模型输出；兼容模型把 JSON 包在 ```json 里的情况。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S)
    try:
        obj = json.loads(cleaned)
        return GenerationResult(
            answer=str(obj.get("answer", "")),
            citations=[str(x) for x in obj.get("citations", [])],
            refused=bool(obj.get("refused", False)),
            raw=text,
        )
    except json.JSONDecodeError:
        refused = "无法回答" in text or "无法依据" in text
        return GenerationResult(answer=text.strip(), citations=[], refused=refused, raw=text)


class AnswerGenerator:
    def __init__(self, client: LLMClient):
        self.client = client

    def build_messages(self, question: str, contexts: Sequence[dict]) -> list[dict]:
        block = "\n".join(
            f"[{c['chunk_id']}] {c.get('title', '')}\n{c['text']}" for c in contexts
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context_block=block, question=question)},
        ]

    def answer(self, question: str, contexts: Sequence[dict]) -> GenerationResult:
        if not contexts:
            return GenerationResult(answer="根据现有资料无法回答该问题", refused=True)
        text = self.client.chat(self.build_messages(question, contexts), temperature=0.0)
        return parse_answer(text)


class MockLLM:
    """离线冒烟用：直接拼接第一条资料的片段，不做真实生成。"""

    def chat(self, messages: Sequence[dict], **_) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[([^\]]+)\]\s*(.*?)\n(.*)", user, flags=re.S)
        cid = m.group(1) if m else "unknown"
        snippet = (m.group(3) if m else user).strip()[:80]
        return json.dumps(
            {"answer": f"（离线模拟）{snippet}", "citations": [cid], "refused": False},
            ensure_ascii=False,
        )
