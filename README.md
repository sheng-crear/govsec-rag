# govsec-rag · 政务与网络安全领域可评测 RAG

> 面向政务数据、网络安全、个人信息保护场景的检索增强问答系统。
> 重点不是「接了个大模型」，而是**把 RAG 做成一条可量化、可复现、可消融的实验链路**。

![CI](https://github.com/sheng-crear/govsec-rag/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

```bash
git clone https://github.com/sheng-crear/govsec-rag.git
```

---

## 为什么做这个项目

政务和安全领域的问答有两个硬约束：

1. **不能编**——答错一条备案时限、审批天数的代价远高于拒答；
2. **要能引**——每个结论必须能回到原文条款，可追溯、可复核。

市面上多数 RAG demo 停在「向量库 + 套个 prompt」，缺少三样东西：自建评测集、消融对比、坏例分析。
这个项目把这三样补齐：**固定评测集（当前 14 题示例，目标 100 题）+ 6 组消融 + 拒答作为独立指标**。

## 核心特性

| 特性 | 实现 |
|---|---|
| 混合检索 | BM25（自实现，含倒排）+ bge 向量 + RRF 融合（k=60） |
| 精排 | bge-reranker CrossEncoder，Top20 → Top5 送模型 |
| 引用与拒答 | 严格 JSON 输出 `{answer, citations, refused}`；资料不足即拒答 |
| 切块消融 | fixed / sentence / recursive 三种策略可切换 |
| 离线可测 | 无模型、无 API key 也能跑通全链路（`--embedder hashing` + MockLLM） |
| 可复现 | 索引构建参数写入 `meta.json`，同一份语料换参数重跑即对比 |
| CI | GitHub Actions：14 个单测 + 端到端冒烟，Python 3.11/3.12 双版本 |

## 快速开始

```bash
pip install -r requirements.txt

# 1) 建索引（先用手头的小语料跑通）
python scripts/build_index.py --data data/sample --out data/index \
    --strategy recursive --size 400 --embedder BAAI/bge-small-zh-v1.5 --backend faiss

# 2) 检索评测：BM25 / 向量 / 混合 三路对比
python scripts/run_eval.py --index data/index --eval data/eval/eval_set.jsonl \
    --modes bm25 vector hybrid --out results

# 3) 加精排再跑一组
python scripts/run_eval.py --index data/index --eval data/eval/eval_set.jsonl \
    --modes hybrid --rerank --out results

# 4) 启动 demo（需要 LLM API key，DeepSeek / 智谱 / 星火均可）
export DEEPSEEK_API_KEY=sk-xxx
python scripts/demo.py --index data/index
```

无 GPU、无网络时验证链路是否通：

```bash
python scripts/build_index.py --data data/sample --out data/index --embedder hashing --size 260
python scripts/run_eval.py --index data/index --modes bm25 vector hybrid --top-k 3
python -m pytest tests -q
```

## 结果

> ⚠️ 下表是**示例语料**（3 篇 / 7 个块）上的冒烟结果，指标已饱和，**不代表真实效果**。
> 正式语料跑完后用真实数字覆盖本表。

| 配置 | Recall@3 | Hit@3 | MRR | nDCG@3 |
|---|---|---|---|---|
| BM25 | 1.000 | 1.000 | 1.000 | 1.000 |
| 向量（bge） | 1.000 | 1.000 | 1.000 | 1.000 |
| 混合 RRF | 1.000 | 1.000 | 1.000 | 1.000 |

正式消融矩阵与记录纪律见 [`docs/eval_protocol.md`](docs/eval_protocol.md)：

| 编号 | 切块 | 召回 | 精排 | 验证什么 |
|---|---|---|---|---|
| E1 | recursive | BM25 | 否 | 词面 baseline |
| E2 | recursive | 向量 | 否 | 语义 baseline |
| E3 | recursive | 混合 | 否 | 混合是否涨点 |
| E4 | recursive | 混合 | 是 | 精排是否涨点 |
| E5 | fixed | 混合 | 是 | 切块策略 |
| E6 | sentence | 混合 | 是 | 切块策略 |

## 项目结构

```
govsec-rag/
├─ src/govsec_rag/
│  ├─ tokenizer.py     中英混合切词（中文 bigram + 英文整词）
│  ├─ chunking.py      fixed / sentence / recursive 三种切块
│  ├─ bm25.py          Okapi BM25（自实现，带倒排表）
│  ├─ embedder.py      bge 向量 / Hashing（离线测试）
│  ├─ vector_store.py  NumPy 暴力检索 / FAISS IndexFlatIP
│  ├─ hybrid.py        RRF 融合
│  ├─ rerank.py        bge-reranker 精排
│  ├─ llm.py           OpenAI 兼容生成 + JSON 解析 + 拒答
│  ├─ pipeline.py      端到端编排
│  └─ metrics.py       Recall@k / Hit@k / MRR / nDCG@k / 拒答准确率
├─ scripts/
│  ├─ build_index.py   建索引
│  ├─ run_eval.py      跑评测、出指标表
│  └─ demo.py          Gradio 演示
├─ data/
│  ├─ sample/          合成示例语料（仅跑通用）
│  ├─ raw/             正式语料（不入库，见 docs/data_card.md）
│  └─ eval/            评测集
├─ docs/               架构取舍、评测协议、数据卡
├─ tests/              14 个单测
└─ .github/workflows/  CI
```

## 设计取舍（面试可讲）

- **为什么 BM25 自己写**：能把 k1 / b 当消融变量，也讲得清「短块在 BM25 下天然占优 → 块长要控制」。
- **为什么用 RRF 而不是加权分数**：BM25 分数量纲随 query 漂移，余弦恒在 [0,1]，直接加权需归一化且对分布敏感；RRF 只看名次。
- **为什么拒答是一等公民**：不可答题单列 20 道，`refused` 独立统计，不看答案「像不像」。
- **为什么切块要三种策略**：中文长条款一刀切会切断条件句，sentence 保边界但块长不均，recursive 折中——必须用数据说话。

更多见 [`docs/architecture.md`](docs/architecture.md)。

## Roadmap

- [ ] 采集 300–1000 篇公开文档，完成数据卡（篇数 / 清洗量 / 领域分布）
- [ ] 100 题评测集定稿（50 单跳 / 30 多跳 / 20 不可答）
- [ ] 6 组消融实验跑完并回填上表
- [ ] 坏例分析：召回失败 / 排序失败 / 幻觉 / 应拒未拒
- [ ] LLM-as-judge 评判要点命中率
- [ ] 博客：给政务问答做一条可评测的 RAG 链路

## 合规声明

示例语料为合成文本，不代表真实法规条文；正式语料仅采集公开材料，不包含任何内部文件或个人信息。
项目仅用于学习与技术验证，不构成法律或业务建议。

## License

MIT
