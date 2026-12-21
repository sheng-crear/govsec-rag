# 架构与设计取舍

## 链路

```mermaid
flowchart LR
    Q[用户问题] --> BM[BM25 倒排检索<br/>中文 bigram]
    Q --> EM[bge-small-zh 向量化]
    EM --> VS[向量检索<br/>FAISS / NumPy]
    BM --> RRF[RRF 融合<br/>k=60]
    VS --> RRF
    RRF --> RR[bge-reranker 精排<br/>Top20 → Top5]
    RR --> GEN[LLM 生成<br/>严格 JSON + 引用 + 拒答]
    GEN --> OUT[answer / citations / refused]
```

## 模块职责

| 模块 | 职责 | 关键决策 |
|---|---|---|
| `tokenizer.py` | 中英混合切词 | 中文 bigram + 英文整词，不依赖 jieba，未登录词更鲁棒 |
| `chunking.py` | 三种切块策略 | fixed / sentence / recursive，作为消融变量 |
| `bm25.py` | Okapi BM25 | 自实现 + 倒排表，面试可讲清公式与每项作用 |
| `embedder.py` | 向量化 | bge-small-zh-v1.5（检索加指令前缀）；Hashing 仅用于离线测试 |
| `hybrid.py` | 多路融合 | RRF 只用排名、不受量纲影响，比加权分数稳 |
| `rerank.py` | CrossEncoder 精排 | 可选；多召回 20 个再压到 5 个送模型，控制上下文长度 |
| `llm.py` | 生成与解析 | JSON 输出、引用标注、资料不足拒答、解析兜底 |
| `metrics.py` | 评测指标 | Recall@k / Hit@k / MRR / nDCG@k / 拒答准确率 / 引用准确率 |

## 三个值得在面试里讲的取舍

**1. 为什么 BM25 也要自己写**
省一个依赖是次要的，主要是能把 `k1`（词频饱和）和 `b`（长度归一）在消融里当变量调，
并且说得清「为什么短文本块在 BM25 下有天然优势、所以块长要控制」。

**2. 为什么用 RRF 而不是加权分数**
BM25 分数量纲随 query 长度漂移，余弦相似度恒在 [0,1]，直接加权需要每路归一化且对分布敏感。
RRF 只看名次，天然鲁棒，也少一组需要调的超参。

**3. 为什么把「拒答」做成一等公民**
政务/安全场景里，答错比拒答代价高得多。评测集专门放 20 道不可答题，
把 `refused` 作为独立指标统计，而不是只看答案文本像不像。

## 已知局限

- 示例语料只有 3 篇 / 7 个块，检索指标已经饱和，真实数字必须在正式语料上重跑；
- 生成评测目前依赖人工抽检 + 关键词匹配，还没有做 LLM-as-judge；
- 精排在 CPU 上单条 query 增加约 100ms 延迟，未做批量优化。
