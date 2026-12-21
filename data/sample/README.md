# 示例语料说明

`docs.jsonl` 中的 3 篇文档是**合成的**，仅用于跑通「切块 → 索引 → 检索 → 评测」链路与单元测试，
**不是真实法规条文**，不能作为业务依据。

正式实验请把采集到的公开文档放进 `data/raw/`（每行一个 JSON，字段 `id / title / text / source`），
然后执行：

```bash
python scripts/build_index.py --data data/raw --out data/index \
    --strategy recursive --size 400 --embedder BAAI/bge-small-zh-v1.5 --backend faiss
```

`data/raw/*` 已加入 `.gitignore`：语料体积大且可能含敏感信息，不入库，只在 `docs/data_card.md` 记录规模与来源。
