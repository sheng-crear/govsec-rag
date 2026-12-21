# 语料来源登记

> 每采集一批语料就在此登记一行，便于复核与引用。`data/raw/*.jsonl` 不入库（见 `.gitignore`）。

| 批次 | 来源名称 | URL | 获取日期 | 篇数 | 快照哈希（SHA1，前 12 位） | 备注 |
|---|---|---|---|---|---|---|
| demo | 合成示例（非真实法规） | — | 2026-12-21 | 3 | — | 仅用于跑通链路，见 `data/sample/` |

字段说明：

- 快照哈希：对整理后的 `id + text` 拼接串取 SHA1 前 12 位，用于判断语料是否被替换；
- 来源只接受公开可访问页面；不含内部系统数据、个人隐私数据；
- 获取日期写到天，便于复现「当时页面内容」。

生成脚本（可选，整目录打包成一份 jsonl 时用）：

```python
import hashlib, json, sys
from pathlib import Path

p = Path(sys.argv[1])
rows, digest = [], hashlib.sha1()
for i, f in enumerate(sorted(p.glob("*.txt"))):
    text = f.read_text(encoding="utf-8").strip()
    doc = {"id": f"doc{i:04d}", "title": f.stem, "text": text, "source": str(f.name)}
    digest.update(doc["id"].encode()); digest.update(text.encode())
    rows.append(doc)
with (p.parent / "docs.jsonl").open("w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
print("docs:", len(rows), "sha1:", digest.hexdigest()[:12])
```
