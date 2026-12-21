.PHONY: install index eval test demo clean

install:
	pip install -r requirements.txt pytest

# 用示例语料 + 离线 embedder 建索引（CI / 冒烟）
index-sample:
	python scripts/build_index.py --data data/sample --out data/index --strategy recursive --size 260 --embedder hashing --backend numpy

# 正式语料 + bge 向量 + faiss
index:
	python scripts/build_index.py --data data/raw data/sample --out data/index --strategy recursive --size 400 --embedder BAAI/bge-small-zh-v1.5 --backend faiss

eval:
	python scripts/run_eval.py --index data/index --eval data/eval/eval_set.jsonl --modes bm25 vector hybrid --out results

eval-rerank:
	python scripts/run_eval.py --index data/index --eval data/eval/eval_set.jsonl --modes hybrid --rerank --out results

test:
	python -m pytest tests -q

demo:
	python scripts/demo.py --index data/index

clean:
	rm -rf data/index/* results/*.json .pytest_cache
