# save as make_parquet.py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
rng = np.random.default_rng(42)

N = 1000
DIM = 384

# 三种语言，分布随便 mock 一下
langs = rng.choice(["python","java","cpp"], size=N, p=[0.5,0.3,0.2])
repo_ids = rng.integers(low=100, high=110, size=N)  # 10个仓之间分布
ids = np.arange(1, N+1, dtype=np.int64)

# 生成随机向量并做 L2 归一化，便于用 COSINE
vecs = rng.normal(size=(N, DIM)).astype("float32") #实际上是一个矩阵
norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
vecs = vecs / norms

# Parquet 里我们把向量存成 Python list（Arrow 会识别为 list<float>）
rows = []
for i in range(N):
    rows.append({
        "id": int(ids[i]),
        "repo_id": int(repo_ids[i]),
        "lang": str(langs[i]),
        "vec": vecs[i].tolist()
    })
df = pd.DataFrame(rows)

# 写 parquet
table = pa.Table.from_pandas(df, preserve_index=False)
pq.write_table(table, "embeddings_k.parquet")

print("Wrote embeddings_k.parquet with", N, "rows.")
