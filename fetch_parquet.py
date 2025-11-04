import pyarrow.parquet as pq
import pandas as pd

# 打开 parquet 文件
table = pq.read_table("embeddings_k.parquet")

# 打印 schema（列名、类型）
print("Schema:")
print(table.schema)

# 打印前 5 行
df = table.to_pandas()
print("\n前 5 行数据:")
print(df.head())
