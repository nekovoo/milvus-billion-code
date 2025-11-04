# save as run_milvus_demo.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pyarrow.parquet as pq
import numpy as np
import time

MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices"
DIM = 384

def ensure_connection():
    connections.connect(alias="default", uri=MILVUS_URI)
    print("Connected to Milvus at", MILVUS_URI)

def recreate_collection():
    if utility.has_collection(COLLECTION):
        utility.drop_collection(COLLECTION)
        print("Dropped existing collection:", COLLECTION)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="repo_id", dtype=DataType.INT64),
        FieldSchema(name="lang", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]
    schema = CollectionSchema(fields, description="demo: code slice embeddings")
    coll = Collection(name=COLLECTION, schema=schema, shards_num=2)
    print("Created collection:", COLLECTION)
    return coll

def create_indexes(coll: Collection):
    # 为标量字段建过滤索引（可选，但对 filter 有帮助）
    coll.create_index("repo_id", index_params={"index_type": "STL_SORT"})
    coll.create_index("lang", index_params={"index_type": "INVERTED"})

    # 为向量字段建 HNSW + COSINE 索引
    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200}
    }
    coll.create_index("vec", index_params)
    print("Indexes created (HNSW/COSINE).")

def load_parquet_and_insert(coll: Collection, parquet_path="embeddings_5k.parquet"):
    table = pq.read_table(parquet_path)
    df = table.to_pandas()

    # Milvus 的 insert 要求按字段顺序提供列表
    entities = [
        df["id"].astype("int64").tolist(),
        df["repo_id"].astype("int64").tolist(),
        df["lang"].astype("string").tolist(),
        df["vec"].tolist()  # list[list[float]]
    ]
    mr = coll.insert(entities)
    coll.flush()
    print(f"Inserted {len(df)} rows; insert mutation result: {mr.primary_keys[0]}..")
    # 统计一下
    print("Row count:", coll.num_entities)

def simple_search(coll: Collection):
    # 加载到内存（HNSW 就是驻内存索引；小数据几乎瞬间）
    coll.load()

    # 构造一个查询向量：取集合里的某个向量并加一点噪声
    # 这里直接随机生成一个单位向量也行
    q = np.random.normal(size=(1, DIM)).astype("float32")
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)

    # 搜索参数：HNSW 用 ef；topK 设 5
    search_params = {"metric_type": "COSINE", "params": {"ef": 128}}
    # 带一个过滤条件（只搜 python / 某些 repo）
    expr = "lang in ['python'] and repo_id in [100,101,102,103,104]"

    start = time.time()
    res = coll.search(
        data=q.tolist(),
        anns_field="vec",
        param=search_params,
        limit=5,
        expr=expr,
        output_fields=["id","repo_id","lang"]
    )
    ms = (time.time() - start) * 1000
    print(f"Search done in {ms:.2f} ms. Top-5:")
    for hit in res[0]:
        print(f"  id={hit.entity.get('id')}, repo_id={hit.entity.get('repo_id')}, "
              f"lang={hit.entity.get('lang')}, score={hit.distance:.4f}")

def main():
    ensure_connection()
    coll = recreate_collection()
    create_indexes(coll)
    load_parquet_and_insert(coll, "embeddings_k.parquet")
    simple_search(coll)

if __name__ == "__main__":
    main()
