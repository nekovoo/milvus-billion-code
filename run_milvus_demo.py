# save as run_milvus_demo.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pyarrow.parquet as pq
import numpy as np
import time
import pandas as pd

MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices"
DIM = 384
PARQUET_PATH = "embeddings_k.parquet"   # ← 用你真实存在的文件名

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
    # 标量索引（可选，用于过滤加速）
    coll.create_index("repo_id", index_params={"index_type": "STL_SORT"})
    coll.create_index("lang", index_params={"index_type": "INVERTED"})
    # 向量索引 HNSW + COSINE
    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200}
    }
    coll.create_index("vec", index_params)
    print("Indexes created (HNSW/COSINE).")

def load_parquet_and_insert(coll: Collection, parquet_path=PARQUET_PATH):
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    entities = [
        df["id"].astype("int64").tolist(),
        df["repo_id"].astype("int64").tolist(),
        df["lang"].astype("string").tolist(),
        df["vec"].tolist()  # list[list[float]]
    ]
    mr = coll.insert(entities)
    coll.flush()
    print(f"Inserted {len(df)} rows; insert mutation result: {mr.primary_keys[0]}..")
    print("Row count:", coll.num_entities)
    return df  # 返还 DataFrame，后面选查询样本用

def pick_query_from_parquet(df: pd.DataFrame):
    """从 parquet 中挑一条满足过滤条件的样本作为查询向量，并打印信息。"""
    cand = df[(df["lang"] == "python") ]
    if cand.empty:
        # 兜底：如果没有符合过滤条件的，就不加过滤做一次搜索
        row = df.sample(1, random_state=42).iloc[0]
        use_filter = False
    else:
        row = cand.sample(1, random_state=42).iloc[0]
        use_filter = True

    q_id = int(row["id"])
    q_repo = int(row["repo_id"])
    q_lang = str(row["lang"])
    q_vec = np.asarray(row["vec"], dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))

    print("\n[Query sample picked from parquet]")
    print(f"  id={q_id}, repo_id={q_repo}, lang={q_lang}")
    print(f"  vec_dim={q_vec.shape[0]}, L2_norm={q_norm:.6f}")
    print(f"  vec_preview={np.array2string(q_vec[:10], precision=6, separator=', ')} ...")

    return q_id, q_repo, q_lang, q_vec, use_filter

def simple_search(coll: Collection, q_vec: np.ndarray, use_filter: bool):
    coll.load()

    # HNSW 搜索参数
    search_params = {"metric_type": "COSINE", "params": {"ef": 128}}

    expr = None
    if use_filter:
        expr = "lang in ['python'] and repo_id in [100,101,102,103,104]"

    start = time.time()
    res = coll.search(
        data=[q_vec.tolist()],
        anns_field="vec",
        param=search_params,
        limit=5,
        expr=expr,
        output_fields=["id","repo_id","lang"]
    )
    ms = (time.time() - start) * 1000
    print(f"\nSearch done in {ms:.2f} ms. Top-5:")
    top_ids = []
    for hit in res[0]:
        # Milvus 的 distance（COSINE）≈ 1 - cosine_similarity
        sim = 1.0 - float(hit.distance)
        print(f"  id={hit.entity.get('id')}, repo_id={hit.entity.get('repo_id')}, "
              f"lang={hit.entity.get('lang')}, distance={hit.distance:.4f}, cosine_sim≈{sim:.4f}")
        top_ids.append(int(hit.entity.get('id')))
    print("Top-5 IDs =", top_ids)
    return top_ids

def main():
    ensure_connection()
    coll = recreate_collection()
    create_indexes(coll)
    df = load_parquet_and_insert(coll, PARQUET_PATH)

    # 从 parquet 里挑一个样本作为查询向量（并打印它的信息）
    q_id, q_repo, q_lang, q_vec, use_filter = pick_query_from_parquet(df)

    # 真正执行检索
    top_ids = simple_search(coll, q_vec, use_filter)

    # 为后续“验证脚本”准备数据的提示
    print("\n[For verify]")
    print(f"  QUERY_ID = {q_id}")
    print(f"  TOP_IDS  = {top_ids}")
    print(f"  PARQUET  = '{PARQUET_PATH}'")

if __name__ == "__main__":
    main()
