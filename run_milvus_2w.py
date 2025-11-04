# save as run_milvus_demo_csv.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pandas as pd
import numpy as np
import time

# --- 全局配置 ---
MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices_csv"
DIM = 768
CSV_PATH = "embedding.csv"
BATCH_SIZE = 5000  # <--- 新增：定义批处理大小


# ---

def parse_embedding_string(s: str) -> list[float] | None:
    """
    解析 "tensor([ 7.9825e-01,  ..., -4.4406e-01])" 格式的字符串
    """
    if not isinstance(s, str):
        return None
    s = s.strip()

    if s.startswith("tensor([") and s.endswith("])"):
        s = s[8:-2]
    elif s.startswith("[") and s.endswith("]"):
        s = s[1:-1]

    try:
        vec = [float(x.strip()) for x in s.split(',')]
        if len(vec) == DIM:
            return vec
        else:
            return None
    except Exception:
        return None


def ensure_connection():
    connections.connect(alias="default", uri=MILVUS_URI)
    print("Connected to Milvus at", MILVUS_URI)


def recreate_collection():
    if utility.has_collection(COLLECTION):
        utility.drop_collection(COLLECTION)
        print("Dropped existing collection:", COLLECTION)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="filePath", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="className", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="functionName", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]
    schema = CollectionSchema(fields, description="demo: code slice embeddings from csv")
    coll = Collection(name=COLLECTION, schema=schema, shards_num=2)
    print("Created collection:", COLLECTION)
    return coll


def create_indexes(coll: Collection):
    coll.create_index("filePath", index_params={"index_type": "INVERTED"})
    print("Created scalar index for 'filePath'.")

    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200}
    }
    coll.create_index("vec", index_params)
    print("Indexes created (HNSW/COSINE).")


#
# --- vvvvvv 函数已修改 vvvvvv ---
#
def load_csv_and_insert(coll: Collection, csv_path=CSV_PATH):
    """
    读取 CSV，解析 embedding 字符串，并分批插入 Milvus
    """
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    initial_rows = len(df)
    print(f"Loaded {initial_rows} rows.")

    print("Parsing 'embedding' column...")
    df['vec'] = df['embedding'].apply(parse_embedding_string)

    df = df.dropna(subset=['vec'])
    parsed_rows = len(df)
    print(f"Successfully parsed {parsed_rows} / {initial_rows} embeddings.")

    if parsed_rows == 0:
        print("Error: No embeddings were successfully parsed. Check DIM or string format.")
        return df

    # --- 修改：分批插入 ---
    print(f"Inserting {parsed_rows} rows in batches of {BATCH_SIZE}...")
    first_inserted_id = None

    for i in range(0, parsed_rows, BATCH_SIZE):
        batch_df = df.iloc[i: i + BATCH_SIZE]
        print(f"  Inserting batch {i // BATCH_SIZE + 1} ({len(batch_df)} rows)...")

        # 准备当前批次的数据
        entities = [
            batch_df["filePath"].fillna("").astype("string").tolist(),
            batch_df["className"].fillna("").astype("string").tolist(),
            batch_df["functionName"].fillna("").astype("string").tolist(),
            batch_df["vec"].tolist()
        ]

        mr = coll.insert(entities)

        if first_inserted_id is None:
            first_inserted_id = mr.primary_keys[0]

    # --- 修改：在所有批次插入后 F lush ---
    coll.flush()
    print(f"Insertion complete. First inserted ID: {first_inserted_id}")
    print("Row count in Milvus:", coll.num_entities)
    return df


#
# --- ^^^^^^ 函数已修改 ^^^^^^ ---
#

#
# --- vvvvvv 函数已修改 vvvvvv ---
#
def pick_query_from_csv(df: pd.DataFrame):
    """从 DataFrame 中挑选第一条样本作为查询向量，并打印信息。"""

    # --- 修改：直接选第一行 ---
    row = df.iloc[0]
    use_filter = False

    q_filePath = str(row["filePath"])
    q_className = str(row["className"])
    q_funcName = str(row["functionName"])
    q_vec = np.asarray(row["vec"], dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))

    # --- 修改：更新打印信息 ---
    print("\n[Query sample picked from CSV (First Row)]")
    print(f"  filePath={q_filePath}")
    print(f"  className={q_className}, functionName={q_funcName}")
    print(f"  vec_dim={q_vec.shape[0]}, L2_norm={q_norm:.6f}")
    # print(f"  vec_preview={np.array2string(q_vec[:10], precision=6, separator=', ')} ...")

    return q_filePath, q_funcName, q_vec, use_filter


#
# --- ^^^^^^ 函数已修改 ^^^^^^ ---
#

def simple_search(coll: Collection, q_vec: np.ndarray, use_filter: bool):
    coll.load()

    search_params = {"metric_type": "COSINE", "params": {"ef": 128}}
    expr = None

    start = time.time()
    res = coll.search(
        data=[q_vec.tolist()],
        anns_field="vec",
        param=search_params,
        limit=5,
        expr=expr,
        output_fields=["id", "filePath", "className", "functionName"]
    )
    ms = (time.time() - start) * 1000
    print(f"\nSearch done in {ms:.2f} ms. Top-5:")
    top_ids = []
    for hit in res[0]:
        sim = 1.0 - float(hit.distance)
        print(f"  id={hit.entity.get('id')}, "
              f"filePath={hit.entity.get('filePath')}, "
              f"func={hit.entity.get('functionName')}, "
              f"distance={hit.distance:.4f}, cosine_sim≈{sim:.4f}")
        top_ids.append(int(hit.entity.get('id')))
    print("Top-5 IDs =", top_ids)
    return top_ids


def main():
    ensure_connection()
    coll = recreate_collection()
    create_indexes(coll)

    df = load_csv_and_insert(coll, CSV_PATH)

    if df.empty:
        print("No data was inserted, exiting.")
        return

    q_filePath, q_funcName, q_vec, use_filter = pick_query_from_csv(df)
    top_ids = simple_search(coll, q_vec, use_filter)

    print("\n[Query Info]")
    print(f"  Query filePath: {q_filePath}")
    print(f"  Query funcName: {q_funcName}")
    print(f"  Found Top-5 IDs: {top_ids}")


if __name__ == "__main__":
    main()