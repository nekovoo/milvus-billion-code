# save as build_real_2w.py (FIXED)
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pandas as pd
import numpy as np
import time
from tqdm import tqdm

# --- vvvvvv 全局配置 (已修改) vvvvvv ---
MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices_real_2w"  # <--- 新 Collection 名
DIM = 768
CSV_PATH = "embedding.csv"  # <--- 使用你的真实数据
INSERT_BATCH_SIZE = 5000  # <--- 2w条数据用 5000 即可
DATA_CACHE_PATH = "benchmark_data_real_2w.parquet"  # <--- 新 Parquet 缓存


# --- ^^^^^^ 全局配置 (已修改) ^^^^^^ ---


def parse_embedding_string(s: str) -> list[float] | None:
    """
    解析 "tensor([...])" 字符串，并进行 L2 归一化
    """
    if not isinstance(s, str):
        return None
    s = s.strip()

    if s.startswith("tensor([") and s.endswith("])"):
        s = s.strip("tensor([])")
    elif s.startswith("[") and s.endswith("]"):
        s = s.strip("[]")

    try:
        vec = [float(x.strip()) for x in s.split(',')]
        if len(vec) != DIM:
            print(f"Warning: Parsed vector dim {len(vec)} != {DIM}. Skipping row.")
            return None

        np_vec = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(np_vec) + 1e-9
        normalized_vec = np_vec / norm
        return normalized_vec.tolist()

    except Exception as e:
        print(f"Error parsing string '{s}': {e}")
        return None


def ensure_connection():
    connections.connect(alias="default", uri=MILVUS_URI)
    print("Connected to Milvus at", MILVUS_URI)


def recreate_collection():
    if utility.has_collection(COLLECTION):
        utility.drop_collection(COLLECTION)
        print("Dropped existing collection:", COLLECTION)

    # 定义所有字段 (和 20w 的库保持一致)
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="filePath", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="className", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="functionName", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="functionType", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="loc", dtype=DataType.INT64),
        FieldSchema(name="code", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    ]

    schema = CollectionSchema(fields, description="Full real code slice embeddings (2w)")
    coll = Collection(name=COLLECTION, schema=schema, shards_num=2)
    print("Created collection with FULL schema:", COLLECTION)
    return coll


def create_indexes(coll: Collection):
    coll.create_index("filePath", index_params={"index_type": "INVERTED"})
    coll.create_index("className", index_params={"index_type": "INVERTED"})
    print("Created scalar indexes.")

    index_params = {
        "index_type": "HNSW",
        "metric_type": "L2",
        "params": {"M": 16, "efConstruction": 200}
    }

    print("Creating HNSW index (Metric: L2)...")
    start_index = time.time()
    coll.create_index("vec", index_params)
    print(f"Indexes created (HNSW/L2). Time taken: {time.time() - start_index:.2f} s")


def load_csv_and_insert(coll: Collection, csv_path=CSV_PATH):
    print(f"\n--- Loading and Inserting Data ---")
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    initial_rows = len(df)
    print(f"Loaded {initial_rows} rows.")

    print("Parsing 'embedding' column (with L2 normalization)...")
    df['vec'] = df['embedding'].apply(parse_embedding_string)
    df = df.dropna(subset=['vec'])

    # 填充空值
    df["filePath"] = df["filePath"].fillna("").astype("string")
    df["className"] = df["className"].fillna("").astype("string")
    df["functionName"] = df["functionName"].fillna("").astype("string")
    df["functionType"] = df["functionType"].fillna("").astype("string")

    # --- vvvvvv 这是修复后的代码 vvvvvv ---
    # 1. 使用 pd.to_numeric，errors='coerce' 会把所有“坏”值（像文件路径）强制变成 NaN
    df["loc"] = pd.to_numeric(df["loc"], errors='coerce')
    # 2. 现在，我们把所有 NaN (无论是原本的还是刚生成的) 都填充为 0
    df["loc"] = df["loc"].fillna(0).astype("int64")
    # --- ^^^^^^ 这是修复后的代码 ^^^^^^ ---

    df["code"] = df["code"].fillna("").astype("string")
    df['code'] = df['code'].str.slice(0, 65535)

    parsed_rows = len(df)
    print(f"Successfully parsed and normalized {parsed_rows} / {initial_rows} embeddings.")

    if parsed_rows == 0:
        print("Error: No embeddings were successfully parsed.")
        return pd.DataFrame()

    print(f"Inserting {parsed_rows} rows (with full data) in batches of {INSERT_BATCH_SIZE}...")
    all_batch_dfs = []
    for i in tqdm(range(0, parsed_rows, INSERT_BATCH_SIZE), desc="Inserting batches", unit="batch"):
        batch_df = df.iloc[i: i + INSERT_BATCH_SIZE].copy()

        entities = [
            batch_df["filePath"].tolist(),
            batch_df["className"].tolist(),
            batch_df["functionName"].tolist(),
            batch_df["functionType"].tolist(),
            batch_df["loc"].tolist(),
            batch_df["code"].tolist(),
            batch_df["vec"].tolist()
        ]

        mr = coll.insert(entities)
        batch_df['milvus_id'] = list(mr.primary_keys)
        all_batch_dfs.append(batch_df)

    print("Flushing data...")
    coll.flush()
    print(f"Insertion complete. Row count in Milvus: {coll.num_entities}")
    full_df = pd.concat(all_batch_dfs)
    return full_df


def main():
    ensure_connection()
    coll = recreate_collection()

    df = load_csv_and_insert(coll, CSV_PATH)

    if df.empty or len(df) == 0:
        print("No data was inserted, exiting.")
        return

    create_indexes(coll)

    print(f"\nSaving FULL benchmark data to {DATA_CACHE_PATH}...")

    try:
        df.to_parquet(DATA_CACHE_PATH, index=False, engine='auto')
        print("Data saved successfully with 'pyarrow' engine.")
    except Exception as e:
        print(f"Error saving Parquet file with 'pyarrow': {e}")
        print("Attempting with 'fastparquet' engine...")
        try:
            df.to_parquet(DATA_CACHE_PATH, index=False, engine='fastparquet')
            print("Data saved successfully with 'fastparquet' engine.")
        except Exception as e2:
            print(f"CRITICAL: Failed to save Parquet with both engines. Error: {e2}")


if __name__ == "__main__":
    main()