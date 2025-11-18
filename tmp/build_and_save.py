# save as build_index_and_save_data.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pandas as pd
import numpy as np
import time
from tqdm import tqdm

# --- 全局配置 ---
MILVUS_URI = "http://localhost:19530"
# (重要) 使用新的 Collection 名，存放归一化的数据
COLLECTION = "code_slices_csv_200k_norm"
DIM = 768
CSV_PATH = "embedding_200000.csv"
INSERT_BATCH_SIZE = 10000

# (重要) 这是我们保存查询数据的文件
DATA_CACHE_PATH = "benchmark_data.parquet"

# --- 搜索配置 ---
SEARCH_LIMIT_TOP_K = 5
SEARCH_EF_PARAM = 128
VERBOSE_PRINT_FIRST_N = 3
SEARCH_BATCH_SIZE = 10000


# ---

def parse_embedding_string(s: str) -> list[float] | None:
    """
    解析 "tensor([...])" 字符串，并进行 L2 归一化 (Normalization)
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
        if len(vec) != DIM:
            return None

        np_vec = np.array(vec, dtype=np.float32)
        # 添加 1e-9 防止除以零
        norm = np.linalg.norm(np_vec) + 1e-9
        normalized_vec = np_vec / norm
        return normalized_vec.tolist()

    except Exception:
        return None


# (ensure_connection, recreate_collection, create_indexes, load_csv_and_insert...
#  这些函数和我们上一版带归一化的代码 *完全一样*)
#
# (为节省空间，这里省略了它们... 你可以从上一条回复复制)
# (或者，我把它们放在这个代码块的末尾)
# ...
# ... (假设 load_csv_and_insert 在这里) ...
#

# (这是 run_benchmark_search，在这里它只是“可选的”，
#  主要用来验证索引构建成功)
def run_benchmark_search(coll: Collection, df: pd.DataFrame):
    print("\n--- 🚀 Starting Benchmark (Batch Search) ---")
    print("Loading collection into memory...")
    start_load = time.time()
    coll.load()
    print(f"Collection loaded. Time taken: {time.time() - start_load:.2f} s")

    query_vectors = df['vec'].tolist()
    ground_truth_ids = df['milvus_id'].tolist()
    num_queries = len(query_vectors)

    if num_queries == 0:
        print("No queries to run.")
        return

    search_params = {
        "metric_type": "COSINE",
        "params": {"ef": SEARCH_EF_PARAM}
    }

    print(f"Executing {num_queries} queries (Top-{SEARCH_LIMIT_TOP_K}) with ef={SEARCH_EF_PARAM}...")
    print(f"Using Search Batch Size: {SEARCH_BATCH_SIZE}")

    all_results = []
    total_benchmark_start_time = time.time()

    for i in tqdm(range(0, num_queries, SEARCH_BATCH_SIZE), desc="Searching batches", unit="batch"):
        batch_vectors = query_vectors[i: i + SEARCH_BATCH_SIZE]
        if not batch_vectors: continue

        res_batch = coll.search(
            data=batch_vectors,
            anns_field="vec",
            param=search_params,
            limit=SEARCH_LIMIT_TOP_K,
            expr=None,
            output_fields=["id"]
        )
        all_results.extend(res_batch)

    total_time_s = (time.time() - total_benchmark_start_time)

    print(f"\n--- 📊 Benchmark Report (Data Size: {num_queries}) ---")

    avg_time_ms = (total_time_s * 1000) / num_queries
    qps = num_queries / total_time_s

    print("--- Performance ---")
    print(f"  Total Queries: {num_queries}")
    print(f"  Total Time:    {total_time_s:.2f} seconds")
    print(f"  Avg Latency:   {avg_time_ms:.4f} ms/query")
    print(f"  QPS (Queries Per Second): {qps:.2f}")

    print("\nCalculating recall (self-hit rate)...")
    top_1_hits = 0
    top_k_hits = 0

    for i in range(num_queries):
        query_id = ground_truth_ids[i]
        result_hits = all_results[i]
        result_ids = [hit.entity.get('id') for hit in result_hits]

        if result_ids and result_ids[0] == query_id:
            top_1_hits += 1
        if query_id in result_ids:
            top_k_hits += 1

    print("\n--- Accuracy (Self-Hit Recall) ---")
    print(f"  Top-1 Self-Hit Rate (Recall@1): {top_1_hits} / {num_queries} ({(top_1_hits / num_queries) * 100:.2f}%)")
    print(
        f"  Top-{SEARCH_LIMIT_TOP_K} Self-Hit Rate (Recall@{SEARCH_LIMIT_TOP_K}): {top_k_hits} / {num_queries} ({(top_k_hits / num_queries) * 100:.2f}%)")
    print("  (Note: Recall should now be ~100%)")

    if VERBOSE_PRINT_FIRST_N > 0:
        print(f"\n--- Result Examples (First {VERBOSE_PRINT_FIRST_N} Queries) ---")
        for i in range(min(num_queries, VERBOSE_PRINT_FIRST_N)):
            print(f"  Query (ID={ground_truth_ids[i]}, filePath={df.iloc[i]['filePath']}):")
            hits = all_results[i]
            for hit in hits:
                sim = 1.0 - float(hit.distance)
                is_self = " (Self!)" if hit.entity.get('id') == ground_truth_ids[i] else ""
                print(f"    - Hit ID: {hit.entity.get('id')}, Dist: {hit.distance:.4f}, Sim: {sim:.4f}{is_self}")

    print("--- Build & Benchmark Finished ---")


# --- (这里是脚本 1 缺少的函数) ---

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
    print("Creating HNSW index (this may take a minute for 200k vectors)...")
    start_index = time.time()
    coll.create_index("vec", index_params)
    print(f"Indexes created (HNSW/COSINE). Time taken: {time.time() - start_index:.2f} s")


def load_csv_and_insert(coll: Collection, csv_path=CSV_PATH):
    print(f"\n--- Loading and Inserting Data ---")
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    initial_rows = len(df)
    print(f"Loaded {initial_rows} rows.")

    print("Parsing 'embedding' column (with L2 normalization)...")
    df['vec'] = df['embedding'].apply(parse_embedding_string)
    df = df.dropna(subset=['vec'])
    parsed_rows = len(df)
    print(f"Successfully parsed and normalized {parsed_rows} / {initial_rows} embeddings.")

    if parsed_rows == 0:
        print("Error: No embeddings were successfully parsed.")
        return pd.DataFrame()

    print(f"Inserting {parsed_rows} rows in batches of {INSERT_BATCH_SIZE}...")
    all_batch_dfs = []
    for i in tqdm(range(0, parsed_rows, INSERT_BATCH_SIZE), desc="Inserting batches", unit="batch"):
        batch_df = df.iloc[i: i + INSERT_BATCH_SIZE].copy()
        entities = [
            batch_df["filePath"].fillna("").astype("string").tolist(),
            batch_df["className"].fillna("").astype("string").tolist(),
            batch_df["functionName"].fillna("").astype("string").tolist(),
            batch_df["vec"].tolist()
        ]
        mr = coll.insert(entities)
        batch_df['milvus_id'] = mr.primary_keys
        all_batch_dfs.append(batch_df)

    print("Flushing data...")
    coll.flush()
    print(f"Insertion complete. Row count in Milvus: {coll.num_entities}")
    full_df = pd.concat(all_batch_dfs)
    return full_df


# --- (脚本 1 的 main 函数) ---

def main():
    ensure_connection()
    coll = recreate_collection()

    # 1. 插入数据，并获取包含 Milvus ID 和归一化 vec 的 df
    df = load_csv_and_insert(coll, CSV_PATH)

    if df.empty or len(df) == 0:
        print("No data was inserted, exiting.")
        return

    # 2. 创建索引
    create_indexes(coll)

    # 3. (可选) 立即运行一次基准测试
    run_benchmark_search(coll, df)

    # 4. --- vvvvvv 关键新增步骤 vvvvvv ---
    print(f"\nSaving benchmark data (IDs and vectors) to {DATA_CACHE_PATH}...")
    # 我们只需要这三列来进行未来的基准测试
    df_to_save = df[['milvus_id', 'vec', 'filePath']]
    df_to_save.to_parquet(DATA_CACHE_PATH, index=False)
    print("Data saved successfully.")
    # --- ^^^^^^ 关键新增步骤 ^^^^^^ ---


if __name__ == "__main__":
    main()