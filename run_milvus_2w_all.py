# save as run_milvus_benchmark_200k_batched.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)
import pandas as pd
import numpy as np
import time
from tqdm import tqdm  # 导入 tqdm

# --- 全局配置 ---
MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices_csv_200k"
DIM = 768
CSV_PATH = "embedding_200000.csv"
INSERT_BATCH_SIZE = 10000

# --- 搜索配置 ---
SEARCH_LIMIT_TOP_K = 5
SEARCH_EF_PARAM = 128
VERBOSE_PRINT_FIRST_N = 3

# --- vvvvvv 关键修复 vvvvvv ---
SEARCH_BATCH_SIZE = 10000  # <--- 每次批量搜索的查询数量


# --- ^^^^^^ 关键修复 ^^^^^^ ---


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
    print("Creating HNSW index (this may take a minute for 200k vectors)...")
    start_index = time.time()
    coll.create_index("vec", index_params)
    print(f"Indexes created (HNSW/COSINE). Time taken: {time.time() - start_index:.2f} s")


def load_csv_and_insert(coll: Collection, csv_path=CSV_PATH):
    """
    读取 CSV，解析 embedding 字符串，分批插入 Milvus，并返回带 Milvus ID 的 DataFrame
    """
    print(f"\n--- Loading and Inserting Data ---")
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
        return pd.DataFrame()

    print(f"Inserting {parsed_rows} rows in batches of {INSERT_BATCH_SIZE}...")
    all_batch_dfs = []  # 存储带 ID 的批次

    # 使用 tqdm 显示插入进度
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


def run_benchmark_search(coll: Collection, df: pd.DataFrame):
    """
    使用 DataFrame 中的所有向量进行批量搜索，并报告性能统计。
    (已修改为分批查询以避免 gRPC 消息限制)
    """
    print("\n--- 🚀 Starting Benchmark (Batch Search) ---")
    print("Loading collection into memory (this may take a few seconds for 200k)...")
    start_load = time.time()
    coll.load()
    print(f"Collection loaded. Time taken: {time.time() - start_load:.2f} s")

    # 准备查询数据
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

    # --- vvvvvv 这是修复问题的核心 vvvvvv ---
    all_results = []  # 存储所有批次的结果
    total_benchmark_start_time = time.time()

    # 用一个循环把 200,000 次查询拆分成 20 次（每次 10,000）
    for i in tqdm(range(0, num_queries, SEARCH_BATCH_SIZE), desc="Searching batches", unit="batch"):

        # 1. 准备当前批次的查询向量
        batch_vectors = query_vectors[i: i + SEARCH_BATCH_SIZE]

        if not batch_vectors:
            continue

        # 2. 执行当前批次的搜索
        res_batch = coll.search(
            data=batch_vectors,  # <--- 只发送当前批次的向量
            anns_field="vec",
            param=search_params,
            limit=SEARCH_LIMIT_TOP_K,
            expr=None,
            output_fields=["id"]
        )

        # 3. 聚合结果
        all_results.extend(res_batch)

    total_time_s = (time.time() - total_benchmark_start_time)
    # --- ^^^^^^ 这是修复问题的核心 ^^^^^^ ---

    # 检查结果数量是否匹配
    if len(all_results) != num_queries:
        print(f"Warning: Number of results ({len(all_results)}) does not match number of queries ({num_queries}).")

    print(f"\n--- 📊 Benchmark Report (Data Size: {num_queries}) ---")

    # 1. 性能统计
    avg_time_ms = (total_time_s * 1000) / num_queries
    qps = num_queries / total_time_s

    print("--- Performance ---")
    print(f"  Total Queries: {num_queries}")
    print(f"  Total Time:    {total_time_s:.2f} seconds")
    print(f"  Avg Latency:   {avg_time_ms:.4f} ms/query")
    print(f"  QPS (Queries Per Second): {qps:.2f}")
    print(f"  (Note: Total Time includes Python loop overhead. QPS reflects overall throughput.)")

    # 2. 准确性/召回率统计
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
    print("  (Note: Ideally, recall should be 100%)")

    # 3. 打印前 N 个查询的示例结果
    if VERBOSE_PRINT_FIRST_N > 0:
        print(f"\n--- Result Examples (First {VERBOSE_PRINT_FIRST_N} Queries) ---")
        for i in range(min(num_queries, VERBOSE_PRINT_FIRST_N)):
            print(f"  Query (ID={ground_truth_ids[i]}, filePath={df.iloc[i]['filePath']}):")
            hits = all_results[i]

            for hit in hits:
                sim = 1.0 - float(hit.distance)
                is_self = " (Self!)" if hit.entity.get('id') == ground_truth_ids[i] else ""
                print(f"    - Hit ID: {hit.entity.get('id')}, Dist: {hit.distance:.4f}, Sim: {sim:.4f}{is_self}")

    print("--- Benchmark Finished ---")


def main():
    ensure_connection()
    coll = recreate_collection()

    df = load_csv_and_insert(coll, CSV_PATH)

    if df.empty or len(df) == 0:
        print("No data was inserted, exiting.")
        return

    create_indexes(coll)

    run_benchmark_search(coll, df)


if __name__ == "__main__":
    main()