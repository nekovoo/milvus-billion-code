# save as run_benchmark_real_2w.py
from pymilvus import (
    connections, Collection, utility
)
import pandas as pd
import numpy as np
import time
from tqdm import tqdm

# --- vvvvvv 全局配置 (已修改) vvvvvv ---
MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices_real_2w"  # <--- 匹配新 Collection
DATA_CACHE_PATH = "benchmark_data_real_2w.parquet"  # <--- 匹配新 Parquet
# --- ^^^^^^ 全局配置 (已修改) ^^^^^^ ---

# --- 搜索配置 ---
SEARCH_LIMIT_TOP_K = 5
SEARCH_EF_PARAM = 128
VERBOSE_PRINT_FIRST_N = 3
SEARCH_BATCH_SIZE = 5000  # <--- 匹配 2w 数据量


def ensure_connection():
    connections.connect(alias="default", uri=MILVUS_URI)
    print("Connected to Milvus at", MILVUS_URI)


def run_benchmark_search(coll: Collection, df: pd.DataFrame):
    print("\n--- 🚀 Starting Benchmark (Batch Search) ---")
    print("Loading collection into memory...")
    start_load = time.time()

    coll.load()
    print(f"Collection loaded/verified. Time taken: {time.time() - start_load:.2f} s")

    query_vectors = df['vec'].tolist()
    ground_truth_ids = df['milvus_id'].tolist()
    num_queries = len(query_vectors)

    if num_queries == 0:
        print("No queries to run.")
        return

    search_params = {
        "metric_type": "L2",
        "params": {"ef": SEARCH_EF_PARAM}
    }

    print(f"Executing {num_queries} queries (Top-{SEARCH_LIMIT_TOP_K}) with ef={SEARCH_EF_PARAM} (Metric: L2)...")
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
            output_fields=["id"] # 基准测试只关心 ID 和速度
        )
        all_results.extend(res_batch)

    total_time_s = (time.time() - total_benchmark_start_time)

    if len(all_results) != num_queries:
        print(f"Warning: Number of results ({len(all_results)}) does not match number of queries ({num_queries}).")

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
    print("  (Note: Recall should be ~100%)")

    if VERBOSE_PRINT_FIRST_N > 0:
        print(f"\n--- Result Examples (First {VERBOSE_PRINT_FIRST_N} Queries) ---")
        for i in range(min(num_queries, VERBOSE_PRINT_FIRST_N)):
            # 注意：这里的 filePath 是从本地 df 读的，不是从 Milvus 返回的
            print(f"  Query (ID={ground_truth_ids[i]}, filePath={df.iloc[i]['filePath']}):")
            hits = all_results[i]
            for hit in hits:
                is_self = " (Self!)" if hit.entity.get('id') == ground_truth_ids[i] else ""
                print(f"    - Hit ID: {hit.entity.get('id')}, Dist: {hit.distance:.6f}{is_self}")

    print("--- Benchmark Finished ---")


def main():
    ensure_connection()

    if not utility.has_collection(COLLECTION):
        print(f"Error: Collection '{COLLECTION}' does not exist.")
        print("Please run 'build_real_2w.py' first.") # <--- 修改了提示
        return

    coll = Collection(name=COLLECTION)

    try:
        print(f"Loading benchmark data from {DATA_CACHE_PATH}...")
        df = pd.read_parquet(DATA_CACHE_PATH)
        print(f"Loaded {len(df)} query vectors and IDs.")
    except Exception as e:
        print(f"Error loading {DATA_CACHE_PATH}: {e}")
        print("Trying with 'fastparquet' engine...")
        try:
            df = pd.read_parquet(DATA_CACHE_PATH, engine='fastparquet')
            print(f"Loaded {len(df)} query vectors and IDs with 'fastparquet'.")
        except Exception as e2:
            print(f"CRITICAL: Failed to load Parquet with both engines. Error: {e2}")
            return

    run_benchmark_search(coll, df)


if __name__ == "__main__":
    main()