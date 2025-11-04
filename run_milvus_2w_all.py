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
BATCH_SIZE = 5000  # 插入批处理大小

# --- vvvv 新增：搜索配置 vvvv ---
SEARCH_LIMIT = 5  # Top-K
VERBOSE_PRINT_FIRST_N = 3  # 仅打印前 N 个查询的详细结果，设为 0 可关闭


# --- ^^^^ 新增：搜索配置 ^^^^ ---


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


def load_csv_and_insert(coll: Collection, csv_path=CSV_PATH):
    """
    读取 CSV，解析 embedding 字符串，并分批插入 Milvus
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
        return df

    print(f"Inserting {parsed_rows} rows in batches of {BATCH_SIZE}...")

    for i in range(0, parsed_rows, BATCH_SIZE):
        batch_df = df.iloc[i: i + BATCH_SIZE]
        print(f"  Inserting batch {i // BATCH_SIZE + 1} ({len(batch_df)} rows)...")

        entities = [
            batch_df["filePath"].fillna("").astype("string").tolist(),
            batch_df["className"].fillna("").astype("string").tolist(),
            batch_df["functionName"].fillna("").astype("string").tolist(),
            batch_df["vec"].tolist()
        ]

        coll.insert(entities)

    coll.flush()
    print(f"Insertion complete. Row count in Milvus: {coll.num_entities}")
    return df


#
# --- vvvvvv 函数已修改 vvvvvv ---
#
def run_all_searches(coll: Collection, df: pd.DataFrame):
    """
    遍历 DataFrame 中的所有向量，对每个向量执行搜索，并统计性能。
    """
    print("\n--- Starting Batch Search (Querying all vectors) ---")

    # 1. 加载 Collection 到内存
    coll.load()
    print("Collection loaded into memory.")

    # 2. 准备搜索参数和查询数据
    search_params = {"metric_type": "COSINE", "params": {"ef": 128}}

    # 我们将使用 df 中解析好的 'vec' 列作为查询向量
    # 注意：这里我们查询的是原始数据，而不是 Milvus ID
    query_vectors = df["vec"].tolist()
    original_data = df[["filePath", "functionName"]].to_dict('records')

    num_queries = len(query_vectors)
    if num_queries == 0:
        print("No queries to run.")
        return

    print(f"Preparing to run {num_queries} queries (Top-{SEARCH_LIMIT})...")

    # 3. 循环执行搜索并计时
    all_search_times_ms = []
    total_start_time = time.time()

    for i in range(num_queries):
        q_vec = query_vectors[i]

        # 计时单次搜索
        search_start_time = time.time()

        res = coll.search(
            data=[q_vec],
            anns_field="vec",
            param=search_params,
            limit=SEARCH_LIMIT,
            expr=None,
            output_fields=["id", "filePath", "className", "functionName"]
        )

        ms = (time.time() - search_start_time) * 1000
        all_search_times_ms.append(ms)

        # 打印进度和前 N 个查询的详细信息
        if i < VERBOSE_PRINT_FIRST_N:
            print(
                f"\n[Query {i + 1}/{num_queries}] (Source: {original_data[i]['filePath']} -> {original_data[i]['functionName']})")
            print(f"  Search done in {ms:.2f} ms. Top-{SEARCH_LIMIT}:")
            top_ids = []
            for hit in res[0]:
                sim = 1.0 - float(hit.distance)  # COSINE 距离转为相似度
                print(f"    id={hit.entity.get('id')}, "
                      f"filePath={hit.entity.get('filePath')}, "
                      f"func={hit.entity.get('functionName')}, "
                      f"distance={hit.distance:.4f}, cosine_sim≈{sim:.4f}")
                top_ids.append(int(hit.entity.get('id')))
            print(f"  Top-{SEARCH_LIMIT} IDs = {top_ids}")

        # 打印进度
        if (i + 1) % 1000 == 0 and i >= VERBOSE_PRINT_FIRST_N:
            print(f"  ... completed {i + 1}/{num_queries} queries.")

    total_end_time = time.time()
    print("... Batch search finished.")

    # 4. 计算并打印统计信息
    total_duration_s = total_end_time - total_start_time
    avg_time_ms = np.mean(all_search_times_ms)
    p95_time_ms = np.percentile(all_search_times_ms, 95)
    p99_time_ms = np.percentile(all_search_times_ms, 99)
    qps = num_queries / total_duration_s if total_duration_s > 0 else 0

    print("\n--- Overall Search Performance ---")
    print(f"Total Queries Executed: {num_queries}")
    print(f"Total Time Taken:       {total_duration_s:.2f} seconds")
    print(f"Queries Per Second (QPS): {qps:.2f}")
    print("--- Latency ---")
    print(f"Average Query Latency:  {avg_time_ms:.2f} ms")
    print(f"P95 Query Latency:      {p95_time_ms:.2f} ms (95% of queries < this time)")
    print(f"P99 Query Latency:      {p99_time_ms:.2f} ms (99% of queries < this time)")


#
# --- ^^^^^^ 函数已修改 ^^^^^^ ---
#

def main():
    ensure_connection()
    coll = recreate_collection()
    create_indexes(coll)

    # 1. 加载并插入数据
    df = load_csv_and_insert(coll, CSV_PATH)

    if df.empty or len(df) == 0:
        print("No data was inserted, exiting.")
        return

    # 2. 运行批量搜索测试
    run_all_searches(coll, df)


if __name__ == "__main__":
    main()