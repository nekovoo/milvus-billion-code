# save as search_app.py (FINAL-FIXED)
from pymilvus import connections, Collection, utility
import pandas as pd
import numpy as np
import time
import random

# --- 全局配置 ---
MILVUS_URI = "http://localhost:19530"
COLLECTION = "code_slices_full"
DATA_CACHE_PATH = "benchmark_data_full.parquet"
TOP_K = 5


def ensure_connection():
    try:
        connections.connect(alias="default", uri=MILVUS_URI)
        print(f"✅ Connected to Milvus at {MILVUS_URI}")
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        print("Please ensure Milvus is running (docker-compose up -d).")
        exit(1)


def get_random_samples(df, n=3):
    """从 DataFrame 中随机抽取样本以便用户复制ID"""
    print("\n--- 💡 随机ID示例 (可复制) ---")
    samples = df.sample(n)
    for _, row in samples.iterrows():
        print(f"  ID: {row['milvus_id']}  (File: {row['filePath']})")
    print("---------------------------------")


def search_by_id(coll: Collection, query_id: int):
    """
    根据 Milvus ID 查找 Top-K 相似项
    """
    print(f"\n--- 🔍 正在查询 ID: {query_id} ---")

    # 1. 根据 ID 获取该条目的向量
    try:
        expr = f"id == {query_id}"
        res = coll.query(
            expr=expr,
            output_fields=["vec", "filePath", "functionName"]
        )

        if not res:
            print(f"Error: 找不到 ID {query_id}")
            return
    except Exception as e:
        print(f"Error retrieving vector for ID: {e}")
        return

    query_vec = res[0]['vec']
    query_info = f"Source: {res[0]['filePath']} -> {res[0]['functionName']}"
    print(f"✅ 成功获取查询向量。{query_info}")

    # 2. 使用该向量进行搜索
    search_params = {
        "metric_type": "L2",
        "params": {"ef": 128}
    }

    print("🚀 正在执行向量搜索...")
    start_search = time.time()

    output_fields_we_want = [
        "id", "filePath", "className", "functionName",
        "functionType", "loc", "code"
    ]

    res_search = coll.search(
        data=[query_vec],
        anns_field="vec",
        param=search_params,
        limit=TOP_K,
        expr=None,
        output_fields=output_fields_we_want
    )

    search_time = (time.time() - start_search) * 1000
    print(f"✅ 搜索完成 (耗时: {search_time:.2f} ms)")

    # 3. 打印漂亮的结果
    print("\n--- 🌟 Top-K 搜索结果 ---")
    hits = res_search[0]
    for i, hit in enumerate(hits):
        is_self = " (Self!)" if hit.id == query_id else ""

        print(f"\n--- 结果 #{i + 1} (ID: {hit.id}, 距离: {hit.distance:.6f}){is_self} ---")

        entity = hit.entity
        print(f"  File: {entity.get('filePath')}")
        print(f"  Func: {entity.get('functionName')} (Type: {entity.get('functionType')})")
        print(f"  LoC:  {entity.get('loc')}")

        # --- vvvvvv 关键修复 vvvvvv ---
        # 错误：entity.get('code', 'N/A') 会传递 3 个参数
        # 修复：必须分两步走，先 get，再检查 None
        code_val = entity.get('code')
        if code_val is None or code_val == "":
            code_val = "[No Code Snippet]"

        code_snippet = code_val.strip().replace('\n', ' ')
        if len(code_snippet) > 100:
            code_snippet = code_snippet[:100] + "..."
        # --- ^^^^^^ 关键修复 ^^^^^^ ---

        print(f"  Code: {code_snippet}")


def main():
    ensure_connection()

    if not utility.has_collection(COLLECTION):
        print(f"Error: Collection '{COLLECTION}' 不存在。")
        print(f"请先运行 (已升级的) 'build_and_save.py' 来构建数据库。")
        return

    coll = Collection(name=COLLECTION)

    try:
        df = pd.read_parquet(DATA_CACHE_PATH)
    except FileNotFoundError:
        print(f"Error: 缓存文件 '{DATA_CACHE_PATH}' 不存在。")
        print(f"请先运行 (已升级的) 'build_and_save.py' 来创建它。")
        return

    print("Loading collection into memory...")
    coll.load()
    print("✅ Collection 已加载。")

    get_random_samples(df, n=3)

    while True:
        try:
            user_input = input("\n请输入一个 Milvus ID 进行查询 (或 'r' 换一批随机ID, 'q' 退出): ")

            if user_input.lower() == 'q':
                break
            if user_input.lower() == 'r':
                get_random_samples(df, n=3)
                continue

            query_id = int(user_input)
            search_by_id(coll, query_id)
        except ValueError:
            print("❌ 输入无效，请输入一个数字 ID。")
        except Exception as e:
            # 捕获我们在 search_by_id 中未预料到的任何错误
            print(f"发生意外错误: {e}")
            # 打印更详细的堆栈跟踪
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()