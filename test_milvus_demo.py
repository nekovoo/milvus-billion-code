# save as verify_from_ids.py
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

# ======= 按上一脚本打印出来的值填写 =======
PARQUET_PATH = "embeddings_k.parquet"
QUERY_ID = 134              # ← 替换成刚才 print 出来的 QUERY_ID
TOP_IDS  = [134, 89, 499, 723, 856]  # ← 替换成刚才的 Top-5 IDs
PRINT_FULL_VECTOR = True     # True: 打印全部 384 维；False: 仅前 10 维
# =======================================

def l2(v): return float(np.linalg.norm(v))
def cos(a,b): return float(np.dot(a,b) / ((l2(a)*l2(b))+1e-12))

def get_vec(df, _id):
    row = df.loc[df["id"]==_id]
    if row.empty:
        raise ValueError(f"id={_id} not found in parquet")
    return np.asarray(row.iloc[0]["vec"], dtype=np.float32)

def preview_vec(v, k=10):
    if PRINT_FULL_VECTOR:
        return np.array2string(v, precision=6, separator=", ")
    return np.array2string(v[:k], precision=6, separator=", ") + f", ... (dim={v.shape[0]})"

def main():
    table = pq.read_table(PARQUET_PATH)
    df = table.to_pandas()

    # 1) 取出查询向量 & 打印
    q = get_vec(df, QUERY_ID)
    print(f"[Query] id={QUERY_ID}, dim={q.shape[0]}, L2={l2(q):.6f}")
    print("vec =", preview_vec(q))

    # 2) 依次取出 Top-N，并打印每个向量与计算过程
    sims = []
    dists = []
    for rid in TOP_IDS:
        v = get_vec(df, rid)
        sim = cos(q, v)
        dist = 1.0 - sim
        sims.append(sim)
        dists.append(dist)
        print(f"\n[Top] id={rid}, dim={v.shape[0]}, L2={l2(v):.6f}")
        print("vec =", preview_vec(v))
        print(f"calc: cosine_sim = (q·v)/(|q||v|) = {sim:.6f}  →  cosine_distance = 1 - sim = {dist:.6f}")

    # 3) 汇总
    if sims:
        print("\nSummary:")
        for rid, sim, dist in zip(TOP_IDS, sims, dists):
            print(f"  id={rid}: sim={sim:.6f}, dist={dist:.6f}  (Milvus distance≈dist)")

if __name__ == "__main__":
    main()
