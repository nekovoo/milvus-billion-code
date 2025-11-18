import csv
import numpy as np
import random
from tqdm import tqdm
import os  # 导入 os

# --- 🚀🚀🚀 在这里修改要生成的总行数 🚀🚀🚀 ---
TOTAL_ROWS_TO_GENERATE = 200000  # 示例：20 万
# ------------------------------------------------

# --- 其他配置 ---
DIM = 768  # 向量维度


# --- 辅助函数 ---

def generate_mock_embedding_string() -> str:
    """
    生成一个 768 维的随机向量，并格式化为 "tensor([num,num,...])" 字符串。

    使用 numpy 高效生成随机数 (范围 -0.5 到 0.5)，
    并格式化为科学计数法，以匹配你的解析器。
    """
    # 1. 高效生成随机向量
    # np.random.rand(DIM) -> 范围 [0.0, 1.0)
    # - 0.5 -> 范围 [-0.5, 0.5)
    vec = (np.random.rand(DIM) - 0.5).astype(np.float32)

    # 2. 转换为字符串列表，使用 .6e 格式 (例如 1.234567e-01)
    # 你的解析器使用 s.split(',') 和 x.strip()，所以我们不需要担心空格
    vec_str = ",".join([f"{x:.6e}" for x in vec])

    # 3. 返回最终的 tensor 格式字符串
    return f"tensor([{vec_str}])"


def generate_mock_row(i: int) -> list:
    """
    为一行生成所有 mock 字段。
    """

    # 1. 文件/类/函数 (生成一些重复，更真实)
    filePath = f"/src/com/example/service/File_{i // 100}.java"
    className = f"ServiceClass_{i // 10}"
    functionName = f"handleRequest_{i % 5}"
    functionType = random.choice(["METHOD", "CONSTRUCTOR", "STATIC_BLOCK"])

    # 2. 行号
    funcStartLine = random.randint(20, 5000)
    funcTotalLines = random.randint(5, 80)
    funcEndLine = funcStartLine + funcTotalLines

    funcBlockStartLine = funcStartLine + 1
    funcBlockTotalLines = max(1, funcTotalLines - 2)
    funcBlockEndLine = funcBlockStartLine + funcBlockTotalLines

    # 3. 其他
    memberInfo = random.choice(["public", "private", "protected", ""])
    loc = funcTotalLines
    code = f"// Mock code for {functionName} in {className}...\nint x = 1;"

    # 4. 关键：Embedding
    embedding = generate_mock_embedding_string()

    return [
        filePath, className, functionName, functionType,
        funcStartLine, funcEndLine, funcBlockStartLine, funcBlockEndLine,
        funcTotalLines, funcBlockTotalLines, memberInfo, loc, code, embedding
    ]


# --- 主函数 ---

def main():
    # --- 修改：直接使用全局变量 ---
    num_rows = TOTAL_ROWS_TO_GENERATE

    if num_rows <= 0:
        print("Error: TOTAL_ROWS_TO_GENERATE 必须大于 0。请修改脚本顶部的变量。")
        return  # 使用 return 替代 sys.exit()

    output_filename = f"embedding_{num_rows}.csv"

    headers = [
        "filePath", "className", "functionName", "functionType",
        "funcStartLine", "funcEndLine", "funcBlockStartLine", "funcBlockEndLine",
        "funcTotalLines", "funcBlockTotalLines", "memberInfo", "loc", "code", "embedding"
    ]

    print(f"Starting to generate {num_rows} rows into {output_filename}...")
    print(f"Vector Dimension: {DIM}")

    try:
        with open(output_filename, 'w', newline='', encoding='utf-8') as f:
            # 创建 CSV 写入器
            writer = csv.writer(f)

            # 1. 写入表头
            writer.writerow(headers)

            # 2. 逐行生成和写入数据
            # 使用 tqdm 显示进度条
            for i in tqdm(range(num_rows), desc="Generating rows", unit="row"):
                row = generate_mock_row(i)
                writer.writerow(row)

        print(f"\n✅ Success! Generated {output_filename} with {num_rows} rows.")
        print(f"   File size: {os.path.getsize(output_filename) / (1024 * 1024):.2f} MB")

    except Exception as e:
        print(f"\nAn error occurred: {e}")


if __name__ == "__main__":
    main()