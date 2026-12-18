
import json
import random
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


# ================= 配置 =================

INPUT_FILE = Path("data/msi_repair.jsonl")
OUTPUT_DIR = Path("data/split")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

RANDOM_SEED = 42

# ========================================


def load_jsonl(file_path):
    """读取 JSONL 文件，每行作为一条完整对话样本。"""
    data = []

    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"第 {line_num} 行 JSON 格式错误：{e}"
                )

            if not isinstance(item, dict):
                raise ValueError(f"第 {line_num} 行必须是 JSON 对象")

            messages = item.get("messages")

            if not isinstance(messages, list) or not messages:
                raise ValueError(
                    f"第 {line_num} 行缺少有效的 messages 数组"
                )

            roles = [m.get("role") for m in messages]

            if "user" not in roles or "assistant" not in roles:
                raise ValueError(
                    f"第 {line_num} 行必须包含 user 和 assistant 消息"
                )

            data.append(item)

    return data


def save_jsonl(data, file_path):
    """保存 JSONL，保留原始 ChatML 结构。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )


def split_dataset(data):
    """按 80:10:10 划分训练集、验证集和测试集。"""

    if len(data) < 10:
        raise ValueError("数据量太少，至少需要 10 条数据")

    # 第一次：80% 训练集，20% 临时集
    train_data, temp_data = train_test_split(
        data,
        test_size=0.2,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # 第二次：临时集平分为验证集和测试集
    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.5,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    return train_data, val_data, test_data


def main():
    random.seed(RANDOM_SEED)

    print("正在读取数据...")
    data = load_jsonl(INPUT_FILE)

    print(f"原始数据量：{len(data)}")

    train_data, val_data, test_data = split_dataset(data)

    # 保存文件
    save_jsonl(train_data, OUTPUT_DIR / "train.jsonl")
    save_jsonl(val_data, OUTPUT_DIR / "validation.jsonl")
    save_jsonl(test_data, OUTPUT_DIR / "test.jsonl")

    # 输出统计
    print("\n数据集划分完成")
    print("-" * 40)

    for name, dataset in [
        ("Train", train_data),
        ("Validation", val_data),
        ("Test", test_data),
    ]:
        ratio = len(dataset) / len(data) * 100
        print(f"{name:12s}: {len(dataset):6d} 条 ({ratio:.2f}%)")

    print("-" * 40)
    print(f"文件保存位置：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
