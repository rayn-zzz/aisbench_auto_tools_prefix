"""
gen_prefix_dataset.py —— 生成带前缀/普通 GSM8K 数据集

用途：单独生成数据集，供后续「软链到 aisbench 数据集目录 → 预热前缀 → 寻优/复测」使用，
      不触发 aisbench 压测。

使用方法（在 aisbench_auto_tools_prefix 目录下执行，需已配置 config.py 的 MODEL_PATH / DATASET_PATH）：

    # 1. 生成带前缀数据集（默认 prefix_cache + 50% 重复率）
    python gen_prefix_dataset.py --input_len 2048 --data_num 160 --dp 2

    # 2. 生成普通数据集（无前缀）
    python gen_prefix_dataset.py --dataset_type normal --input_len 2048 --data_num 160

    # 3. 生成变长带前缀数据集（8k~128k，平均 32k，重复率 90%）
    python gen_prefix_dataset.py --input_len 32768 --data_num 32 --dp 2 \
        --repeat_rate 90% --length_mean 32768 --length_std 49152 \
        --length_min 8192 --length_max 131072

参数说明（默认值对齐 aisbench_test.py）：
    --input_len     输入长度（默认 2048）
    --data_num      数据集条数（默认 160）
    --dataset_type  normal 或 prefix_cache（默认 prefix_cache）
    --model_path    tokenizer 权重路径（默认取 config.py 的 MODEL_PATH）
    --save_path     输出目录（默认取 config.py 的 DATASET_PATH，脚本会自动创建）
    --repeat_rate   前缀重复率，支持 0.5 或 50%（默认 0.5）
    --prefix_num    前缀种类数（默认 1）
    --seed          随机种子（默认 1）
    --dp            dp 域数量（默认 1）
    --length_mean/--length_std/--length_min/--length_max  变长数据集的长度分布参数

输出：
    PREFIX  —— 前缀文件路径（用于预热，普通数据集时为空）
    DATASET —— 完整数据集路径（用于寻优/复测）

注意：
    - 需在 aisbench_auto_tools_prefix 目录下运行（data_picker 读 ./GSM8K.jsonl，写 ./picked_ids.txt）。
    - 若报「生成数据集失败，请清空 picked ids」，删除 picked_ids.txt 后重跑。
"""

import argparse
import os

from config import DATASET_PATH, MODEL_PATH
from generate_dataset import create_multi_prefix_dataset, parse_prefix_ratio


def main():
    parser = argparse.ArgumentParser(
        description="生成带前缀/普通 GSM8K 数据集（供后续软链到 aisbench 数据集目录做寻优/复测用）"
    )
    parser.add_argument("--input_len", type=int, default=2048, help="输入长度")
    parser.add_argument("--data_num", type=int, default=160, help="数据集条数")
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="prefix_cache",
        choices=["normal", "prefix_cache"],
        help="normal 或 prefix_cache",
    )
    parser.add_argument("--model_path", type=str, default=MODEL_PATH, help="tokenizer 权重路径（默认取 config.py 的 MODEL_PATH）")
    parser.add_argument("--save_path", type=str, default=DATASET_PATH, help="输出目录（默认取 config.py 的 DATASET_PATH，需先 mkdir）")
    parser.add_argument("--repeat_rate", type=str, default="0.5", help="前缀重复率，支持 0.5 或 50%%，默认 0.5")
    parser.add_argument("--prefix_num", type=int, default=1, help="前缀种类数，默认 1")
    parser.add_argument("--seed", type=int, default=1, help="随机种子，默认 1")
    parser.add_argument("--dp", type=int, default=1, help="dp 域数量，默认 1")
    parser.add_argument("--length_mean", type=int, default=None, help="变长：长度均值（与 length_std 同时提供）")
    parser.add_argument("--length_std", type=float, default=None, help="变长：长度标准差")
    parser.add_argument("--length_min", type=int, default=None, help="变长：长度最小值")
    parser.add_argument("--length_max", type=int, default=None, help="变长：长度最大值")
    args = parser.parse_args()

    repeat_rate = parse_prefix_ratio(args.repeat_rate)
    prefix_flag = 1 if args.dataset_type == "prefix_cache" else 0

    os.makedirs(args.save_path, exist_ok=True)

    prefix_path, dataset_path = create_multi_prefix_dataset(
        tokenizer_path=args.model_path,
        input_len=args.input_len,
        number=args.data_num,
        save_path=args.save_path,
        prefix_flag=prefix_flag,
        dp=args.dp,
        repeat_rate=repeat_rate,
        seed=args.seed,
        prefix_num=args.prefix_num,
        length_mean=args.length_mean,
        length_std=args.length_std,
        length_min=args.length_min,
        length_max=args.length_max,
    )

    print("PREFIX :", prefix_path or "(无，普通数据集)")
    print("DATASET:", dataset_path)


if __name__ == "__main__":
    main()
