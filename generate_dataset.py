import logging
from transformers import AutoTokenizer
from data_picker import *
import json
import math
import os
import random
import torch

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def _abort_dataset_failed():
    """语料池耗尽时只打一条错误并退出，不再用 exit(0) 把失败伪装成成功"""
    logging.error("请执行命令python3 aisbench_test.py --reset_corpus以进行清理，例如："
                  "python3 aisbench_test.py --reset_corpus --dataset_type prefix_cache "
                  "--prefix_num 3 --repeat_rate 0.5")
    raise SystemExit(1)


def create_dataset(tokenizer_path: str, input_len: int, number: int, prefix_flag, *, prefix_seed=None):

    logging.info(f"加载tokenizer: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    output_samples = []
    attempts = 0
    max_attempts = number * 10  # 防止意外无限循环

    pbar = tqdm(total=number, desc="Generating dataset", unit="row") if tqdm else None
    while len(output_samples) < number and attempts < max_attempts:
        attempts += 1
        # 随机选择一条文本
        picker = DataPicker("./GSM8K.jsonl", "./picked_ids.txt", prefix_flag, prefix_seed=prefix_seed)
        raw_text = picker.pick_one()
        if raw_text is None:
            break

        # tokenize
        tokens = tokenizer.encode(raw_text, add_special_tokens=False)

        if len(tokens) == 0:
            # logging.info(f"生成数据集失败，请清空pick ids")
            break

        # 根据需求调整长度：重复或截断
        if len(tokens) >= input_len:
            # 截断到 input_len
            adjusted_tokens = tokens[:input_len]
        else:
            # 重复整个序列直到达到 input_len
            repeat_times = (input_len + len(tokens) - 1) // len(tokens)
            repeated_tokens = tokens * repeat_times
            adjusted_tokens = repeated_tokens[:input_len]

        # 解码回文本
        adjusted_text = tokenizer.decode(adjusted_tokens, skip_special_tokens=True)
        final_len = len(tokenizer.encode(adjusted_text, add_special_tokens=False))
        if final_len != input_len:
            corrected_tokens = tokenizer.encode(adjusted_text, add_special_tokens=False)
            if len(corrected_tokens) >= input_len:
                corrected_tokens = corrected_tokens[:input_len]
            else:
                corrected_tokens = (corrected_tokens * ((input_len // len(corrected_tokens)) + 1))[:input_len]
            adjusted_text = tokenizer.decode(corrected_tokens, skip_special_tokens=True)


        output_samples.append(adjusted_text)
        if pbar:
            pbar.update(1)

    if pbar:
        pbar.close()

    if len(output_samples) < number:
        return None

    return output_samples


def generate_unique_tokens(tokenizer_path, seed, n, number):
    """
    根据模型 tokenizer 和随机种子，生成 n 个不相同的 token，共 number 行数据

    Args:
        model_name_or_tokenizer: 模型名称或已加载的 tokenizer 对象
        seed: 随机种子
        n: 每行需要生成的 token 数量
        number: 需要生成的数据行数

    Returns:
        list: 包含 number 行数据的列表
    """
    # 设置随机种子
    random.seed(seed)
    torch.manual_seed(seed)

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # 获取词表大小
    vocab_size = len(tokenizer)

    if n > vocab_size:
        raise ValueError(f"每行请求的 token 数量 {n} 超过词表大小 {vocab_size}")

    all_lines = []
    pbar = tqdm(total=number, desc="Generating unique tokens", unit="row") if tqdm else None

    for line_idx in range(number):
        if pbar:
            pbar.update(1)
        # 为每一行使用不同的种子，确保行间数据不重复
        line_seed = seed + line_idx
        random.seed(line_seed)
        torch.manual_seed(line_seed)

        unique_tokens = []
        seen_tokens = set()
        max_attempts = n * 10  # 防止无限循环
        attempts = 0

        while len(unique_tokens) < n and attempts < max_attempts:
            # 随机生成 token ID
            token_id = random.randint(0, vocab_size - 1)

            # 检查是否重复
            if token_id in seen_tokens:
                attempts += 1
                continue

            # 转换为文本
            try:
                token_text = tokenizer.decode([token_id])

                # 可选：跳过特殊 token 或空 token
                # if token_text.strip() or token_text:  # 保留非空 token
                unique_tokens.append(token_text)
                seen_tokens.add(token_id)
            except:
                pass

            attempts += 1

        if len(unique_tokens) < n:
            print(f"警告：第 {line_idx + 1} 行只生成了 {len(unique_tokens)} 个唯一 token")
        # combined_text = ''.join(unique_tokens)
        all_lines.append(''.join(unique_tokens))

    if pbar:
        pbar.close()
    return all_lines

def write_data(path, dataset, num):
    if num is not None:
        if len(dataset) < num:
            # 重复数据
            repeats = num // len(dataset)
            remainder = num % len(dataset)
            dataset = dataset * repeats + dataset[:remainder]
        else:
            # 截取数据
            dataset = dataset[:num]
    with open(path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps({"question": item, "answer": "none"}, ensure_ascii=False))
            f.write("\n")

def sample_target_length(rng, fixed_length, length_mean=None, length_std=None, length_min=None, length_max=None):
    """从高斯或均匀分布中采样目标长度"""
    fixed_length = max(1, int(fixed_length))
    has_gauss = (length_mean is not None) and (length_std is not None)
    has_range = (length_min is not None) and (length_max is not None)

    lo = 1 if length_min is None else max(1, int(length_min))
    hi = None if length_max is None else max(1, int(length_max))
    if hi is not None and lo > hi:
        lo, hi = hi, lo

    if has_gauss:
        mu = max(1, int(length_mean))
        sigma = max(0.0, float(length_std))
        val = mu if sigma == 0 else int(round(rng.gauss(mu, sigma)))
        if hi is not None:
            val = min(val, hi)
        val = max(lo, val)
        return max(1, val)

    if has_range:
        return rng.randint(lo, hi)

    return fixed_length


def _build_length_tag(input_len, length_mean, length_std, length_min, length_max):
    if (length_mean is not None) and (length_std is not None):
        tag = f"G{int(length_mean)}_{str(length_std).replace('.', 'd')}"
        if (length_min is not None) and (length_max is not None):
            tag += f"_C{int(length_min)}_{int(length_max)}"
        return tag
    if (length_min is not None) and (length_max is not None):
        return f"U{int(length_min)}_{int(length_max)}"
    return f"L{int(input_len)}"


def _truncate_or_pad_text(tokenizer, text, target_len):
    """将文本的 token 长度调整到 target_len（截断或重复填充）"""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) >= target_len:
        tokens = tokens[:target_len]
    else:
        repeat_times = (target_len + len(tokens) - 1) // len(tokens)
        tokens = (tokens * repeat_times)[:target_len]
    return tokenizer.decode(tokens, skip_special_tokens=True)


MIX_WARMUP_NAME = "warmup.jsonl"
_ORDINARY_WARMUP_SEED_OFFSET = 1000003
_PREFIX_BLOCK_PROBE = "__AUTO_PREFIX_BLOCK_PROBE__"


def chat_template_prefix_tokens(tokenizer_path, tokenizer=None):
    """测量 chat template 在用户内容之前注入的固定 token 数（T）。

    服务端 vLLM 走 chat completions 时，模板前缀（如 Qwen3.8 的 45 tokens）也在
    prefix cache 的共享前缀内；prefix block 对齐必须把 T 计入。无 chat_template
    / 调用失败返回 0（退化为仅对 client prefix 对齐，不阻断 legacy 路径）。
    """
    try:
        tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(tokenizer_path)
        if not getattr(tok, "chat_template", None):
            return 0
        text = tok.apply_chat_template(
            [{"role": "user", "content": _PREFIX_BLOCK_PROBE}],
            tokenize=False, add_generation_prompt=True)
        if not isinstance(text, str) or _PREFIX_BLOCK_PROBE not in text:
            return 0
        prefix_text = text.split(_PREFIX_BLOCK_PROBE, 1)[0]
        ids = tok.encode(prefix_text, add_special_tokens=False)
        return max(0, len(ids))
    except Exception:  # noqa: BLE001 - 模板探测失败退化为 T=0
        return 0


def align_prefix_len(raw_len, input_len, block_size, template_prefix_tokens=0):
    """把共享前缀长度就近对齐到有效 block 边界（含模板前缀偏移 T）。

    默认 block_size<=0 时原样返回（legacy 兼容）。>0 时按（与甜点其它工具
    “就近对齐”一致，避免粗 block 下总是向上虚高）：
      aligned_total = round((raw_len + T) / block) * block
      prefix_final  = aligned_total - T
    返回客户端应生成的 prefix_len；越界（留不出 3 个唯一 token、前缀<=0
    或低于半个 block 无法构造）抛 ValueError，由调用方 fail-loud（不静默
    生成错位数据集）。
    """
    raw = int(raw_len)
    block = int(block_size or 0)
    if block <= 0 or raw <= 0:
        return raw
    tpl = max(0, int(template_prefix_tokens or 0))
    total = raw + tpl
    aligned_total = int(round(total / block)) * block
    prefix = aligned_total - tpl
    max_prefix = int(input_len) - 3
    if prefix > max_prefix:
        aligned_total -= block
        prefix = aligned_total - tpl
    if prefix <= 0 or prefix > max_prefix:
        raise ValueError(
            "prefix block 对齐失败: input_len=%d target=%d block=%d "
            "template_prefix=%d -> prefix=%d（无法在留出 3 个唯一 token 内对齐）"
            % (int(input_len), raw, block, tpl, prefix))
    return int(prefix)


def _ordinary_warmup_seed(seed):
    """普通预热专用 seed 命名空间：与正式数据（seed+idx）错开，降低开头 token 重合概率（随机生成，非绝对保证）。"""
    try:
        return int(seed) + _ORDINARY_WARMUP_SEED_OFFSET
    except (TypeError, ValueError):
        return _ORDINARY_WARMUP_SEED_OFFSET


def _build_ordinary_warmup_rows(tokenizer_path, tokenizer, lengths, warmup_rows, seed, suffix_pool):
    """生成普通预热行：每行 3 个唯一随机 token 开头（与正式数据/彼此不同），后缀复用已生成语料。

    命中=0 场景专用：开头 3 个随机 token 与正式数据/彼此错开（概率上无公共前缀，非绝对保证），
    不产生设计上的 prefix cache 命中；长度按传入 lengths 循环，覆盖正式数据的各档长度。
    """
    rows_n = int(warmup_rows)
    if rows_n <= 0:
        raise ValueError("普通预热条数必须 >= 1（=dp）")
    uniq = generate_unique_tokens(tokenizer_path, _ordinary_warmup_seed(seed), 3, rows_n)
    lens = [max(4, int(x)) for x in (lengths or [4])]
    pool = suffix_pool or []
    out = []
    for idx in range(rows_n):
        length = lens[idx % len(lens)]
        need = max(0, length - 3)
        suffix = ""
        if need > 0 and pool:
            suffix = _truncate_or_pad_text(tokenizer, pool[idx % len(pool)], need)
        out.append(uniq[idx] + suffix)
    return out


def create_multi_prefix_dataset(tokenizer_path: str, input_len: int, number: int, save_path, prefix_flag, dp, repeat_rate, seed, prefix_num,
                                length_mean=None, length_std=None, length_min=None, length_max=None,
                                length_mix=None, prefix_mode="per_tier", fixed_names=False,
                                prefix_block_size=0, template_prefix_tokens=None,
                                *, prefix_seed=None):
    base_name = os.path.basename(os.path.normpath(tokenizer_path))
    block = max(0, int(prefix_block_size or 0))
    if block > 0 and template_prefix_tokens is None:
        template_prefix_tokens = chat_template_prefix_tokens(tokenizer_path)
    tpl = max(0, int(template_prefix_tokens or 0)) if block > 0 else 0
    use_variable_length = (
        (length_mean is not None and length_std is not None)
        or (length_min is not None and length_max is not None)
    )
    if prefix_seed is not None and (
        length_mix or prefix_flag != 1 or use_variable_length or repeat_rate != 1.0 or prefix_num != 1
    ):
        raise ValueError("prefix_seed requires a fixed-length 100% single prefix")
    if length_mix:
        # 多档位（离散档位配比 + 逐档命中率）：per_tier 逐档独立前缀 / shared 单池截断
        return _create_mix_dataset(tokenizer_path, input_len, number, save_path, base_name, prefix_flag,
                                   dp, repeat_rate, seed, prefix_num, length_mix, prefix_mode, fixed_names,
                                   prefix_block_size=block, template_prefix_tokens=tpl)

    # ========== 普通数据集（无前缀）==========
    if prefix_flag == 0:
        if use_variable_length:
            rng = random.Random(seed)
            real_lens = [max(1, int(sample_target_length(rng, input_len, length_mean, length_std, length_min, length_max))) for _ in range(number)]
            max_len = max(real_lens)
            # 先生成统一最大长度的文本池，再逐条截断
            long_texts = create_dataset(tokenizer_path, max_len, number, 0)
            if long_texts is None:
                _abort_dataset_failed()
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            dataset = []
            pbar = tqdm(total=number, desc="Truncating to variable lengths", unit="row") if tqdm else None
            for i, rl in enumerate(real_lens):
                adjusted = _truncate_or_pad_text(tokenizer, long_texts[i], rl)
                dataset.append(adjusted)
                if pbar:
                    pbar.update(1)
            if pbar:
                pbar.close()
            length_tag = _build_length_tag(input_len, length_mean, length_std, length_min, length_max)
            dataset_path = os.path.join(save_path, f'GSM8K-{length_tag}-num{number}-{base_name}.jsonl')
            write_data(dataset_path, dataset, number)
            return "", dataset_path
        else:
            dataset = create_dataset(tokenizer_path, input_len, number, 0)
            if dataset is None:
                _abort_dataset_failed()
            dataset_path = os.path.join(save_path, f'GSM8K-in{input_len}-num{number}-{base_name}.jsonl')
            write_data(dataset_path, dataset, number)
            return "", dataset_path

    # ========== 前缀数据集 ==========
    if use_variable_length:
        return _create_prefix_dataset_variable(tokenizer_path, input_len, number, save_path, base_name, dp, repeat_rate, seed, prefix_num,
                                               length_mean, length_std, length_min, length_max,
                                               prefix_block_size=block, template_prefix_tokens=tpl)

    # -------- 定长前缀数据集（原有逻辑）--------
    prefix_len = int(input_len * repeat_rate)
    ordinary_warmup = (repeat_rate < 1 and prefix_len <= 0)
    if block > 0 and not ordinary_warmup and repeat_rate < 1 and prefix_len > 0:
        prefix_len = align_prefix_len(prefix_len, input_len, block, tpl)
        logging.info("  [prefix-block] block=%d template_prefix=%d -> prefix_len=%d"
                     % (block, tpl, prefix_len))
    prefix_dataset = []
    prefix_path = ""
    if ordinary_warmup:
        # hit=0（repeat_rate=0）：不写空前缀行；正式数据集行仍为 3 唯一 token + 后缀
        prefix_data = [""] * max(1, int(prefix_num))
    else:
        prefix_data = create_dataset(tokenizer_path, prefix_len, prefix_num, 1, prefix_seed=prefix_seed)
        if prefix_data is None:
            _abort_dataset_failed()

        for i in range(prefix_num):
            for j in range(dp):
                prefix_dataset.append(prefix_data[i])

        prefix_path = os.path.join(save_path, f'prefix-GSM8K-in{prefix_len}-num{dp*prefix_num}-{base_name}.jsonl')
        write_data(prefix_path, prefix_dataset, dp*prefix_num)
        if repeat_rate >= 1:
            dataset_path = os.path.join(save_path, f'GSM8K-in{prefix_len}-num{number}-{base_name}-repeatRate{repeat_rate}.jsonl')
            write_data(dataset_path, prefix_dataset, number)
            return prefix_path, dataset_path

    # 前缀后插入3个随机token
    uniq_token_set = generate_unique_tokens(tokenizer_path, seed, 3, number)
    # 后缀数据
    suffix_len = int(input_len - prefix_len - 3)
    if ordinary_warmup and suffix_len < 0:
        suffix_len = 0
    suffix_dataset = create_dataset(tokenizer_path, suffix_len, number, 0)
    if suffix_dataset is None:
        _abort_dataset_failed()

    # 拼接完整数据集
    dataset = []
    data_len = 0
    pbar = tqdm(total=number, desc="Stitching dataset", unit="row") if tqdm else None
    while data_len < number:
        prefix_text = "" if ordinary_warmup else prefix_data[data_len % prefix_num]
        single_data = prefix_text + uniq_token_set[data_len] + suffix_dataset[data_len]
        dataset.append(single_data)
        data_len += 1
        if pbar:
            pbar.update(1)
    if pbar:
        pbar.close()

    if ordinary_warmup:
        warms = int(dp)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        warm_rows = _build_ordinary_warmup_rows(
            tokenizer_path, tokenizer, [input_len], warms, seed, suffix_dataset)
        prefix_path = os.path.join(save_path, f'warmup-GSM8K-in{input_len}-num{warms}-{base_name}.jsonl')
        write_data(prefix_path, warm_rows, warms)
        logging.info("  [普通预热] %s（%d 行；与正式数据集无公共前缀，不制造命中）"
                     % (prefix_path, warms))

    dataset_path = os.path.join(save_path, f'GSM8K-in{input_len}-num{number}-{base_name}-repeatRate{repeat_rate}.jsonl')
    write_data(dataset_path, dataset, number)

    return prefix_path, dataset_path


def _create_prefix_dataset_variable(tokenizer_path, input_len, number, save_path, base_name, dp, repeat_rate, seed, prefix_num,
                                    length_mean, length_std, length_min, length_max,
                                    prefix_block_size=0, template_prefix_tokens=0):
    """变长前缀数据集生成：预采样长度 → 前缀池 → 逐条截断前缀/后缀并拼接"""
    rng = random.Random(seed)

    # 预采样每条数据的实际长度和公共前缀长度
    real_lens = [max(1, int(sample_target_length(rng, input_len, length_mean, length_std, length_min, length_max))) for _ in range(number)]
    common_lens = [max(0, min(rl, int(round(rl * repeat_rate)))) for rl in real_lens]
    block = max(0, int(prefix_block_size or 0))
    tpl = max(0, int(template_prefix_tokens or 0)) if block > 0 else 0
    if block > 0 and repeat_rate < 1:
        common_lens = [align_prefix_len(cl, rl, block, tpl) if cl > 0 else 0
                       for cl, rl in zip(common_lens, real_lens)]
        logging.info("  [prefix-block] block=%d template_prefix=%d -> common_lens 已按 block 对齐"
                     % (block, tpl))
    max_common_len = max(common_lens) if common_lens else 0

    # 生成前缀池（统一最大公共长度，后续逐条截断）
    prefix_data = []
    if max_common_len > 0:
        prefix_data = create_dataset(tokenizer_path, max_common_len, prefix_num, 1)
        if prefix_data is None:
            _abort_dataset_failed()
    else:
        prefix_data = [""] * prefix_num

    # 写前缀文件
    prefix_dataset = []
    for i in range(prefix_num):
        for j in range(dp):
            prefix_dataset.append(prefix_data[i])
    ordinary_warmup = (max_common_len <= 0)
    prefix_path = ""
    if not ordinary_warmup:
        prefix_path = os.path.join(save_path, f'prefix-GSM8K-in{max_common_len}-num{dp*prefix_num}-{base_name}.jsonl')
        write_data(prefix_path, prefix_dataset, dp*prefix_num)
    if repeat_rate >= 1:
        dataset_path = os.path.join(save_path, f'GSM8K-in{max_common_len}-num{number}-{base_name}-repeatRate{repeat_rate}.jsonl')
        write_data(dataset_path, prefix_dataset, number)
        return prefix_path, dataset_path

    # 生成唯一 token 集合（每组3个不同token）
    uniq_token_set = generate_unique_tokens(tokenizer_path, seed, 3, number)

    # 后缀池：生成最大后缀长度，逐条截断
    max_suffix_len = max(rl - cl - 3 for rl, cl in zip(real_lens, common_lens))
    if max_suffix_len < 1:
        max_suffix_len = 1
    suffix_pool = create_dataset(tokenizer_path, max_suffix_len, number, 0)
    if suffix_pool is None:
        _abort_dataset_failed()

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    if ordinary_warmup:
        warms = int(dp)
        warm_rows = _build_ordinary_warmup_rows(
            tokenizer_path, tokenizer, real_lens, warms, seed, suffix_pool)
        prefix_path = os.path.join(save_path, f'warmup-GSM8K-in{max(real_lens) if real_lens else input_len}-num{warms}-{base_name}.jsonl')
        write_data(prefix_path, warm_rows, warms)
        logging.info("  [普通预热] %s（%d 行；与正式数据集无公共前缀，不制造命中）"
                     % (prefix_path, warms))

    # 逐条拼接
    dataset = []
    pbar = tqdm(total=number, desc="Stitching dataset (variable)", unit="row") if tqdm else None
    for idx in range(number):
        rl = real_lens[idx]
        cl = common_lens[idx]
        suffix_len_needed = max(0, rl - cl - 3)

        # 前缀截断
        prefix_text = prefix_data[idx % prefix_num]
        if cl > 0 and prefix_text:
            prefix_text = _truncate_or_pad_text(tokenizer, prefix_text, cl)
        else:
            prefix_text = ""

        # 后缀截断
        suffix_text = suffix_pool[idx]
        if suffix_len_needed > 0 and suffix_text:
            suffix_text = _truncate_or_pad_text(tokenizer, suffix_text, suffix_len_needed)
        else:
            suffix_text = ""

        single_data = prefix_text + uniq_token_set[idx] + suffix_text
        dataset.append(single_data)

        if pbar:
            pbar.update(1)
    if pbar:
        pbar.close()

    length_tag = _build_length_tag(input_len, length_mean, length_std, length_min, length_max)
    dataset_path = os.path.join(save_path, f'GSM8K-{length_tag}-num{number}-{base_name}-repeatRate{repeat_rate}.jsonl')
    write_data(dataset_path, dataset, number)

    logging.info(f"  max_common_len={max_common_len}, max_suffix_len={max_suffix_len}")
    logging.info(f"  avg_hit_ratio={sum(c / r for c, r in zip(common_lens, real_lens)) / len(real_lens):.2%}")

    return prefix_path, dataset_path

def parse_prefix_ratio(r: str) -> float:
    """
    "50%" -> 0.5, "0.5" -> 0.5, "0.500" -> 0.5
    """
    r = str(r).strip()
    if r.endswith("%"):
        v = float(r[:-1]) / 100.0
    else:
        v = float(r)
    if not (0.0 <= v <= 1.0):
        raise ValueError("prefix-ratio 必须在 [0,1] 区间或百分数 [0%,100%]")
    return v

# ─────────────────────────────────────────────────────────────────────────────
# 多档位（length_mix）支持
#
# 语义：spec = "L1:pct1[:h1],L2:pct2[:h2],..."；L=目标 token 长度（可带 k 后缀=×1024）；
#       pct=该档请求占比（和须≈100）；h=该档命中率（[0,1)，缺省回落 --repeat_rate）。
# 生成：
#   per_tier（默认）：每档独立前缀池（长度 round(L_t*h_t)），数据集行绑定本档前缀；
#                    前缀文件 = Σ_{h>0} P×dp 行，按"档 → 种类 → dp 份"排列（行序不变式）。
#   shared         ：单池 P 条（长度 max round(L*h)），逐行截断（上游原语义）。
# 命中率：行首 round(L*h) token 与预热文本一致，随后 3 个唯一 token 打断 ⇒ 该行命中 ≈ h_t；
#         聚合 h_eff = Σ(c_i·L_i·h_i)/Σ(c_i·L_i)，供 --repeat_rate / params.prefix_cache_hit_rate。
# 注意：本文件的 parse/allocate/h_eff 与 SKILL `scripts/derive/mix_spec.py` 是同一算法，
#       改一处必须同步改另一处（SKILL 侧有对拍用例）。
# ─────────────────────────────────────────────────────────────────────────────

GENERATOR_VERSION = "mix-1"

_MIX_PREFIX_MODE = ("per_tier", "shared")


def parse_length_mix(spec, default_h=None):
    """length_mix 字符串 → [{"L":int,"pct":float,"h":float|None}]（保持输入顺序）。"""
    items = []
    for raw in str(spec or "").split(","):
        part = raw.strip()
        if not part:
            continue
        fields = [x.strip() for x in part.split(":")]
        if len(fields) < 2 or len(fields) > 3:
            raise ValueError("length_mix 项格式应为 L:pct[:h]: %r" % (part,))
        l_s, pct_s = fields[0].lower(), fields[1]
        mult = 1
        if l_s.endswith("k"):
            l_s, mult = l_s[:-1].strip(), 1024
        try:
            length = int(round(float(l_s) * mult))
            pct = float(pct_s)
        except ValueError as exc:
            raise ValueError("length_mix 项无法解析: %r" % (part,)) from exc
        h = None
        if len(fields) == 3:
            try:
                h = float(fields[2])
            except ValueError as exc:
                raise ValueError("length_mix 命中率无法解析: %r" % (part,)) from exc
            if not (0.0 <= h < 1.0):
                raise ValueError("length_mix 命中率必须在 [0,1): %r" % (part,))
        if length <= 0 or pct <= 0:
            raise ValueError("length_mix 长度/占比必须为正: %r" % (part,))
        items.append({"L": length, "pct": pct, "h": h})
    if not items:
        raise ValueError("length_mix 为空")
    total = sum(i["pct"] for i in items)
    if not (99.0 <= total <= 101.0):
        raise ValueError("length_mix 占比之和应≈100，实际 %g" % total)
    if default_h is not None and not (0.0 <= float(default_h) < 1.0):
        raise ValueError("--repeat_rate 必须在 [0,1)（length_mix 下不允许 >=1）")
    return items


def allocate_counts(items, total):
    """最大余数法 + 每个非零占比档至少 1 条，Σ == total。"""
    if total <= 0:
        raise ValueError("data_num 必须为正")
    quotas = [i["pct"] * total / 100.0 for i in items]
    counts = [max(1, int(math.floor(q))) if q > 0 else 0 for q in quotas]
    diff = total - sum(counts)
    while diff > 0:
        idx = max(range(len(items)), key=lambda i: quotas[i] - counts[i])
        counts[idx] += 1
        diff -= 1
    while diff < 0:
        cand = [i for i in range(len(items)) if counts[i] > 1]
        if not cand:
            raise ValueError("data_num 小于档位数，无法满足每档至少 1 条")
        idx = min(cand, key=lambda i: (counts[i], -quotas[i]))
        counts[idx] -= 1
        diff += 1
    return counts


def resolve_tier_h(item, default_h):
    """该档生效命中率：显式 :h 优先，否则回落 --repeat_rate（上游"重复率"原语义）。"""
    h = item.get("h")
    return float(default_h) if h is None else float(h)


def _mix_tier_plen(L, h, prefix_block_size=0, template_prefix_tokens=0):
    """档位原始前缀长度；开启 block 对齐时按 round((plen+T)/block)*block - T。"""
    if h <= 0:
        return 0
    plen = max(0, min(L, int(round(L * h))))
    block = int(prefix_block_size or 0)
    if plen > 0 and block > 0:
        plen = align_prefix_len(plen, L, block, template_prefix_tokens)
    return plen


def build_mix_plan(items, counts, seed, default_h, prefix_block_size=0, template_prefix_tokens=0):
    """seed 洗牌 + 最长档稳定置尾；返回 [(tier_idx, L, h, plen), ...]（Σ=Σcounts）。"""
    rows = []
    for idx, (item, n) in enumerate(zip(items, counts)):
        h = resolve_tier_h(item, default_h)
        plen = _mix_tier_plen(item["L"], h, prefix_block_size, template_prefix_tokens)
        rows.extend([(idx, item["L"], h, plen)] * n)
    rng = random.Random(seed)
    rng.shuffle(rows)
    longest = max(range(len(items)), key=lambda i: items[i]["L"])
    rows.sort(key=lambda row: row[0] == longest)
    return rows


def mix_plan_summary(length_mix, data_num, default_h, seed, prefix_block_size=0, template_prefix_tokens=0):
    """解析 + 校验 + 分配 + 行序 + h_eff（单一真源；生成与 manifest 都读它）。"""
    items = parse_length_mix(length_mix, default_h)
    if len(items) > data_num:
        raise ValueError("档位数 %d > data_num %d（每档至少 1 条）" % (len(items), data_num))
    counts = allocate_counts(items, data_num)
    rows = build_mix_plan(items, counts, seed, default_h,
                          prefix_block_size=prefix_block_size,
                          template_prefix_tokens=template_prefix_tokens)
    tiers = []
    blk = max(0, int(prefix_block_size or 0))
    tpl = max(0, int(template_prefix_tokens or 0)) if blk > 0 else 0
    for item, n in zip(items, counts):
        h = resolve_tier_h(item, default_h)
        plen = _mix_tier_plen(item["L"], h, prefix_block_size, template_prefix_tokens)
        if item["L"] < 4:
            raise ValueError("档位长度 %d < 4（需容纳 3 个唯一 token）" % item["L"])
        if h > 0:
            eff_plen = plen + tpl if blk > 0 else plen
            _min_eff = blk if blk > 0 else 128
            if eff_plen < _min_eff:
                if blk > 0:
                    raise ValueError("档位 L=%d h=%g → 有效前缀 %d token < %d（不足 1 个 block）"
                                     % (item["L"], h, eff_plen, _min_eff))
                raise ValueError("档位 L=%d h=%g → 前缀 %d token < 128（不足 1 个 block）"
                                 % (item["L"], h, plen))
            if plen + 3 > item["L"]:
                raise ValueError("档位 L=%d h=%g → 前缀 %d + 3 > L（后缀为负）"
                                 % (item["L"], h, plen))
        tiers.append({"L": item["L"], "pct": item["pct"], "h": h, "plen": plen, "count": n})
    denom = sum(t["count"] * t["L"] for t in tiers)
    numer = sum(t["count"] * t["L"] * t["h"] for t in tiers)
    h_eff = (numer / denom) if denom > 0 else 0.0
    return {"items": items, "counts": counts, "rows": rows, "tiers": tiers, "h_eff": h_eff}


def _mix_tag(tiers, h_eff, prefix_mode):
    return "M%d-H%.3f-%s" % (len(tiers), h_eff, prefix_mode)


def _create_mix_dataset(tokenizer_path, input_len, number, save_path, base_name, prefix_flag,
                        dp, repeat_rate, seed, prefix_num, length_mix, prefix_mode, fixed_names,
                        prefix_block_size=0, template_prefix_tokens=0):
    """多档位数据集生成（prefix_flag=0 表示普通集：离散档位、无前缀）。"""
    if prefix_mode not in _MIX_PREFIX_MODE:
        raise ValueError("prefix_mode 非法: %r（per_tier/shared）" % (prefix_mode,))
    if repeat_rate >= 1:
        raise ValueError("length_mix 与 repeat_rate>=1 互斥（repeat_rate>=1 会把数据集折叠成前缀行）")
    block = max(0, int(prefix_block_size or 0))
    if prefix_flag == 0:
        # 普通数据集（无前缀）不做 prefix block 对齐
        block = 0
    tpl = max(0, int(template_prefix_tokens or 0)) if block > 0 else 0
    summary = mix_plan_summary(length_mix, number, repeat_rate, seed,
                               prefix_block_size=block, template_prefix_tokens=tpl)
    tiers, rows, h_eff = summary["tiers"], summary["rows"], summary["h_eff"]
    tag = _mix_tag(tiers, h_eff, prefix_mode)
    logging.info("[多档位] %s  mode=%s  档位数=%d  h_eff=%.4f%s"
                 % (length_mix, prefix_mode, len(tiers), h_eff,
                    ("  prefix_block=%d template_prefix=%d" % (block, tpl)) if block > 0 else ""))
    _mod_n = block if block > 0 else 128
    for t in tiers:
        logging.info("  档位 L=%d pct=%g h=%g → prefix_len=%d count=%d (mod%d=%d)"
                     % (t["L"], t["pct"], t["h"], t["plen"], t["count"], _mod_n,
                        t["plen"] % _mod_n))

    # ---- 普通数据集（无前缀）：离散档位 + 无前缀 ----
    if prefix_flag == 0:
        max_len = max(row[1] for row in rows)
        long_texts = create_dataset(tokenizer_path, max_len, number, 0)
        if long_texts is None:
            _abort_dataset_failed()
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        dataset = [_truncate_or_pad_text(tokenizer, long_texts[i], rows[i][1])
                   for i in range(number)]
        name = "full.jsonl" if fixed_names else "GSM8K-%s-num%d-%s.jsonl" % (tag, number, base_name)
        dataset_path = os.path.join(save_path, name)
        write_data(dataset_path, dataset, number)
        return "", dataset_path

    # ---- 前缀数据集 ----
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    plens = [t["plen"] for t in tiers]
    ordinary_warmup = all(int(p) <= 0 for p in plens)
    prefix_rows = []
    pools = {}
    if prefix_mode == "per_tier":
        for t_idx, plen in enumerate(plens):
            if plen <= 0:
                continue
            pool = create_dataset(tokenizer_path, plen, prefix_num, 1)
            if pool is None:
                _abort_dataset_failed()
            pools[t_idx] = pool
            # 行序不变式：档内"种类 → dp 份"连续块；预热并发=dp 轮询下
            # 每个 engine 恰好拿到该档全部 P 种前缀（乱序=静默掉命中率）
            for k in range(prefix_num):
                prefix_rows.extend([pool[k]] * dp)
    else:
        max_plen = max(plens) if plens else 0
        if max_plen > 0:
            pool = create_dataset(tokenizer_path, max_plen, prefix_num, 1)
            if pool is None:
                _abort_dataset_failed()
            pools["shared"] = pool
            for k in range(prefix_num):
                prefix_rows.extend([pool[k]] * dp)

    prefix_path = ""
    if prefix_rows:
        name = "prefix.jsonl" if fixed_names else "prefix-%s-%s.jsonl" % (tag, base_name)
        prefix_path = os.path.join(save_path, name)
        write_data(prefix_path, prefix_rows, len(prefix_rows))
        logging.info("  前缀文件: %s（%d 行 = dp %d × P %d × h>0 档位数 %d）"
                     % (prefix_path, len(prefix_rows), dp, prefix_num,
                        sum(1 for p in plens if p > 0)))
    elif ordinary_warmup:
        logging.info("  [退化] 全档 h=0：不生成共享前缀文件，转普通预热数据集（行数=dp）")
    else:
        logging.info("  [退化] 全档 h=0：不生成前缀文件（等价无前缀普通数据集）")

    suffix_needs = [max(0, row[1] - row[3] - 3) for row in rows]
    max_suffix = max(suffix_needs) if suffix_needs else 0
    suffix_pool = None
    if max_suffix > 0:
        suffix_pool = create_dataset(tokenizer_path, max_suffix, number, 0)
        if suffix_pool is None:
            _abort_dataset_failed()
    uniq_token_set = generate_unique_tokens(tokenizer_path, seed, 3, number)

    dataset = []
    counters = {}
    for idx, (t_idx, length, _h, plen) in enumerate(rows):
        if plen > 0 and prefix_mode == "per_tier":
            k = counters.get(t_idx, 0)
            counters[t_idx] = k + 1
            prefix_text = pools[t_idx][k % prefix_num]
        elif plen > 0:
            prefix_text = _truncate_or_pad_text(tokenizer, pools["shared"][idx % prefix_num], plen)
        else:
            prefix_text = ""
        need = suffix_needs[idx]
        suffix_text = (_truncate_or_pad_text(tokenizer, suffix_pool[idx], need)
                       if need > 0 and suffix_pool is not None else "")
        dataset.append(prefix_text + uniq_token_set[idx] + suffix_text)

    name = "full.jsonl" if fixed_names else "GSM8K-%s-num%d-%s.jsonl" % (tag, number, base_name)
    dataset_path = os.path.join(save_path, name)
    write_data(dataset_path, dataset, number)
    logging.info("  数据集: %s（%d 行）" % (dataset_path, number))

    if ordinary_warmup:
        warms = int(dp)
        # 行数固定=dp（与 --dp 预热并发/契约一致）；长度按档位降序轮转，
        # 不按 rows 洗牌后的行序取前几行（最长档固定置尾，否则小 dp 会漏暖最大 prefll 图）。
        # 边界：dp < 档位数时只覆盖最长 dp 个档（需全档覆盖请保证 dp>=档位数；见 business-modeling.md）。
        warm_lengths = [t["L"] for t in sorted(tiers, key=lambda _t: -int(_t["L"]))]
        warm_rows = _build_ordinary_warmup_rows(
            tokenizer_path, tokenizer, warm_lengths, warms, seed, suffix_pool)
        if fixed_names:
            warm_name = MIX_WARMUP_NAME
        else:
            warm_name = "warmup-GSM8K-%s-num%d-%s.jsonl" % (tag, warms, base_name)
        prefix_path = os.path.join(save_path, warm_name)
        write_data(prefix_path, warm_rows, warms)
        logging.info("  普通预热数据集: %s（%d 行 = dp=%d；与正式数据/彼此无公共前缀）"
                     % (prefix_path, warms, warms))
    return prefix_path, dataset_path
