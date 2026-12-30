import os, errno
import sys
import argparse
import hashlib
import json
import re
import logging
import shutil
import subprocess
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import *
from generate_dataset import *
from save_file import get_data, save_csv, save_log
from cal_prefix_hit_rate import *
logging.getLogger().setLevel(logging.INFO)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_len', type=int, default=None,
                        help="input token length (optional when --length_mix is given; defaults to max(L_i))")
    parser.add_argument("--output_len", type=str, default="1500", help="output token length")
    parser.add_argument("--data_num", type=int, default=8192, help="dataset number")
    parser.add_argument("--concurrency", type=str, default="2048", help="max concurrency")
    parser.add_argument("--request_rate", type=str, default="0", help="request rate")
    parser.add_argument("--test_type", type=str, default="stream", help="text or stream")
    parser.add_argument("--dataset", type=str, default="none", help="dataset path")
    parser.add_argument("--dataset_prefix", type=str, default="none",
                        help="prefix-only dataset path for warmup when --dataset is used")
    parser.add_argument("--prefix_block_size", type=int, default=0,
                        help="align effective shared prefix length to this block size "
                             "(e.g. 896 for hybrid Qwen3.8-27B); 0 keeps legacy exact behavior")
    parser.add_argument("--repeat", type=int, default=1, help="number of test repeat times")
    parser.add_argument("--enable_think", action='store_true', default=False, help="enable thinking for ds v3.1")
    parser.add_argument("--test_accuracy", action='store_true', default=False, help="test accuracy")
    parser.add_argument("--npu_num", type=int, default=1, help="npu numbers")
    parser.add_argument("--dataset_type", type=str, default="normal", help="normal or prefix_cache")
    parser.add_argument("--prefix_num", type=int, default=1, help="prefix numbers")
    parser.add_argument("--repeat_rate", type=str, default="0", help="dataset repeat rate")
    parser.add_argument("--prefix_test", action='store_true', default=False, help="test prefix dataset firstly")
    parser.add_argument("--seed", type=int, default=1, help="dataset random seed")
    parser.add_argument("--prefix_seed", type=int, default=None,
                        help="replay a GSM8K question for a fixed-length, 100% single prefix")
    parser.add_argument("--dp", type=int, default=1, help="dp size")
    parser.add_argument("--warmup_output_len", type=int, default=1,
                        help="prefix-warmup output length; 1 keeps legacy, >0 uses N, <=0 follows --output_len")
    parser.add_argument("--length_mean", type=int, default=None, help="gaussian mean for variable length")
    parser.add_argument("--length_std", type=float, default=None, help="gaussian std for variable length")
    parser.add_argument("--length_min", type=int, default=None, help="min length for uniform range or gaussian clip")
    parser.add_argument("--length_max", type=int, default=None, help="max length for uniform range or gaussian clip")
    parser.add_argument("--reset_corpus", action='store_true', default=False,
                        help="clear the corpus usage record (picked_ids.txt) before generating")
    parser.add_argument("--reverse_dataset", action='store_true', default=False,
                        help="generate a reversed-order dataset copy (block = prefix_num)")
    parser.add_argument("--length_mix", type=str, default="",
                        help='discrete length tiers "L1:pct1[:h1],L2:pct2[:h2],..." '
                             '(L in tokens, k suffix = *1024; h optional, defaults to --repeat_rate)')
    parser.add_argument("--prefix_mode", type=str, default="per_tier", choices=["per_tier", "shared"],
                        help="per_tier: one independent prefix pool per tier (default); "
                             "shared: single pool + per-row truncation")
    parser.add_argument("--generate-only", action='store_true', default=False,
                        help="generate dataset (sig-idempotent) then print dataset=/prefix=/h_eff= and exit")
    parser.add_argument("--dataset-out", type=str, default="none",
                        help="output dir for --generate-only (fixed names full.jsonl/prefix.jsonl; "
                             "ordinary hit=0 warmup uses full.jsonl/warmup.jsonl)")
    args = parser.parse_args()
    if args.prefix_seed is not None:
        if (args.dataset != "none" or args.dataset_type != "prefix_cache"
                or args.prefix_num != 1 or parse_prefix_ratio(args.repeat_rate) != 1.0
                or bool(args.length_mix)
                or any(v is not None for v in (args.length_mean, args.length_std,
                                               args.length_min, args.length_max))):
            parser.error("--prefix_seed requires a generated fixed-length prefix_cache "
                         "dataset with --prefix_num 1 and --repeat_rate 1.0")
        if args.reset_corpus:
            parser.error("--prefix_seed does not use the corpus history; omit --reset_corpus")
    return args

def symlink_force(target, link_name):
    logging.info(f"make symlink: {link_name} ==> {target}")
    try:
        os.symlink(target, link_name)
    except OSError as e:
        if e.errno == errno.EEXIST:
            os.remove(link_name)
            os.symlink(target, link_name)
        else:
            raise e

def create_gsm8k_dataset(dataset_type, input_len, data_num, model_path, dataset_path, prefix_num, repeat_rate, seed,
                         length_mean=None, length_std=None, length_min=None, length_max=None,
                         length_mix=None, prefix_mode="per_tier", fixed_names=False, dp=None,
                         prefix_block_size=0, template_prefix_tokens=None,
                         *, prefix_seed=None):
    if not os.path.exists(dataset_path):
        logging.warning(f"dataset work path {dataset_path} not exist. creating it automatically.")
        os.makedirs(dataset_path, exist_ok=True)
        logging.info(f"dataset work path {dataset_path} created.")

    # `dp` 原先来自脚本 __main__ 的模块级全局；被函数调用（--generate-only/preflight）时
    # 需显式传入，否则 NameError。
    dp_eff = int(dp) if dp is not None else int(globals().get("dp", 1))
    _mix_kw = dict(length_mix=length_mix, prefix_mode=prefix_mode, fixed_names=fixed_names,
                   prefix_block_size=prefix_block_size,
                   template_prefix_tokens=template_prefix_tokens)
    base_name = os.path.basename(os.path.normpath(model_path))
    if dataset_type == "prefix_cache":
        prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,1,dp_eff,repeat_rate,seed,prefix_num,
                                                                             length_mean, length_std, length_min, length_max,
                                                                             prefix_seed=prefix_seed, **_mix_kw)
        logging.info("[完成] 数据集已生成：")
        _rows = 0
        if prefix_jsonl_path:
            with open(prefix_jsonl_path, encoding="utf-8", errors="replace") as _fh:
                _rows = sum(1 for _line in _fh if _line.strip())
        elif not length_mix:
            _rows = dp_eff * prefix_num
        logging.info(f"  - 公共前缀：{prefix_jsonl_path or '(无：全档 h=0 退化)'}  (行数={_rows})")
        logging.info(f"  - 数据集：  {dataset_jsonl_path} (行数={data_num})")
        logging.info("[信息] 配置：")
        logging.info(f"  tokens(单条长度)={input_len}, prefix_ratio(前缀重复率)={repeat_rate}")
        if length_mix:
            logging.info(f"  length_mix={length_mix}, prefix_mode={prefix_mode}")
        elif length_mean is not None and length_std is not None:
            logging.info(f"  length_dist=gaussian(mean={length_mean}, std={length_std}, min={length_min}, max={length_max})")
        elif length_min is not None and length_max is not None:
            logging.info(f"  length_dist=uniform_int([{length_min}, {length_max}])")
        else:
            logging.info("  length_dist=fixed")
    else:
        dataset_name = "GSM8K-in" + str(input_len) + "-num" + str(data_num) + "-" + base_name + ".jsonl"
        logging.info(f"dataset_name: {dataset_name}")
        dataset_jsonl_path = os.path.join(dataset_path, dataset_name)
        prefix_jsonl_path = ""
        # 判断数据集是否存在（length_mix 时不复用旧文件：档位/命中率可能已变）
        if not length_mix and os.path.exists(dataset_jsonl_path):
            logging.info(f"Dataset {dataset_name} exist.")
        else:
            logging.warning(f"Dataset {dataset_name} is not exist. Start create dataset")
            # create_data(input_len, data_num, model_path, dataset_path)
            prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,0,dp_eff,0,seed,prefix_num,
                                                                                 length_mean, length_std, length_min, length_max,
                                                                                 **_mix_kw)
            logging.info(f"Dataset {dataset_name} created.")
    return prefix_jsonl_path, dataset_jsonl_path

def _run_ais_bench(cmd):
    """执行 ais_bench：bash + pipefail（命令含 `| tee`，必须让 rc 反映 ais_bench 本身）。"""
    # 无 /bin/bash 时回退 None（= shell 默认 /bin/sh）。注意不能传 True——subprocess 的
    # executable 只接受路径字符串，传 True 会 TypeError。此时 pipefail 不生效（降级为
    # 旧语义：rc 取 tee），属目标 Linux 之外的边缘场景。
    bash = "/bin/bash" if os.path.exists("/bin/bash") else None
    subprocess.run(cmd, shell=True, check=True, executable=bash)

def generate_aisbench_command(DEFAULT_PERFORMANCE_TEST):
    if globals().get("test_accuracy", False):
        ais_bench_cmd = f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --work-dir {OUTPUT_DIR} --dump-eval-details"
    else:
        # set -o pipefail：否则管道取 tee 的 rc，ais_bench 失败被吞 → 仍写默认值（input_len=99999）垃圾 CSV。
        # 仅当 /bin/bash 存在才加：dash/sh 不支持 pipefail（会报错使整条命令失败），
        # 无 bash 时保持上游原命令（继承性优先）。
        _pipefail = "set -o pipefail; " if os.path.exists("/bin/bash") else ""
        ais_bench_cmd = (_pipefail +
                         f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf "
                         f"--mode perf --summarizer {DEFAULT_PERFORMANCE_TEST} --work-dir {OUTPUT_DIR} "
                         f"--debug --num-warmups 0 2>&1 | tee -a aisbench.log | tee -a aisbench_all.log")
    return ais_bench_cmd

def write_reversed_dataset(src_file, block):
    """按 block 行分块，第 1、3、5… 块整块逆序（首组即逆序），写出副本（只缓冲一块，不整包读入）"""
    name = os.path.splitext(os.path.basename(src_file))[0] + ".reversed.jsonl"
    try:
        out = open(os.path.join(DATASET_PATH, name), "wb")
    except OSError:
        # 数据集目录不可写时回退到当前目录；仍不可写则直接抛出，不做顺序降级
        out = open(os.path.join(os.getcwd(), name), "wb")
        logging.warning(f"数据集目录 {DATASET_PATH} 不可写，副本改写到当前目录")
    out_file = out.name
    buf, block_index, n_rows = [], 0, 0
    with open(src_file, "rb") as src, out:
        for raw in src:
            if not raw.strip():
                continue
            buf.append(raw)
            n_rows += 1
            if len(buf) == block:
                out.writelines(buf if block_index % 2 else reversed(buf))
                buf, block_index = [], block_index + 1
        if buf:
            out.writelines(buf if block_index % 2 else reversed(buf))
    logging.info(f"[逆序数据集] {src_file} -> {out_file} ({n_rows} 行, 块大小={block})")
    return out_file


def generate_test_dataset(src_file, dst_dir, reverse_dataset=False, block_size=1):
    dst_file = os.path.join(dst_dir, "test.jsonl")
    logging.info(f"src_file: {src_file}")
    if reverse_dataset:
        src_file = write_reversed_dataset(src_file, block_size)
    logging.info(f"dst_file: {dst_file}")
    # 使用软连接
    symlink_force(src_file, dst_file)
    return dst_file

def save_result(request_rate, npu_num, repeat_rate):
    aisbench_log_dir = "aisbench.log"
    filename = "aisbench_result.csv"
    ans, log_dir=get_data(aisbench_log_dir,request_rate,npu_num,repeat_rate)
    save_log(aisbench_log_dir, log_dir)
    save_csv(ans, filename)

def modify_aisbench_api(concurrency, output_len, request_rate_param=None):
    if request_rate_param is None:
        request_rate_param = request_rate
    file_default = open("default_api.py", 'r+')
    file_temp = open("temp_api.py", 'w+')
    logging.info("Api config file:")
    for ss in file_default.readlines():
        tt = re.sub("model_path_for_replace", MODEL_PATH, ss)
        tt = re.sub("model_name_for_replace", MODEL_NAME, tt)
        tt = re.sub("api_key_for_replace", API_KEY, tt)
        tt = re.sub("rr_for_replace", request_rate_param, tt)
        tt = re.sub("test_type_for_replace", api_test_type, tt)
        tt = re.sub("test_abbr_for_replace", api_test_abbr, tt)
        tt = re.sub("ip_for_replace", HOST_IP, tt)
        tt = re.sub("port_for_replace", HOST_PORT, tt)
        tt = re.sub("url_for_replace", URL, tt)
        tt = re.sub("outputlen_for_replace", output_len, tt)
        tt = re.sub("concurrency_for_replace", concurrency, tt)
        if test_accuracy:
            generation_kwargs = "temperature=0.6,\n\t\t\ttop_p = 0.95"
        else:
            generation_kwargs = "temperature=0,\n\t\t\tignore_eos=True"
        if enable_think:
            generation_kwargs = generation_kwargs + ",\n\t\t\tchat_template_kwargs={\"enable_thinking\": True}"
        tt = re.sub("generation_kwargs_for_replace", generation_kwargs.expandtabs(4), tt)
        print(tt, end='')
        file_temp.write(tt)
    file_default.close()
    file_temp.close()
    symlink_force(
        os.path.join(os.getcwd(), "temp_api.py"),
        os.path.join(WORK_PATH, "ais_bench/benchmark/configs/models/vllm_api/vllm_api_chat_temp.py")
    )

def _fetch_pod_metrics(pod):
    if pod.startswith('['):
        # IPv6 格式: [ip]:port
        ip = pod.split(']:')[0][1:]
        port = pod.split(']:')[1]
    elif pod.count(':') > 1:
        # IPv6 格式无方括号: ip:port
        ip, port = pod.rsplit(':', 1)
    else:
        # IPv4 格式: ip:port
        ip, port = pod.split(":")
    query_token, query_external, hit_token, hit_external = get_prefix_cache_snapshot(ip, port, MODEL_NAME)
    return pod, query_token, query_external, hit_token, hit_external

def get_pod_metrics_info(pod_info):
    query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = {}, {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(pod_info)) as executor:
        futures = [executor.submit(_fetch_pod_metrics, pod) for pod in pod_info]
        for future in as_completed(futures):
            pod, q_n, q_e, h_n, h_e = future.result()
            query_tokens[pod] = q_n
            query_tokens_external[pod] = q_e
            hit_tokens[pod] = h_n
            hit_tokens_external[pod] = h_e
    return query_tokens, query_tokens_external, hit_tokens, hit_tokens_external

def cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external, query_tokens_new,
                        query_tokens_external_new, hit_tokens_new, hit_tokens_external_new):
    if not query_tokens:
        logging.warning("No prefix cache metrics found.")
        return

    # 输出格式
    line_width = 118
    scope_width, hbm_rate_width, hbm_detail_width, external_rate_width = 35, 19, 21, 21
    headers = ["scope", "hbm_hit_rate", "hbm(hit/query)", "external_hit_rate", "external(hit/query)"]
    header = (f"{headers[0]:<{scope_width}}{headers[1]:<{hbm_rate_width}}"
              f"{headers[2]:<{hbm_detail_width}}{headers[3]:<{external_rate_width}}{headers[4]}")

    def format_rate(hits, queries):
        return "0.00%" if queries == 0 else format(hits / queries, ".2%")

    def build_row(scope, hbm_hits, hbm_queries, external_hits, external_queries):
        return (f"{scope:<{scope_width}}{format_rate(hbm_hits, hbm_queries):<{hbm_rate_width}}"
                f"{f'{hbm_hits}/{hbm_queries}':<{hbm_detail_width}}"
                f"{format_rate(external_hits, external_queries):<{external_rate_width}}"
                f"{external_hits}/{external_queries}")

    total_hbm_queries = total_hbm_hits = total_external_queries = total_external_hits = 0
    pod_sections, skipped_pods = [], []

    for pod, engines in sorted(query_tokens.items()):
        # 八类指标必须全部存在，且 engine_id 完全一致；
        # 否则无法可靠计算"测试后累计值 - 测试前累计值"，跳过该 POD
        metrics = [query_tokens.get(pod), query_tokens_external.get(pod), hit_tokens.get(pod),
                   hit_tokens_external.get(pod), query_tokens_new.get(pod), query_tokens_external_new.get(pod),
                   hit_tokens_new.get(pod), hit_tokens_external_new.get(pod)]

        if not all(metrics):
            skipped_pods.append(pod)
            continue

        engine_ids = set(engines)
        if any(set(metric) != engine_ids for metric in metrics[1:]):
            skipped_pods.append(pod)
            continue

        # 按 engine_id 升序遍历，为每个 engine 单独生成一行
        engine_rows = []
        for engine_id in sorted(engine_ids):
            engine_scope = f"{pod}/engine{engine_id}"
            engine_hbm_queries = query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
            engine_hbm_hits = hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
            engine_external_queries = query_tokens_external_new[pod][engine_id] \
                - query_tokens_external[pod][engine_id]
            engine_external_hits = hit_tokens_external_new[pod][engine_id] \
                - hit_tokens_external[pod][engine_id]
            engine_rows.append(build_row(engine_scope, engine_hbm_hits, engine_hbm_queries,
                                         engine_external_hits, engine_external_queries))

        # 合并当前 POD 下所有 engine_id 的指标增量，用于 ALL_PODS 汇总
        pod_hbm_queries = sum(query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
                              for engine_id in engine_ids)
        pod_hbm_hits = sum(hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
                           for engine_id in engine_ids)
        pod_external_queries = sum(query_tokens_external_new[pod][engine_id]
                                   - query_tokens_external[pod][engine_id] for engine_id in engine_ids)
        pod_external_hits = sum(hit_tokens_external_new[pod][engine_id]
                                - hit_tokens_external[pod][engine_id] for engine_id in engine_ids)

        # 每个 POD 按 engine 升序输出，POD 之间用分隔线隔开
        pod_sections.append(engine_rows)
        total_hbm_queries += pod_hbm_queries
        total_hbm_hits += pod_hbm_hits
        total_external_queries += pod_external_queries
        total_external_hits += pod_external_hits

    if not pod_sections:
        logging.warning(f"No valid prefix cache metrics found. Skipped PODs: {', '.join(skipped_pods)}")
        return

    all_pods_row = build_row("ALL_PODS", total_hbm_hits, total_hbm_queries,
                             total_external_hits, total_external_queries)
    skipped_pods_line = f"Skipped PODs: {', '.join(skipped_pods)}" if skipped_pods else None

    # 控制台只输出所有有效 POD 的汇总
    console_lines = ["=" * line_width, "Prefix cache hit summary", "=" * line_width, header,
                     "-" * line_width, all_pods_row, "=" * line_width]

    # 日志输出每个 POD 下所有 engine 的详细信息，POD 之间用分隔线隔开
    log_lines = ["=" * line_width, "Prefix cache hit detail", "=" * line_width, header,
                 "-" * line_width]
    for idx, section in enumerate(pod_sections):
        if idx > 0:
            log_lines.append("-" * line_width)
        log_lines.extend(section)
    log_lines.extend(["-" * line_width, all_pods_row, "=" * line_width])

    if skipped_pods_line:
        console_lines.append(skipped_pods_line)
        log_lines.append(skipped_pods_line)

    print("\n".join(console_lines))

    try:
        with open("aisbench.log", "a", encoding="utf-8") as log_file:
            log_file.write("\n" + "\n".join(log_lines) + "\n")
        with open("aisbench_all.log", "a", encoding="utf-8") as all_log_file:
            all_log_file.write("\n" + "\n".join(log_lines) + "\n")
    except OSError as error:
        logging.error(f"Failed to write prefix cache information to log files: {error}")

def setup_logging():
    """配置 Python logging：同时输出到控制台、aisbench.log 和 aisbench_all.log"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # 清除已有 handlers（避免重复），但保留会输出到控制台的 StreamHandler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 写入 aisbench.log（本次运行日志）
    file_handler = logging.FileHandler("aisbench.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 写入 aisbench_all.log（所有运行累积日志）
    all_file_handler = logging.FileHandler("aisbench_all.log", mode="a", encoding="utf-8")
    all_file_handler.setFormatter(formatter)
    logger.addHandler(all_file_handler)


# ─────────────────────────────────────────────────────────────────────────────
# 多档位：--generate-only 幂等生成 / 运行期一致性守卫
#
# manifest.json（最后写＝完成标记）：{sig, dp, prefix_num, data_num, seed, tiers, mode,
#   h_eff, prefix, generator_version}
# sig = sha256(规范化 tiers + mode + dp + prefix_num + seed + data_num + repeat_rate
#              + tokenizer 指纹 + 生成器版本) ⇒ "改档位/改 h/改 mode/换生成器"重生成，
#              "没改"秒级跳过（且不清语料池）。
# ─────────────────────────────────────────────────────────────────────────────

FIXED_DATASET_NAME = "full.jsonl"
FIXED_PREFIX_NAME = "prefix.jsonl"
_TOKENIZER_HINT_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.json",
                         "merges.txt", "special_tokens_map.json", "added_tokens.json")


def _reset_corpus():
    """清理语料池使用记录（只删 picked_ids.txt，不动已生成的数据集）。"""
    if os.path.exists("./picked_ids.txt"):
        os.remove("./picked_ids.txt")
        logging.info("语料池使用记录已清理: ./picked_ids.txt")
    else:
        logging.info("语料池使用记录不存在，无需清理")


def _sha256_of_file(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def tokenizer_fingerprint(model_path):
    """tokenizer 配置/词表文件的 size + 内容摘要（禁用 mtime，避免拷贝/挂载误重生成）。"""
    parts = []
    for name in _TOKENIZER_HINT_FILES:
        path = os.path.join(model_path, name)
        if os.path.isfile(path):
            digest, size = _sha256_of_file(path)
            parts.append("%s:%d:%s" % (name, size, digest))
    return "|".join(parts) if parts else "path:%s" % model_path


def compute_mix_sig(summary, prefix_mode, dp, prefix_num, seed, data_num, repeat_rate, model_path,
                    ordinary_warmup=False, prefix_block_size=0, template_prefix_tokens=0):
    payload = {
        "tiers": [{k: t[k] for k in ("L", "pct", "h", "plen", "count")} for t in summary["tiers"]],
        "mode": prefix_mode,
        "dp": int(dp),
        "prefix_num": int(prefix_num),
        "seed": int(seed),
        "data_num": int(data_num),
        "repeat_rate": round(float(repeat_rate), 6),
        "tokenizer": tokenizer_fingerprint(model_path),
        "generator": GENERATOR_VERSION,
    }
    if ordinary_warmup:
        # 仅普通预热（全档 h=0）纳入 sig；共享前缀路径 payload 保持逐字节不变
        payload["warmup_mode"] = "ordinary"
    if int(prefix_block_size or 0) > 0:
        # 仅显式开启 block 对齐时纳入 sig；block=0 的 legacy manifest/sig 保持逐字节不变
        payload["prefix_block_size"] = int(prefix_block_size)
        payload["prefix_template_tokens"] = int(template_prefix_tokens or 0)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_mix_args(length_mix, length_mean, length_std, length_min, length_max,
                      repeat_rate, dataset, dataset_prefix, test_accuracy, prefix_mode):
    """length_mix 的形态互斥与参数合法性（生成前 fail-loud）。"""
    if prefix_mode not in ("per_tier", "shared"):
        raise ValueError("--prefix_mode 非法: %r（per_tier/shared）" % (prefix_mode,))
    if repeat_rate >= 1:
        raise ValueError("--length_mix 与 --repeat_rate>=1 互斥")
    if any(v is not None for v in (length_mean, length_std, length_min, length_max)):
        raise ValueError("--length_mix 与 --length_mean/--length_std/--length_min/--length_max 互斥")
    if dataset not in ("", "none"):
        raise ValueError("--length_mix 与 --dataset 互斥（运行期只读文件，不再生成）")
    if dataset_prefix not in ("", "none"):
        raise ValueError("--length_mix 与 --dataset_prefix 互斥")
    if test_accuracy:
        raise ValueError("--length_mix 与 --test_accuracy 互斥（构造语料无真实答案）")


def do_generate_only(length_mix, dataset_out, input_len, data_num, dp, prefix_num, repeat_rate,
                     seed, prefix_mode, reset, prefix_block_size=0):
    """--generate-only：sig 命中则复用，否则原子生成；打印 dataset=/prefix=/h_eff= 后返回 0。"""
    out_dir = os.path.abspath(os.path.expanduser(dataset_out))
    os.makedirs(out_dir, exist_ok=True)
    block = max(0, int(prefix_block_size or 0))
    tpl = chat_template_prefix_tokens(MODEL_PATH) if block > 0 else 0
    summary = mix_plan_summary(length_mix, data_num, repeat_rate, seed,
                               prefix_block_size=block, template_prefix_tokens=tpl)
    ordinary_warmup = float(summary["h_eff"]) <= 0
    sig = compute_mix_sig(summary, prefix_mode, dp, prefix_num, seed, data_num, repeat_rate, MODEL_PATH,
                          ordinary_warmup=ordinary_warmup,
                          prefix_block_size=block, template_prefix_tokens=tpl)
    manifest_path = os.path.join(out_dir, "manifest.json")
    full_path = os.path.join(out_dir, FIXED_DATASET_NAME)
    prefix_path = os.path.join(out_dir, FIXED_PREFIX_NAME)
    warmup_path = os.path.join(out_dir, MIX_WARMUP_NAME)

    old = None
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as stream:
                old = json.load(stream)
        except (OSError, ValueError):
            logging.warning("[mix] manifest 损坏，按缺失处理（将重生成）")
            old = None
    has_prefix_expected = any(t["plen"] > 0 for t in summary["tiers"])
    reuse_ok = False
    if old and old.get("sig") == sig and os.path.isfile(full_path):
        if ordinary_warmup:
            reuse_ok = (os.path.isfile(warmup_path)
                        and str(old.get("warmup_mode") or "") == "ordinary")
        else:
            reuse_ok = (os.path.isfile(prefix_path) == bool(old.get("prefix")))
    if reuse_ok:
        logging.info("[mix] sig 命中，复用已有数据集（不重生成、不清语料池）")
        print("dataset=%s" % full_path)
        print("prefix=%s" % (prefix_path if old.get("prefix") else "none"))
        if ordinary_warmup:
            print("warmup=%s" % warmup_path)
        print("h_eff=%.6f" % float(old.get("h_eff") or 0.0))
        return 0

    tmp_dir = os.path.join(out_dir, ".mix_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    if reset:
        _reset_corpus()
    try:
        gen_prefix, gen_full = create_gsm8k_dataset(
            "prefix_cache", input_len, data_num, MODEL_PATH, tmp_dir, prefix_num, repeat_rate, seed,
            length_mix=length_mix, prefix_mode=prefix_mode, fixed_names=True, dp=dp,
            prefix_block_size=block, template_prefix_tokens=tpl)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - 生成失败必须响亮
        logging.error("[mix] 数据集生成失败: %s", exc)
        return 1

    tmp_full = os.path.join(tmp_dir, FIXED_DATASET_NAME)
    if not os.path.isfile(tmp_full):
        logging.error("[mix] 生成产物缺失: %s", tmp_full)
        return 1
    os.replace(tmp_full, full_path)
    final_prefix = ""
    final_warmup = ""
    if ordinary_warmup:
        tmp_warmup = os.path.join(tmp_dir, MIX_WARMUP_NAME)
        if not os.path.isfile(tmp_warmup):
            logging.error("[mix] 普通预热产物缺失: %s", tmp_warmup)
            return 1
        os.replace(tmp_warmup, warmup_path)
        final_warmup = warmup_path
        if os.path.isfile(prefix_path):
            os.remove(prefix_path)  # 模式切换：清掉上次残留共享前缀
    elif gen_prefix:
        os.replace(os.path.join(tmp_dir, FIXED_PREFIX_NAME), prefix_path)
        final_prefix = prefix_path
        if os.path.isfile(warmup_path):
            os.remove(warmup_path)  # 模式切换：清掉上次残留普通预热
    elif os.path.isfile(prefix_path):
        os.remove(prefix_path)  # 退化：清掉上次残留前缀，避免误用
    if not has_prefix_expected and final_prefix:
        logging.error("[mix] 内部不一致：全档 h=0 却产出了前缀文件")
        return 1

    manifest = {
        "sig": sig, "dp": int(dp), "prefix_num": int(prefix_num), "data_num": int(data_num),
        "seed": int(seed), "tiers": summary["tiers"], "mode": prefix_mode,
        "h_eff": round(float(summary["h_eff"]), 6), "prefix": final_prefix,
        "generator_version": GENERATOR_VERSION,
    }
    if ordinary_warmup:
        manifest["warmup_mode"] = "ordinary"
        manifest["warmup"] = final_warmup
    if block > 0:
        manifest["prefix_block_size"] = int(block)
        manifest["prefix_template_tokens"] = int(tpl)
    tmp_manifest = manifest_path + ".tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    os.replace(tmp_manifest, manifest_path)  # manifest 最后写＝完成标记
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("dataset=%s" % full_path)
    print("prefix=%s" % (final_prefix or "none"))
    if ordinary_warmup:
        print("warmup=%s" % final_warmup)
    print("h_eff=%.6f" % float(summary["h_eff"]))
    return 0


def _mix_manifest_meta(dataset_path):
    """读固定路径多档生成件的 manifest（非生成件/缺失/损坏返回 None）。"""
    dataset_dir = os.path.dirname(os.path.abspath(dataset_path))
    if (os.path.basename(dataset_path) != FIXED_DATASET_NAME
            or os.path.basename(dataset_dir) != "mix"):
        return None
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def check_mix_manifest(dataset_path, dp, prefix_num, data_num, seed, prefix_block_size=0):
    """运行期轻量校验：本工具生成的数据集必须带 manifest，且 dp/P/data_num/seed 与 argv 一致。"""
    dataset_dir = os.path.dirname(os.path.abspath(dataset_path))
    # 生成件判定：固定名 + 固定父目录（datasets/mix），避免用户自建同名文件被误判
    if (os.path.basename(dataset_path) != FIXED_DATASET_NAME
            or os.path.basename(dataset_dir) != "mix"):
        return  # 用法 C：用户自带数据集（不要求 manifest）
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        # [继承性] 用户自带数据集恰好同名同目录（datasets/mix/full.jsonl）不得因此中断；
        # SKILL 链路由 launch 前置 mix_preflight 强制 manifest 存在并校验，这里只告警。
        logging.warning("[mix] 固定路径数据集缺 manifest（%s）——无法校验 dp/prefix_num/data_num/seed；"
                        "单档/外部用法可继续，SKILL 多档请由 launch 前置生成", manifest_path)
        return
    try:
        with open(manifest_path, encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError) as exc:
        # 运行时无法重生成：损坏即无法校验一致性，静默跳过会拿错数据压测
        logging.error("[mix] manifest 损坏（%s）: %s——请删除该目录后重跑 launch 重新生成",
                      manifest_path, exc)
        sys.exit(1)
    bad = []
    for key, value in (("dp", dp), ("prefix_num", prefix_num),
                       ("data_num", data_num), ("seed", seed)):
        recorded = manifest.get(key)
        if recorded is None:
            continue
        try:
            if int(recorded) != int(value):
                bad.append("%s: manifest=%s argv=%s" % (key, recorded, value))
        except (TypeError, ValueError):
            bad.append("%s: manifest=%r argv=%s" % (key, recorded, value))
    want_block = int(prefix_block_size or 0)
    recorded_block = manifest.get("prefix_block_size")
    try:
        recorded_block_i = int(recorded_block) if recorded_block is not None else 0
    except (TypeError, ValueError):
        recorded_block_i = -1
    if want_block > 0 or recorded_block is not None:
        if recorded_block_i != want_block:
            bad.append("prefix_block_size: manifest=%s argv=%s"
                       % (recorded_block, want_block))
    if bad:
        logging.error("[mix] 数据集与本次参数不一致（%s）——请重跑 Phase 6 前置生成，"
                      "或删除 %s 后由 launch 重新生成", "; ".join(bad), os.path.dirname(manifest_path))
        sys.exit(1)


def check_prefix_rows(prefix_path, dp, prefix_num, ordinary=False):
    """运行期守卫：前缀/预热文件 0 行必须 fail-loud；共享前缀模式行数不整除 dp×P 仅告警。"""
    try:
        with open(prefix_path, encoding="utf-8", errors="replace") as _fh:
            rows = sum(1 for line in _fh if line.strip())
    except OSError as exc:
        logging.error("[mix] 前缀/预热文件不可读: %s (%s)", prefix_path, exc)
        sys.exit(1)
    if rows == 0:
        logging.error("[mix] 前缀/预热文件 0 行（文件: %s）", prefix_path)
        sys.exit(1)
    if ordinary:
        return
    unit = max(1, int(dp) * int(prefix_num))
    if rows % unit != 0:
        logging.warning("[mix] 前缀行数 %d 不是 dp×P=%d 的整数倍——部分引擎可能未被预热，"
                        "实测命中率可能偏低", rows, unit)


if __name__ == '__main__':
    args = parse_arguments()
    length_mix = (args.length_mix or "").strip()
    generate_only = args.generate_only
    dataset_out = args.dataset_out
    prefix_mode = args.prefix_mode
    input_len = args.input_len
    if input_len is None:
        if length_mix:
            try:
                input_len = max(item["L"] for item in parse_length_mix(length_mix))
            except ValueError as exc:
                logging.error("[mix] %s", exc)
                sys.exit(1)
        else:
            input_len = 3500
    output_len = args.output_len
    data_num = args.data_num
    concurrency = args.concurrency
    request_rate = args.request_rate
    test_type = args.test_type
    dataset_path_input = args.dataset
    dataset_prefix_input = args.dataset_prefix
    prefix_block_size = int(args.prefix_block_size or 0)
    if prefix_block_size < 0:
        logging.error("--prefix_block_size 必须 >= 0（0=legacy 关闭对齐）")
        sys.exit(1)
    test_times = args.repeat
    enable_think = args.enable_think
    test_accuracy = args.test_accuracy
    npu_num = args.npu_num
    prefix_num = args.prefix_num
    repeat_rate = parse_prefix_ratio(args.repeat_rate)
    prefix_test = args.prefix_test
    dataset_type = args.dataset_type
    seed = args.seed
    dp = args.dp
    warmup_output_len = args.warmup_output_len
    length_mean = args.length_mean
    length_std = args.length_std
    length_min = args.length_min
    length_max = args.length_max
    reset_corpus = args.reset_corpus
    reverse_dataset = args.reverse_dataset
    # 逆序分块：正常情况请求集按 prefix_num 循环；repeat_rate=100% 时请求集直接
    # 循环含 dp 副本的 prefix_dataset，周期变成 dp*prefix_num，块大小必须跟着变
    reverse_block = dp * prefix_num if repeat_rate >= 1 else prefix_num

    # 初始化日志文件：清空 aisbench.log（新运行覆盖），aisbench_all.log 添加分隔符（续写）
    with open("aisbench.log", "w", encoding="utf-8") as f:
        f.write("")
    with open("aisbench_all.log", "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"New run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*50}\n\n")

    # 配置日志输出到控制台 + aisbench.log + aisbench_all.log
    setup_logging()
    logging.info("aisbench.log has been cleared for this run.")
    logging.info("aisbench_all.log separator added for this run.")

    # ── --generate-only：sig 幂等生成后打印路径并退出（不预热/不压测，不要求 WORK_PATH）──
    if generate_only:
        if dataset_out in ("", "none"):
            logging.error("--generate-only 需要 --dataset-out <dir>")
            sys.exit(1)
        try:
            validate_mix_args(length_mix, length_mean, length_std, length_min, length_max,
                              repeat_rate, dataset_path_input, dataset_prefix_input,
                              test_accuracy, prefix_mode)
            sys.exit(do_generate_only(length_mix, dataset_out, input_len, data_num, dp, prefix_num,
                                      repeat_rate, seed, prefix_mode, reset_corpus,
                                      prefix_block_size=prefix_block_size))
        except ValueError as exc:
            logging.error("[mix] %s", exc)
            sys.exit(1)

    # 清理语料池使用记录（只删 picked_ids.txt，不动已生成的数据集）
    if reset_corpus:
        _reset_corpus()

    # 变长参数校验
    if (length_mean is None) ^ (length_std is None):
        raise ValueError("length_mean 和 length_std 必须同时提供或同时不提供")
    if (length_min is None) ^ (length_max is None):
        raise ValueError("length_min 和 length_max 必须同时提供或同时不提供")
    if length_mean is not None and length_mean < 1:
        raise ValueError("length_mean 必须 >= 1")
    if length_std is not None and length_std < 0:
        raise ValueError("length_std 必须 >= 0")
    if length_min is not None and length_min < 1:
        raise ValueError("length_min 必须 >= 1")
    if length_max is not None and length_max < 1:
        raise ValueError("length_max 必须 >= 1")

    # 多档位参数校验（形态互斥 + 规格），仅 --length_mix 时生效
    mix_summary = None
    _dd_eff = prefix_block_size if dataset_type == "prefix_cache" else 0
    _prefix_tpl_tokens = (chat_template_prefix_tokens(MODEL_PATH)
                          if _dd_eff > 0 and (length_mix or dataset_path_input == "none")
                          else 0)
    if length_mix:
        try:
            validate_mix_args(length_mix, length_mean, length_std, length_min, length_max,
                              repeat_rate, dataset_path_input, dataset_prefix_input,
                              test_accuracy, prefix_mode)
            mix_summary = mix_plan_summary(length_mix, data_num, repeat_rate, seed,
                                           prefix_block_size=_dd_eff,
                                           template_prefix_tokens=_prefix_tpl_tokens)
        except ValueError as exc:
            logging.error("[mix] %s", exc)
            sys.exit(1)
        logging.info(f"length_mix: {length_mix}")
        logging.info(f"prefix_mode: {prefix_mode}")
    elif prefix_mode != "per_tier":
        logging.warning("--prefix_mode 仅在 --length_mix 下生效（已忽略）")

    logging.info(f"input token length: {input_len}")
    logging.info(f"output token length: {output_len}")
    logging.info(f"number of dataset: {data_num}")
    logging.info(f"concurrency: {concurrency}")
    logging.info(f"request rate: {request_rate}")
    logging.info(f"test type: {test_type}")
    logging.info(f"test_times: {test_times}")
    logging.info(f"v3.1 enable_think: {enable_think}")
    logging.info(f"accuracy test: {test_accuracy}")
    logging.info(f"npu numbers: {npu_num}")
    logging.info(f"prefix numbers: {prefix_num}")
    logging.info(f"dataset repeat rate: {repeat_rate}")
    logging.info(f"test prefix dataset: {prefix_test}")
    logging.info(f"dataset type: {dataset_type}")
    logging.info(f"seed: {seed}")
    logging.info(f"dp size: {dp}")
    logging.info(f"length_mean: {length_mean}")
    logging.info(f"length_std: {length_std}")
    logging.info(f"length_min: {length_min}")
    logging.info(f"length_max: {length_max}")
    logging.info(f"prefix_block_size: {prefix_block_size}")

    # 区分流式和非流式
    if test_type == "text":
        api_test_type = "VLLMCustomAPIChat"
        api_test_abbr = "vllm-api-general-chat"
    elif test_type == "stream":
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"
    else:
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"

    if dataset_prefix_input != "none" and dataset_path_input == "none":
        logging.error("--dataset_prefix requires --dataset (full dataset path).")
        sys.exit(1)

    if dataset_path_input == "none":
        src_file_prefix,src_file_data = create_gsm8k_dataset(dataset_type, input_len, data_num, MODEL_PATH, DATASET_PATH, prefix_num, repeat_rate, seed,
                                                              length_mean, length_std, length_min, length_max,
                                                              length_mix=length_mix, prefix_mode=prefix_mode,
                                                              prefix_block_size=_dd_eff,
                                                              template_prefix_tokens=(_prefix_tpl_tokens if _dd_eff > 0 else None),
                                                              prefix_seed=args.prefix_seed)
    else:
        # 指定数据集路径逻辑
        if not os.path.exists(dataset_path_input):
            logging.error(f"Dataset {dataset_path_input} is not exist.")
            sys.exit(1)
        src_file_data = dataset_path_input
        if dataset_prefix_input != "none":
            if not os.path.isfile(dataset_prefix_input):
                logging.error(f"Dataset prefix {dataset_prefix_input} is not an existing file.")
                sys.exit(1)
            src_file_prefix = dataset_prefix_input
        else:
            src_file_prefix = ""
        if dataset_type == "prefix_cache" and prefix_test and not src_file_prefix:
            logging.error(
                "--prefix_test requires a prefix dataset; pass --dataset_prefix "
                "or omit --dataset (tool-generated gsm8k provides one).")
            sys.exit(1)
        logging.info(f"external dataset: {src_file_data}")
        logging.info(f"external prefix dataset: {src_file_prefix or 'none'}")

    # ── 普通预热（hit=0）判定：length_mix 用 summary h_eff；多档固定路径读 manifest；
    #    单档/外部数据集按 repeat_rate==0（无共享前缀）。共享前缀路径不进入该分支。
    manifest_meta = _mix_manifest_meta(src_file_data) if dataset_path_input != "none" else None
    ordinary_warmup = False
    if length_mix and mix_summary is not None:
        ordinary_warmup = float(mix_summary["h_eff"]) <= 0
    elif manifest_meta is not None:
        if str(manifest_meta.get("warmup_mode") or "") == "ordinary":
            ordinary_warmup = True
        elif manifest_meta.get("h_eff") is not None:
            try:
                ordinary_warmup = float(manifest_meta.get("h_eff")) <= 0
            except (TypeError, ValueError):
                ordinary_warmup = False
        else:
            ordinary_warmup = (dataset_type == "prefix_cache" and repeat_rate <= 0)
    elif dataset_type == "prefix_cache" and repeat_rate <= 0:
        ordinary_warmup = True

    # ── 多档运行期守卫：manifest 与 argv 一致 / 前缀/预热文件行数 ──
    if dataset_path_input != "none":
        check_mix_manifest(src_file_data, dp, prefix_num, data_num, seed,
                           prefix_block_size=prefix_block_size)
        if src_file_prefix:
            check_prefix_rows(src_file_prefix, dp, prefix_num, ordinary=ordinary_warmup)

    # A 模式（工具自生成）：生成后无前缀却要求预热 → 明确报错（避免 symlink("") 崩）
    if dataset_type == "prefix_cache" and prefix_test and not src_file_prefix:
        logging.error("--prefix_test 但无预热数据集（全档 h=0 应生成普通预热文件）——"
                      "请检查工具生成逻辑，或给至少一个档位非零 :h")
        sys.exit(1)

    dst_dir = os.path.join(WORK_PATH, "ais_bench/datasets/gsm8k")

    # 判断 aisbench 的 gsm8k 文件夹是否存在在
    if not os.path.exists(dst_dir):
        logging.info("dataset work path not exist. creating.")
        os.makedirs(dst_dir)
        logging.info("dataset work path created.")
    # 判断 aisbench 的 gsm8k 文件夹是否存在在 train.jsonl 文件
    train_dataset = os.path.join(dst_dir, "train.jsonl")
    if not os.path.exists(train_dataset):
        logging.info("train dataset not exist. creating.")
        file = open(train_dataset, 'w')
        file.close()
        logging.info("train dataset created.")    
    
    # 生成 aisbench 命令
    ais_bench_cmd = generate_aisbench_command(DEFAULT_PERFORMANCE_TEST)
    logging.info(f"test start, use command: {ais_bench_cmd}")
    
    # 执行命令    
    if dataset_type == "prefix_cache":
        # 前缀数据集测试
        if prefix_test:
            if not POD_INFO:
                pod_info = [HOST_IP+":"+HOST_PORT]
            else:
                pod_info = POD_INFO
            logging.info(f"pod_info: {pod_info}")
            
            logging.info(f"[开始] 前缀数据集测试")
            # 前缀测试: request rate 固定为 0
            warmup_concurrency = prefix_num if dp == 1 else dp
            if ordinary_warmup:
                logging.info(
                    f"[普通预热] rows={int(dp)} concurrency={warmup_concurrency}"
                    "（沿用 --dp 语义；无共享前缀，不制造命中）")
            warmup_output = str(warmup_output_len) if warmup_output_len > 0 else str(output_len)
            modify_aisbench_api(str(warmup_concurrency), warmup_output, request_rate_param="0")
            dst_file = generate_test_dataset(src_file_prefix, dst_dir)

            # 命中率计算
            query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = get_pod_metrics_info(pod_info)

            _run_ais_bench(ais_bench_cmd)
            logging.info(f"[完成] 前缀数据集测试完成，结果保存在aisbench_result.csv")

            query_tokens_new, query_tokens_external_new, hit_tokens_new, hit_tokens_external_new = get_pod_metrics_info(pod_info)
            cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external,query_tokens_new,
                                query_tokens_external_new, hit_tokens_new, hit_tokens_external_new)
            
            # 保存前缀测试结果
            save_result(0, npu_num, repeat_rate)
            logging.info(f"[开始] 全量数据集测试")
            # 命中率计算
            query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = get_pod_metrics_info(pod_info)
            
            modify_aisbench_api(concurrency,str(output_len))
            dst_file = generate_test_dataset(src_file_data, dst_dir,
                                             reverse_dataset=reverse_dataset,
                                             block_size=reverse_block)
            # 执行测试命令
            _run_ais_bench(ais_bench_cmd)
            logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")
            
            query_tokens_new, query_tokens_external_new, hit_tokens_new, hit_tokens_external_new = get_pod_metrics_info(pod_info)
            cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external, query_tokens_new,
                                query_tokens_external_new, hit_tokens_new, hit_tokens_external_new)
            
        else:
            logging.info(f"[开始] 全量数据集测试")
            modify_aisbench_api(concurrency,str(output_len))
            dst_file = generate_test_dataset(src_file_data, dst_dir,
                                             reverse_dataset=reverse_dataset,
                                             block_size=reverse_block)
            _run_ais_bench(ais_bench_cmd)
            logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

    else:
        logging.info(f"[开始] 全量数据集测试")
        modify_aisbench_api(concurrency,str(output_len))
        dst_file = generate_test_dataset(src_file_data, dst_dir,
                                         reverse_dataset=reverse_dataset,
                                         block_size=reverse_block)
        if test_times > 1:
            for test_time in range(test_times):
                logging.info(f"Execution rounds: {test_time + 1}")
                _run_ais_bench(ais_bench_cmd)
        else:
            _run_ais_bench(ais_bench_cmd)
        logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

    
    # 保存结果
    save_result(request_rate, npu_num, repeat_rate)
