# aisbench_auto_tools_prefix

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：脚本会自动生成数据集，需先创建存放生成数据集的文件夹，eg：mkdir /mnt/path_to_store_dataset**

```
# 数据集文件夹路径，需可访问(请使用绝对路径)
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

# 鉴权信息
API_KEY = ""

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个P节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

缓存计数按 `MODEL_NAME` 精确匹配 `/metrics` 中的 `model_name` 标签；两者应保持一致。
每个节点的一次采样只发送一次请求，同时读取 normal/external 的 queries 和 hits。
缺失的指标保持空值，由现有命中率统计跳过，不会补成零命中。
单独调用 `get_prefix_queries_total` 或 `get_prefix_hits_total` 时仍可省略模型名，
但仅接受单模型响应；多模型响应需显式传入 `model_name`。

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len | int|输入长度|
| --output_len | int|输出长度 |
| --data_num | int | 数据集条数 |
| --concurrency | int |系统最大并发数 |
| --request_rate | float |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 数据集路径，可指定测试数据集，仅限gsm8k格式 |
| --dataset_prefix | str | 外部数据集场景下的纯前缀文件路径，配合 `--dataset` 与 `--prefix_test` 做前缀预热；要求同时提供 `--dataset`，且与 `--length_mix` 互斥 |
| --repeat | int | 单条命令的测试次数，默认值1，注：数据采集功能只能采集最后一次测试数据 |
| --enable_think | bool | DeepSeek V3.1模型开启think功能，默认值false |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal or prefix_cache，一般数据集or带前缀数据集，默认值normal|
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 数据集前缀重复率，默认值0.5，支持格式：百分比如 "50%" 或小数如 "0.5" |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --warmup_output_len | int | 前缀预热阶段的输出长度：默认 1 保持 legacy，大于 0 使用指定值，小于等于 0 跟随 `--output_len` |
| --seed | int | 随机种子，默认值 1。控制部分前缀后的 3 个随机 token，也用于变长采样。 |
| --prefix_seed | int | 可选，仅用于工具自生成的定长、100% 单前缀 `prefix_cache` 数据集（`--prefix_num 1`、`--repeat_rate 100%`）的 GSM8K 选题；省略时按原规则随机抽取未使用的题目。 |
| --dp| int | dp域数量，默认值1 ，保证模型推理时前缀会预热到每个dp域上|
| --reverse_dataset | bool | 按 prefix_num 分块生成回文全量数据集，默认 false |
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|
| --length_mix | str | 多档位离散配比 `"L1:pct1[:h1],L2:pct2[:h2],..."`：L=目标 token 长度（`k` 后缀=×1024）、pct=请求占比（和≈100）、h=该档命中率（`[0,1)`，缺省回落 `--repeat_rate`）。与 `--length_mean/--length_std/--length_min/--length_max`/`--dataset`/`--test_accuracy`/`repeat_rate>=1` 互斥 |
| --prefix_mode | str | `per_tier`（默认，每档独立前缀池）/ `shared`（单池+逐行截断）；仅 `--length_mix` 时生效；**同时影响 `--prefix_num` 语义**：per_tier=每档种类数，shared=全局种类数 |
| --generate-only | bool | 只生成数据集并打印 `dataset=/prefix=/h_eff=`（普通预热另打印 `warmup=`）后退出（不预热/不压测）；配合 `--dataset-out`，按内容签名幂等（未变化则秒级跳过） |
| --dataset-out | str | `--generate-only` 的输出目录（固定名 `full.jsonl`/`prefix.jsonl`，普通预热为 `full.jsonl`/`warmup.jsonl`，附 `manifest.json`） |
| --prefix_block_size | int | 可选，默认 `0`=关闭对齐、保持 legacy 精确长度（不会自动按 128 对齐）。显式传入正整数 `N`（如 Qwen3.8-27B hybrid 模型为 `896`，普通模型为 `128`）时，按 `round((prefix_len+T)/N)*N - T` 将服务端有效共享前缀就近对齐到该 block 边界（`T` 为 chat template 固定前缀 token 数）；`--length_mix` 逐档、变长逐行同样对齐；仅对 `prefix_cache` 自生成数据集生效，`repeat_rate>=1`（整份前缀数据集特例）、外部数据集及 `--prefix_seed` 路径不改写；负数报错 |
| --reset_corpus | bool | 压测前清理数据集已使用记录（picked_ids.txt），默认 false |

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

前缀重复率低于 100% 时，完整数据集 = 前缀 + 3 个随机 token（`--seed` 控制）+ 后缀。

前缀重复率为 100% 时，完整请求直接复用前缀，不插入随机 token。定长单前缀复测可加 `--prefix_seed`，例如

```bash
python3 aisbench_test.py --input_len 2048 --output_len 128 --data_num 16 --concurrency 4 --dataset_type prefix_cache --prefix_num 1 --repeat_rate 100% --prefix_test --prefix_seed 42
```

在语料内容和行序相同的情况下，同一 `--prefix_seed` 会选中同一题。工具记录从 1 开始的行号，预热和正式请求使用相同前缀。不同种子可能抽到同一题。该模式不读写 `picked_ids.txt`，不能与 `--reset_corpus`、`--length_mix`、外部数据集或变长参数一起使用。

若模型 KV block 大小已知，可显式指定 `--prefix_block_size`（不指定时保持 legacy 精确长度，不会按 128 自动对齐），例如：

```bash
python3 aisbench_test.py --input_len 65536 --output_len 128 --data_num 32 --concurrency 8 --dataset_type prefix_cache --prefix_num 1 --repeat_rate 90% --prefix_test --prefix_block_size 896
```

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子 `--seed` 控制部分前缀后的随机 token。每行用 `seed + 行下标` 采样，行内的 3 个 token ID 互不重复，跨行或跨次可能重复。

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

4、回文数据集

假设前缀为a b c，全量数据集默认顺序是

```
a1 b1 c1 a2 b2 c2 a3 b3 c3
```
相同前缀的请求间有间隔，不利于"预热→命中"。

`--prefix_test` 的预热阶段按**正序** `a → b → c` 把前缀写进缓存，加 `--reverse_dataset` 后会将全量数据集做成回文顺序，再发送请求：

```
c1 b1 a1 a2 b2 c2 c3 b3 a3
```
这能有效避免连续驱逐导致命中率为0的极端情况


## 三、命令示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

8、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率90%，**先预热前缀**（仅限**gsm8k**格式），使用回文顺序的数据集，在压测前清理语料池

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --dataset_type prefix_cache --prefix_num 3 --repeat_rate 0.9  --prefix_test --reverse_dataset --reset_corpus
`

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
见打屏日志

## 五、语料池清理

生成数据集时，工具会从 `GSM8K.jsonl` 里逐条取**未使用**的文本作为前缀，已用行号记录在 `picked_ids.txt` 中。这个记录只增不减，而内置语料只有 1319 行，所以：

| prefix_num | 大约能跑多少次 |
| --- | --- |
| 1 | 1319 |
| 3 | 439 |
| 6 | 219 |

**记录用完时任务会直接失败**，所以请及时清理语料池。

清理方式：在压测命令中加：--reset_corpus 


# FAQ（常见问题）

## 1、出现ERROR日志：前缀池生成失败/生成数据集失败（语料已耗尽）

解决方案：清理语料池使用记录后重试

```
python3 aisbench_test.py --reset_corpus <其余参数保持不变>
```

或直接删除 `picked_ids.txt`。

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：**升级 ais_bench 到 v3.1+**（v3.0 线没有该参数）。`--num-warmups 0` 是工具**必须**下发的
（用于关掉 ais_bench 自带预热，避免与工具的“前缀预热”重复预热污染 `/metrics` 差分），
**不要删除它**；删掉会导致双重预热、命中率与延迟失真。

```bash
# 二选一
pip uninstall -y ais-bench-benchmark && pip install -e <v3.1+ 源码>/benchmark
# 或：用镜像内 v3.1+ 离线包重装（装完 `ais_bench --help` 应能看到 --num-warmups）
```

SKILL 侧 `phase2_tool_params.sh` 的 `aisbench_auto` 依赖闸会自动校验该参数；
需要自动覆盖安装时设 `AISBENCH_AUTO_UPGRADE=1` 重跑 Phase 2。

※ `--num-warmups` 参数为 aisbench 新版本功能，使用时需配置为 0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

只有开启--prefix_test才会打印命中率信息，其余情况可参考【2）b.发送curl命令】在测试前后分别发送curl命令获取metrics信息，自行计算命中率，计算公式如下：

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：配置P节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息

9、测试**多档位离散配比**（30% 8k + 70% 32k，两档命中率 0.6 / 0.2），默认逐档独立前缀：

```bash
# h_eff = Σ(c·L·h)/Σ(c·L) = 0.2387（300 条：90×8192×0.6 + 210×32768×0.2 → / (90×8192 + 210×32768)）
python3 aisbench_test.py --length_mix "8192:30:0.6,32768:70:0.2" \
    --output_len 448 --data_num 300 --concurrency 64 --dataset_type prefix_cache \
    --prefix_test --prefix_num 1 --repeat_rate 0.2387
```

> `--repeat_rate` 同时是"未写 `:h` 档位的缺省命中率"和"验收目标"；逐档写全时建议填聚合值
> `h_eff = Σ(c·L·h)/Σ(c·L)`（工具日志会打印它）。`--prefix_mode shared` 可退回单池+截断。

10、**只生成数据集**（供多次压测复用；按内容签名幂等，未变化则秒级跳过）：

```bash
python3 aisbench_test.py --generate-only --dataset-out /mnt/datasets/mix \
    --length_mix "8192:30:0.6,32768:70:0.2" --data_num 300 --dp 8 --prefix_num 1 \
    --repeat_rate 0.2387 --dataset_type prefix_cache
# → dataset=<abs>  prefix=<abs>  h_eff=<值>
```

> 产物固定为 `<dir>/full.jsonl` + `<dir>/prefix.jsonl` + `<dir>/manifest.json`（manifest 最后写＝完成标记）；
> 运行期用 `--dataset`/`--dataset_prefix` 指回这两个文件即可（不再生成）。
