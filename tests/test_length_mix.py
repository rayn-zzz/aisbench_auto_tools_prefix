"""多档位（--length_mix）回归测试。

覆盖：
- parse_length_mix / allocate_counts / mix_plan_summary 的纯函数语义与校验
- per_tier / shared 两种前缀绑定的行数、行长、行序不变式
- 全档 h=0 退化（不产前缀文件）
- --generate-only 的 sig 幂等 / 原子落盘 / manifest 契约

不依赖真实 tokenizer 与语料：用"token==字符"的假 tokenizer + 合成语料，
这样可以在无 torch/transformers 的环境里跑（CI/本机都能执行）。
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

_TOOL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOL_DIR not in sys.path:
    sys.path.insert(0, _TOOL_DIR)

# torch/transformers 缺失或不可用时用最小桩；可用时保留真实模块
try:
    import torch  # noqa: F401
except Exception:
    sys.modules.pop("torch", None)
    _fake_torch = types.ModuleType("torch")
    _fake_torch.manual_seed = lambda *a, **k: None
    sys.modules["torch"] = _fake_torch
try:
    import transformers  # noqa: F401
except Exception:
    for _name in [n for n in sys.modules if n == "transformers" or n.startswith("transformers.")]:
        sys.modules.pop(_name, None)
    _fake_tr = types.ModuleType("transformers")
    _fake_tr.AutoTokenizer = object
    sys.modules["transformers"] = _fake_tr

import generate_dataset as gd  # noqa: E402


class _FakeTokenizer:
    """token==字符：encode 全映射为 1，decode 1 → 'a'，其余 id 映射为唯一字符。"""

    def __init__(self):
        self._vocab = 2048

    @classmethod
    def from_pretrained(cls, *_a, **_k):
        return cls()

    def __len__(self):
        return self._vocab

    def encode(self, text, add_special_tokens=False):
        return [1] * len(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join("a" if int(i) == 1 else chr(0x1000 + int(i)) for i in ids)


def _fake_create_dataset(tokenizer_path, input_len, number, prefix_flag, **kwargs):
    n = int(input_len)
    if int(prefix_flag) == 1 and n >= 1:
        # 前缀池要求"内容不同"：末位换成唯一字符（长度不变，token 数仍为 n）
        return ["a" * (n - 1) + chr(0x1100 + i) for i in range(int(number))]
    return ["a" * n for _ in range(int(number))]


class _MixBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mix_")
        self._orig_tok = gd.AutoTokenizer
        self._orig_create = gd.create_dataset
        gd.AutoTokenizer = _FakeTokenizer
        gd.create_dataset = _fake_create_dataset

    def tearDown(self):
        gd.AutoTokenizer = self._orig_tok
        gd.create_dataset = self._orig_create
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _gen(self, spec, *, number=20, dp=4, prefix_num=1, mode="per_tier",
             repeat_rate=0.75, prefix_flag=1, fixed=False):
        return gd.create_multi_prefix_dataset(
            "fake-tokenizer", 4096, number, self.tmp, prefix_flag, dp, repeat_rate, 7, prefix_num,
            length_mix=spec, prefix_mode=mode, fixed_names=fixed)


class TestParse(unittest.TestCase):
    def test_k_suffix_and_optional_h(self):
        items = gd.parse_length_mix("8k:60:0.5, 32768:40")
        self.assertEqual(items[0]["L"], 8192)
        self.assertEqual(items[0]["h"], 0.5)
        self.assertIsNone(items[1]["h"])

    def test_sum_tolerance_and_bad_forms(self):
        with self.assertRaises(ValueError):
            gd.parse_length_mix("8192:60,32768:30")          # 和=90
        with self.assertRaises(ValueError):
            gd.parse_length_mix("8192:50:0.5:7,32768:50")    # 第 4 段
        with self.assertRaises(ValueError):
            gd.parse_length_mix("8192:50:1.0,32768:50")      # h 必须 <1
        with self.assertRaises(ValueError):
            gd.parse_length_mix("8192:0,32768:100")          # pct 必须 >0

    def test_default_h_is_repeat_rate(self):
        items = gd.parse_length_mix("8192:50,32768:50")
        self.assertEqual(gd.resolve_tier_h(items[0], 0.6), 0.6)
        items2 = gd.parse_length_mix("8192:50:0.2,32768:50")
        self.assertEqual(gd.resolve_tier_h(items2[0], 0.6), 0.2)


class TestAllocate(unittest.TestCase):
    def test_sum_and_min_one(self):
        items = gd.parse_length_mix("6144:41.5,51200:20.6,94208:32,145408:5.8,262144:0.1")
        counts = gd.allocate_counts(items, 300)
        self.assertEqual(sum(counts), 300)
        self.assertTrue(all(c >= 1 for c in counts), counts)

    def test_data_num_smaller_than_tiers_rejected(self):
        items = gd.parse_length_mix("8192:50,16384:50")
        with self.assertRaises(ValueError):
            gd.mix_plan_summary("8192:50,16384:50", 1, 0.5, 1)
        self.assertEqual(gd.allocate_counts(items, 2), [1, 1])


class TestPlan(unittest.TestCase):
    def test_longest_tier_at_tail_and_seed_stable(self):
        spec = "6144:50,51200:50"
        a = gd.mix_plan_summary(spec, 20, 0.5, 3)["rows"]
        b = gd.mix_plan_summary(spec, 20, 0.5, 3)["rows"]
        self.assertEqual(a, b)
        self.assertTrue(all(r[0] == 1 for r in a[-10:]), "最长档必须置尾")

    def test_plan_validations(self):
        with self.assertRaises(ValueError):          # plen < 128
            gd.mix_plan_summary("1024:100:0.05", 10, 0.5, 1)
        with self.assertRaises(ValueError):          # plen + 3 > L
            gd.mix_plan_summary("1000:100:0.998", 10, 0.5, 1)
        with self.assertRaises(ValueError):          # L < 4
            gd.mix_plan_summary("3:100:0", 10, 0.5, 1)


class TestHEff(unittest.TestCase):
    def test_weighted_by_actual_counts(self):
        spec = "6144:41.5:0.75,51200:20.6:0.0,94208:32:0.6,145408:5.8:0.5,262144:0.1:0.3"
        summary = gd.mix_plan_summary(spec, 300, 0.75, 2)
        denom = sum(t["count"] * t["L"] for t in summary["tiers"])
        numer = sum(t["count"] * t["L"] * t["h"] for t in summary["tiers"])
        self.assertAlmostEqual(summary["h_eff"], numer / denom, places=9)
        self.assertAlmostEqual(summary["h_eff"], 0.465, delta=0.005)


class TestGeneratePerTier(_MixBase):
    def test_rows_and_prefix_layout(self):
        spec = "8192:50:0.5,32768:25:0.0,16384:25:0.25"
        prefix_path, dataset_path = self._gen(spec, number=20, dp=4, prefix_num=1)
        summary = gd.mix_plan_summary(spec, 20, 0.75, 7)
        rows = summary["rows"]
        # 数据集行数
        with open(dataset_path, encoding="utf-8") as stream:
            dataset = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(dataset), 20)
        # 前缀文件：dp×P×(h>0 档位数)，每行 = 该档自身长度
        with open(prefix_path, encoding="utf-8") as stream:
            prefixes = [json.loads(line)["question"] for line in stream]
        live = [(t_idx, t["plen"]) for t_idx, t in enumerate(summary["tiers"]) if t["plen"] > 0]
        self.assertEqual(len(prefixes), 4 * 1 * len(live))
        # 行序不变式 + 每档文本：每档 P×dp 行连续块，块内同文本
        pool_by_tier, cursor = {}, 0
        for t_idx, plen in live:
            block = prefixes[cursor:cursor + 4]
            self.assertEqual({len(x) for x in block}, {plen})
            self.assertEqual(len(set(block)), 1)
            pool_by_tier[t_idx] = block[0]
            cursor += 4
        # 数据集行：长度=档位 L；行首前缀与所属档的池文本逐字符一致
        for row, text in zip(rows, dataset):
            t_idx, length, _h, plen = row
            self.assertEqual(len(text), length)
            if plen > 0:
                self.assertEqual(text[:plen], pool_by_tier[t_idx])
            else:
                self.assertTrue(all(ch != "a" for ch in text[:3]), "h=0 档无前缀")

    def test_prefix_num_kinds_cover_each_engine(self):
        # P=2：每档 2×dp 行，块内按"种类→dp 份"排列；轮询下每个 engine 拿到两种
        spec = "8192:100:0.5"
        prefix_path, _ = self._gen(spec, number=8, dp=3, prefix_num=2)
        with open(prefix_path, encoding="utf-8") as stream:
            rows = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(rows), 3 * 2)
        self.assertEqual(len(set(rows)), 2, "应有 2 种前缀")
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[1], rows[2])
        self.assertNotEqual(rows[2], rows[3])

    def test_all_zero_h_degrades(self):
        spec = "8192:50:0,32768:50:0"
        warmup_path, dataset_path = self._gen(spec, number=10, dp=2)
        self.assertTrue(warmup_path.endswith(".jsonl"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "prefix.jsonl")))
        with open(warmup_path, encoding="utf-8") as stream:
            warms = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(warms), 2, "普通预热行数=dp")
        self.assertEqual(len(set(warms)), len(warms), "普通预热行彼此不重复")
        self.assertTrue(all(len(w) in (8192, 32768) for w in warms))
        self.assertEqual({len(w) for w in warms}, {8192, 32768},
                         "普通预热需覆盖所有档位（含最长档）")
        with open(dataset_path, encoding="utf-8") as stream:
            rows = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(len(r) in (8192, 32768) for r in rows))
        # 预热行首 3 token 应与正式数据行首不同（无公共前缀）
        self.assertTrue(all(w[:3] not in {r[:3] for r in rows} for w in warms))

    def test_all_zero_h_dp_smaller_than_tiers(self):
        """边界：普通预热行数=dp；dp<档位数时按长度降序只暖最长 dp 档。"""
        warmup_path, _ = gd.create_multi_prefix_dataset(
            "fake-tokenizer", 4096, 6, self.tmp, 1, 2, 0.0, 7, 1,
            length_mix="8192:30:0,16384:30:0,32768:40:0", prefix_mode="per_tier",
            fixed_names=True)
        with open(warmup_path, encoding="utf-8") as stream:
            warms = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(warms), 2)
        self.assertEqual({len(w) for w in warms}, {16384, 32768})

    def test_single_tier_repeat_rate_zero_ordinary_warmup(self):
        warmup_path, dataset_path = gd.create_multi_prefix_dataset(
            "fake-tokenizer", 64, 5, self.tmp, 1, 3, 0.0, 7, 1)
        self.assertTrue(os.path.basename(warmup_path).startswith("warmup-"))
        with open(warmup_path, encoding="utf-8") as stream:
            warms = [json.loads(line)["question"] for line in stream]
        with open(dataset_path, encoding="utf-8") as stream:
            rows = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(warms), 3, "普通预热默认 auto=dp")
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(len(w) == 64 for w in warms))
        self.assertTrue(all(len(r) == 64 for r in rows))
        self.assertEqual(len(set(warms)), len(warms))
        self.assertTrue(all(w[:3] not in {r[:3] for r in rows} for w in warms))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "prefix.jsonl")))

    def test_fixed_names(self):
        spec = "8192:100:0.5"
        prefix_path, dataset_path = self._gen(spec, number=6, dp=2, fixed=True)
        self.assertTrue(dataset_path.endswith("full.jsonl"))
        self.assertTrue(prefix_path.endswith("prefix.jsonl"))


class TestGenerateShared(_MixBase):
    def test_single_pool_truncated(self):
        spec = "8192:50:0.5,32768:50:0.25"
        prefix_path, dataset_path = self._gen(spec, number=10, dp=3, mode="shared")
        summary = gd.mix_plan_summary(spec, 10, 0.75, 7)
        max_plen = max(t["plen"] for t in summary["tiers"])
        with open(prefix_path, encoding="utf-8") as stream:
            prefixes = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(prefixes), 3 * 1)
        self.assertTrue(all(len(p) == max_plen for p in prefixes))
        with open(dataset_path, encoding="utf-8") as stream:
            dataset = [json.loads(line)["question"] for line in stream]
        for row, text in zip(summary["rows"], dataset):
            self.assertEqual(len(text), row[1])
            self.assertEqual(text[:row[3]], "a" * row[3])


class TestGenerateOnly(unittest.TestCase):
    """--generate-only 的 sig 幂等 / manifest 契约（用 aisbench_test 的真实实现）。"""

    @classmethod
    def setUpClass(cls):
        import aisbench_test  # noqa: F401 - 依赖路径在模块顶部已注入
        cls.t = aisbench_test

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="genonly_")
        self._orig = (gd.AutoTokenizer, gd.create_dataset)
        gd.AutoTokenizer = _FakeTokenizer
        gd.create_dataset = _fake_create_dataset

    def tearDown(self):
        gd.AutoTokenizer, gd.create_dataset = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, spec, mode="per_tier", repeat_rate=0.75, reset=False, prefix_block_size=0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.t.do_generate_only(spec, self.tmp, 4096, 20, 4, 1, repeat_rate, 7, mode, reset,
                                         prefix_block_size=prefix_block_size)
        return rc, buf.getvalue()

    def test_first_generate_then_sig_hit_skips(self):
        spec = "8192:50:0.5,16384:50:0.25"
        rc, out = self._run(spec)
        self.assertEqual(rc, 0)
        self.assertIn("dataset=", out)
        self.assertIn("h_eff=", out)
        manifest = os.path.join(self.tmp, "manifest.json")
        self.assertTrue(os.path.isfile(manifest))
        full = os.path.join(self.tmp, "full.jsonl")
        mtime = os.stat(full).st_mtime_ns
        rc2, out2 = self._run(spec)
        self.assertEqual(rc2, 0)
        self.assertEqual(os.stat(full).st_mtime_ns, mtime, "sig 命中必须不重写文件")
        self.assertIn("h_eff=", out2)
        with open(manifest, encoding="utf-8") as stream:
            data = json.load(stream)
        for key in ("sig", "dp", "prefix_num", "data_num", "seed", "tiers", "mode",
                    "h_eff", "prefix", "generator_version"):
            self.assertIn(key, data)
        self.assertEqual(data["mode"], "per_tier")

    def test_mode_change_regenerates(self):
        spec = "8192:50:0.5,16384:50:0.25"
        rc, _ = self._run(spec, mode="per_tier")
        self.assertEqual(rc, 0)
        full = os.path.join(self.tmp, "full.jsonl")
        mtime = os.stat(full).st_mtime_ns
        rc2, _ = self._run(spec, mode="shared")
        self.assertEqual(rc2, 0)
        self.assertNotEqual(os.stat(full).st_mtime_ns, mtime, "mode 进 sig，必须重生成")

    def test_all_zero_h_manifest_prefix_empty(self):
        rc, out = self._run("8192:50:0,16384:50:0")
        self.assertEqual(rc, 0)
        self.assertIn("prefix=none", out)
        self.assertIn("warmup=", out)
        with open(os.path.join(self.tmp, "manifest.json"), encoding="utf-8") as stream:
            data = json.load(stream)
        self.assertEqual(data["prefix"], "")
        self.assertEqual(data["warmup_mode"], "ordinary")
        self.assertNotIn("warmup_num", data)
        self.assertTrue(data["warmup"].endswith("warmup.jsonl"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "prefix.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "warmup.jsonl")))
        with open(os.path.join(self.tmp, "warmup.jsonl"), encoding="utf-8") as stream:
            self.assertEqual(sum(1 for _ in stream if _.strip()), 4, "普通预热行数=dp")

    def test_all_zero_h_sig_reuse(self):
        rc, _ = self._run("8192:50:0,16384:50:0")
        self.assertEqual(rc, 0)
        warm = os.path.join(self.tmp, "warmup.jsonl")
        mtime = os.stat(warm).st_mtime_ns
        rc2, out2 = self._run("8192:50:0,16384:50:0")
        self.assertEqual(rc2, 0)
        self.assertIn("warmup=", out2)
        self.assertEqual(os.stat(warm).st_mtime_ns, mtime, "sig 命中复用已有 warmup 文件")

    def test_shared_prefix_manifest_unchanged(self):
        spec = "8192:50:0.5,16384:50:0.25"
        rc, out = self._run(spec)
        self.assertEqual(rc, 0)
        self.assertNotIn("warmup=", out)
        with open(os.path.join(self.tmp, "manifest.json"), encoding="utf-8") as stream:
            data = json.load(stream)
        self.assertNotIn("warmup_mode", data)
        self.assertNotIn("warmup_num", data)
        self.assertTrue(data["prefix"].endswith("prefix.jsonl"))
        # legacy（prefix_block_size=0）不得新增 block 字段，保持旧 manifest 契约
        self.assertNotIn("prefix_block_size", data)
        self.assertNotIn("prefix_template_tokens", data)

    def test_prefix_block_align_manifest_and_sig(self):
        spec = "8192:50:0.5,16384:50:0.25"
        rc, out = self._run(spec, prefix_block_size=896)
        self.assertEqual(rc, 0)
        with open(os.path.join(self.tmp, "manifest.json"), encoding="utf-8") as stream:
            data = json.load(stream)
        self.assertEqual(data["prefix_block_size"], 896)
        self.assertEqual(data["prefix_template_tokens"], 0)
        # tiers plen 必须按 align_prefix_len 对齐
        for t in data["tiers"]:
            raw = int(round(t["L"] * t["h"]))
            self.assertEqual(t["plen"], gd.align_prefix_len(raw, t["L"], 896, 0))
        # block 不同 → sig 不同（强制重生成）
        rc2, _ = self._run(spec, prefix_block_size=128)
        self.assertEqual(rc2, 0)
        with open(os.path.join(self.tmp, "manifest.json"), encoding="utf-8") as stream:
            data2 = json.load(stream)
        self.assertNotEqual(data["sig"], data2["sig"])
        self.assertEqual(data2["prefix_block_size"], 128)


class TestPrefixBlockAlign(unittest.TestCase):
    def test_align_with_template_prefix_nearest(self):
        # Qwen3.8-27B：target=58982, T=45, block=896 → (58982+45)=59027 → 就近 66*896=59136
        self.assertEqual(gd.align_prefix_len(58982, 65536, 896, 45), 59136 - 45)
        self.assertEqual(gd.align_prefix_len(58982, 65536, 896, 0), 59136)
        # 就近而非向上：3072+45=3117 距 3*896=2688 更近（不是 ceil 的 3539）
        self.assertEqual(gd.align_prefix_len(3072, 4096, 896, 45), 2688 - 45)
        # legacy block=0 原样
        self.assertEqual(gd.align_prefix_len(58982, 65536, 0, 45), 58982)
        # 对齐后放不下 3 个唯一 token / 低于半 block → fail-loud
        with self.assertRaises(ValueError):
            gd.align_prefix_len(100, 512, 896, 45)
        with self.assertRaises(ValueError):
            gd.align_prefix_len(50, 512, 896, 0)

    def test_mix_effective_prefix_min_128_with_template(self):
        # block=128、T=45 时 client plen=83 但有效共享=128（1 block）应合法
        summ = gd.mix_plan_summary("1024:100:0.1", 10, 0.5, 1,
                                    prefix_block_size=128, template_prefix_tokens=45)
        t = summ["tiers"][0]
        self.assertEqual(t["plen"] + 45, 128)

    def test_mix_custom_block_64_allowed(self):
        # 自定义 block=64 时 1 个 block 有效前缀 64 不应被硬编码 128 误杀
        summ = gd.mix_plan_summary("1024:100:0.1", 10, 0.5, 1,
                                    prefix_block_size=64, template_prefix_tokens=0)
        self.assertEqual(summ["tiers"][0]["plen"], 128)  # 102 -> 就近 2*64=128
        summ2 = gd.mix_plan_summary("1024:100:0.04", 10, 0.5, 1,
                                     prefix_block_size=64, template_prefix_tokens=0)
        self.assertEqual(summ2["tiers"][0]["plen"], 64)

    def test_chat_template_prefix_tokens_fake(self):
        class _Tok:
            chat_template = "dummy"
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "PRE:" + messages[0]["content"] + ":POST"
            def encode(self, text, add_special_tokens=False):
                return list(text)
        self.assertEqual(gd.chat_template_prefix_tokens("x", tokenizer=_Tok()), 4)


class TestFixedBlockAlign(_MixBase):
    def test_fixed_single_tier_align_and_legacy(self):
        prefix_path, _ = gd.create_multi_prefix_dataset(
            "fake-tokenizer", 1024, 5, self.tmp, 1, 2, 0.3, 7, 1,
            prefix_block_size=384)
        self.assertTrue(os.path.basename(prefix_path).startswith("prefix-GSM8K-in384-"), prefix_path)
        with open(prefix_path, encoding="utf-8") as stream:
            rows = [json.loads(line)["question"] for line in stream]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(len(r) == 384 for r in rows))
        # 默认 block=0：legacy int(1024*0.3)=307 保持不变
        legacy_path, _ = gd.create_multi_prefix_dataset(
            "fake-tokenizer", 1024, 5, self.tmp, 1, 2, 0.3, 7, 1)
        self.assertTrue(os.path.basename(legacy_path).startswith("prefix-GSM8K-in307-"), legacy_path)


if __name__ == "__main__":
    unittest.main()

class TestAisBenchPipefail(unittest.TestCase):
    """`| tee` 会吞掉 ais_bench 的退出码：有 bash 时前置 pipefail，无 bash 时保持上游原命令。"""

    def test_command_prepends_pipefail(self):
        import aisbench_test as T
        cmd = T.generate_aisbench_command("default_perf")
        if os.path.exists("/bin/bash"):
            self.assertTrue(cmd.startswith("set -o pipefail; "), cmd[:40])
        else:
            self.assertNotIn("pipefail", cmd)
            self.assertIn("--num-warmups 0", cmd)

    def test_run_uses_bash(self):
        import aisbench_test as T
        captured = {}
        orig = T.subprocess.run

        def _fake(*a, **k):
            captured.update(k)
            return None
        try:
            T.subprocess.run = _fake
            T._run_ais_bench("true")
        finally:
            T.subprocess.run = orig
        # /bin/bash 存在 → 用 bash（pipefail 生效）；不存在 → None（shell 默认 /bin/sh，
        # 不能传 True：subprocess 的 executable 只接受路径字符串）
        self.assertIn(captured.get("executable"), ("/bin/bash", None))
        self.assertTrue(captured.get("check"))