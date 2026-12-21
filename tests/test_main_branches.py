"""__main__ 三分支回归：prefix_cache 预热 / prefix_cache 仅正式 / normal 仅正式。

用最小桩替换工具外部依赖（config/generate_dataset/save_file/cal_prefix_hit_rate），
只执行 aisbench_test.py 的 __main__ 控制流，防止缩进错位导致预热段被吞/分支错配。
"""
import contextlib
import io
import logging
import os
import runpy
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_TOOL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(max(1, int(rows))):
            fh.write('{"question": "q%d", "answer": "none"}\n' % i)
    return path


class TestMainBranches(unittest.TestCase):
    def setUp(self):
        self._old_cwd = os.getcwd()
        self._old_argv = sys.argv[:]
        self._old_modules = {k: sys.modules.get(k) for k in
                             ("config", "generate_dataset", "save_file", "cal_prefix_hit_rate")}
        self.tmp = tempfile.mkdtemp(prefix="mainbr_")
        self._old_handlers = logging.getLogger().handlers[:]

    def tearDown(self):
        os.chdir(self._old_cwd)
        sys.argv = self._old_argv
        for k, v in self._old_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for h in logging.getLogger().handlers[:]:
            if h not in self._old_handlers:
                logging.getLogger().removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_main(self, cli_args):
        work_dir = os.path.join(self.tmp, "work")
        os.makedirs(os.path.join(work_dir, "ais_bench", "benchmark",
                                 "configs", "models", "vllm_api"), exist_ok=True)
        dataset_dir = os.path.join(self.tmp, "datasets")
        os.makedirs(dataset_dir, exist_ok=True)
        shutil.copyfile(os.path.join(_TOOL_DIR, "default_api.py"),
                        os.path.join(self.tmp, "default_api.py"))
        os.chdir(self.tmp)

        cfg = types.ModuleType("config")
        cfg.MODEL_PATH = "/fake/model"
        cfg.MODEL_NAME = "fake-model"
        cfg.HOST_IP = "127.0.0.1"
        cfg.HOST_PORT = "8000"
        cfg.URL = ""
        cfg.API_KEY = ""
        cfg.WORK_PATH = work_dir
        cfg.DATASET_PATH = dataset_dir
        cfg.OUTPUT_DIR = "./outputs/default"
        cfg.POD_INFO = []
        cfg.DEFAULT_PERFORMANCE_TEST = "default_perf"
        sys.modules["config"] = cfg

        gd = types.ModuleType("generate_dataset")

        def _parse_prefix_ratio(r):
            s = str(r).strip()
            v = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
            if not (0.0 <= v <= 1.0):
                raise ValueError("ratio")
            return v

        def _create_multi(tokenizer_path, input_len, number, save_path, prefix_flag,
                          dp, repeat_rate, seed, prefix_num, *a, **k):
            full = _write_jsonl(os.path.join(save_path, "full.jsonl"), number)
            if int(prefix_flag) == 0:
                return "", full
            warm = _write_jsonl(os.path.join(save_path, "warmup.jsonl"), dp)
            return warm, full

        gd.parse_prefix_ratio = _parse_prefix_ratio
        gd.parse_length_mix = lambda *_a, **_k: []
        gd.mix_plan_summary = lambda *_a, **_k: {}
        gd.validate_mix_args = lambda *_a, **_k: None
        gd.create_multi_prefix_dataset = _create_multi
        sys.modules["generate_dataset"] = gd

        sf = types.ModuleType("save_file")
        sf.get_data = lambda *_a, **_k: ({}, "")
        sf.save_csv = lambda *_a, **_k: None
        sf.save_log = lambda *_a, **_k: None
        sys.modules["save_file"] = sf

        ch = types.ModuleType("cal_prefix_hit_rate")
        ch.get_prefix_cache_snapshot = lambda ip, port, model_name: (
            {"0": 1}, {"0": 0}, {"0": 1}, {"0": 0})
        sys.modules["cal_prefix_hit_rate"] = ch

        runs = []

        def fake_run(cmd, *args, **kwargs):
            runs.append(cmd)
            return mock.Mock(returncode=0)

        # symlink_force 在无符号链接权限的 Windows 也能跑：用占位文件替代
        def fake_symlink(src, dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8"):
                pass

        sys.argv = ["aisbench_test.py"] + list(cli_args)
        out = io.StringIO()
        with mock.patch("subprocess.run", side_effect=fake_run), \
                mock.patch("os.symlink", side_effect=fake_symlink), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            runpy.run_path(os.path.join(_TOOL_DIR, "aisbench_test.py"), run_name="__main__")
        return runs, out.getvalue()

    def test_prefix_cache_with_prefix_test_runs_two_stages(self):
        runs, out = self._main_common("--prefix_test", "--repeat_rate", "0.5")
        self.assertEqual(len(runs), 2, "命中率>0 + --prefix_test 必须预热+正式各跑一轮")
        self.assertNotIn("[普通预热]", out)

    def test_prefix_cache_hit_zero_prefix_test_runs_two_stages(self):
        runs, out = self._main_common("--prefix_test", "--repeat_rate", "0")
        self.assertEqual(len(runs), 2, "hit=0 普通预热 + 正式各跑一轮")
        self.assertIn("[普通预热]", out)

    def test_prefix_cache_without_prefix_test_runs_one_stage(self):
        runs, out = self._main_common("--repeat_rate", "0")
        self.assertEqual(len(runs), 1, "未开 --prefix_test 只跑正式一轮")
        self.assertNotIn("[普通预热]", out)

    def test_normal_dataset_runs_one_stage(self):
        runs, out = self._run_main([
            "--dataset_type", "normal", "--input_len", "128", "--output_len", "16",
            "--data_num", "4", "--concurrency", "2", "--prefix_test", "--repeat_rate", "0",
        ])
        self.assertEqual(len(runs), 1, "normal 分支只跑正式一轮（不进入 prefix_test）")

    def _main_common(self, *extra):
        return self._run_main([
            "--dataset_type", "prefix_cache", "--input_len", "128", "--output_len", "16",
            "--data_num", "4", "--concurrency", "2", "--dp", "2", *extra,
        ])


if __name__ == "__main__":
    unittest.main()
