"""Single-prefix replay and compatibility with the existing seed and history."""

import contextlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import aisbench_test as cli
import generate_dataset as datasets


class CharacterTokenizer:
    """Small reversible tokenizer for testing offline."""

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))

    def __len__(self):
        return 256


class PrefixSeedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        self.history = Path("picked_ids.txt")
        self.questions = ["question %d" % i for i in range(8)]
        Path("GSM8K.jsonl").write_text("".join(
            json.dumps({"question": q}) + "\n" for q in self.questions
        ), encoding="utf-8")
        for p in (
            patch.object(datasets.AutoTokenizer, "from_pretrained", return_value=CharacterTokenizer()),
            patch.object(datasets, "tqdm", None),
            patch.object(cli, "dp", 2, create=True),
        ):
            p.start()
            self.addCleanup(p.stop)

    def parse(self, *extra):
        argv = ["aisbench_test.py", "--dataset_type", "prefix_cache",
                "--repeat_rate", "100%", *extra]
        with patch.object(sys, "argv", argv):
            return cli.parse_arguments()

    def generate(self, *extra):
        args = self.parse(*extra)
        prefix, full = cli.create_gsm8k_dataset(
            args.dataset_type, 32, 5, "model", ".", args.prefix_num,
            cli.parse_prefix_ratio(args.repeat_rate), args.seed, prefix_seed=args.prefix_seed,
        )
        return Path(prefix).read_bytes(), Path(full).read_bytes()

    def test_seed_default_and_explicit_one_keep_the_corpus_history(self):
        self.assertEqual(self.parse().seed, 1)
        with patch("data_picker.random.choice", side_effect=lambda ids: min(ids)):
            a = self.generate()
            b = self.generate("--seed", "1")
            c = self.generate("--seed", "263")
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, c)
        self.assertEqual(self.history.read_text().splitlines(), ["0", "1", "2"])

    def test_replay_is_independent_of_history_and_token_seed(self):
        state = random.getstate()
        first = self.generate("--prefix_seed", "0")
        self.assertFalse(self.history.exists())
        exhausted = "".join(f"{i}\n" for i in range(len(self.questions)))
        self.history.write_text(exhausted)
        second = self.generate("--repeat_rate", "1.0", "--seed", "42", "--prefix_seed", "0")
        self.assertEqual(first, second)
        self.assertEqual(self.history.read_text(), exhausted)
        self.assertEqual(random.getstate(), state)
        prefix, full = first
        self.assertEqual(len(prefix.splitlines()), 2)
        self.assertEqual(full.splitlines(), [prefix.splitlines()[0]] * 5)
        self.assertEqual(prefix.splitlines()[0], prefix.splitlines()[1])
        q = self.questions[random.Random(0).randrange(len(self.questions))]
        self.assertEqual(json.loads(full.splitlines()[0])["question"], (q * 4)[:32])

    def test_partial_prefix_keeps_seeded_separator(self):
        with patch.object(datasets, "generate_unique_tokens", return_value=["XYZ"] * 5) as tokens:
            prefix, full = self.generate("--repeat_rate", "50%", "--seed", "17")
        tokens.assert_called_once_with("model", 17, 3, 5)
        text = json.loads(prefix.splitlines()[0])["question"]
        self.assertTrue(json.loads(full.splitlines()[0])["question"].startswith(text + "XYZ"))

    def test_unsupported_replay_fails_before_mutating_history(self):
        self.history.write_bytes(b"1\n")
        for flags in (("--dataset_type", "normal"), ("--dataset", "input.jsonl"),
                      ("--prefix_num", "2"), ("--repeat_rate", "0.9"),
                      ("--length_min", "1", "--length_max", "8"),
                      ("--length_mean", "8", "--length_std", "1"),
                      ("--length_mix", "8192:100"), ("--reset_corpus",)):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.parse("--prefix_seed", "42", *flags)
                self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.history.read_bytes(), b"1\n")


if __name__ == "__main__":
    unittest.main()
