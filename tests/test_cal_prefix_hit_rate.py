"""Cache-counter parsing and native-call integration without model or HTTP calls.

Run from the repository root:
    python -m unittest discover -s tests -p test_cal_prefix_hit_rate.py -v
"""
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cal_prefix_hit_rate as metrics


ROOT = Path(__file__).resolve().parents[1]
EMPTY = ({}, {}, {}, {})
FAMILIES = (
    'vllm:prefix_cache_queries_total',
    'vllm:external_prefix_cache_queries_total',
    'vllm:prefix_cache_hits_total',
    'vllm:external_prefix_cache_hits_total',
)


def samples(model='target', engine=0, values=(100, 80, 20, 10), extra_labels=''):
    """Build known Prometheus samples, omitting families whose value is None."""
    labels = 'engine="%s",model_name=%s' % (engine, json.dumps(model))
    if extra_labels:
        labels = extra_labels + ',' + labels
    return ''.join('%s{%s} %s\n' % (name, labels, value)
                   for name, value in zip(FAMILIES, values) if value is not None)


def native_namespace():
    """Load only native metric call functions; avoid tokenizer/model imports."""
    path = ROOT / 'aisbench_test.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    names = {'_fetch_pod_metrics', 'get_pod_metrics_info'}
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in tree.body} != names:
        raise AssertionError('native metric-call functions are missing')
    namespace = {
        'MODEL_NAME': 'target',
        'ThreadPoolExecutor': ThreadPoolExecutor,
        'as_completed': as_completed,
        'get_prefix_cache_snapshot': metrics.get_prefix_cache_snapshot,
        'get_prefix_queries_total': metrics.get_prefix_queries_total,
        'get_prefix_hits_total': metrics.get_prefix_hits_total,
    }
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


class CacheSnapshotTests(unittest.TestCase):
    def setUp(self):
        # Replace the only HTTP boundary for every parser/integration test.
        fetch_patch = patch.object(metrics, '_fetch_metrics')
        self.fetch = fetch_patch.start()
        self.addCleanup(fetch_patch.stop)
        self.fetch.return_value = samples()

    def snapshot(self, text, model_name='target'):
        self.fetch.return_value = text
        return metrics.get_prefix_cache_snapshot('127.0.0.1', '7100', model_name)

    def test_snapshot_returns_four_maps_from_one_response(self):
        self.assertEqual(self.snapshot(samples()), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))
        self.fetch.assert_called_once_with('127.0.0.1', '7100')

    def test_explicit_model_does_not_use_later_other_model(self):
        text = samples(values=(100, 80, 20, 10)) + samples('other', values=(999, 888, 777, 666))
        self.assertEqual(self.snapshot(text), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_model_and_sample_order_do_not_change_selection(self):
        text = samples('other', values=(999, 888, 777, 666)) + samples()
        expected = ({0: 100}, {0: 80}, {0: 20}, {0: 10})
        self.assertEqual(self.snapshot(text), expected)
        self.assertEqual(self.snapshot('\n'.join(reversed(text.splitlines())) + '\n'), expected)

    def test_missing_requested_model_is_not_replaced_with_another_model(self):
        self.assertEqual(self.snapshot(samples('other')), EMPTY)

    def test_legacy_helpers_still_return_two_maps(self):
        self.assertEqual(metrics.get_prefix_queries_total('127.0.0.1', '7100'), ({0: 100}, {0: 80}))
        self.assertEqual(metrics.get_prefix_hits_total('127.0.0.1', '7100'), ({0: 20}, {0: 10}))

    def test_legacy_helpers_accept_an_explicit_model(self):
        self.fetch.return_value = samples() + samples('other', values=(999, 888, 777, 666))
        self.assertEqual(metrics.get_prefix_queries_total('127.0.0.1', '7100', 'target'),
                         ({0: 100}, {0: 80}))
        self.assertEqual(metrics.get_prefix_hits_total('127.0.0.1', '7100', model_name='target'),
                         ({0: 20}, {0: 10}))

    def test_unnamed_single_model_remains_supported(self):
        self.assertEqual(self.snapshot(samples(), None), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_unnamed_multiple_models_are_ambiguous(self):
        self.assertEqual(self.snapshot(samples() + samples('other'), None), EMPTY)
        self.assertEqual(metrics.get_prefix_queries_total('127.0.0.1', '7100'), ({}, {}))

    def test_missing_external_families_are_empty_not_zero(self):
        text = samples(values=(100, None, 20, None))
        self.assertEqual(self.snapshot(text), ({0: 100}, {}, {0: 20}, {}))
        self.assertEqual(metrics.get_prefix_queries_total('127.0.0.1', '7100'), ({0: 100}, {}))

    def test_query_only_legacy_source_does_not_require_hit_families(self):
        self.fetch.return_value = samples(values=(100, 80, None, None))
        self.assertEqual(metrics.get_prefix_queries_total('127.0.0.1', '7100'), ({0: 100}, {0: 80}))
        self.assertEqual(metrics.get_prefix_hits_total('127.0.0.1', '7100'), ({}, {}))

    def test_unowned_samples_are_not_assigned_to_requested_model(self):
        unowned = 'vllm:prefix_cache_queries_total{engine="0"} 999\n'
        self.assertEqual(self.snapshot(unowned + samples()), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))
        self.assertEqual(self.snapshot(unowned, None), EMPTY)

    def test_exact_engine_label_keeps_two_ranks_with_other_engine_label(self):
        text = (samples(engine=0, extra_labels='other_engine="99"')
                + samples(engine=1, values=(200, 180, 40, 30), extra_labels='other_engine="99"'))
        self.assertEqual(self.snapshot(text),
                         ({0: 100, 1: 200}, {0: 80, 1: 180}, {0: 20, 1: 40}, {0: 10, 1: 30}))

    def test_missing_engine_is_not_read_from_a_label_substring(self):
        self.assertEqual(self.snapshot(samples().replace('engine="0"', 'other_engine="0"')), EMPTY)

    def test_duplicate_target_metric_and_rank_are_rejected(self):
        text = samples()
        self.assertEqual(self.snapshot(text + text.splitlines()[0] + '\n'), EMPTY)

    def test_equivalent_rank_spellings_cannot_overwrite_the_same_rank(self):
        self.assertEqual(self.snapshot(samples(engine='0') + samples(engine='00')), EMPTY)

    def test_scientific_integer_notation_and_large_integers_are_exact(self):
        exact = 2 ** 53 + 1
        result = self.snapshot(samples(values=(str(exact), '1.25e3', '9.007199254740993e15', '1.0')))
        self.assertEqual(result, ({0: exact}, {0: 1250}, {0: exact}, {0: 1}))
        self.assertTrue(all(type(value) is int for family in result for value in family.values()))

    def test_invalid_target_counter_rejects_the_snapshot(self):
        for value in ('NaN', '+Inf', '-Inf', '-1', '0.5', '1e-400', '1e309', 'not-a-number'):
            with self.subTest(value=value):
                self.assertEqual(self.snapshot(samples(values=(value, 80, 20, 10))), EMPTY)

    def test_invalid_foreign_counter_does_not_replace_valid_target(self):
        foreign = samples('other', engine='not-a-rank', values=('NaN', '-1', '0.5', 'bad'))
        self.assertEqual(self.snapshot(foreign + samples()), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_optional_timestamp_is_not_the_counter_value(self):
        text = '\n'.join(line + ' 1796200000000' for line in samples().splitlines()) + '\n'
        self.assertEqual(self.snapshot(text), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_whitespace_between_metric_name_and_labels_is_supported(self):
        for whitespace in (' ', '\t'):
            with self.subTest(whitespace=repr(whitespace)):
                text = samples().replace('{', whitespace + '{')
                self.assertEqual(self.snapshot(text), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_escaped_model_label_matches_exact_alias(self):
        model = 'model"name\\part'
        self.assertEqual(self.snapshot(samples(model), model), ({0: 100}, {0: 80}, {0: 20}, {0: 10}))

    def test_duplicate_and_malformed_labels_are_rejected(self):
        texts = [samples().replace('engine="0"', 'engine="0",engine="1"'),
                 samples().replace('model_name="target"', 'model_name="target')]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(self.snapshot(text), EMPTY)

    def test_fetch_failure_returns_four_empty_maps(self):
        self.fetch.side_effect = RuntimeError('controlled transport failure')
        self.assertEqual(metrics.get_prefix_cache_snapshot('127.0.0.1', '7100', 'target'), EMPTY)
        self.fetch.assert_called_once()

    def test_native_fetch_passes_model_and_uses_one_snapshot(self):
        namespace = native_namespace()
        snapshot = Mock(return_value=({0: 1}, {0: 2}, {0: 3}, {0: 4}))
        namespace['get_prefix_cache_snapshot'] = snapshot
        actual = namespace['_fetch_pod_metrics']('127.0.0.1:7100')
        self.assertEqual(actual, ('127.0.0.1:7100', {0: 1}, {0: 2}, {0: 3}, {0: 4}))
        snapshot.assert_called_once_with('127.0.0.1', '7100', 'target')
        self.fetch.assert_not_called()

    def test_native_query_and_hit_maps_use_the_same_dynamic_http_response(self):
        namespace = native_namespace()
        self.fetch.side_effect = [samples(values=(100, 80, 20, 10)),
                                  samples(values=(200, 180, 40, 30))]
        actual = namespace['get_pod_metrics_info'](['127.0.0.1:7100'])
        self.assertEqual(actual, ({'127.0.0.1:7100': {0: 100}}, {'127.0.0.1:7100': {0: 80}},
                                  {'127.0.0.1:7100': {0: 20}}, {'127.0.0.1:7100': {0: 10}}))
        self.fetch.assert_called_once_with('127.0.0.1', '7100')

    def test_native_multiple_endpoints_each_fetch_once(self):
        namespace = native_namespace()
        self.fetch.side_effect = lambda ip, port: samples(engine=int(port[-1]))
        actual = namespace['get_pod_metrics_info'](['127.0.0.1:7100', '127.0.0.1:7101'])
        self.assertEqual(actual[0], {'127.0.0.1:7100': {0: 100}, '127.0.0.1:7101': {1: 100}})
        self.assertEqual(actual[2], {'127.0.0.1:7100': {0: 20}, '127.0.0.1:7101': {1: 20}})
        self.assertEqual(self.fetch.call_count, 2)


class HttpBoundaryTests(unittest.TestCase):
    @patch.object(metrics.requests, 'get')
    def test_http_response_status_is_checked_before_snapshot_parsing(self, get):
        response = get.return_value
        response.text = samples()
        self.assertEqual(metrics.get_prefix_cache_snapshot('127.0.0.1', '7100', 'target'),
                         ({0: 100}, {0: 80}, {0: 20}, {0: 10}))
        get.assert_called_once_with('http://127.0.0.1:7100/metrics',
                                    proxies={'http': None, 'https': None}, timeout=30)
        response.raise_for_status.assert_called_once_with()

    @patch.object(metrics.requests, 'get')
    def test_http_error_is_unavailable_instead_of_zero_hits(self, get):
        get.return_value.raise_for_status.side_effect = RuntimeError('controlled HTTP failure')
        self.assertEqual(metrics.get_prefix_cache_snapshot('127.0.0.1', '7100', 'target'), EMPTY)
        get.assert_called_once()


if __name__ == '__main__':
    unittest.main()
