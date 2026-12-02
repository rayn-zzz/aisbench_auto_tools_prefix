import logging
import re
from decimal import Decimal, InvalidOperation
import requests

logging.getLogger().setLevel(logging.INFO)

_COUNTER_NAMES = (
    'vllm:prefix_cache_queries_total',
    'vllm:external_prefix_cache_queries_total',
    'vllm:prefix_cache_hits_total',
    'vllm:external_prefix_cache_hits_total',
)
_COUNTER_INDEX = {name: index for index, name in enumerate(_COUNTER_NAMES)}
_SAMPLE = re.compile(r'^([^{}\s]+)\s*\{(.*)\}\s+(\S+)(?:\s+[+-]?[0-9]+)?\s*$')
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\[\\n"])*)"\s*(?:,|$)')
# Prometheus 的有限数值范围；保留十进制整数，不经二进制 float 转换。
_MAX_COUNTER = Decimal('1.7976931348623157e308')


def _fetch_metrics(ip_address, port):
    """获取 /metrics 接口文本"""
    url = f"http://{ip_address}:{port}/metrics"
    resp = requests.get(url, proxies={"http": None, "https": None}, timeout=30)
    resp.raise_for_status()
    return resp.text


def _parse_labels(raw):
    """按完整标签名读取 Prometheus 转义值，拒绝重复或不完整标签。"""
    labels, offset = {}, 0
    while raw[offset:].strip():
        match = _LABEL.match(raw, offset)
        if not match:
            raise ValueError('malformed cache metric labels')
        name, value = match.groups()
        if name in labels:
            raise ValueError(f'duplicate cache metric label: {name}')
        labels[name] = re.sub(r'\\([\\n"])', lambda item: '\n' if item[1] == 'n' else item[1], value)
        offset = match.end()
    return labels


def _parse_cache_snapshot(text, model_name):
    samples = []
    for line in text.splitlines():
        name = line.lstrip().split('{', 1)[0].split(None, 1)
        if not name or name[0] not in _COUNTER_INDEX:
            continue
        if '{' not in line:
            continue  # 无标签样本没有模型归属。
        match = _SAMPLE.fullmatch(line.strip())
        if not match:
            raise ValueError('malformed prefix cache counter sample')
        metric, raw_labels, value = match.groups()
        labels = _parse_labels(raw_labels)
        # 未标模型的聚合样本无法归属，不混入指定模型的计数。
        if labels.get('model_name'):
            samples.append((metric, labels, value))

    if model_name is None:
        models = {labels['model_name'] for _, labels, _ in samples}
        if len(models) != 1:
            raise ValueError('cache metrics require one model or an explicit model_name')
        model_name = models.pop()

    counters = ({}, {}, {}, {})
    for metric, labels, value in samples:
        if labels['model_name'] != model_name:
            continue
        engine = labels.get('engine', '')
        if not re.fullmatch(r'[0-9]+', engine):
            raise ValueError('cache counter lacks a valid engine label')
        engine = int(engine)
        destination = counters[_COUNTER_INDEX[metric]]
        if engine in destination:
            raise ValueError('duplicate cache counter for the same model and engine')
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError('cache counter is not numeric') from None
        if (not number.is_finite() or number < 0 or number > _MAX_COUNTER
                or number != number.to_integral_value()):
            raise ValueError('cache counters must be finite nonnegative integers')
        # 直接从十进制转换，避免 float 丢失大于 2**53 的整数增量。
        destination[engine] = int(number)
    return counters


def get_prefix_cache_snapshot(ip_address, port, model_name=None):
    """一次请求读取 normal/external 的 queries 和 hits 四类计数。

    返回 (normal_queries, external_queries, normal_hits, external_hits)，每项
    为 {engine: tokens}。省略模型时只接受单模型响应；缺失的指标保持空字典，
    不伪造零值。请求失败或样本有歧义时记录错误并返回四个空字典。
    """
    try:
        if model_name is not None and (not isinstance(model_name, str) or not model_name):
            raise ValueError('model_name must be a nonempty string')
        counters = _parse_cache_snapshot(_fetch_metrics(ip_address, port), model_name)
        logging.info(f'queries: normal={counters[0]}, external={counters[1]}')
        logging.info(f'hits: normal={counters[2]}, external={counters[3]}')
        return counters
    except Exception as error:
        logging.error(f'获取prefix cache指标失败: {error}')
        return {}, {}, {}, {}


def _get_prefix_cache_metrics(ip_address, port, metric_type, model_name=None):
    """兼容按 queries/hits 分别读取的调用方。"""
    if metric_type not in ('queries', 'hits'):
        logging.error(f'不支持的prefix cache指标: {metric_type}')
        return {}, {}
    snapshot = get_prefix_cache_snapshot(ip_address, port, model_name)
    return snapshot[:2] if metric_type == 'queries' else snapshot[2:]


def get_prefix_queries_total(ip_address, port, model_name=None):
    """获取查询token总数，返回 (normal, external) 两个 {engine: tokens}。"""
    return _get_prefix_cache_metrics(ip_address, port, 'queries', model_name)


def get_prefix_hits_total(ip_address, port, model_name=None):
    """获取命中token总数，返回 (normal, external) 两个 {engine: tokens}。"""
    return _get_prefix_cache_metrics(ip_address, port, 'hits', model_name)
