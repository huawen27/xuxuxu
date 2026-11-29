"""Official SemEval-2027 Task 3 metric adapter.

``evaluation.OfficialScorer`` loads this file with ``spec_from_file_location``,
so it must stay self-contained: no relative imports.

The scoring functions come from the vendored official repository
(``third_party/semeval2027_task3_official``, commit ``0e69238``).  ``score``
maps this project's row schema onto those functions so that every reported
number uses the official metric definitions:

* Subtask 1a: per-word BCubed F1 (``bcubed`` package), macro over words.
* Subtask 1b: Spearman between gold and predicted adjacent-period JSD,
  restricted to period pairs with at least 10 gold usages in both periods.
* Subtask 2: per-word macro F1 (mean of the 0-class and 1-class F1), macro
  over words.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import types
import warnings
import zipfile


_ROOT = Path(__file__).resolve().parents[2]
_DIR = _ROOT / 'third_party' / 'semeval2027_task3_official'
_PACKAGE = _DIR / 'official_package.pkg'
_PACKAGE_DIR = _DIR / 'official_package'
_UTILS_NAME = 'semeval_task3_official_utils'
_EVAL_NAME = 'semeval_task3_official_evaluation'


def _source(filename):
    if _PACKAGE.is_file():
        with zipfile.ZipFile(_PACKAGE) as archive:
            return archive.read(filename).decode('utf-8')
    if (_DIR / 'official_package.zip').is_file():
        with zipfile.ZipFile(_DIR / 'official_package.zip') as archive:
            return archive.read(filename).decode('utf-8')
    return (_PACKAGE_DIR / filename).read_text(encoding='utf-8')


def _load_module(name, filename, transform=None):
    source = _source(filename)
    if transform is not None:
        source = transform(source)
    module = types.ModuleType(name)
    module.__file__ = f'{_PACKAGE}!/{filename}'
    sys.modules[name] = module
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


def _prepare(source):
    # The vendored evaluation module uses a flat import; give it its own name.
    return source.replace('from evaluation_utils import', f'from {_UTILS_NAME} import')


_utils = _load_module(_UTILS_NAME, 'evaluation_utils.py')
_evaluation = _load_module(_EVAL_NAME, 'evaluation.py', _prepare)


def _usage_key(row):
    return f"{row['word']};{row['sentence_id']}"


def _ordered(rows, predictions):
    lookup = {(row['word'], row['sentence_id']): row for row in rows}
    seen = set()
    result = []
    for prediction in predictions:
        usage = (prediction['word'], prediction['sentence_id'])
        if usage not in lookup:
            raise ValueError(f'Unknown usage in predictions: {usage!r}')
        if usage in seen:
            raise ValueError(f'Duplicate usage in predictions: {usage!r}')
        seen.add(usage)
        result.append(prediction)
    missing = set(lookup) - seen
    if missing:
        raise ValueError(f'Missing usage in predictions: {sorted(missing)[0]!r}')
    return result


def _counts(rows, predictions):
    counts = defaultdict(lambda: defaultdict(Counter))
    for row, prediction in zip(rows, predictions):
        labels = prediction['label']
        weight = 1.0 / len(labels)
        for label in labels:
            counts[row['word']][row['period_label']][label] += weight
    return {word: dict(periods) for word, periods in counts.items()}


def score(rows, pred1=None, pred2=None):
    result = {
        'bcubed_f1': None,
        'spearman_1b': None,
        'mean_word_f1_subtask2': None,
    }
    if pred1 is not None:
        pred1 = _ordered(rows, pred1)
        gold_labels = {_usage_key(row): list(row['label1']) for row in rows}
        predicted_labels = {_usage_key(prediction): list(prediction['label']) for prediction in pred1}
        bcubed = _evaluation.compute_bcubed(gold_labels, predicted_labels, 'adapter')
        result['bcubed_f1'] = bcubed['fcubed']
        result['bcubed_precision'] = bcubed['precision']
        result['bcubed_recall'] = bcubed['recall']

        gold_counts = _counts(rows, [{'label': row['label1']} for row in rows])
        predicted_counts = _counts(rows, pred1)
        gold_jsd = _utils.calculate_JSD_distances(gold_counts)
        predicted_jsd = _utils.calculate_JSD_distances(predicted_counts)
        gold_jsd = _evaluation.filter_jsd_by_min_instances(gold_jsd, gold_counts, min_instances=10)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result['spearman_1b'] = _evaluation.compute_spearman(
                gold_jsd, predicted_jsd, 'adapter')['rho']
    if pred2 is not None:
        pred2 = _ordered(rows, pred2)
        gold = [_usage_key(row) for row in rows]
        gold_labels = {key: int(row['label2']) for key, row in zip(gold, rows)}
        predicted_labels = {key: int(prediction['label']) for key, prediction in zip(gold, pred2)}
        result['mean_word_f1_subtask2'] = _evaluation.compute_f1_score(
            gold_labels, predicted_labels, 'adapter')
    return result