"""Regenerate the official scorer alignment fixture.

Expected values are produced by running the vendored official CLI on small
synthetic gold/submission pairs.  The resulting JSON binds the adapter and
package hashes, so any edit to either requires rerunning this script.

    PYTHONPATH=src python -X utf8 scripts/build_official_alignment.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'third_party' / 'semeval2027_task3_official'
ADAPTER = ROOT / 'src' / 'semeval_task3' / 'official_adapter.py'
PACKAGE = OFFICIAL / 'official_package.pkg'
OUTPUT = ROOT / 'configs' / 'official_alignment.json'
WORK = ROOT / '.tmp' / 'alignment_build'


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(path):
    import hashlib
    data = Path(path).read_text(encoding='utf-8').replace(chr(13)+chr(10), chr(10)).replace(chr(13), chr(10))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def make_rows(word, period_labels):
    rows = []
    for period, labels in period_labels:
        for index, label1 in enumerate(labels):
            rows.append(dict(
                word=word,
                sentence_id=f'{word}_{period}_{index:02d}',
                period_label=period,
                label1=list(label1),
                label2=1 if 1 in label1 else 0,
            ))
    return rows


def write_case(name, rows, pred1, pred2):
    case_dir = WORK / name
    gold_dir = case_dir / 'gold' / 'SV'
    gold_dir.mkdir(parents=True, exist_ok=True)
    with (gold_dir / 'subtask1.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         period_label=row['period_label'], label=row['label1'])) + '\n')
    with (gold_dir / 'subtask2.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         label=row['label2'])) + '\n')
    import zipfile
    submission = case_dir / 'submission.zip'
    with zipfile.ZipFile(submission, 'w') as archive:
        archive.writestr('SV_subtask1.jsonl', ''.join(
            json.dumps(dict(word=p['word'], sentence_id=p['sentence_id'], label=p['label'])) + '\n'
            for p in pred1))
        archive.writestr('SV_subtask2.jsonl', ''.join(
            json.dumps(dict(word=p['word'], sentence_id=p['sentence_id'], label=p['label'])) + '\n'
            for p in pred2))
    results_path = case_dir / 'results.json'
    subprocess.run(
        [sys.executable, '-X', 'utf8', str(OFFICIAL / 'evaluation.py'),
         str(submission), str(case_dir / 'gold'), '-o', str(results_path)],
        cwd=OFFICIAL, check=True, capture_output=True, text=True,
    )
    results = json.loads(results_path.read_text(encoding='utf-8'))
    if results['errors']:
        raise RuntimeError(f'{name}: official evaluation failed: {results["errors"]}')
    return {
        'bcubed_f1': float(results['results']['subtask1a']['SV']['fcubed']),
        'spearman_1b': float(results['results']['subtask1b']['SV']),
        'mean_word_f1_subtask2': float(results['results']['subtask2']['SV']),
    }


def preds(rows, fn):
    return [dict(word=row['word'], sentence_id=row['sentence_id'], label=fn(row)) for row in rows]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    def two_words(first, second):
        return (make_rows('alpha', first) + make_rows('beta', second))

    flipped = [('1900-1909', [[0]] * 12), ('1910-1919', [[1]] * 12)]
    partial = [('1900-1909', [[0]] * 12), ('1910-1919', [[0]] * 6 + [[1]] * 6)]
    stable = [('1900-1909', [[0]] * 12), ('1910-1919', [[0]] * 12),
              ('1920-1929', [[0]] * 12)]

    alpha_beta = two_words(flipped, partial)
    gamma_beta = two_words([('1900-1909', [[0]] * 12), ('1920-1929', [[1]] * 12)], partial)
    delta_zeta = two_words(stable, stable)
    epsilon_eta = two_words([('1900-1909', [[0]] * 12), ('1910-1919', [[0]] * 12)],
                            [('1900-1909', [[0]] * 12), ('1910-1919', [[0]] * 12)])

    cases = []
    for name, rows, p1, p2 in [
        ('perfect', alpha_beta, preds(alpha_beta, lambda r: list(r['label1'])),
         preds(alpha_beta, lambda r: r['label2'])),
        ('renamed', alpha_beta,
         preds(alpha_beta, lambda r: [7 if x == 0 else 9 for x in r['label1']]),
         preds(alpha_beta, lambda r: r['label2'])),
        ('overlap', alpha_beta,
         preds(alpha_beta, lambda r: [7] if r['period_label'] == '1900-1909' else [7, 9]),
         preds(alpha_beta, lambda r: r['label2'])),
        ('missing_period', gamma_beta, preds(gamma_beta, lambda r: list(r['label1'])),
         preds(gamma_beta, lambda r: r['label2'])),
        ('constant_positive', alpha_beta, preds(alpha_beta, lambda r: [0]),
         preds(alpha_beta, lambda r: 1)),
        ('constant_negative', alpha_beta, preds(alpha_beta, lambda r: [0]),
         preds(alpha_beta, lambda r: 0)),
        ('ties', delta_zeta, preds(delta_zeta, lambda r: [0]),
         preds(delta_zeta, lambda r: r['label2'])),
        ('zero_positive', epsilon_eta,
         preds(epsilon_eta, lambda r: list(r['label1'])),
         preds(epsilon_eta, lambda r: int(r['sentence_id'][-2:]) % 2)),
    ]:
        expected = write_case(name, rows, p1, p2)
        cases.append(dict(name=name, rows=rows, pred1=p1, pred2=p2, expected=expected))
        print(name, expected)

    alignment = {
        'adapter_sha256': text_sha256(ADAPTER),
        'package_sha256': sha256(PACKAGE),
        'official_commit': '0e69238bf8b69b4ea0933627ed14e6ca2769d670',
        'cases': cases,
    }
    OUTPUT.write_text(json.dumps(alignment, indent=1, ensure_ascii=False), encoding='utf-8')
    print(OUTPUT)

    sys.path.insert(0, str(ROOT / 'src'))
    from semeval_task3.evaluation import OfficialScorer
    scorer = OfficialScorer(adapter=str(ADAPTER), package=str(PACKAGE),
                            version='official-2027-task3', alignment=str(OUTPUT))
    print('status:', scorer.status)
    print('version:', scorer.version)


if __name__ == '__main__':
    main()