"""Evaluate folder embeddings against a CSV without feeding labels to clustering.

CSV columns: filename,visual_category. Categories beginning outlier_ expect Review.
Activation requires disjoint regression and holdout sets and better results on both.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import folder_embedding
import organize
import playground


def score(categories, labels):
    categories = np.asarray(categories)
    labels = np.asarray(labels)
    if len(categories) != len(labels) or not len(labels):
        raise ValueError('Expected one label per image in a nonempty collection.')
    names = sorted({str(c) for c in categories if not c.startswith('outlier_')})
    groups = sorted(set(labels) - {-1})
    # One-to-one matching prevents rewarding many tiny fragments of one subject.
    matrix = np.array([[np.count_nonzero((labels == g) & (categories == c))
                        for c in names] for g in groups], dtype=int).reshape(len(groups), len(names))
    mapping = {}
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        mapping = {int(groups[r]): names[c] for r, c in zip(rows, columns)}
    correct = sum(label >= 0 and mapping.get(int(label)) == category
                  for category, label in zip(categories, labels))
    expected_review = np.array([c.startswith('outlier_') for c in categories])
    good_review = int(np.count_nonzero(expected_review & (labels == -1)))
    assigned = int(np.count_nonzero(labels >= 0))
    unresolved = int(np.count_nonzero(~expected_review & (labels == -1)))
    return {'total': len(labels), 'groups': len(groups), 'correctly_grouped': int(correct),
            'correct_review': good_review, 'incorrectly_grouped': assigned - int(correct),
            'unresolved': unresolved, 'review_count': len(labels) - assigned,
            'success_rate': (correct + good_review) / len(labels),
            'assigned_accuracy': correct / assigned if assigned else 0.0,
            'coverage': assigned / len(labels), 'cluster_categories': mapping}


def load_collection(folder, key):
    folder = Path(folder).resolve()
    with Path(key).open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) > organize.MAX_IMAGES:
        raise ValueError('The benchmark needs between 1 and 500 labeled images.')
    result, seen = [], set()
    for row in rows:
        path = (folder / row['filename']).resolve()
        if not path.is_relative_to(folder) or path in seen:
            raise ValueError('Duplicate filename or path outside the benchmark folder.')
        seen.add(path)
        category = row['visual_category'].strip()
        if not category:
            raise ValueError('Every image needs a visual_category.')
        if path.stat().st_size > playground.MAX_BYTES:
            raise ValueError('Benchmark image exceeds 10 MB.')
        body = path.read_bytes()
        result.append({'filename': row['filename'], 'category': category,
                       'hash': hashlib.sha256(body).hexdigest(), 'image': playground.decode_image(body)})
    return result


def evaluate(collection, backend):
    vectors = []
    for index, item in enumerate(collection, 1):
        vectors.append(organize.extract(item['image'], backend))
        if index % 10 == 0:
            print(f'{backend}: embedded {index}/{len(collection)} images', flush=True)
    labels, note = organize.group_features(np.stack(vectors))
    result = score([item['category'] for item in collection], labels)
    result['note'] = note
    result['images'] = [{'filename': item['filename'], 'category': item['category'],
                         'sha256': item['hash'], 'cluster': int(label) + 1}
                        for item, label in zip(collection, labels)]
    return result


def qualifies(baseline, candidate):
    return (candidate['success_rate'] > baseline['success_rate']
            and candidate['assigned_accuracy'] >= baseline['assigned_accuracy']
            and candidate['incorrectly_grouped'] <= baseline['incorrectly_grouped'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--backend', choices=['mobilenet', 'clip', 'both'], default='both')
    parser.add_argument('--holdout-folder', type=Path)
    parser.add_argument('--holdout-labels', type=Path)
    parser.add_argument('--output', type=Path, default=playground.ROOT / 'test_collections/benchmark.json')
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    if bool(args.holdout_folder) != bool(args.holdout_labels):
        parser.error('Provide both holdout folder and labels.')
    if args.activate and (args.backend != 'both' or not args.holdout_folder):
        parser.error('Activation needs --backend both and a separate labeled holdout folder.')
    collections = {'regression': load_collection(args.folder, args.labels)}
    if args.holdout_folder:
        collections['holdout'] = load_collection(args.holdout_folder, args.holdout_labels)
        hashes = {item['hash'] for item in collections['regression']}
        if any(item['hash'] in hashes for item in collections['holdout']):
            parser.error('Regression and holdout folders must not share image contents.')
    report = {'evaluation': 'One-to-one cluster/category matching; outlier_* expects Review.',
              'clip_model_sha256': folder_embedding.SHA256, 'results': {}, 'errors': {}}
    backends = ['mobilenet', 'clip'] if args.backend == 'both' else [args.backend]
    for name, collection in collections.items():
        report['results'][name] = {}
        for backend in backends:
            try:
                report['results'][name][backend] = evaluate(collection, backend)
            except playground.PlaygroundUnavailable as exc:
                report['errors'][f'{name}/{backend}'] = str(exc)
    report['activated'] = False
    if args.activate:
        passed = not report['errors'] and all(
            qualifies(results['mobilenet'], results['clip']) for results in report['results'].values())
        if passed:
            folder_embedding.CONFIG.parent.mkdir(parents=True, exist_ok=True)
            temporary = folder_embedding.CONFIG.with_suffix('.tmp')
            temporary.write_text(json.dumps({'backend': 'clip', 'benchmark': str(args.output.resolve()),
                                              'model_sha256': folder_embedding.SHA256}, indent=2), encoding='utf-8')
            temporary.replace(folder_embedding.CONFIG)
            report['activated'] = True
        else:
            report['errors']['activation'] = 'Candidate did not pass both comparisons; active model unchanged.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, results in report['results'].items():
        for backend, result in results.items():
            print(f"{name}/{backend}: {result['success_rate']:.1%} placements; "
                  f"{result['assigned_accuracy']:.1%} assigned accuracy; {result['unresolved']} unresolved")
    print(f'Report: {args.output}')
    if report['errors']:
        raise SystemExit(json.dumps(report['errors'], indent=2))


if __name__ == '__main__':
    main()
