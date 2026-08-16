"""Reusable feature cache and dataset validation for offline model selection."""
import hashlib
import json
from pathlib import Path

import numpy as np

import benchmark_organizer as benchmark
import folder_embedding
import organize
import playground


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def load_suite(path):
    path = Path(path).resolve()
    suite = json.loads(path.read_text(encoding='utf-8'))
    result, seen, names = [], set(), set()
    for entry in suite['collections']:
        if entry['split'] not in {'development', 'holdout'} or entry['name'] in names:
            raise ValueError('Invalid split or duplicate collection name.')
        names.add(entry['name'])
        folder, labels = (path.parent / entry['folder']).resolve(), (path.parent / entry['labels']).resolve()
        if not folder.is_relative_to(path.parent) or not labels.is_relative_to(path.parent):
            raise ValueError('Suite paths must remain within the suite directory.')
        collection = benchmark.load_collection(folder, labels)
        for item in collection:
            digest = pixel_hash(item['image'])
            if digest in seen:
                raise ValueError('Duplicate image pixels across the evaluation suite.')
            seen.add(digest)
        result.append({**entry, 'items': collection})
    if not all(any(c['split'] == split for c in result) for split in ('development', 'holdout')):
        raise ValueError('Both development and holdout collections are required.')
    return result


def embeddings(collection, backend, cache_dir):
    # The key includes model weights and preprocessing code; labels are never inputs.
    model = folder_embedding.MODEL if backend == 'clip' else playground.WEIGHTS
    with model.open('rb') as stream:
        model_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    digest = hashlib.sha256(backend.encode() + model_hash.encode())
    for filename in ('organize.py', 'folder_embedding.py', 'playground.py'):
        digest.update((Path(__file__).parent / filename).read_bytes())
    for item in collection:
        digest.update(item['hash'].encode())
    cache_dir = Path(cache_dir)
    path = cache_dir / f'{digest.hexdigest()}.npy'
    if path.exists():
        matrix = np.load(path, allow_pickle=False)
        expected = 512 if backend == 'clip' else 1280
        if matrix.shape == (len(collection), expected) and np.isfinite(matrix).all():
            return matrix
    vectors = []
    for index, item in enumerate(collection, 1):
        vectors.append(organize.extract(item['image'], backend))
        if index % 25 == 0:
            print(f'{backend}: embedded {index}/{len(collection)}', flush=True)
    matrix = np.stack(vectors)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as output:
        np.save(output, matrix, allow_pickle=False)
    temporary.replace(path)
    return matrix


def evaluate(items, features, grouping):
    labels, note = organize.group_features(features, grouping)
    result = benchmark.score([item['category'] for item in items], labels)
    result['note'] = note
    result['assignments'] = [{'filename': item['filename'], 'category': item['category'],
                              'cluster': int(label) + 1} for item, label in zip(items, labels)]
    return result


def totals(results):
    names = ['total', 'correctly_grouped', 'correct_review', 'incorrectly_grouped', 'unresolved', 'review_count']
    total = {name: sum(result[name] for result in results) for name in names}
    assigned = total['total'] - total['review_count']
    total['success_rate'] = (total['correctly_grouped'] + total['correct_review']) / total['total']
    total['assigned_accuracy'] = total['correctly_grouped'] / assigned if assigned else 0.0
    total['coverage'] = assigned / total['total']
    return total
