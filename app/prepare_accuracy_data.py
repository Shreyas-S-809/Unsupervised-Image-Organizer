"""Create 512 labeled evaluation images from the official Caltech-101 ZIP.

No archive paths are extracted. Only validated images are written, with neutral names.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import tarfile
import zipfile
from pathlib import Path

import playground

SOURCE = 'https://data.caltech.edu/records/mzrjq-6wc02'
ARCHIVE_MD5 = '3138e1922a9193bfa496528edbbc45d0'
SUBJECTS = ['airplanes', 'Motorbikes', 'bonsai', 'car_side', 'chair', 'ketch', 'Leopards', 'watch']
OUTLIERS = ['accordion', 'anchor', 'butterfly', 'camera', 'elephant', 'flamingo', 'hedgehog', 'sunflower']
SPLITS = ['development_a', 'development_b', 'holdout_a', 'holdout_b']


def read_images(archive, categories=None):
    selected = set(categories or SUBJECTS + OUTLIERS)
    found = {name: [] for name in sorted(selected)}
    seen = set()
    with zipfile.ZipFile(archive) as outer:
        members = [name for name in outer.namelist() if name.endswith('/101_ObjectCategories.tar.gz')
                   or name == '101_ObjectCategories.tar.gz']
        if len(members) != 1:
            raise ValueError('Expected the official ZIP containing 101_ObjectCategories.tar.gz.')
        with outer.open(members[0]) as compressed, tarfile.open(fileobj=compressed, mode='r|gz') as inner:
            for member in inner:
                parts = member.name.split('/')
                category = parts[-2] if len(parts) >= 2 else ''
                if (not member.isfile() or category not in selected
                        or not member.name.lower().endswith('.jpg') or not 0 < member.size <= playground.MAX_BYTES):
                    continue
                stream = inner.extractfile(member)
                with stream:
                    raw = stream.read(playground.MAX_BYTES + 1)
                image = playground.decode_image(raw)
                # Canonical pixels catch identical images with different file metadata.
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                found[category].append((member.name, raw, digest))
    return found


def build(archive, destination):
    if destination.exists():
        raise ValueError(f'Output already exists: {destination}. Use a new --output path; nothing was overwritten.')
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != ARCHIVE_MD5:
            raise ValueError('ZIP checksum differs from the official Caltech-101 release. Download it again.')
    found = read_images(archive)
    rng = random.Random(20261007)
    for category, images in found.items():
        images.sort(key=lambda item: item[0])
        rng.shuffle(images)
        needed = 60 if category in SUBJECTS else 4
        if len(images) < needed:
            raise ValueError(f'Not enough distinct images for {category}: need {needed}, found {len(images)}.')
    destination.mkdir(parents=True)
    suite = {'source': SOURCE, 'source_md5': ARCHIVE_MD5, 'seed': 20261007,
             'description': 'Eight subjects x 15 images plus eight singleton subjects per collection; '
                            'development and holdout are disjoint images from the same dataset.', 'collections': []}
    for split_index, name in enumerate(SPLITS):
        chosen = []
        for category in SUBJECTS:
            chosen.extend((category, item) for item in found[category][split_index * 15:(split_index + 1) * 15])
        for category in OUTLIERS:
            chosen.append(('outlier_' + category, found[category][split_index]))
        rng.shuffle(chosen)
        folder = destination / name
        folder.mkdir()
        labels = destination / f'{name}.csv'
        provenance = []
        with labels.open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output)
            writer.writerow(['filename', 'visual_category'])
            for index, (category, (source, raw, digest)) in enumerate(chosen, 1):
                filename = f'image_{index:03d}.jpg'
                (folder / filename).write_bytes(raw)
                writer.writerow([filename, category])
                provenance.append({'filename': filename, 'source': source, 'pixel_sha256': digest})
        (destination / f'{name}_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        suite['collections'].append({'name': name, 'split': 'development' if name.startswith('development') else 'holdout',
                                     'folder': name, 'labels': labels.name})
    (destination / 'suite.json').write_text(json.dumps(suite, indent=2), encoding='utf-8')
    return destination / 'suite.json'


def build_fresh_holdout(archive, previous, destination):
    """Keep development fixed; use entirely new subjects for a second experiment."""
    import accuracy_evaluation
    if destination.exists():
        raise ValueError('Fresh suite destination already exists; nothing was overwritten.')
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != ARCHIVE_MD5:
            raise ValueError('ZIP checksum differs from the official release.')
    old = accuracy_evaluation.load_suite(previous / 'suite.json')
    used = {accuracy_evaluation.pixel_hash(item['image']) for collection in old for item in collection['items']}
    subjects = ['chandelier', 'dolphin', 'electric_guitar', 'ferry', 'grand_piano', 'laptop', 'revolver', 'umbrella']
    outliers = ['ant', 'barrel', 'brain', 'crab', 'cup', 'dragonfly', 'pyramid', 'strawberry']
    assert not set(subjects + outliers) & set(SUBJECTS + OUTLIERS)
    found = read_images(archive, subjects + outliers)
    rng = random.Random(20261008)
    for category in found:
        found[category] = sorted((item for item in found[category] if item[2] not in used), key=lambda item: item[0])
        rng.shuffle(found[category])
        if len(found[category]) < (30 if category in subjects else 2):
            raise ValueError(f'Not enough fresh images in {category}.')
    destination.mkdir(parents=True)
    suite = {'source': SOURCE, 'source_md5': ARCHIVE_MD5, 'seed': 20261008,
             'description': 'Original development collections; new holdout images AND subjects, '
                            'prepared after the first candidate failed.', 'collections': []}
    for collection in old:
        if collection['split'] != 'development':
            continue
        name = collection['name']; folder = destination / name; folder.mkdir()
        for item in collection['items']:
            shutil.copyfile(previous / collection['folder'] / item['filename'], folder / item['filename'])
        shutil.copyfile(previous / collection['labels'], destination / f'{name}.csv')
        suite['collections'].append({'name': name, 'split': 'development', 'folder': name, 'labels': f'{name}.csv'})
    for index in range(2):
        name = f'fresh_holdout_{index + 1}'; folder = destination / name; folder.mkdir()
        chosen = [(category, item) for category in subjects for item in found[category][index * 15:(index + 1) * 15]]
        chosen += [('outlier_' + category, found[category][index]) for category in outliers]
        rng.shuffle(chosen)
        provenance = []
        with (destination / f'{name}.csv').open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output); writer.writerow(['filename', 'visual_category'])
            for i, (category, (source, raw, digest)) in enumerate(chosen, 1):
                filename = f'image_{i:03d}.jpg'; (folder / filename).write_bytes(raw)
                writer.writerow([filename, category])
                provenance.append({'filename': filename, 'source': source, 'pixel_sha256': digest})
        (destination / f'{name}_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        suite['collections'].append({'name': name, 'split': 'holdout', 'folder': name, 'labels': f'{name}.csv'})
    (destination / 'suite.json').write_text(json.dumps(suite, indent=2), encoding='utf-8')
    return destination / 'suite.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=playground.ROOT / 'test_collections/caltech-101.zip')
    parser.add_argument('--output', type=Path, default=playground.ROOT / 'test_collections/caltech_accuracy')
    parser.add_argument('--fresh-holdout-from', type=Path, help='Reuse only development from an existing prepared suite.')
    args = parser.parse_args()
    if not args.archive.exists():
        parser.error(f'Download caltech-101.zip from {SOURCE} and save it as {args.archive}')
    prepared = (build_fresh_holdout(args.archive, args.fresh_holdout_from, args.output)
                if args.fresh_holdout_from else build(args.archive, args.output))
    print(f'Prepared: {prepared}')


if __name__ == '__main__':
    main()
