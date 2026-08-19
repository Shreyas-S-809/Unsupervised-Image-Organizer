import io
import json
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import accuracy_evaluation as evaluation
import folder_grouping as grouping
import prepare_accuracy_data as preparation
import tune_organizer as tuning


class AccuracyTests(unittest.TestCase):
    def test_consistency_rejects_misassigned_member_without_rescuing_noise(self):
        features = np.array([[1., 0, 0]] * 4 + [[0, 1., 0]] * 5 + [[0, 0, 1.]])
        labels = np.array([0] * 4 + [1] * 4 + [0, -1])
        result = grouping.consistent_members(features, labels, .02)
        self.assertEqual(result[-2], -1)
        self.assertEqual(result[-1], -1)
        np.testing.assert_array_equal(result[:8], labels[:8])

    def test_grouping_candidates_keep_distinct_groups_and_isolated_review(self):
        rng = np.random.default_rng(9)
        features = np.concatenate([np.eye(16)[i] + rng.normal(0, .003, (8, 16)) for i in range(3)])
        features = np.vstack([features, np.eye(16)[12]])
        for method in ('eom', 'leaf'):
            labels, _ = grouping.group(features, {'method': method, 'consistency': True, 'min_size': 3})
            self.assertEqual(labels[-1], -1)
            self.assertEqual(len(set(labels) - {-1}), 3)
            for start in (0, 8, 16):
                self.assertEqual(len(set(labels[start:start + 8])), 1)

    def test_small_and_invalid_features(self):
        labels, _ = grouping.group(np.eye(4)[:3], {'min_size': 5, 'consistency': True})
        self.assertTrue(np.all(labels == -1))
        for features in (np.zeros((4, 4)), np.array([[np.nan]]), np.ones(4)):
            with self.assertRaises(ValueError): grouping.group(features)
        with self.assertRaises(ValueError): grouping.validate({'min_samples': True})

    def test_promotion_rejects_accuracy_gained_only_by_more_review(self):
        baseline = {'success_rate': .6, 'assigned_accuracy': .8, 'coverage': .7, 'incorrectly_grouped': 4}
        candidate = {'success_rate': .7, 'assigned_accuracy': .9, 'coverage': .6, 'incorrectly_grouped': 2}
        self.assertFalse(tuning.improves(baseline, candidate))
        candidate['coverage'] = .8
        self.assertTrue(tuning.improves(baseline, candidate))

    def test_precision_objective_bounds_the_review_tradeoff(self):
        baseline = {'success_rate': .8, 'assigned_accuracy': .9, 'coverage': .85, 'incorrectly_grouped': 8}
        candidate = {'success_rate': .79, 'assigned_accuracy': .96, 'coverage': .82, 'incorrectly_grouped': 3}
        self.assertTrue(tuning.improves(baseline, candidate, 'precision'))
        self.assertFalse(tuning.improves(baseline, candidate, 'balanced'))
        candidate['coverage'] = .79
        self.assertFalse(tuning.improves(baseline, candidate, 'precision'))
        candidate.update(coverage=.82, success_rate=.77)
        self.assertFalse(tuning.improves(baseline, candidate, 'precision'))

    def test_holdout_duplicate_pixels_are_rejected_even_with_different_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new('RGB', (12, 12), 'red')
            entries = []
            for split in ('development', 'holdout'):
                folder = root / split; folder.mkdir()
                image.save(folder / 'one.png', compress_level=0 if split == 'development' else 9)
                (root / f'{split}.csv').write_text('filename,visual_category\none.png,red\n')
                entries.append({'name': split, 'split': split, 'folder': split, 'labels': f'{split}.csv'})
            suite = root / 'suite.json'; suite.write_text(json.dumps({'collections': entries}))
            with self.assertRaisesRegex(ValueError, 'Duplicate image pixels'):
                evaluation.load_suite(suite)

    def test_archive_reader_never_extracts_untrusted_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            buffer = io.BytesIO(); Image.new('RGB', (12, 12), 'red').save(buffer, 'JPEG')
            raw = buffer.getvalue(); compressed = io.BytesIO()
            with tarfile.open(fileobj=compressed, mode='w:gz') as archive:
                for name in ('../../escape.txt', '101_ObjectCategories/airplanes/photo.jpg'):
                    member = tarfile.TarInfo(name); member.size = len(raw)
                    archive.addfile(member, io.BytesIO(raw))
            path = root / 'sample.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('caltech-101/101_ObjectCategories.tar.gz', compressed.getvalue())
            found = preparation.read_images(path)
            self.assertEqual(len(found['airplanes']), 1)
            self.assertEqual(list(root.iterdir()), [path])

    def test_failed_holdout_does_not_activate_candidate(self):
        def metrics(correct, wrong, review):
            assigned = correct + wrong; total = assigned + review
            return {'total': total, 'correctly_grouped': correct, 'correct_review': 0,
                    'incorrectly_grouped': wrong, 'unresolved': review, 'review_count': review,
                    'success_rate': correct / total, 'assigned_accuracy': correct / assigned,
                    'coverage': assigned / total}
        baseline = metrics(6, 2, 2); good = metrics(8, 1, 1); bad = metrics(5, 4, 1)
        selected = {'backend': 'clip', 'grouping': grouping.validate({'method': 'leaf'})}
        data = [{'name': split, 'split': split, 'items': [{'filename': split}]} for split in ('development', 'holdout')]
        def assess(items, features, config):
            if config['method'] == 'eom': return baseline.copy()
            return (good if items[0]['filename'] == 'development' else bad).copy()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            output = Path(directory) / 'report.json'; config = Path(directory) / 'active.json'
            with patch.object(evaluation, 'load_suite', return_value=data), \
                 patch.object(evaluation, 'embeddings', return_value=np.ones((1, 8))), \
                 patch.object(evaluation, 'evaluate', side_effect=assess), \
                 patch.object(tuning, 'candidates', return_value=iter([selected])), \
                 patch.object(tuning.folder_embedding, 'CONFIG', config):
                report = tuning.run('ignored.json', output, activate=True)
                self.assertFalse(report['passed'])
                self.assertFalse(config.exists())
                self.assertTrue(output.exists())

    def test_passing_holdout_activates_exactly_the_frozen_settings(self):
        baseline = {'total': 10, 'correctly_grouped': 6, 'correct_review': 0,
                    'incorrectly_grouped': 2, 'unresolved': 2, 'review_count': 2,
                    'success_rate': .6, 'assigned_accuracy': .75, 'coverage': .8}
        improved = {**baseline, 'correctly_grouped': 8, 'incorrectly_grouped': 0,
                    'success_rate': .8, 'assigned_accuracy': 1.0}
        selected = {'backend': 'clip', 'grouping': grouping.validate({'method': 'leaf'})}
        data = [{'name': split, 'split': split, 'items': []} for split in ('development', 'holdout')]
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            output = Path(directory) / 'report.json'; config = Path(directory) / 'active.json'
            def assess(items, features, options):
                if options['method'] == 'leaf':
                    return improved.copy()
                return baseline.copy()
            with patch.object(evaluation, 'load_suite', return_value=data), \
                 patch.object(evaluation, 'embeddings', return_value=np.ones((1, 8))), \
                 patch.object(evaluation, 'evaluate', side_effect=assess), \
                 patch.object(tuning, 'candidates', return_value=iter([selected])), \
                 patch.object(tuning.folder_embedding, 'CONFIG', config):
                report = tuning.run('ignored.json', output, activate=True)
                self.assertTrue(report['activated'])
                self.assertEqual(tuning.folder_embedding.selected_settings(), selected)
                frozen = json.loads(output.with_name('report-selection.json').read_text())
                self.assertEqual(frozen['selected'], selected)


if __name__ == '__main__': unittest.main()
