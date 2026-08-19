import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import organize

class OrganizeTests(unittest.TestCase):
    def test_identical_images_stay_together(self):
        labels, _ = organize.group_features(np.ones((5, 8)))
        self.assertEqual(set(labels), {0})

    def test_separated_features_form_groups(self):
        rng = np.random.default_rng(42)
        features = np.concatenate([rng.normal(0, .01, (6, 8)) + np.eye(8)[i] for i in range(3)])
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        labels, _ = organize.group_features(features)
        self.assertEqual(len(set(labels)), 3)
        for start in (0, 6, 12):
            self.assertEqual(len(set(labels[start:start+6])), 1)

    def test_isolated_images_go_to_review(self):
        rng = np.random.default_rng(7)
        features = np.concatenate([rng.normal(0, .005, (8, 16)) + np.eye(16)[i] for i in range(3)])
        features = np.vstack([features, np.eye(16)[12]])
        labels, _ = organize.group_features(features)
        self.assertEqual(labels[-1], -1)
        self.assertEqual(len(set(labels) - {-1}), 3)

    def test_small_unrelated_collections_are_not_forced_together(self):
        for features in (np.eye(8)[:1], np.eye(8)[:2], np.eye(8)):
            labels, _ = organize.group_features(features)
            self.assertTrue(np.all(labels == -1))

    def test_all_review_exports_without_cluster_folders(self):
        buffer = io.BytesIO(); Image.new('RGB', (32, 32), 'blue').save(buffer, 'PNG')
        key = organize.create()['session']
        try:
            with patch.object(organize, 'extract', return_value=np.ones(8)):
                organize.add(key, 'single.png', buffer.getvalue())
            result = organize.cluster(key)
            self.assertEqual(result['groups'], 0)
            self.assertEqual(result['reviewCount'], 1)
            self.assertEqual(result['items'][0]['cluster'], 0)
            with organize.export(key, [0]) as output, zipfile.ZipFile(output) as archive:
                self.assertEqual(set(archive.namelist()), {'Review/0001_single.png', 'manifest.json'})
        finally: organize.discard(key)

    def test_export_preserves_bytes_and_prevents_path_collisions(self):
        buffer = io.BytesIO(); Image.new('RGB', (32, 32), 'red').save(buffer, 'PNG'); raw = buffer.getvalue()
        key = organize.create()['session']
        try:
            with patch.object(organize, 'extract', return_value=np.ones(8)):
                organize.add(key, '../first/photo.png', raw)
                organize.add(key, 'second/photo.png', raw)
            result = organize.cluster(key)
            self.assertEqual(len(result['items']), 2)
            with organize.export(key, [1, 0]) as output, zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read('Cluster_1/0001_photo.png'), raw)
                self.assertEqual(archive.read('Review/0002_photo.png'), raw)
                self.assertEqual(len(json.loads(archive.read('manifest.json'))), 2)
            with self.assertRaises(ValueError): organize.export(key, [1])
            with self.assertRaises(ValueError): organize.export(key, [99, 0])
            self.assertTrue(organize.thumbnail(key, 0).startswith(b'\xff\xd8'))
        finally: organize.discard(key)
        with self.assertRaises(ValueError): organize.get(key)

    def test_invalid_image_does_not_enter_collection(self):
        key = organize.create()['session']
        try:
            with self.assertRaises(ValueError): organize.add(key, 'bad.png', b'not an image')
            self.assertEqual(organize.get(key).items, [])
        finally: organize.discard(key)

if __name__ == '__main__': unittest.main()
