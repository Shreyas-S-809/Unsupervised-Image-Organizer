import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import benchmark_organizer as benchmark
import folder_embedding as clip
import organize
import playground


class FolderEmbeddingTests(unittest.TestCase):
    def test_processor_normalizes_rgb_and_center_crops(self):
        image = Image.new('RGB', (448, 224), 'red')
        image.paste(Image.new('RGB', (224, 224), 'blue'), (112, 0))
        pixels = clip.preprocess(image)
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        self.assertEqual(pixels.dtype, np.float32)
        expected = (np.array([0, 0, 1]) - clip.MEAN) / clip.STD
        np.testing.assert_allclose(pixels[0, :, 100, 100], expected, rtol=1e-6)

    def test_processor_rejects_extreme_aspect_ratio(self):
        with self.assertRaises(ValueError):
            clip.preprocess(Image.new('RGB', (1, 1000)))

    def test_no_configuration_keeps_existing_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            with patch.object(clip, 'CONFIG', config):
                self.assertEqual(clip.selected_backend(), 'mobilenet')
                config.write_text('{bad json', encoding='utf-8')
                with self.assertRaises(playground.PlaygroundUnavailable):
                    clip.selected_backend()

    def test_collection_keeps_encoder_when_configuration_changes(self):
        with patch.object(clip, 'selected_settings', return_value={'backend': 'mobilenet', 'grouping': {'method': 'eom'}}):
            key = organize.create()['session']
        try:
            with patch.object(clip, 'selected_settings', return_value={'backend': 'clip', 'grouping': {'method': 'leaf'}}):
                self.assertEqual(organize.get(key).backend, 'mobilenet')
                self.assertEqual(organize.get(key).grouping, {'method': 'eom'})
        finally:
            organize.discard(key)

    def test_clip_failure_does_not_silently_mix_embedding_spaces(self):
        with patch.object(clip, 'extract', side_effect=playground.PlaygroundUnavailable('Missing model')):
            with self.assertRaises(playground.PlaygroundUnavailable):
                organize.extract(Image.new('RGB', (32, 32)), 'clip')

    def test_scoring_separates_errors_from_abstentions(self):
        result = benchmark.score(['ship', 'ship', 'horse', 'horse', 'outlier_cat', 'outlier_dog'],
                                 [5, 5, 5, -1, -1, 5])
        self.assertEqual(result['correctly_grouped'], 2)
        self.assertEqual(result['correct_review'], 1)
        self.assertEqual(result['incorrectly_grouped'], 2)
        self.assertEqual(result['unresolved'], 1)
        self.assertEqual(result['success_rate'], .5)

    def test_fragmenting_one_category_does_not_inflate_score(self):
        result = benchmark.score(['ship'] * 4, [0, 0, 1, 1])
        self.assertEqual(result['correctly_grouped'], 2)

    def test_all_review_and_arbitrary_cluster_numbers(self):
        result = benchmark.score(['ship', 'outlier_cat'], [-1, -1])
        self.assertEqual(result['correct_review'], 1)
        self.assertEqual(result['assigned_accuracy'], 0)
        result = benchmark.score(['ship', 'ship', 'horse', 'horse'], [9, 9, 4, 4])
        self.assertEqual(result['success_rate'], 1)

    def test_promotion_rejects_coverage_gain_with_more_errors(self):
        baseline = {'success_rate': .5, 'assigned_accuracy': .8, 'incorrectly_grouped': 4}
        candidate = {'success_rate': .7, 'assigned_accuracy': .7, 'incorrectly_grouped': 6}
        self.assertFalse(benchmark.qualifies(baseline, candidate))
        candidate.update(assigned_accuracy=.9, incorrectly_grouped=2)
        self.assertTrue(benchmark.qualifies(baseline, candidate))


if __name__ == '__main__':
    unittest.main()
