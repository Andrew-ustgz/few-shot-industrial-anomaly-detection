"""Scientific checks for frozen spatial aggregation and exact tied image AUC."""
import unittest
import tempfile
import contextlib
import io
from pathlib import Path
import numpy as np
from spatial_scoring import aggregate, image_auc, operating_metrics


class SpatialScoringTests(unittest.TestCase):
    def test_contiguous_region_beats_isolated_spike(self):
        region = np.zeros((7, 8), dtype=np.float32)
        region[2:5, 3:6] = 2
        spike = np.zeros_like(region)
        spike[3, 4] = 9
        self.assertEqual(aggregate(region)['local3'], 2)
        self.assertEqual(aggregate(spike)['local3'], 1)
        self.assertGreater(aggregate(spike)['max'], aggregate(region)['max'])

    def test_only_valid_windows_and_no_input_mutation(self):
        a = np.zeros((5, 6))
        a[0, 0] = 9
        before = a.copy()
        self.assertEqual(aggregate(a)['local3'], 1)
        np.testing.assert_array_equal(a, before)

    def test_top1_floor_and_small_grid_fallback(self):
        self.assertEqual(aggregate(np.arange(200).reshape(10, 20))['top1'], 198.5)
        self.assertEqual(aggregate(np.arange(12).reshape(3, 4))['top1'], 11)

    def test_reject_invalid_grid(self):
        for a in (np.ones((2, 3)), np.full((3, 3), np.nan), np.ones(9)):
            with self.assertRaises(ValueError):
                aggregate(a)

    def test_auc_ties_and_direction(self):
        self.assertEqual(image_auc([0, 1], [2, 2]), .5)
        self.assertEqual(image_auc([0, 1, 0, 1], [1, 2, 2, 3]), .875)
        self.assertEqual(image_auc([0, 1], [2, 1]), 0)

    def test_threshold_is_calibration_only_and_strict(self):
        result = operating_metrics([0, 1], [.95, .96], np.linspace(0, 1, 20))
        self.assertAlmostEqual(result['threshold'], .95)
        self.assertEqual(result['false_positives'], 0)
        self.assertEqual(result['false_negatives'], 0)

    def test_full_replay_preserves_sources_and_rejects_mismatch(self):
        from run_spatial_scoring import CATEGORIES, run, write, sha
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = {'references': [{'image': 'train/ref.JPG'}],
                         'calibration': [{'image': f'train/c{i}.JPG', 'label': 0} for i in range(20)]}
            refhash = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
            test = [{'image': f'test/{i}.JPG', 'label': i % 2} for i in range(4)]
            for category in CATEGORIES:
                write(root / 'manifests' / f'{category}_data.json', {'test': test})
                for shot in [1, 2, 4, 8]:
                    for seed in [0, 1, 2]:
                        src = root / 'results/anomalydino' / category / f'shot{shot}_seed{seed}'
                        src.mkdir(parents=True)
                        rows = []
                        for i, r in enumerate(test + selection['calibration']):
                            a = np.full((3, 4), float(i), dtype=np.float64)
                            np.save(src / f'{i}.npy', a)
                            rows.append(dict(**r, kind=('calibration' if i >= 4 else ('bad' if r['label'] else 'good')),
                                             score=float(i), map=f'{i}.npy'))
                        old = operating_metrics([0, 1, 0, 1], [0, 1, 2, 3], range(4, 24))
                        old.update(category=category, shot=shot, seed=seed,
                                   reference_sha256=refhash, pixel_auroc=.8, test_images=4)
                        write(src / 'metrics.json', old)
                        write(src / 'scores.json', rows)
                        write(src / 'selection.json', selection)
            source = root / 'results/anomalydino/candle/shot1_seed0/scores.json'
            before = sha(source)
            with contextlib.redirect_stdout(io.StringIO()):
                run(root, root / 'out')
            self.assertEqual(sha(source), before)
            complete = json.loads((root / 'out/complete.json').read_text())
            self.assertEqual(complete['settings'], 72)
            self.assertEqual(complete['method_settings'], 216)
            rows = json.loads(source.read_text())
            rows[0]['score'] += 1
            write(source, rows)
            with self.assertRaises(AssertionError):
                run(root, root / 'bad')


if __name__ == '__main__':
    unittest.main()
