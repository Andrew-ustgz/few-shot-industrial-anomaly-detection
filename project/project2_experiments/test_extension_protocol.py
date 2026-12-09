"""Checks for the exposed-category extension's new data and threshold rules."""
import unittest
import numpy as np

from extension_protocol import choose, calibrated_metrics, aggregate, remaining_output_bytes


class ExtensionChecks(unittest.TestCase):
    def test_disk_budget_counts_only_remaining_settings(self):
        samples = [dict(method=m,output_bytes=b) for m,b in zip(['template','sketch','anomalydino'],[100,50,1])]
        self.assertEqual(remaining_output_bytes(samples, []), 151*240)
        done = [dict(method=m) for m in ['template','sketch','anomalydino'] for _ in range(239)]
        self.assertEqual(remaining_output_bytes(samples, done), 151)
        done.extend(dict(method=m) for m in ['template','sketch','anomalydino'])
        self.assertEqual(remaining_output_bytes(samples, done), 0)

    def test_nested_shared_draws_exclude_calibration(self):
        names = [f'{i:04d}.JPG' for i in range(900)]
        for seed in range(10):
            cal, full = choose(names[::-1], 8, seed)
            self.assertEqual(cal, names[:100])
            self.assertEqual(len(set(full)), 8)
            self.assertFalse(set(cal) & set(full))
            for shot in (1, 2, 4, 8):
                self.assertEqual(choose(names, shot, seed)[1], full[:shot])
        self.assertNotEqual(choose(names, 8, 0)[1], choose(names, 8, 1)[1])
        with self.assertRaises(ValueError):
            choose(names[:107], 8, 0)

    def test_order_statistic_strict_ties_and_raw_auc(self):
        result = calibrated_metrics(list(range(100)), [0, 0, 1, 1], [95, 96, 95, 99])
        self.assertEqual(result['threshold'], 95)
        self.assertEqual(result['false_positives'], 1)
        self.assertEqual(result['false_negatives'], 1)
        self.assertAlmostEqual(result['image_auroc'], .625)
        self.assertEqual(result['false_positive_rate'], .5)
        with self.assertRaises(ValueError):
            calibrated_metrics([0] * 20, [0, 1], [0, 1])
        with self.assertRaises(ValueError):
            calibrated_metrics([np.nan] * 100, [0, 1], [0, 1])

    def test_category_equal_weight_and_paired_differences(self):
        rows = []
        for method, bump in [('template', 0), ('sketch', .1), ('anomalydino', .2)]:
            for cat, value in [('a', .3), ('b', .7)]:
                for seed in range(10):
                    rows.append(dict(method=method, category=cat, shot=1, seed=seed,
                                     image_auroc=value+bump, pixel_auroc=value-bump,
                                     false_positive_rate=.1, false_negative_rate=.2))
        result = aggregate(rows, categories=['a', 'b'], shots=[1])
        rgb = next(r for r in result['macro'] if r['method']=='template')
        self.assertAlmostEqual(rgb['image_auroc_mean'], .5)
        self.assertAlmostEqual(result['paired_macro'][0]['image_auroc_mean'], .1)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], categories=['a', 'b'], shots=[1])


if __name__ == '__main__':
    unittest.main()
