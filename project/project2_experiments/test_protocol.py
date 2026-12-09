"""Small checks for the data boundary, template definition and AUROC inputs."""
import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from protocol import geometry, template_map, top_fraction, choose_references, validate_reference_sets


class ProtocolTests(unittest.TestCase):
    def test_geometry_preserves_aspect_and_crops_patch_boundary(self):
        image = np.zeros((600, 800, 3), np.uint8)
        self.assertEqual(geometry(image).shape, (448, 588, 3))

    def test_template_picks_global_nearest_and_exposes_local_difference(self):
        query = np.zeros((100, 100, 3), np.float32)
        query[0, 0] = 1
        refs = [np.ones_like(query), np.zeros_like(query)]
        anomaly, nearest = template_map(query, refs, sigma=0)
        self.assertEqual(nearest, 1)
        self.assertEqual(anomaly[0, 0], 1)
        self.assertEqual(float(anomaly.sum()), 1)
        self.assertAlmostEqual(top_fraction(anomaly), .01)

    def test_top_fraction_at_least_one(self):
        self.assertEqual(top_fraction(np.array([.1, .2, .5])), .5)

    def test_calibration_excluded_and_official_slice(self):
        names = [f'{i:04}.JPG' for i in range(60)]
        calibration, refs = choose_references(names, 4, 2)
        self.assertEqual(calibration, names[:20])
        self.assertEqual(refs, names[28:32])
        validate_reference_sets(names, calibration, refs, refs)
        with self.assertRaises(AssertionError):
            validate_reference_sets(names, calibration, refs, [names[0]])

    def test_normal_zero_masks_and_corresponding_pixel_scores(self):
        truth = [np.zeros((2, 2), np.uint8), np.array([[0, 0], [1, 1]], np.uint8)]
        prediction = [np.zeros((2, 2)), np.array([[0, 0], [1, 1]])]
        self.assertEqual(roc_auc_score(np.concatenate([m.ravel() for m in truth]),
                                         np.concatenate([m.ravel() for m in prediction])), 1)


if __name__ == '__main__':
    unittest.main()
