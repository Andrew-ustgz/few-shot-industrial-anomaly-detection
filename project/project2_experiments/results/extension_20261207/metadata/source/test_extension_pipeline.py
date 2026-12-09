"""Real-image parity and full-pixel evaluation checks, run in the server venv."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import run_extension as ext


class PipelineChecks(unittest.TestCase):
    def test_rgb_and_sketch_match_existing_definitions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original_data = ext.base.DATA
            ext.base.DATA = root
            try:
                rng = np.random.default_rng(7)
                for name, shape in [('ref.png',(40,60,3)), ('query.png',(60,40,3))]:
                    Image.fromarray(rng.integers(0,256,shape,dtype=np.uint8)).save(root/name)
                selection = dict(references=[dict(image='ref.png')])
                records = [dict(image='query.png', label=1, split='test')]
                old, _ = ext.base.template_run(selection, root/'old', records)
                new, _ = ext.cpu_run('template', selection, root/'new', records)
                self.assertEqual(old[0]['score'], new[0]['score'])
                with np.load(root/'old'/old[0]['map']) as a, np.load(root/'new'/new[0]['map']) as b:
                    np.testing.assert_array_equal(a['anomaly'], b['anomaly'])
                sketch, _ = ext.cpu_run('sketch', selection, root/'sketch', records)
                query = ext.edges.sketch(root/'query.png')[0]
                reference = ext.edges.sketch(root/'ref.png')[0]
                expected, _ = ext.edges.anomaly_map(query, [reference])
                self.assertEqual(sketch[0]['score'], ext.top_fraction(expected))
                with np.load(root/'sketch'/sketch[0]['map']) as a:
                    np.testing.assert_array_equal(a['anomaly'], expected)
            finally:
                ext.base.DATA = original_data
                ext.base.rgb_input.cache_clear()

    def test_full_native_pixels_include_normal_zero_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original_data = ext.base.DATA
            ext.base.DATA = root
            try:
                records, outputs, labels, scores = [], [], [], []
                for i in range(4):
                    label = int(i>=2)
                    mask = np.array([[0,1],[0,1]],dtype=np.uint8) if label else np.zeros((2,2),np.uint8)
                    values = np.array([[.0,.5],[.5,1.]],np.float32) + i/10
                    Image.fromarray(mask*255).save(root/f'mask{i}.png')
                    np.savez_compressed(root/f'map{i}.npz', anomaly=values)
                    records.append(dict(image=str(i), label=label, split='test', shape=[2,2], mask=f'mask{i}.png' if label else None))
                    outputs.append(dict(image=str(i), label=label, kind='bad' if label else 'good', score=i/10, map=f'map{i}.npz'))
                    labels.extend(mask.ravel()); scores.extend(values.ravel())
                for i in range(100):
                    records.append(dict(image=f'cal{i}',label=0,split='train'))
                    outputs.append(dict(image=f'cal{i}',label=0,kind='calibration',score=.1))
                result = ext.evaluate('template', root, outputs, records)
                self.assertEqual(result['evaluated_pixels'],16)
                self.assertEqual(result['normal_test_images'],2)
                self.assertAlmostEqual(result['pixel_auroc'], roc_auc_score(labels,scores),places=12)
                self.assertEqual(result['threshold'],.1)
                self.assertEqual(outputs[1]['prediction'],'OK')
                self.assertFalse((root/'_pixel_scores.dat').exists())
            finally:
                ext.base.DATA = original_data


if __name__=='__main__':
    unittest.main()
