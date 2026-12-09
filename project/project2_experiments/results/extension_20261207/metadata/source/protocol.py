"""Frozen Part 1 definition and shared reference protocol. No test-label tuning."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
COMMIT = 'b9d1c2648e3a5247437d4d953d907a8f3d994457'
COUNTS = {'candle': (900, 100, 100), 'capsules': (542, 60, 100),
          'cashew': (450, 50, 100), 'chewinggum': (453, 50, 100),
          'fryum': (450, 50, 100), 'pipe_fryum': (450, 50, 100)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def geometry(image, short_edge=448):
    """Same PIL bicubic short-edge resize and top-left patch crop as official DINO."""
    image = Image.fromarray(image) if isinstance(image, np.ndarray) else image.convert('RGB')
    width, height = image.size
    if width <= height:
        new_width, new_height = short_edge, int(short_edge * height / width)
    else:
        new_height, new_width = short_edge, int(short_edge * width / height)
    image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
    image = image.crop((0, 0, new_width - new_width % 14, new_height - new_height % 14))
    return np.asarray(image, dtype=np.float32) / np.float32(255)


def template_map(query, references, sigma=1):
    """Choose one template by global RGB L1; do not choose a different template per pixel."""
    best_index, best_mean, best_map = None, float('inf'), None
    for index, reference in enumerate(references):
        if reference.shape != query.shape:
            raise ValueError('Template reference must be geometrically resized to query shape')
        difference = np.abs(query - reference).mean(axis=2, dtype=np.float32)
        mean = float(difference.mean(dtype=np.float64))
        if mean < best_mean:
            best_index, best_mean, best_map = index, mean, difference
    if best_map is None:
        raise ValueError('At least one reference is required')
    if sigma:
        best_map = gaussian_filter(best_map, sigma=sigma, mode='reflect', truncate=4.0)
    return best_map, best_index


def top_fraction(array, fraction=.01):
    flat = np.asarray(array).ravel()
    count = max(1, int(flat.size * fraction))
    return float(np.partition(flat, flat.size - count)[-count:].mean())


def choose_references(names, shots, seed):
    ordered = sorted(names)
    calibration, candidates = ordered[:20], ordered[20:]
    references = candidates[seed * shots:(seed + 1) * shots]
    assert len(references) == shots
    return calibration, references


def validate_reference_sets(training, calibration, first, second):
    assert list(first) == list(second), 'Methods must share exactly the same references'
    assert not set(calibration) & set(first), 'Calibration/reference leakage'
    assert set(first) <= set(training), 'References must be normal training images'
    assert len(set(first)) == len(first)
