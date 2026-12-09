"""Fixed Canny-sketch nearest-reference comparison for Project 2."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from protocol import CATEGORIES, SHOTS, SEEDS, COUNTS, geometry, top_fraction, sha256

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "1cls"
OUT = ROOT / "results" / "sketch"
CONFIG = {
    "method": "grayscale Canny edge-map nearest-reference difference",
    "geometry": "same protocol geometry: PIL bicubic short edge 448, aspect ratio preserved, top-left crop to multiples of 14",
    "grayscale": "OpenCV COLOR_RGB2GRAY on uint8 RGB",
    "prefilter": "OpenCV GaussianBlur 5x5, sigmaX=sigmaY=1.0, BORDER_REFLECT_101",
    "edge_detector": "OpenCV Canny thresholds 50 and 150, apertureSize=3, L2gradient=true",
    "edge_values": "binary edge pixels 1.0, background 0.0",
    "shape_mismatch": "resize reference edge map to query geometry using INTER_NEAREST",
    "reference_selection": "minimum whole-map mean absolute edge-map difference; one global reference per query",
    "anomaly_map": "pixelwise absolute difference between binary query and selected reference sketch",
    "smoothing": "scipy.ndimage.gaussian_filter sigma=1, mode=reflect, truncate=4.0 in 448-short-edge input coordinates",
    "image_score": "mean of highest max(1,floor(0.01*N)) input-map pixels",
    "calibration": "per-setting 95th percentile of the same 20 normal training calibration images, numpy linear method; NG iff score > threshold",
    "pixel_evaluation": "exact AUROC on every original-resolution pixel of all normal and anomalous test images; normal masks are all zero; maps resized with INTER_LINEAR",
    "test_data_was_previously_viewed": True,
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sketch(path):
    rgb = geometry(Image.open(path))
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0, sigmaY=1.0,
                              borderType=cv2.BORDER_REFLECT_101)
    edges = cv2.Canny(smooth, 50, 150, apertureSize=3, L2gradient=True)
    return edges.astype(np.float32) / np.float32(255), (height, width)


def anomaly_map(query, references):
    best_index, best_mean, best_map = None, float("inf"), None
    for index, reference in enumerate(references):
        if reference.shape != query.shape:
            reference = cv2.resize(reference, (query.shape[1], query.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
        difference = np.abs(query - reference)
        mean = float(difference.mean(dtype=np.float64))
        if mean < best_mean:
            best_index, best_mean, best_map = index, mean, difference
    if best_map is None:
        raise ValueError("At least one reference sketch is required")
    return gaussian_filter(best_map, sigma=1, mode="reflect", truncate=4.0), best_index


def native_map(path, shape):
    with np.load(path) as archive:
        small = archive["anomaly"]
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float64)


def get_auc(labels, values):
    import torch
    if torch.cuda.is_available():
        from exact_auc import exact_auc_cuda
        return exact_auc_cuda(labels, values), "exact CUDA float64 ranks with tie handling"
    return float(roc_auc_score(labels, values)), "sklearn.metrics.roc_auc_score CPU"


def run_setting(category, shot, seed, selection, manifest):
    key = f"{category}/{shot}/{seed}"
    chosen = selection[key]
    refs = chosen["references"]
    calibration = chosen["calibration"]
    train_names = {Path(item["image"]).name for item in manifest["train"]}
    assert len(refs) == shot and len(calibration) == 20
    assert {Path(r["image"]).name for r in refs} <= train_names
    assert not ({Path(r["image"]).name for r in refs} & {Path(r["image"]).name for r in calibration})
    records = sorted(manifest["test"], key=lambda row: row["image"])
    expected_normal, expected_good_test, expected_bad_test = COUNTS[category]
    assert len(records) == expected_good_test + expected_bad_test
    assert sum(int(r["label"]) for r in records) == expected_bad_test
    records_to_score = records + calibration
    directory = OUT / category / f"shot{shot}_seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    setting_selection = {
        "category": category, "shot": shot, "seed": seed,
        "references": [{"image": item["image"], "sha256": item["sha256"]} for item in refs],
        "calibration": [{"image": item["image"], "sha256": item["sha256"]} for item in calibration],
        "source_references_json_sha256": sha256(ROOT / "manifests" / "references.json"),
        "config_sha256": sha256(ROOT / "provenance" / "sketch_protocol.json"),
    }
    result_file = directory / "metrics.json"
    score_file = directory / "scores.json"
    if result_file.exists() and score_file.exists() and (directory / "selection.json").exists():
        old = read_json(directory / "selection.json")
        if old == setting_selection:
            return "reused", read_json(result_file)
        raise RuntimeError(f"Existing sketch result has a different frozen identity: {directory}")

    start = time.perf_counter()
    reference_sketches = [sketch(DATA / row["image"])[0] for row in refs]
    bank_seconds = time.perf_counter() - start
    outputs = []
    for item in records_to_score:
        begin = time.perf_counter()
        query, grid_shape = sketch(DATA / item["image"])
        anomaly, nearest = anomaly_map(query, reference_sketches)
        score = top_fraction(anomaly)
        inference_seconds = time.perf_counter() - begin
        kind = "calibration" if item["split"] == "train" else ("bad" if item["label"] else "good")
        map_relative = f"maps/{kind}/{Path(item['image']).stem}.npz"
        map_path = directory / map_relative
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(map_path, anomaly=anomaly.astype(np.float32))
        outputs.append({
            "image": item["image"], "kind": kind, "label": int(item["label"]),
            "score": score, "map": map_relative,
            "nearest_reference": refs[nearest]["image"],
            "cached_pipeline_seconds": inference_seconds,
            "grid_shape": list(grid_shape),
        })

    test = [row for row in outputs if row["kind"] != "calibration"]
    assert {row["image"] for row in test} == {row["image"] for row in records}
    total_pixels = sum(int(np.prod(row["shape"])) for row in records)
    score_tmp = directory / "_pixel_scores.dat"
    label_tmp = directory / "_pixel_labels.dat"
    pixel_scores = np.memmap(score_tmp, dtype=np.float64, mode="w+", shape=(total_pixels,))
    pixel_labels = np.memmap(label_tmp, dtype=np.uint8, mode="w+", shape=(total_pixels,))
    offset = 0
    for row in test:
        item = next(x for x in records if x["image"] == row["image"])
        anomaly = native_map(directory / row["map"], item["shape"])
        mask = np.asarray(Image.open(DATA / item["mask"])) > 0 if item["mask"] else np.zeros(item["shape"], bool)
        assert anomaly.shape == mask.shape == tuple(item["shape"])
        assert bool(mask.any()) == bool(item["label"])
        count = mask.size
        pixel_scores[offset:offset + count] = anomaly.ravel()
        pixel_labels[offset:offset + count] = mask.ravel()
        offset += count
    assert offset == total_pixels
    pixel_scores.flush()
    pixel_labels.flush()
    pixel_auc, auc_backend = get_auc(pixel_labels, pixel_scores)
    del pixel_scores, pixel_labels
    gc.collect()
    score_tmp.unlink(missing_ok=True)
    label_tmp.unlink(missing_ok=True)

    image_auc = float(roc_auc_score([r["label"] for r in test], [r["score"] for r in test]))
    calibration_scores = [row["score"] for row in outputs if row["kind"] == "calibration"]
    assert len(calibration_scores) == 20
    threshold = float(np.quantile(calibration_scores, 0.95, method="linear"))
    for row in outputs:
        row["prediction"] = "NG" if row["score"] > threshold else "OK"
    metrics = {
        "method": "sketch", "category": category, "shot": shot, "seed": seed,
        "image_auroc": image_auc, "pixel_auroc": float(pixel_auc),
        "test_images": len(test), "normal_test_images": sum(not r["label"] for r in test),
        "anomalous_test_images": sum(bool(r["label"]) for r in test),
        "evaluated_pixels": total_pixels, "threshold": threshold,
        "false_positives": sum(r["prediction"] == "NG" and not r["label"] for r in test),
        "false_negatives": sum(r["prediction"] == "OK" and r["label"] for r in test),
        "pixel_auc_backend": auc_backend, "reference_bank_seconds": bank_seconds,
        "mean_pipeline_seconds_per_image": float(np.mean([r["cached_pipeline_seconds"] for r in test])),
        "inference_timing_scope": "decode, geometry, grayscale, blur, Canny, reference comparison, anomaly map; excludes disk writing and AUROC",
        "map_dtype": "float32 compressed NPZ; image scores and pixel metrics use float32 maps before any color rendering",
        "previous_test_exposure": "test labels/results were viewed during earlier baseline analysis; this comparison is exploratory",
    }
    write_json(directory / "selection.json", setting_selection)
    write_json(score_file, outputs)
    write_json(result_file, metrics)
    return "computed", metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "initial", "full"], default="full")
    args = parser.parse_args()
    refs_path = ROOT / "manifests" / "references.json"
    refs = read_json(refs_path)
    selected = CATEGORIES if args.stage == "full" else ["cashew"]
    settings = [(category, shot, seed) for category in selected
                for shot in SHOTS for seed in SEEDS]
    if args.stage == "smoke":
        settings = [("cashew", 1, 0)]
    elif args.stage == "initial":
        settings = [(category, 1, 0) for category in CATEGORIES]
    all_manifests = {category: read_json(ROOT / "manifests" / f"{category}_data.json") for category in selected}
    OUT.mkdir(parents=True, exist_ok=True)
    computed, reused = 0, 0
    for index, (category, shot, seed) in enumerate(settings, start=1):
        status, metrics = run_setting(category, shot, seed, refs, all_manifests[category])
        computed += status == "computed"
        reused += status == "reused"
        print(f"[{index}/{len(settings)}] {category} {shot}-shot seed {seed} {status}: "
              f"Image AUROC={metrics['image_auroc']:.4f}, Pixel AUROC={metrics['pixel_auroc']:.4f}", flush=True)
    write_json(OUT / f"{args.stage}_complete.json", {
        "stage": args.stage, "settings": len(settings), "computed": computed, "reused": reused,
        "script_sha256": sha256(__file__), "config_sha256": sha256(ROOT / "provenance" / "sketch_protocol.json"),
        "completed_unix": time.time(),
    })


if __name__ == "__main__":
    main()
