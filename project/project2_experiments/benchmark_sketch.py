"""Uncached fixed-setting sketch timing comparable to benchmark.py template timing."""
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np

from protocol import CATEGORIES, sha256
from run_sketch import DATA, OUT, anomaly_map, read_json, sketch, top_fraction, write_json

ROOT = Path(__file__).resolve().parent


def main():
    refs_all = read_json(ROOT / "manifests" / "references.json")
    records_out = []
    for category in CATEGORIES:
        selection = refs_all[f"{category}/1/0"]
        test = read_json(ROOT / "manifests" / f"{category}_data.json")["test"]
        bank_start = time.perf_counter()
        bank = [sketch(DATA / item["image"])[0] for item in selection["references"]]
        bank_seconds = time.perf_counter() - bank_start
        expected = {row["image"]: row for row in read_json(OUT / category / "shot1_seed0" / "scores.json")
                    if row["kind"] != "calibration"}
        latencies, max_abs_diff = [], 0.0
        for item in test:
            start = time.perf_counter()
            query, _ = sketch(DATA / item["image"])
            anomaly, _ = anomaly_map(query, bank)
            score = top_fraction(anomaly)
            native = cv2.resize(anomaly, (item["shape"][1], item["shape"][0]), interpolation=cv2.INTER_LINEAR)
            assert np.isfinite(native).all()
            latencies.append(time.perf_counter() - start)
            difference = abs(score - expected[item["image"]]["score"])
            max_abs_diff = max(max_abs_diff, difference)
            assert difference < 1e-7, (category, item["image"], difference)
        metrics = {
            "method": "sketch", "category": category, "shot": 1, "seed": 0,
            "test_images": len(test), "full_inference_mean_seconds": float(np.mean(latencies)),
            "full_inference_p95_seconds": float(np.quantile(latencies, 0.95)),
            "uncached_bank_seconds": bank_seconds,
            "peak_rss_gib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)),
            "gpu_peak_memory": "not used; sketch extraction, scoring and map reconstruction ran on CPU",
            "benchmark_revision": "sketch_uncached_v1",
            "scope": "all test images; decode, geometry, grayscale, blur, Canny, reference comparison, image score and native-resolution map reconstruction; excludes writing and AUROC; no feature or image cache",
            "max_abs_score_difference_vs_matrix": max_abs_diff,
            "latencies_seconds": latencies,
        }
        target = ROOT / "provenance" / "benchmarks" / f"sketch_{category}.json"
        write_json(target, metrics)
        records_out.append(metrics)
        print(json.dumps({k: v for k, v in metrics.items() if k != "latencies_seconds"}), flush=True)
    write_json(ROOT / "provenance" / "sketch_cost_benchmarks.json", records_out)
    print("benchmark code sha256", sha256(__file__), flush=True)


if __name__ == "__main__":
    main()
