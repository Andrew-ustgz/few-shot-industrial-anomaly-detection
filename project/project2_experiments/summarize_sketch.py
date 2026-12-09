"""Create paired tables and a compact shot curve from the frozen sketch run."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import CATEGORIES, SHOTS, SEEDS, sha256

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    complete = load(ROOT / "results" / "sketch" / "full_complete.json")
    config_hash = sha256(ROOT / "provenance" / "sketch_protocol.json")
    runner_hash = sha256(ROOT / "run_sketch.py")
    assert complete["stage"] == "full" and complete["settings"] == 72
    assert complete["computed"] + complete["reused"] == 72
    assert complete["config_sha256"] == config_hash
    assert complete["script_sha256"] == runner_hash

    paired, per_category, seed_macro = [], [], []
    values = {method: {} for method in ("template", "sketch")}
    for category in CATEGORIES:
        for shot in SHOTS:
            for seed in SEEDS:
                sketch = load(ROOT / "results" / "sketch" / category / f"shot{shot}_seed{seed}" / "metrics.json")
                rgb = load(ROOT / "results" / "template" / category / f"shot{shot}_seed{seed}" / "metrics.json")
                assert sketch["test_images"] == rgb["test_images"]
                assert sketch["evaluated_pixels"] == rgb["evaluated_pixels"]
                values["sketch"][(category, shot, seed)] = sketch
                values["template"][(category, shot, seed)] = rgb
                paired.append({
                    "category": category, "shot": shot, "seed": seed,
                    "rgb_image_auroc": rgb["image_auroc"], "sketch_image_auroc": sketch["image_auroc"],
                    "delta_image_auroc_sketch_minus_rgb": sketch["image_auroc"] - rgb["image_auroc"],
                    "rgb_pixel_auroc": rgb["pixel_auroc"], "sketch_pixel_auroc": sketch["pixel_auroc"],
                    "delta_pixel_auroc_sketch_minus_rgb": sketch["pixel_auroc"] - rgb["pixel_auroc"],
                    "rgb_false_positives": rgb.get("false_positives", ""),
                    "sketch_false_positives": sketch["false_positives"],
                    "rgb_false_negatives": rgb.get("false_negatives", ""),
                    "sketch_false_negatives": sketch["false_negatives"],
                    "evaluated_pixels": sketch["evaluated_pixels"],
                })
                if shot == 1 and seed == 0:
                    per_category.append({
                        "category": category,
                        "rgb_image_auroc": rgb["image_auroc"], "sketch_image_auroc": sketch["image_auroc"],
                        "delta_image_auroc_sketch_minus_rgb": sketch["image_auroc"] - rgb["image_auroc"],
                        "rgb_pixel_auroc": rgb["pixel_auroc"], "sketch_pixel_auroc": sketch["pixel_auroc"],
                        "delta_pixel_auroc_sketch_minus_rgb": sketch["pixel_auroc"] - rgb["pixel_auroc"],
                        "rgb_false_positives": rgb.get("false_positives", ""),
                        "sketch_false_positives": sketch["false_positives"],
                        "rgb_false_negatives": rgb.get("false_negatives", ""),
                        "sketch_false_negatives": sketch["false_negatives"],
                    })

    for shot in SHOTS:
        for seed in SEEDS:
            for method in ("template", "sketch"):
                rows = [values[method][(cat, shot, seed)] for cat in CATEGORIES]
                seed_macro.append({
                    "method": method, "shot": shot, "seed": seed,
                    "category_macro_image_auroc": float(np.mean([r["image_auroc"] for r in rows])),
                    "category_macro_pixel_auroc": float(np.mean([r["pixel_auroc"] for r in rows])),
                })

    summary = []
    for shot in SHOTS:
        for method in ("template", "sketch"):
            rows = [r for r in seed_macro if r["shot"] == shot and r["method"] == method]
            image = [r["category_macro_image_auroc"] for r in rows]
            pixel = [r["category_macro_pixel_auroc"] for r in rows]
            summary.append({
                "method": method, "shot": shot,
                "image_auroc_mean_across_seeds": float(np.mean(image)),
                "image_auroc_seed_sd_ddof1": float(np.std(image, ddof=1)),
                "pixel_auroc_mean_across_seeds": float(np.mean(pixel)),
                "pixel_auroc_seed_sd_ddof1": float(np.std(pixel, ddof=1)),
            })

    tables = ROOT / "tables"
    write_csv(tables / "sketch_paired_per_setting.csv", paired)
    write_csv(tables / "sketch_category_1shot_seed0.csv", per_category)
    write_csv(tables / "sketch_seed_macro.csv", seed_macro)
    write_csv(tables / "sketch_shot_summary.csv", summary)

    cost_rows = []
    for category in CATEGORIES:
        for method in ("template", "sketch"):
            filename = f"{method}_{category}.json" if method == "template" else f"sketch_{category}.json"
            cost = load(ROOT / "provenance" / "benchmarks" / filename)
            assert cost["shot"] == 1 and cost["seed"] == 0 and cost["test_images"] == values[method][(category, 1, 0)]["test_images"]
            cost_rows.append({
                "method": method, "category": category, "test_images": cost["test_images"],
                "uncached_bank_seconds": cost.get("uncached_bank_seconds", cost.get("bank_seconds")),
                "full_inference_mean_seconds": cost["full_inference_mean_seconds"],
                "full_inference_p95_seconds": cost["full_inference_p95_seconds"],
                "peak_rss_gib": cost.get("peak_rss_gib", cost.get("peak_rss_gib_sampled")),
                "gpu_peak_allocated_gib": cost.get("gpu_peak_allocated_gib", 0),
                "timing_scope": ("all test images; file decode, shared geometry, nearest RGB-template comparison, RGB difference map, image score and native-resolution map reconstruction; excludes output writing and AUROC; caches disabled"
                                 if method == "template" else cost["scope"]),
                "max_abs_score_difference_vs_matrix": cost["max_abs_score_difference_vs_matrix"],
            })
    write_csv(tables / "sketch_runtime_comparison.csv", cost_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colors = {"template": "#2A6FBB", "sketch": "#E87522"}
    labels = {"template": "RGB template difference", "sketch": "Sketch edge comparison"}
    for ax, metric, ylabel, title in [
        (axes[0], "image_auroc", "Image AUROC", "Detecting whether an image is abnormal"),
        (axes[1], "pixel_auroc", "Pixel AUROC", "Locating the defect pixels"),
    ]:
        for method in ("template", "sketch"):
            subset = [r for r in summary if r["method"] == method]
            means = [r[f"{metric}_mean_across_seeds"] for r in subset]
            errors = [r[f"{metric}_seed_sd_ddof1"] for r in subset]
            ax.errorbar(SHOTS, means, yerr=errors, marker="o", capsize=3,
                        color=colors[method], label=labels[method], linewidth=2)
        ax.set_xticks(SHOTS)
        ax.set_xlabel("Number of normal reference images")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.25)
    axes[1].legend(frameon=False, fontsize=8)
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "sketch_vs_rgb_reference_count.png", dpi=180)
    fig.savefig(figures / "sketch_vs_rgb_reference_count.svg")
    plt.close(fig)

    delta_image = {shot: next(r["image_auroc_mean_across_seeds"] for r in summary if r["shot"] == shot and r["method"] == "sketch") -
                   next(r["image_auroc_mean_across_seeds"] for r in summary if r["shot"] == shot and r["method"] == "template") for shot in SHOTS}
    delta_pixel = {shot: next(r["pixel_auroc_mean_across_seeds"] for r in summary if r["shot"] == shot and r["method"] == "sketch") -
                   next(r["pixel_auroc_mean_across_seeds"] for r in summary if r["shot"] == shot and r["method"] == "template") for shot in SHOTS}
    (tables / "sketch_summary.json").write_text(json.dumps({
        "settings": 72, "test_exposure": "exploratory; same test set was inspected in earlier baseline error analysis",
        "seed_sd": "sample standard deviation, ddof=1, over three seed-level six-category means",
        "image_auroc_delta_by_shot": delta_image, "pixel_auroc_delta_by_shot": delta_pixel,
        "table_sha256": {name: sha256(tables / name) for name in ["sketch_paired_per_setting.csv", "sketch_category_1shot_seed0.csv", "sketch_seed_macro.csv", "sketch_shot_summary.csv", "sketch_runtime_comparison.csv"]},
        "figure": "figures/sketch_vs_rgb_reference_count.png",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"settings": len(paired), "summary": summary, "figure": "figures/sketch_vs_rgb_reference_count.png"}, indent=2))


if __name__ == "__main__":
    main()
