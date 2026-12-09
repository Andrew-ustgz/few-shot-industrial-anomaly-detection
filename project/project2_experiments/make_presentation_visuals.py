"""Create simple presentation figures from the saved experiment tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
COLORS = {"Template difference": "#3478b8", "AnomalyDINO": "#ee8732"}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def finish(fig, stem):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def category_metrics():
    rows = {row["Category"]: row for row in read_csv(TABLES / "category_1shot_seed0.csv")}
    x = np.arange(len(CATEGORIES))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    metrics = [
        ("Template Image %", "Image detection", "Can the method rank defective images higher?"),
        ("Template Pixel %", "Defect localization", "Can the heatmap rank defect pixels higher?"),
    ]
    for ax, (template_key, title, subtitle) in zip(axes, metrics):
        dino_key = template_key.replace("Template", "DINO")
        for offset, label, key in [(-width / 2, "Template difference", template_key),
                                   (width / 2, "AnomalyDINO", dino_key)]:
            values = [float(rows[c][key]) for c in CATEGORIES]
            bars = ax.bar(x + offset, values, width, label=label, color=COLORS[label])
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
        ax.set_title(f"{title}\n{subtitle}", fontsize=11)
        ax.set_ylim(0, 108)
        ax.set_ylabel("AUROC (%)")
        ax.set_xticks(x, CATEGORIES, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Six categories, one reference image, seed 0", fontsize=14)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.86), ncol=2, frameon=False)
    fig.subplots_adjust(top=0.68, bottom=0.22, wspace=0.08)
    finish(fig, "category_1shot_comparison")


def threshold_errors():
    counts = {c: {"normal": 0, "anomaly": 0} for c in CATEGORIES}
    with (ROOT.parent / "project2_resources" / "data_protocol" / "1cls.csv").open(
            "r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["object"] not in counts or row["split"] != "test":
                continue
            label = "normal" if row["label"] == "normal" else "anomaly"
            counts[row["object"]][label] += 1

    rows = {row["Category"]: row for row in read_csv(TABLES / "category_1shot_seed0.csv")}
    x = np.arange(len(CATEGORIES))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    panels = [("False alarms among normal images", 0, "normal"),
              ("Missed defects among defective images", 1, "anomaly")]
    for ax, (title, index, denominator_key) in zip(axes, panels):
        for offset, label, key in [(-width / 2, "Template difference", "Template FP/FN"),
                                   (width / 2, "AnomalyDINO", "DINO FP/FN")]:
            rates = []
            for c in CATEGORIES:
                number = int(rows[c][key].split("/")[index])
                denom = counts[c][denominator_key]
                rates.append(100 * number / denom if denom else 0)
            bars = ax.bar(x + offset, rates, width, label=label, color=COLORS[label])
            ax.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Share of images (%)")
        ax.set_xticks(x, CATEGORIES, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("OK/NG decisions at the calibration threshold, one reference image, seed 0", fontsize=14)
    finish(fig, "threshold_error_rates_1shot")


def runtime():
    rows = read_csv(TABLES / "runtime_costs.csv")
    x = np.arange(len(CATEGORIES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for offset, label, method in [(-width / 2, "Template difference", "template"),
                                 (width / 2, "AnomalyDINO", "anomalydino")]:
        by_category = {r["Category"]: float(r["Full ms/image"]) for r in rows if r["Method"] == method}
        bars = ax.bar(x + offset, [by_category[c] for c in CATEGORIES], width,
                      label=label, color=COLORS[label])
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
    ax.set_title("Full inference time per image, one reference image, seed 0")
    ax.set_ylabel("Milliseconds per image (lower is faster)")
    ax.set_xticks(x, CATEGORIES, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    finish(fig, "runtime_by_category")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    category_metrics()
    threshold_errors()
    runtime()
    print("Created category, threshold-error, and runtime figures from saved CSV tables.")
