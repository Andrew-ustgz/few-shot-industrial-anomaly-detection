"""Make fixed-scale, post-run diagnostic examples for sketch vs RGB maps."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from protocol import CATEGORIES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "1cls"
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "sketch_cases"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resized_map(method, category, row, shape):
    path = RESULTS / method / category / "shot1_seed0" / row["map"]
    with np.load(path) as archive:
        raw = archive["anomaly"]
    return cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def main():
    all_rows = []
    maps = {}
    for category in CATEGORIES:
        sketch_scores = read_json(RESULTS / "sketch" / category / "shot1_seed0" / "scores.json")
        rgb_scores = read_json(RESULTS / "template" / category / "shot1_seed0" / "scores.json")
        rgb = {row["image"]: row for row in rgb_scores}
        for row in sketch_scores:
            if row["kind"] == "calibration":
                continue
            original = np.asarray(Image.open(DATA / row["image"]).convert("RGB"))
            shape = original.shape[:2]
            mask_path = row["image"].replace("/test/", "/ground_truth/").replace("/bad/", "/bad/")
            bad = bool(row["label"])
            mask = np.asarray(Image.open(DATA / f"{category}/ground_truth/bad/{Path(row['image']).stem}.png")) > 0 if bad else np.zeros(shape, bool)
            assert mask.shape == shape and bool(mask.any()) == bad
            rgb_row = rgb[row["image"]]
            entry = {
                "category": category, "image": row["image"], "label": row["label"],
                "mask": f"{category}/ground_truth/bad/{Path(row['image']).stem}.png" if bad else None,
                "sketch_score": row["score"], "sketch_prediction": row["prediction"],
                "rgb_score": rgb_row["score"], "rgb_prediction": rgb_row["prediction"],
                "shape": list(shape),
            }
            maps[(category, row["image"])] = (original, mask, row, rgb_row)
            all_rows.append(entry)

    chosen = []
    used = set()
    def add(rows, reason, descending=True):
        candidates = [r for r in rows if (r["category"], r["image"]) not in used]
        if not candidates:
            return
        candidates.sort(key=lambda r: r["sketch_score"], reverse=descending)
        row = candidates[0].copy()
        row["selection_reason"] = reason
        chosen.append(row)
        used.add((row["category"], row["image"]))

    add([r for r in all_rows if r["label"] == 0 and r["sketch_prediction"] == "NG"], "normal image flagged as NG by sketch")
    add([r for r in all_rows if r["label"] == 1 and r["sketch_prediction"] == "OK"], "defect image missed by sketch", descending=True)
    add([r for r in all_rows if r["label"] == 1 and r["sketch_prediction"] == "NG"], "defect image flagged as NG by sketch")
    add([r for r in all_rows if r["label"] == 0 and r["sketch_prediction"] == "OK"], "normal image correctly kept as OK")
    add([r for r in all_rows if r["label"] == 1], "additional defect example from the fixed setting", descending=False)
    if len(chosen) < 5:
        add(all_rows, "additional example from the fixed setting")
    assert len(chosen) == 5 and len({(r["category"], r["image"]) for r in chosen}) == 5

    # Use one scale per method, based only on the 20 calibration maps from each category.
    vmax = {"template": 0.0, "sketch": 0.0}
    for category in CATEGORIES:
        for method in vmax:
            scores = read_json(RESULTS / method / category / "shot1_seed0" / "scores.json")
            for row in scores:
                if row["kind"] == "calibration":
                    shape = json.loads((ROOT / "manifests" / f"{category}_data.json").read_text(encoding="utf-8"))
                    item = next(x for x in shape["train"] if x["image"] == row["image"])
                    anomaly = resized_map(method, category, row, item["shape"])
                    vmax[method] = max(vmax[method], float(anomaly.max()))
    OUT.mkdir(parents=True, exist_ok=True)
    normalizers = {key: Normalize(vmin=0, vmax=value if value > 0 else 1, clip=True) for key, value in vmax.items()}
    fig, axes = plt.subplots(5, 4, figsize=(15, 17), constrained_layout=True)
    headings = ["Query image", "Ground truth", "RGB template difference", "Sketch edge difference"]
    for col, title in enumerate(headings):
        axes[0, col].set_title(title, fontsize=11)
    for idx, row in enumerate(chosen):
        original, mask, sketch_row, rgb_row = maps[(row["category"], row["image"])]
        rgb_map = resized_map("template", row["category"], rgb_row, original.shape[:2])
        sketch_map = resized_map("sketch", row["category"], sketch_row, original.shape[:2])
        axes[idx, 0].imshow(original)
        axes[idx, 1].imshow(original)
        axes[idx, 1].imshow(np.ma.masked_where(~mask, mask), cmap="Reds", vmin=0, vmax=1, alpha=.8)
        im2 = axes[idx, 2].imshow(original)
        im2 = axes[idx, 2].imshow(rgb_map, cmap="magma", norm=normalizers["template"], alpha=.72)
        im3 = axes[idx, 3].imshow(original)
        im3 = axes[idx, 3].imshow(sketch_map, cmap="magma", norm=normalizers["sketch"], alpha=.72)
        for ax in axes[idx]:
            ax.axis("off")
        axes[idx, 0].set_ylabel(f"{row['category']}\n{Path(row['image']).name}\n{row['selection_reason']}", fontsize=8)
        axes[idx, 2].set_xlabel(f"score {row['rgb_score']:.3f}; {row['rgb_prediction']}", fontsize=8)
        axes[idx, 3].set_xlabel(f"score {row['sketch_score']:.3f}; {row['sketch_prediction']}", fontsize=8)
    fig.colorbar(im2, ax=axes[:, 2], shrink=.65, label="RGB anomaly score; one calibration scale")
    fig.colorbar(im3, ax=axes[:, 3], shrink=.65, label="Sketch anomaly score; one calibration scale")
    fig.suptitle("Five examples, fixed setting: 1-shot seed 0\nHeatmap scales fixed from calibration images; test labels were viewed during prior analysis", fontsize=13)
    fig.savefig(OUT / "sketch_vs_rgb_cases.png", dpi=170)
    plt.close(fig)
    for idx, row in enumerate(chosen, 1):
        original, mask, sketch_row, rgb_row = maps[(row["category"], row["image"])]
        rgb_map = resized_map("template", row["category"], rgb_row, original.shape[:2])
        sketch_map = resized_map("sketch", row["category"], sketch_row, original.shape[:2])
        one, ax = plt.subplots(1, 4, figsize=(13, 4), constrained_layout=True)
        ax[0].imshow(original); ax[1].imshow(original); ax[1].imshow(np.ma.masked_where(~mask, mask), cmap="Reds", vmin=0, vmax=1, alpha=.8)
        ax[2].imshow(original); h2 = ax[2].imshow(rgb_map, cmap="magma", norm=normalizers["template"], alpha=.72)
        ax[3].imshow(original); h3 = ax[3].imshow(sketch_map, cmap="magma", norm=normalizers["sketch"], alpha=.72)
        for a in ax: a.axis("off")
        one.suptitle(f"{row['category']} / {Path(row['image']).name} / 1-shot seed 0\n{row['selection_reason']}", fontsize=11)
        one.colorbar(h2, ax=ax[2], fraction=.046, pad=.04)
        one.colorbar(h3, ax=ax[3], fraction=.046, pad=.04)
        one.savefig(OUT / f"case_{idx:02d}_{row['category']}_{Path(row['image']).stem}.png", dpi=160)
        plt.close(one)
    (OUT / "selection.json").write_text(json.dumps({
        "fixed_setting": "1-shot seed 0", "selection_after_run_for_error_analysis": True,
        "test_data_exposure": "All six categories were previously inspected during RGB baseline analysis; these examples are diagnostic, not an independent test set.",
        "color_scale_max_from_calibration_maps": vmax, "cases": chosen,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"figure": "figures/sketch_cases/sketch_vs_rgb_cases.png", "vmax": vmax, "cases": chosen}, ensure_ascii=False))


if __name__ == "__main__":
    main()
