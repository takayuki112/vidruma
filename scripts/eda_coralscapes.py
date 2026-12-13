"""Coralscapes EDA: split sizes, per-class pixel frequencies, cover-group shares, overlay samples.

Writes outputs/eda_coralscapes/{class_freq.csv, per_image_cover.csv, summary.json, overlays/*.jpg}.
The notebook notebooks/01_eda_coralscapes.ipynb runs this and plots the results.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from vidruma.data.coralscapes import (
    COVER_GROUP,
    ID2LABEL,
    SPLITS,
    color_palette,
    iter_split,
    overlay,
)


def main(root: Path = Path("data/coralscapes"), out: Path = Path("outputs/eda_coralscapes"),
         n_overlays: int = 6) -> dict:
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    pal = color_palette(root)
    counts = {s: np.zeros(40, np.int64) for s in SPLITS}
    present = {s: np.zeros(40, np.int64) for s in SPLITS}
    n_images, sizes, rows = {}, set(), []
    for split in SPLITS:
        n = 0
        for name, img, mask in tqdm(iter_split(split, root, images=True), desc=split):
            c = np.bincount(mask.ravel(), minlength=40)[:40]
            counts[split] += c
            present[split] += c > 0
            sizes.add(mask.shape)
            g = pd.Series(c, index=[COVER_GROUP[i] for i in range(40)]).groupby(level=0).sum()
            benthic = g.drop("excluded", errors="ignore").sum()
            rows.append({"split": split, "image": name, "excluded_frac": g.get("excluded", 0) / c.sum(),
                         **{f"{k}_pct": 100 * v / max(1, benthic) for k, v in g.items() if k != "excluded"}})
            if split == "validation" and n < n_overlays:
                overlay(img, mask, pal).resize((1024, 512)).save(out / "overlays" / f"{name}.jpg", quality=85)
            n += 1
        n_images[split] = n

    freq = pd.DataFrame({"class_id": range(1, 40), "name": [ID2LABEL[i] for i in range(1, 40)],
                         "group": [COVER_GROUP[i] for i in range(1, 40)]})
    total = sum(counts.values())
    for s in SPLITS:
        freq[f"{s}_pixels"] = counts[s][1:]
        freq[f"{s}_images_with_class"] = present[s][1:]
    freq["all_pct_of_labelled"] = 100 * total[1:] / total[1:].sum()
    freq = freq.sort_values("all_pct_of_labelled", ascending=False)
    freq.to_csv(out / "class_freq.csv", index=False)
    per_img = pd.DataFrame(rows)
    per_img.to_csv(out / "per_image_cover.csv", index=False)

    summary = {
        "images": n_images, "total_images": sum(n_images.values()),
        "mask_shapes": sorted(map(list, sizes)),
        "unlabelled_pct": round(100 * total[0] / total.sum(), 2),
        "classes_present": int((total[1:] > 0).sum()),
        "classes_missing_in_test": [ID2LABEL[i] for i in range(1, 40) if counts["test"][i] == 0],
        "mean_cover_pct_by_split": per_img.groupby("split")[[c for c in per_img if c.endswith("_pct")]]
        .mean().round(2).to_dict(orient="index"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
