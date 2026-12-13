"""ReefNet EDA: points per genus / source / region, images per source, bleaching labels.

Writes CSVs and summary.json to outputs/eda_reefnet/. Used by notebooks/02_eda_reefnet.ipynb.
"""

import json
from pathlib import Path

import pandas as pd

from vidruma.data.reefnet import load

INDIAN_OCEAN_PROVINCES = {
    "Central Indian Ocean Islands", "Western Indian Ocean", "Red Sea and Gulf of Aden",
    "Somali/Arabian", "West and South Indian Shelf", "Bay of Bengal", "Andaman",
}


def main(root: Path = Path("data/reefnet"), out: Path = Path("outputs/eda_reefnet")) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    d["image_key"] = d["CoralNet_source"].astype(str) + "/" + d["Image_name"].astype(str)
    hc = d[d["Broad_category"] == "Hard corals"]

    genus = (hc[hc["Taxonomic_rank_CoralNet_label"].isin(["Genus", "Species"])]
             .groupby("Sorted_ReefNet_label").size().sort_values(ascending=False).rename("points"))
    genus.to_csv(out / "hard_coral_points_per_genus.csv")

    per_source = d.groupby(["source_id", "CoralNet_source", "Realm", "Province", "Train_or_Test"]).agg(
        points=("Row", "size"), images=("image_key", "nunique"),
        hard_coral_points=("Broad_category", lambda s: (s == "Hard corals").sum()),
        bleached_points=("Condition_indication", lambda s: (s == "Bleached").sum()),
        dead_points=("Condition_indication", lambda s: (s == "Dead").sum()),
    ).reset_index().sort_values("points", ascending=False)
    per_source.to_csv(out / "per_source.csv", index=False)

    per_region = d.groupby(["Realm", "Province"], dropna=False).agg(
        sources=("source_id", "nunique"), images=("image_key", "nunique"), points=("Row", "size"),
        hard_coral_points=("Broad_category", lambda s: (s == "Hard corals").sum()),
    ).reset_index().sort_values("points", ascending=False)
    per_region.to_csv(out / "per_region.csv", index=False)

    io = d[d["Province"].isin(INDIAN_OCEAN_PROVINCES)]
    summary = {
        "points": len(d), "images": int(d["image_key"].nunique()), "sources": int(d["source_id"].nunique()),
        "labels": int(d["Sorted_ReefNet_label"].nunique()),
        "split_points": d["Train_or_Test"].value_counts().to_dict(),
        "broad_category_points": d["Broad_category"].value_counts().to_dict(),
        "hard_coral_points": len(hc), "hard_coral_genera_with_points": int(len(genus)),
        "top10_genera": genus.head(10).to_dict(),
        "condition_points": d["Condition_indication"].value_counts().to_dict(),
        "bleached_pct_of_hard_coral": round(100 * (hc["Condition_indication"] == "Bleached").mean(), 2),
        "indian_ocean": {
            "points": len(io), "images": int(io["image_key"].nunique()),
            "sources": int(io["source_id"].nunique()),
            "points_by_province": io["Province"].value_counts().to_dict(),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=int))
