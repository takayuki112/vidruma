"""Percent cover and bleached fraction from a predicted (or ground-truth) Coralscapes-style mask.

Cover is computed over *benthic* pixels only: water background, darkness, divers, fish and survey
gear are excluded from the denominator (see ``vidruma.data.coralscapes.EXCLUDED``).

Columns per image:
  live_coral_pct, bleached_coral_pct, dead_coral_pct, algae_pct, other_pct   (sum to 100)
  bleached_fraction_of_coral = bleached / (live + bleached)  (the usual "% of coral bleached")
  benthic_pixel_frac = share of the image that counts as seafloor
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vidruma.data.coralscapes import COVER_GROUP, GROUPS

_GROUP_INDEX = {g: i for i, g in enumerate((*GROUPS, "excluded"))}
_LUT = np.array([_GROUP_INDEX[COVER_GROUP[c]] for c in range(40)], dtype=np.int64)


def cover(mask: np.ndarray) -> dict[str, float]:
    """Cover statistics for one class-id mask (ids 0..39)."""
    m = np.clip(mask.astype(np.int64), 0, 39)
    counts = np.bincount(_LUT[m].ravel(), minlength=len(_GROUP_INDEX))
    benthic = counts[: len(GROUPS)].sum()
    res = {f"{g}_pct": (100.0 * counts[i] / benthic) if benthic else float("nan") for i, g in enumerate(GROUPS)}
    coral = counts[_GROUP_INDEX["live_coral"]] + counts[_GROUP_INDEX["bleached_coral"]]
    res["bleached_fraction_of_coral"] = (100.0 * counts[_GROUP_INDEX["bleached_coral"]] / coral) if coral else float("nan")
    res["benthic_pixel_frac"] = float(benthic / max(1, m.size))
    return res


MIN_BENTHIC_FRAC = 0.2


def folder_report(rows: list[dict], out_csv: Path, min_benthic_frac: float = MIN_BENTHIC_FRAC) -> pd.DataFrame:
    """Write a per-image CSV plus a final MEAN row.

    Images where less than ``min_benthic_frac`` of the frame is seafloor (open water, fish
    portraits, blurry shots) get ``usable=False`` and are left out of the MEAN. The MEAN is the
    plain per-image mean, as in quadrat surveys, not a pixel-weighted one.
    """
    df = pd.DataFrame(rows)
    df["usable"] = df["benthic_pixel_frac"] >= min_benthic_frac
    num = df.select_dtypes("number").columns
    mean = df.loc[df["usable"], num].mean().to_dict()
    mean.update({c: "MEAN" for c in df.columns if c not in num and c != "usable"})
    mean["usable"] = int(df["usable"].sum())
    df = pd.concat([df, pd.DataFrame([mean])], ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(out_csv, index=False)
    return df
