"""Score segmentation models against CoralNet expert point annotations.

CoralNet short codes and Coralscapes classes are both mapped to the same cover groups.
Decisions that matter:
  * Soft coral counts as coral and "soft bleached" as bleached, because Coralscapes puts soft
    corals in "other coral alive" / "other coral bleached".
  * HeTiss ("Healthy Tissue") is live coral, although its labelset files it under Hard Substrate.
  * CCA counts as "other": Coralscapes' algae class covers turf and macroalgae only.
  * Unk and HEAL carry no usable ground truth and are not scored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from vidruma.data.coralscapes import GROUPS

CODE_GROUP: dict[str, str | None] = {
    **dict.fromkeys(["Acropora", "Porites", "OTH-HC", "Pocill", "HC", "HC_", "HeTiss", "SC", "F_HC",
                     "Fluro-fung", "Fluro-Acro", "POF"], "live_coral"),
    **dict.fromkeys(["B_Acro", "B_HC", "B_Pocillo", "B_Porit", "SOFT_BL", "SINV_BLC"], "bleached_coral"),
    "D_coral": "dead_coral",
    **dict.fromkeys(["Turf", "MAL", "Halimeda", "ALG_OTH"], "algae"),
    **dict.fromkeys(["CCA", "B_CCA", "CYANOB", "Sand", "Rubble", "Rock", "Other Inv", "SP", "OTH-SINV",
                     "Hydra", "Anemone", "Collimorph", "Seagrass", "Thalassia", "SyrFil", "T_ciliat", "SEnhAco"], "other"),
    **dict.fromkeys(["WATER", "FISH", "DVR", "QUD", "ART"], "excluded"),
    **dict.fromkeys(["Unk", "HEAL"], None),
}
ALL_GROUPS = (*GROUPS, "excluded")


def _key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:120].lower()


def match_images(names: Iterable[str], manifest: pd.DataFrame) -> pd.DataFrame:
    """Map CoralNet image names to crawled filenames; raises unless the match is one-to-one."""
    m = manifest.assign(key=[Path(re.sub(r"^\d+_", "", f)).stem.lower() for f in manifest["filename"]])
    n = pd.DataFrame({"Name": list(names)})
    n["key"] = n["Name"].map(_key)
    out = n.merge(m, on="key", how="left", validate="one_to_one" if m["key"].is_unique else "one_to_many")
    if out["filename"].isna().any() or out["Name"].duplicated().any():
        raise ValueError("annotation names do not match the manifest one-to-one")
    return out


def load_points(annotation_csv: Path, manifest_csv: Path) -> pd.DataFrame:
    ann = pd.read_csv(annotation_csv)
    unknown = set(ann["Label code"]) - set(CODE_GROUP)
    if unknown:
        raise ValueError(f"unmapped CoralNet labels: {sorted(unknown)}")
    ann["truth"] = ann["Label code"].map(CODE_GROUP)
    files = match_images(ann["Name"].unique(), pd.read_csv(manifest_csv))[["Name", "filename"]]
    return ann.merge(files, on="Name")


# EXIF orientation -> (make upright, undo). CoralNet coordinates refer to the raw, unrotated file.
_T = Image.Transpose
_ORIENT = {3: (_T.ROTATE_180, _T.ROTATE_180), 6: (_T.ROTATE_270, _T.ROTATE_90), 8: (_T.ROTATE_90, _T.ROTATE_270)}


def sample_points(predict_fn, img: Image.Image, rows: np.ndarray, cols: np.ndarray, short_side: int) -> np.ndarray:
    """Predict on the upright, resized image and return the class id at each raw-pixel point."""
    turn = _ORIENT.get(img.getexif().get(274, 1))
    w, h = img.size
    s = short_side / min(w, h)
    small = img.convert("RGB").resize((round(w * s), round(h * s)), Image.BILINEAR)
    if turn:
        small = small.transpose(turn[0])
    mask = predict_fn(small)
    if turn:
        mask = np.asarray(Image.fromarray(mask).transpose(turn[1]))
    mh, mw = mask.shape
    r = np.minimum(((rows + 0.5) * mh / h).astype(int), mh - 1)
    c = np.minimum(((cols + 0.5) * mw / w).astype(int), mw - 1)
    return mask[r, c]


def confusion(truth: pd.Series, pred: pd.Series) -> pd.DataFrame:
    return pd.crosstab(truth, pred).reindex(index=ALL_GROUPS, columns=ALL_GROUPS, fill_value=0)


def group_scores(conf: pd.DataFrame) -> pd.DataFrame:
    tp = np.diag(conf).astype(float)
    n, p = conf.sum(axis=1).to_numpy(), conf.sum(axis=0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rec, prec, f1 = tp / n, tp / p, 2 * tp / (n + p)
    return pd.DataFrame({"points": n, "recall": rec, "precision": prec, "f1": f1}, index=conf.index)


def image_cover(df: pd.DataFrame, min_points: int = 10) -> pd.DataFrame:
    """Expert and model cover (%) per image over the same expert-benthic points.

    Points where the model predicts a non-seafloor class stay in the denominator, so the model's
    groups can sum to less than 100.
    """
    d = df[df["truth"].isin(GROUPS)]
    d = d[d.groupby("Name")["truth"].transform("size") >= min_points]
    out = {}
    for who in ("truth", "pred"):
        pct = 100 * pd.crosstab(d["Name"], d[who], normalize="index").reindex(columns=ALL_GROUPS, fill_value=0.0)
        out[who] = pct.assign(any_coral=pct["live_coral"] + pct["bleached_coral"])
    return pd.concat(out, axis=1)
