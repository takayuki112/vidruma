"""Coralscapes (EPFL-ECEO/coralscapes): 2,075 Red Sea images, 1024x2048, 39 benthic classes.

Licence: Apache-2.0. Paper: https://arxiv.org/abs/2503.20000

Masks use ids 1..39; 0 means unlabelled. ``COVER_GROUP`` maps every class onto the groups used for
cover estimates (see ``vidruma.eval.cover``).
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HF_REPO = "EPFL-ECEO/coralscapes"
SPLITS = ("train", "validation", "test")

ID2LABEL: dict[int, str] = {
    1: "seagrass", 2: "trash", 3: "other coral dead", 4: "other coral bleached", 5: "sand",
    6: "other coral alive", 7: "human", 8: "transect tools", 9: "fish",
    10: "algae covered substrate", 11: "other animal", 12: "unknown hard substrate",
    13: "background", 14: "dark", 15: "transect line", 16: "massive/meandering bleached",
    17: "massive/meandering alive", 18: "rubble", 19: "branching bleached", 20: "branching dead",
    21: "millepora", 22: "branching alive", 23: "massive/meandering dead", 24: "clam",
    25: "acropora alive", 26: "sea cucumber", 27: "turbinaria", 28: "table acropora alive",
    29: "sponge", 30: "anemone", 31: "pocillopora alive", 32: "table acropora dead",
    33: "meandering bleached", 34: "stylophora alive", 35: "sea urchin", 36: "meandering alive",
    37: "meandering dead", 38: "crown of thorn", 39: "dead clam",
}

# Cover groups. "excluded" pixels are not seafloor (water, darkness, divers, survey gear, fish)
# and are left out of the denominator, as in standard photoquadrat cover estimates.
# Millepora (fire coral) is a hydrozoan but is conventionally counted in hard-coral cover.
LIVE = {6, 17, 21, 22, 25, 27, 28, 31, 34, 36}
BLEACHED = {4, 16, 19, 33}
DEAD = {3, 20, 23, 32, 37}
ALGAE = {10}
EXCLUDED = {0, 7, 8, 9, 13, 14, 15}
GROUPS = ("live_coral", "bleached_coral", "dead_coral", "algae", "other")


def cover_group(class_id: int) -> str:
    if class_id in LIVE:
        return "live_coral"
    if class_id in BLEACHED:
        return "bleached_coral"
    if class_id in DEAD:
        return "dead_coral"
    if class_id in ALGAE:
        return "algae"
    if class_id in EXCLUDED:
        return "excluded"
    return "other"


COVER_GROUP: dict[int, str] = {i: cover_group(i) for i in range(40)}


def color_palette(root: Path | None = None) -> np.ndarray:
    """(40, 3) uint8 palette indexed by class id; id 0 is black."""
    pal = np.zeros((40, 3), np.uint8)
    path = (root or Path("data/coralscapes")) / "label2color.json"
    if path.exists():
        for name, rgb in json.loads(path.read_text()).items():
            ids = [i for i, n in ID2LABEL.items() if n == name]
            if ids:
                pal[ids[0]] = rgb
    return pal


def iter_split(split: str, root: Path = Path("data/coralscapes"), *, images: bool = True,
               ) -> Iterator[tuple[str, Image.Image | None, np.ndarray]]:
    """Yield (name, RGB image or None, uint8 mask) from local parquet files.

    On Colab/Kaggle without a local copy, use ``datasets.load_dataset(HF_REPO)`` instead.
    """
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split} parquet under {root}/data; run `hf download {HF_REPO}`")
    cols = ["image", "label"] if images else ["label"]
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8, columns=cols):
            d = batch.to_pydict()
            for i, lab in enumerate(d["label"]):
                mask = np.array(Image.open(io.BytesIO(lab["bytes"])))
                img = Image.open(io.BytesIO(d["image"][i]["bytes"])).convert("RGB") if images else None
                yield Path(lab.get("path") or f"{split}_{i}").stem, img, mask


def overlay(img: Image.Image, mask: np.ndarray, palette: np.ndarray, alpha: float = 0.5) -> Image.Image:
    rgb = np.asarray(img.resize(mask.shape[::-1]), dtype=np.float32)
    col = palette[mask].astype(np.float32)
    out = np.where(mask[..., None] > 0, (1 - alpha) * rgb + alpha * col, rgb)
    return Image.fromarray(out.astype(np.uint8))
