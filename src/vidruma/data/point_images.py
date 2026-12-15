"""Small, upright copies of point-annotated photos, plus their points, for training.

The cache folder is self-contained (JPEGs + points.parquet), so it can be copied to Colab/Kaggle.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from vidruma.eval.points import _ORIENT, ALL_GROUPS
from vidruma.models.segformer import MEAN, STD

IGNORE = -1
GROUP_INDEX = {g: i for i, g in enumerate(ALL_GROUPS)}


def upright_uv(u: np.ndarray, v: np.ndarray, orientation: int) -> tuple[np.ndarray, np.ndarray]:
    """Map normalised raw-file coordinates (x, y in 0..1) to the upright image."""
    return {3: (1 - u, 1 - v), 6: (1 - v, u), 8: (v, 1 - u)}.get(orientation, (u, v))


def build_cache(pts: pd.DataFrame, images: Path, out: Path, short_side: int = 768) -> pd.DataFrame:
    """Write resized upright JPEGs and points.parquet (upright normalised u, v). Safe to re-run."""
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for fn, g in pts.groupby("filename"):
        name = Path(fn).stem + ".jpg"
        with Image.open(images / fn) as img:
            o = img.getexif().get(274, 1)
            w, h = img.size
            if not (out / name).exists():
                s = short_side / min(w, h)
                small = img.convert("RGB").resize((round(w * s), round(h * s)), Image.BILINEAR)
                if o in _ORIENT:
                    small = small.transpose(_ORIENT[o][0])
                small.save(out / name, quality=95)
        u, v = upright_uv((g["Column"].to_numpy() + 0.5) / w, (g["Row"].to_numpy() + 0.5) / h, o)
        parts.append(g.assign(image=name, u=u, v=v))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out / "points.parquet")
    return df


class PointCrops(Dataset):
    """Random crops with a sparse label map: group index at annotated pixels, IGNORE elsewhere."""

    def __init__(self, df: pd.DataFrame, root: Path, short_side: int, crop: int, jitter: tuple[float, float]):
        df = df[df["truth"].notna()]
        self.items = [(n, g["u"].to_numpy(), g["v"].to_numpy(), g["truth"].map(GROUP_INDEX).to_numpy())
                      for n, g in df.groupby("image")]
        self.root, self.short, self.crop, self.jitter = Path(root), short_side, crop, jitter

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, u, v, lab = self.items[i]
        with Image.open(self.root / name) as im:
            img = im.convert("RGB")
        w, h = img.size
        s = self.short * random.uniform(*self.jitter) / min(w, h)
        nw, nh = max(self.crop, round(w * s)), max(self.crop, round(h * s))
        x0, y0 = random.randint(0, nw - self.crop), random.randint(0, nh - self.crop)
        img = img.resize((nw, nh), Image.BILINEAR).crop((x0, y0, x0 + self.crop, y0 + self.crop))
        y = np.full((self.crop, self.crop), IGNORE, np.int64)
        c, r = (u * nw).astype(int) - x0, (v * nh).astype(int) - y0
        ok = (c >= 0) & (r >= 0) & (c < self.crop) & (r < self.crop)
        y[r[ok], c[ok]] = lab[ok]
        arr = np.asarray(img)
        if random.random() < 0.5:
            arr, y = arr[:, ::-1].copy(), y[:, ::-1].copy()
        x = torch.from_numpy(np.array(arr)).permute(2, 0, 1).float() / 255
        return (x - MEAN[0]) / STD[0], torch.from_numpy(y)
