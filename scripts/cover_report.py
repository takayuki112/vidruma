"""Photoquadrat folder -> cover/bleaching CSV + overlay images.

  uv run python scripts/cover_report.py path/to/photos --out outputs/cover/my_site
  uv run python scripts/cover_report.py path/to/photos --model b2 --device cpu

Writes <out>/cover.csv (one row per image + MEAN row), <out>/overlays/*.jpg and <out>/run.json
(model, device, seconds per image). Works offline once the model is cached.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

from vidruma.data.coralscapes import color_palette, overlay
from vidruma.eval.cover import cover, folder_report
from vidruma.models import segformer

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", default="b2", help="b2, b5, a Hugging Face id or a local checkpoint dir")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--short-side", type=int, default=1024, help="resize so the short side is this")
    ap.add_argument("--no-overlays", action="store_true")
    a = ap.parse_args()

    out = a.out or Path("outputs/cover") / a.folder.name
    images = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in EXTS)
    if not images:
        raise SystemExit(f"no images under {a.folder}")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = segformer.load(a.model, device=device, fp16=device == "cuda")
    pal = color_palette()
    (out / "overlays").mkdir(parents=True, exist_ok=True)

    rows, times = [], []
    for p in tqdm(images, desc="images"):
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        mask = segformer.predict(model, img, short_side=a.short_side)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        rows.append({"image": str(p.relative_to(a.folder)), "width": img.width, "height": img.height,
                     **cover(mask)})
        if not a.no_overlays:
            small = img.copy()
            small.thumbnail((1600, 1600))
            m_small = Image.fromarray(mask).resize(small.size, Image.NEAREST)
            overlay(small, np.asarray(m_small), pal).save(
                out / "overlays" / f"{p.stem}.jpg", quality=85)

    df = folder_report(rows, out / "cover.csv")
    run = {"model": a.model, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "images": len(images), "short_side": a.short_side,
           "sec_per_image_mean": round(sum(times[1:]) / max(1, len(times) - 1), 3) if len(times) > 1 else round(times[0], 3)}
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(df.tail(1).T.to_string())
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
