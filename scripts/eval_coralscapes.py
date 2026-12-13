"""Evaluate SegFormer checkpoints on Coralscapes (per-class IoU, mIoU, pixel accuracy, time/image).

  uv run python scripts/eval_coralscapes.py b2 b5 --split test
Writes outputs/eval_coralscapes/<model>_<split>.{json,csv}.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from vidruma.data.coralscapes import ID2LABEL, iter_split
from vidruma.eval.metrics import ConfusionMatrix
from vidruma.models import segformer


def evaluate(name: str, split: str, root: Path, out: Path, limit: int | None, fp16: bool,
             short_side: int | None = None, crop: int = 1024) -> dict:
    model = segformer.load(name, fp16=fp16)
    cm = ConfusionMatrix(40, ignore_index=0)
    times = []
    for i, (_, img, mask) in enumerate(tqdm(iter_split(split, root), desc=f"{name}/{split}")):
        if limit and i >= limit:
            break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = segformer.predict(model, img, short_side=short_side, crop=crop, overlap=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        cm.update(mask, pred)
    iou = cm.iou()
    per_class = pd.DataFrame({"class_id": range(1, 40), "name": [ID2LABEL[c] for c in range(1, 40)],
                              "iou": iou[1:] * 100}).round(2)
    res = {
        "model": name, "split": split, "short_side": short_side, "crop": crop, "images": len(times), "fp16": fp16,
        "miou": round(cm.miou() * 100, 2), "pixel_acc": round(cm.pixel_accuracy() * 100, 2),
        "sec_per_image_mean": round(sum(times[1:]) / max(1, len(times) - 1), 3),  # skip warm-up
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(name).name if Path(name).exists() else name
    if Path(name).name == "best":
        tag = Path(name).parent.name
    per_class.to_csv(out / f"{tag}_{split}_per_class.csv", index=False)
    (out / f"{tag}_{split}.json").write_text(json.dumps(res, indent=2))
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="b2, b5 or a Hugging Face id / local path")
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", type=Path, default=Path("data/coralscapes"))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_coralscapes"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--short-side", type=int, default=None,
                    help="resize short side first (512 for the half-resolution fine-tuned models)")
    ap.add_argument("--crop", type=int, default=1024)
    a = ap.parse_args()
    for m in a.models:
        print(json.dumps(evaluate(m, a.split, a.root, a.out, a.limit, not a.fp32, a.short_side, a.crop),
                         indent=2))


if __name__ == "__main__":
    main()
