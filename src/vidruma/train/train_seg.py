"""Fine-tune a small SegFormer (B0/B1) on Coralscapes within 4 GB of VRAM.

  # local sanity run (RTX A500, 4 GB)
  uv run python -m vidruma.train.train_seg --config configs/segformer_b1_coralscapes.yaml --max-steps 200
  # full run (Kaggle/Colab): same config, defaults from the YAML
  python -m vidruma.train.train_seg --config configs/segformer_b1_coralscapes.yaml --data hf

Memory budget: images are downscaled by ``scale`` (0.5 -> 512x1024), random-crop ``crop`` px,
batch ``batch_size`` with ``grad_accum`` steps, bf16/fp16 autocast. Label 0 (unlabelled) is ignored.
Saves the best checkpoint (validation mIoU) with ``save_pretrained`` so ``segformer.load(path)`` works.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation

from vidruma.data.coralscapes import HF_REPO, ID2LABEL
from vidruma.eval.metrics import ConfusionMatrix
from vidruma.models.segformer import MEAN, STD, predict

DEFAULTS = {
    "backbone": "nvidia/mit-b1", "data": "local", "data_root": "data/coralscapes",
    "scale": 0.5, "crop": 512, "scale_jitter": [0.75, 1.5], "batch_size": 2, "grad_accum": 4,
    "lr": 6e-5, "head_lr_mult": 10.0, "weight_decay": 0.01, "max_steps": 20000, "warmup_steps": 500,
    "eval_every": 1000, "eval_images": 166, "num_workers": 2, "seed": 0,
    "out": "outputs/train/segformer_b1_coralscapes",
}


# --------------------------------------------------------------------------- data


def load_split(split: str, data: str, root: str):
    """Return a datasets.Dataset with 'image' and 'label' columns (decoded lazily)."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    if data == "hf":
        ds = load_dataset(HF_REPO, split=split)
    else:
        files = sorted(str(p) for p in (Path(root) / "data").glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no {split} parquet in {root}/data (use --data hf on Kaggle/Colab)")
        ds = load_dataset("parquet", data_files={split: files}, split=split)
    return ds.cast_column("image", HFImage(decode=False)).cast_column("label", HFImage(decode=False))


def _open(rec) -> Image.Image:
    return Image.open(io.BytesIO(rec["bytes"])) if isinstance(rec, dict) else rec


class CoralscapesTrain(Dataset):
    def __init__(self, hf_ds, scale: float, crop: int, jitter: tuple[float, float]):
        self.ds, self.scale, self.crop, self.jitter = hf_ds, scale, crop, jitter

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        r = self.ds[i]
        img, lab = _open(r["image"]).convert("RGB"), _open(r["label"])
        s = self.scale * random.uniform(*self.jitter)
        w, h = img.size
        nw, nh = max(self.crop, round(w * s)), max(self.crop, round(h * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        lab = lab.resize((nw, nh), Image.NEAREST)
        x0, y0 = random.randint(0, nw - self.crop), random.randint(0, nh - self.crop)
        box = (x0, y0, x0 + self.crop, y0 + self.crop)
        img, lab = img.crop(box), lab.crop(box)
        if random.random() < 0.5:
            img, lab = img.transpose(Image.FLIP_LEFT_RIGHT), lab.transpose(Image.FLIP_LEFT_RIGHT)
        x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255
        x = (x - MEAN[0]) / STD[0]
        y = torch.from_numpy(np.asarray(lab, dtype=np.int64))
        return x, y


# --------------------------------------------------------------------------- train


def build_model(backbone: str) -> SegformerForSemanticSegmentation:
    id2label = {0: "unlabelled", **ID2LABEL}
    return SegformerForSemanticSegmentation.from_pretrained(
        backbone, num_labels=40, id2label=id2label, label2id={v: k for k, v in id2label.items()},
        semantic_loss_ignore_index=0, ignore_mismatched_sizes=True,
    )


@torch.inference_mode()
def evaluate(model, val_ds, cfg, limit: int | None) -> float:
    model.eval()
    cm = ConfusionMatrix(40, ignore_index=0)
    n = len(val_ds) if limit is None else min(limit, len(val_ds))
    for i in range(n):
        r = val_ds[i]
        img, lab = _open(r["image"]).convert("RGB"), np.asarray(_open(r["label"]))
        w, h = img.size
        small = img.resize((round(w * cfg["scale"]), round(h * cfg["scale"])), Image.BILINEAR)
        pred = predict(model, small, short_side=None, crop=cfg["crop"], overlap=False)
        pred = np.asarray(Image.fromarray(pred).resize((w, h), Image.NEAREST))
        cm.update(lab, pred)
    model.train()
    return cm.miou()


def train(cfg: dict) -> dict:
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = device == "cuda" and amp_dtype == torch.float16

    train_ds = CoralscapesTrain(load_split("train", cfg["data"], cfg["data_root"]), cfg["scale"], cfg["crop"],
                                tuple(cfg["scale_jitter"]))
    val_ds = load_split("validation", cfg["data"], cfg["data_root"])
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["num_workers"], pin_memory=device == "cuda",
                        persistent_workers=cfg["num_workers"] > 0)

    model = build_model(cfg["backbone"]).to(device).train()
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]},
                             {"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                            weight_decay=cfg["weight_decay"])
    total, warm = cfg["max_steps"], cfg["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, 1 - (s - warm) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    log_f = (out / "log.csv").open("a")
    if log_f.tell() == 0:
        log_f.write("step,loss,lr,imgs_per_s,val_miou,peak_vram_gb\n")
    best, step, t0, seen, running = -1.0, 0, time.perf_counter(), 0, 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    while step < total:
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg["grad_accum"]):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, y, ignore_index=0) / cfg["grad_accum"]
            scaler.scale(loss).backward()
            running += loss.item()
            seen += x.shape[0]
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        last = step == total
        if step % 50 == 0 or last:
            ips = seen / (time.perf_counter() - t0)
            vram = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
            print(f"step {step}/{total} loss {running / 50:.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{ips:.1f} img/s vram {vram:.2f} GB", flush=True)
            log_f.write(f"{step},{running / 50:.4f},{sched.get_last_lr()[0]:.3e},{ips:.2f},,{vram:.2f}\n")
            log_f.flush()
            running = 0.0
        if step % cfg["eval_every"] == 0 or last:
            miou = evaluate(model, val_ds, cfg, cfg["eval_images"])
            print(f"step {step}: val mIoU {100 * miou:.2f} (on {cfg['eval_images']} images)", flush=True)
            log_f.write(f"{step},,,,{miou:.4f},\n")
            log_f.flush()
            if miou > best:
                best = miou
                model.save_pretrained(out / "best")
    log_f.close()
    res = {"best_val_miou": round(100 * best, 2), "steps": step,
           "minutes": round((time.perf_counter() - t0) / 60, 1),
           "imgs_per_s": round(seen / (time.perf_counter() - t0), 2),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "amp": str(amp_dtype)}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. --set lr=1e-4 crop=384")
    for k in ("data", "out", "backbone"):
        ap.add_argument(f"--{k}")
    for k in ("max_steps", "eval_every", "eval_images", "batch_size", "grad_accum", "num_workers"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, type=int)
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    if a.config:
        cfg.update(yaml.safe_load(a.config.read_text()) or {})
    for k in ("data", "out", "backbone", "max_steps", "eval_every", "eval_images", "batch_size",
              "grad_accum", "num_workers"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    if cfg["max_steps"] < cfg["warmup_steps"]:
        cfg["warmup_steps"] = max(1, cfg["max_steps"] // 10)
    if not math.isfinite(cfg["lr"]):
        raise SystemExit("bad lr")
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
