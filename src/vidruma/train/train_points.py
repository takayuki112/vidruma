"""Fine-tune a Coralscapes SegFormer on sparse expert points, mixed with Coralscapes masks.

  uv run python -m vidruma.train.train_points --config configs/b1_kenya_points.yaml

A point only says which cover group is right (e.g. "bleached coral"), not which of the 39 classes.
The loss is therefore -log of the summed probability of all classes in that group. Half of the
micro-batches are Coralscapes crops with full masks, so the other classes are not forgotten.

With ``sources`` and ``leave_out`` in the config, one whole CoralNet source is left out for testing.
With ``target_photos`` > 0, that many photos of the left-out source are added back (label-count experiment).

Splits are whole reef areas. The checkpoint is chosen on the validation area only (macro F1 over
live, bleached, algae and other); test areas and other sources are never looked at here.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from vidruma.data.coralscapes import COVER_GROUP
from vidruma.data.point_images import GROUP_INDEX, IGNORE, PointCrops, build_cache
from vidruma.eval.points import confusion, group_scores, load_points
from vidruma.models.segformer import predict
from vidruma.train.train_seg import CoralscapesTrain, evaluate, load_split

SELECT = ["live_coral", "bleached_coral", "algae", "other"]
CLASS_TO_GROUP = torch.tensor([GROUP_INDEX[COVER_GROUP[i]] for i in range(40)])


def balanced_weights(truth: pd.Series, groups: list[str]) -> torch.Tensor:
    """Per-group weights that give ``groups`` equal total weight and leave their combined weight unchanged."""
    w = torch.ones(len(GROUP_INDEX))
    n = truth.value_counts()
    for g in groups:
        w[GROUP_INDEX[g]] = n[groups].sum() / (len(groups) * n[g])
    return w


def group_point_loss(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """(Weighted) mean -log P(group) over annotated pixels. logits (B, 40, H, W), y (B, H, W) group index."""
    keep = y != IGNORE
    if not keep.any():
        return logits.sum() * 0
    logp = F.log_softmax(logits.permute(0, 2, 3, 1)[keep], dim=1)
    in_group = CLASS_TO_GROUP.to(y.device)[None] == y[keep][:, None]
    nll = -torch.logsumexp(logp.masked_fill(~in_group, float("-inf")), dim=1)
    if weight is None:
        return nll.mean()
    w = weight.to(y.device)[y[keep]]
    return (w * nll).sum() / w.sum()


@torch.inference_mode()
def validate(model, df: pd.DataFrame, root: Path, short: int, crop: int) -> pd.DataFrame:
    model.eval()
    parts = []
    for name, g in df[df["truth"].notna()].groupby("image"):
        with Image.open(root / name) as im:
            mask = predict(model, im.convert("RGB"), short_side=short, crop=crop)
        h, w = mask.shape
        parts.append(g.assign(pred=[COVER_GROUP[c] for c in mask[(g["v"] * h).astype(int), (g["u"] * w).astype(int)]]))
    model.train()
    d = pd.concat(parts)
    return group_scores(confusion(d["truth"], d["pred"]))


def source_points(sid: int, root: Path) -> pd.DataFrame:
    """Cached points of one CoralNet source; builds the image cache on first use."""
    if not (root / "points.parquet").exists():
        build_cache(load_points(Path(f"data/coralnet_annotations/{sid}.csv"), Path(f"data/coralnet/{sid}/manifest.csv")),
                    Path(f"data/eval_images/{sid}"), root)
    return pd.read_parquet(root / "points.parquet").assign(source=sid)


def split_sources(frames: dict[int, pd.DataFrame], rules: dict, leave_out: int) -> pd.DataFrame:
    """Leave-one-source-out: drop ``leave_out`` entirely, hold back whole areas of the others for validation.

    ``rules[sid]`` is None (all training) or {"column": ..., "startswith": ...}.
    """
    if leave_out not in rules:
        raise ValueError(f"leave_out={leave_out} is not one of the sources")
    parts = []
    for sid, rule in rules.items():
        if sid == leave_out:
            continue
        d = frames[sid]
        val = d[rule["column"]].fillna("").str.startswith(rule["startswith"]) if rule else pd.Series(False, d.index)
        if rule and not 0 < val.mean() < 0.5:
            raise ValueError(f"source {sid}: validation rule selects {val.mean():.0%} of points")
        parts.append(d.assign(split=np.where(val, "val", "train"), image=f"{sid}/" + d["image"]))
    return pd.concat(parts, ignore_index=True)


def target_points(d: pd.DataFrame, rule: dict, sid: int, photos: int, seed: int = 0) -> pd.DataFrame:
    """A few labelled photos from a new region: ``photos`` random photos from the training areas
    (nested: the first 25 are also in the first 50), plus its validation areas. Its test areas are dropped."""
    col = d[rule["column"]]
    pool = sorted(d.loc[col.isin(rule["train"]), "image"].unique())
    keep = set(np.random.default_rng(seed).permutation(pool)[:photos])
    if photos > len(pool):
        raise ValueError(f"asked for {photos} photos, only {len(pool)} in the training areas")
    tr, va = d[d["image"].isin(keep)], d[col.isin(rule["val"])]
    return pd.concat([tr.assign(split="train"), va.assign(split="val")]).assign(image=lambda x: f"{sid}/" + x["image"])


def cycle(loader):
    while True:
        yield from loader


def train(cfg: dict) -> dict:
    from transformers import SegformerForSemanticSegmentation

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out, root = Path(cfg["out"]), Path(cfg["cache"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if "sources" in cfg:
        need = [s for s in cfg["sources"] if s != cfg["leave_out"]]
        df = split_sources({s: source_points(s, root / str(s)) for s in need}, cfg["sources"], cfg["leave_out"])
        if cfg.get("target_photos"):
            sid, rule = cfg["leave_out"], cfg["target"]
            df = pd.concat([df, target_points(source_points(sid, root / str(sid)), rule, sid, cfg["target_photos"])],
                           ignore_index=True)
    else:
        df = source_points(cfg["source"], root)
        split = {a: s for s in ("train", "val", "test") for a in cfg["split"][s]}
        if set(df["Region"]) != set(split):
            raise ValueError(f"split does not cover regions exactly: {set(df['Region']) ^ set(split)}")
        df["split"] = df["Region"].map(split)
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    print({s: (g["image"].nunique(), g["truth"].value_counts().to_dict()) for s, g in df.groupby(["source", "split"])}, flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    jitter = tuple(cfg["scale_jitter"])
    kw = {"batch_size": cfg["batch_size"], "shuffle": True, "drop_last": True, "num_workers": cfg["num_workers"],
          "pin_memory": device == "cuda", "persistent_workers": cfg["num_workers"] > 0}
    crops = PointCrops(tr, root, cfg["short_side"], cfg["crop"], jitter)
    if cfg.get("target_photos"):
        # Oversample the new region's photos so they make up ``target_share`` of the point crops.
        new = np.array([n.startswith(f"{cfg['leave_out']}/") for n, *_ in crops.items])
        w = np.where(new, cfg["target_share"] / new.sum(), (1 - cfg["target_share"]) / (~new).sum())
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w), len(crops), replacement=True)
        points = cycle(DataLoader(crops, sampler=sampler, **{**kw, "shuffle": False}))
    else:
        points = cycle(DataLoader(crops, **kw))
    masks = cycle(DataLoader(CoralscapesTrain(load_split("train", cfg["data"], cfg["data_root"]), 0.5,
                                              cfg["crop"], jitter), **kw))
    cs_val = load_split("validation", cfg["data"], cfg["data_root"])

    model = SegformerForSemanticSegmentation.from_pretrained(cfg["init"]).to(device).train()
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]}, {"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                            weight_decay=cfg["weight_decay"])
    total, warm = cfg["max_steps"], min(cfg["warmup_steps"], max(1, cfg["max_steps"] // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, 1 - (s - warm) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and amp == torch.float16)

    balance = cfg.get("balance") or []
    weight = balanced_weights(tr["truth"], balance) if balance else None
    if weight is not None:
        print("point weights", {g: round(float(weight[GROUP_INDEX[g]]), 3) for g in balance}, flush=True)
    stop = min(total, cfg.get("stop_step") or total)  # stop early without changing the LR schedule

    log, best, best_step, t0 = [], -1.0, 0, time.perf_counter()

    def check(step: int, losses: dict) -> None:
        nonlocal best, best_step
        by_source = {k: validate(model, g, root, cfg["short_side"], cfg["crop"]) for k, g in va.groupby("source")}
        f1 = {k: float(v.loc[SELECT, "f1"].fillna(0).mean()) for k, v in by_source.items()}
        pick = [str(k) for k in cfg.get("select_on") or f1]  # sources that choose the checkpoint (default: all)
        score = float(np.mean([v for k, v in f1.items() if str(k) in pick]))
        row = {"step": step, "minutes": round((time.perf_counter() - t0) / 60, 1), **losses, "val_macro_f1": score,
               **{f"{k}_macro_f1": v for k, v in f1.items()},
               **{f"{k}_{g}_{m}": v.loc[g, m] for k, v in by_source.items()
                  for g in SELECT for m in ("recall", "precision")}}
        if step % cfg["coralscapes_every"] == 0 or step == stop:
            row["coralscapes_val_miou"] = evaluate(model, cs_val, {"scale": 0.5, "crop": 512}, cfg["coralscapes_images"])
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print({k: round(float(v), 3) for k, v in row.items()}, flush=True)
        if score > best:
            best, best_step = score, step
            model.save_pretrained(out / "best")

    check(0, {})
    sums = {"points": 0.0, "masks": 0.0}
    for step in range(1, stop + 1):
        opt.zero_grad(set_to_none=True)
        for kind, it in (("points", points), ("masks", masks)) * (cfg["grad_accum"] // 2):
            x, y = (t.to(device, non_blocking=True) for t in next(it))
            with torch.autocast(device_type=device, dtype=amp, enabled=device == "cuda"):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = group_point_loss(logits, y, weight) if kind == "points" else F.cross_entropy(logits, y, ignore_index=0)
            scaler.scale(loss / cfg["grad_accum"]).backward()
            sums[kind] += loss.item() / (cfg["grad_accum"] // 2)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % cfg["eval_every"] == 0 or step == stop:
            check(step, {f"loss_{k}": v / cfg["eval_every"] for k, v in sums.items()})
            sums = dict.fromkeys(sums, 0.0)
    if cfg.get("save_last"):
        model.save_pretrained(out / "last")
    res = {"best_val_macro_f1": round(best, 4), "best_step": best_step, "steps": stop,
           "minutes": round((time.perf_counter() - t0) / 60, 1),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. --set max_steps=20 out=outputs/train/smoke")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"unknown config key: {k}")
        cfg[k] = yaml.safe_load(v)
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
