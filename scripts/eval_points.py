"""Compare segmentation models with CoralNet expert points on the held-out Indian Ocean sources.

  uv run python scripts/eval_points.py 6447 4963 6712 8436

Needs scripts/fetch_annotated.py to have run. Predictions are cached per source and model in
outputs/eval_points/, so re-running only recomputes the tables.

Fine-tuned checkpoints are passed as name=path (512 px). --regions limits scoring to the test areas:
  uv run python scripts/eval_points.py 4963 --models b1 b1kenya=outputs/train/b1_kenya_points/best \\
      --regions "Watamu-Round Reef" "Shimoni-Wasini" --tag kenya_test
"""

import argparse
import ctypes
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from vidruma.data.coralscapes import COVER_GROUP, GROUPS
from vidruma.eval.points import confusion, group_scores, image_cover, load_points, sample_points
from vidruma.models import segformer

MODELS = {  # name: (checkpoint, short side, window)
    "b1": ("outputs/train/segformer_b1_coralscapes/best", 512, 512),
    "b2": ("b2", 1024, 1024),
    "b5": ("b5", 1024, 1024),
}
CHUNK = 100  # photos per worker process
NAMES = {6447: "Chagos 2015", 4963: "Kenya 2024", 6712: "Seychelles", 8436: "Mauritius", 6625: "Oman 2024"}


def _release_memory() -> None:
    """Return freed image buffers to the OS; glibc otherwise keeps them and the process grows by GBs."""
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _predict_chunk(sid: int, spec: tuple, pts: pd.DataFrame) -> pd.DataFrame:
    ckpt, short, crop = spec
    model = segformer.load(ckpt)
    pts = pts.sort_values("filename", kind="stable").reset_index(drop=True)
    pred = np.zeros(len(pts), np.uint8)
    for n, (fn, g) in enumerate(pts.groupby("filename")):
        with Image.open(Path("data/eval_images") / str(sid) / fn) as img:
            cls = sample_points(lambda im: segformer.predict(model, im, short_side=None, crop=crop),
                                img, g["Row"].to_numpy(), g["Column"].to_numpy(), short)
        pred[g.index] = cls
        if n % 10 == 9:
            _release_memory()
    return pts.assign(pred_class=pred)


def predict_points(sid: int, name: str, pts: pd.DataFrame, out: Path) -> pd.DataFrame:
    cache = out / f"{sid}_{name}.parquet"
    if not cache.exists():
        files = sorted(pts["filename"].unique())
        chunks = [pts[pts["filename"].isin(files[i:i + CHUNK])] for i in range(0, len(files), CHUNK)]
        # A fresh process per chunk bounds memory and keeps one bad photo from losing a long run.
        with ProcessPoolExecutor(1, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            jobs = [pool.submit(_predict_chunk, sid, MODELS[name], c) for c in chunks]
            parts = [j.result() for j in tqdm(jobs, desc=f"{sid}/{name}")]
        pd.concat(parts).to_parquet(cache)
    df = pd.read_parquet(cache)
    df["pred"] = df["pred_class"].map(COVER_GROUP)
    return df


def bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """95% CI of the mean, resampling whole clusters (dive sites where known, otherwise images)."""
    g = pd.DataFrame({"v": values, "c": clusters}).groupby("c")["v"].agg(["sum", "size"]).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    means = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [round(float(q), 1) for q in np.percentile(means, [2.5, 97.5])]


def summarise(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    scored = df[df["truth"].notna()]
    conf = confusion(scored["truth"], scored["pred"])
    cov = image_cover(df)
    has_site = "Site" in df and df["Site"].notna().any()
    unit = df["Site"].fillna(df["filename"]) if has_site else df["filename"]
    site = unit.groupby(df["Name"]).first().reindex(cov.index).to_numpy()
    benthic = scored[scored["truth"].isin(GROUPS)]
    res = {"images": len(cov), "points_scored": len(scored), "clusters": len(set(site)),
           "cluster_unit": "site" if has_site else "image",
           "benthic_accuracy": round(100 * (benthic["truth"] == benthic["pred"]).mean(), 1),
           "unk_points_pct": round(100 * df["truth"].isna().mean(), 1), "cover": {}}
    for g in ("any_coral", *GROUPS):
        t, p = cov[("truth", g)], cov[("pred", g)]
        res["cover"][g] = {"expert": round(t.mean(), 1), "model": round(p.mean(), 1),
                           "bias": round((p - t).mean(), 1), "bias_ci95": bootstrap_ci((p - t).to_numpy(), site),
                           "mae": round((p - t).abs().mean(), 1),
                           "r": round(t.corr(p), 2) if t.std() > 0 and p.std() > 0 else None}
    for who in ("truth", "pred"):
        b, live = (benthic[who] == "bleached_coral").sum(), (benthic[who] == "live_coral").sum()
        res[f"bleached_share_of_coral_{who}"] = round(100 * b / max(1, b + live), 1)
    return res, conf, group_scores(conf)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=int)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_points"))
    ap.add_argument("--regions", nargs="+", help="score only photos from these values of the Region column")
    ap.add_argument("--tag", default="", help="suffix for the output tables")
    a = ap.parse_args()
    for m in [m for m in a.models if "=" in m]:
        MODELS[m.split("=", 1)[0]] = (m.split("=", 1)[1], 512, 512)
    a.models = [m.split("=", 1)[0] for m in a.models]
    if unknown := set(a.models) - set(MODELS):
        ap.error(f"unknown models: {sorted(unknown)}")
    tag = f"_{a.tag}" if a.tag else ""
    a.out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for sid in a.sources:
        pts = load_points(Path(f"data/coralnet_annotations/{sid}.csv"), Path(f"data/coralnet/{sid}/manifest.csv"))
        for name in a.models:
            t0 = time.perf_counter()
            df = predict_points(sid, name, pts, a.out)
            if a.regions:
                df = df[df["Region"].isin(a.regions)]
            res, conf, scores = summarise(df)
            allres[f"{sid}_{name}"] = res
            print(f"\n=== {NAMES.get(sid, sid)} / {name}  ({time.perf_counter() - t0:.0f}s)")
            print(json.dumps({k: v for k, v in res.items() if k != "cover"}))
            print(pd.DataFrame(res["cover"]).T.to_string())
            print((scores * [1, 100, 100, 100]).round(1).to_string())
            print("rows = expert, columns = model\n" + conf.to_string(), flush=True)
            conf.to_csv(a.out / f"{sid}_{name}{tag}_confusion.csv")
            scores.to_csv(a.out / f"{sid}_{name}{tag}_scores.csv")
    (a.out / f"summary{tag}.json").write_text(json.dumps(allres, indent=2))


if __name__ == "__main__":
    main()
