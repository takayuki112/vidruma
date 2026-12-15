"""Fetch only the annotated images of crawled CoralNet sources, for point-level evaluation.

  uv run python scripts/fetch_annotated.py 6447 4963 6712 8436 --remote gdrive:reef-ml/coralnet

Reads from local shards when present, otherwise reads single images out of the tar shards on the
remote by byte range (nothing is requested from CoralNet). Every file is checked against the
manifest's SHA-256. Writes data/eval_images/<source>/<filename>. Safe to re-run.
"""

import argparse
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from vidruma.eval.points import match_images

HEADER = 1536  # per member: 512 B pax header + 512 B pax data (float mtime) + 512 B file header


def add_offsets(manifest: pd.DataFrame) -> pd.DataFrame:
    """Byte offset of each image inside its shard (members are written in filename order)."""
    m = manifest.sort_values(["shard", "filename"]).copy()
    padded = (m["bytes"] + 511) // 512 * 512 + HEADER
    m["offset"] = padded.groupby(m["shard"]).cumsum() - padded + HEADER
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=int)
    ap.add_argument("--remote", default="gdrive:reef-ml/coralnet")
    ap.add_argument("--out", type=Path, default=Path("data/eval_images"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    server = subprocess.Popen(["rclone", "serve", "http", a.remote, "--read-only",
                               "--addr", f"127.0.0.1:{a.port}"], stderr=subprocess.DEVNULL)
    time.sleep(5)

    def fetch(job) -> bool:
        sid, r = job
        dest = a.out / str(sid) / r.filename
        if dest.exists():
            return True
        local = Path("data/coralnet") / str(sid) / "shards" / r.shard
        for attempt in range(5):
            try:
                if local.exists():
                    with local.open("rb") as f:
                        f.seek(r.offset)
                        data = f.read(r.bytes)
                else:
                    resp = requests.get(f"http://127.0.0.1:{a.port}/{sid}/shards/{r.shard}", timeout=180,
                                        headers={"Range": f"bytes={r.offset}-{r.offset + r.bytes - 1}"})
                    data = resp.content if resp.status_code == 206 else b""
                if hashlib.sha256(data).hexdigest() == r.sha256:
                    part = dest.with_name(dest.name + ".part")
                    part.write_bytes(data)
                    part.rename(dest)
                    return True
            except (OSError, requests.RequestException):
                pass
            time.sleep(2 ** (attempt + 1))
        print(f"FAILED {sid} {r.filename}", flush=True)
        return False

    failed = 0
    try:
        for sid in a.sources:
            (a.out / str(sid)).mkdir(parents=True, exist_ok=True)
            man = add_offsets(pd.read_csv(f"data/coralnet/{sid}/manifest.csv"))
            ann = pd.read_csv(f"data/coralnet_annotations/{sid}.csv")
            need = set(match_images(ann["Name"].unique(), man)["filename"])
            jobs = [(sid, r) for r in man[man["filename"].isin(need)].itertuples()]
            with ThreadPoolExecutor(4) as pool:
                ok = 0
                for n, good in enumerate(pool.map(fetch, jobs), 1):
                    ok += good
                    if n % 100 == 0 or n == len(jobs):
                        print(f"[{sid}] {n}/{len(jobs)} ok={ok} {time.strftime('%H:%M:%S')}", flush=True)
            failed += len(jobs) - ok
    finally:
        server.terminate()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
