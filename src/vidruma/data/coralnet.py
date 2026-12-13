"""Polite, resumable crawler for public CoralNet sources.

Adapted from ReefNet's coralnet_crawler (https://github.com/ReefNet-Project/coralnet_crawler,
CC BY 4.0, by Yahia Battach et al.) and rewritten for resumability, rate limiting and sharded output.

How it works, per source:
  1. Enumerate the source's "browse images" pages (20 image ids per page). Each finished page is
     appended to ``pages.jsonl``, so a restart continues from the next unfinished page.
  2. For each image id not yet in ``manifest.csv``: fetch its CoralNet view page (for metadata and a
     signed S3 link), then download the full-resolution file from S3.
  3. Images are written atomically into ``staging/shard-NNNNN/``. When a staging shard reaches the
     target size it is packed into ``shards/<source>-shard-NNNNN.tar`` and optionally moved to a
     remote with rclone. The manifest records which shard holds each image.

Politeness: one global rate limit for coralnet.ucsd.edu (default 1 request/s across all workers),
at most 2-3 workers, exponential backoff with jitter on errors, a descriptive User-Agent with a
contact email, and an immediate stop on HTTP 429/403 or anything that looks like a block.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from PIL import Image

log = logging.getLogger("vidruma.coralnet")

BASE = "https://coralnet.ucsd.edu"
MANIFEST_FIELDS = [
    "image_id", "filename", "source", "width", "height", "bytes", "sha256", "shard",
    "date", "aux1", "aux2", "aux3", "aux4", "aux5", "upload_date", "browse_page",
]
STOP_STATUSES = {403, 429}


class BlockedError(RuntimeError):
    """CoralNet signalled we should back off (429/403/captcha). The whole crawl stops."""


# --------------------------------------------------------------------------- HTTP


class RateLimiter:
    """Global minimum interval between requests, shared by all threads."""

    def __init__(self, per_second: float):
        self.interval = 1.0 / per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            time.sleep(delay)


def user_agent(contact_email: str) -> str:
    return f"vidruma-crawler/0.1 (+https://github.com/takayuki112/vidruma; research; contact: {contact_email})"


class Http:
    def __init__(self, contact_email: str, rate: float, retries: int = 6, timeout: float = 60):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent(contact_email)
        self.coralnet_limiter = RateLimiter(rate)
        self.retries = retries
        self.timeout = timeout
        self.stop = threading.Event()
        self.n_coralnet = 0
        self._count_lock = threading.Lock()

    def get(self, url: str, *, coralnet: bool) -> requests.Response:
        for attempt in range(self.retries):
            if self.stop.is_set():
                raise BlockedError("crawl stopped")
            if coralnet:
                self.coralnet_limiter.wait()
                with self._count_lock:
                    self.n_coralnet += 1
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                self._backoff(attempt, f"{type(e).__name__} on {short(url)}")
                continue
            if r.status_code in STOP_STATUSES and coralnet:
                self.stop.set()
                raise BlockedError(f"HTTP {r.status_code} from CoralNet on {short(url)}; stopping")
            if r.status_code == 200:
                if coralnet and looks_blocked(r.text):
                    self.stop.set()
                    raise BlockedError(f"block/captcha page on {short(url)}; stopping")
                return r
            if r.status_code == 404:
                r.raise_for_status()
            self._backoff(attempt, f"HTTP {r.status_code} on {short(url)}")
        raise RuntimeError(f"giving up after {self.retries} attempts: {short(url)}")

    def _backoff(self, attempt: int, why: str) -> None:
        delay = min(300, 2 ** (attempt + 1)) * (0.5 + random.random())
        log.warning("%s; retry %d/%d in %.0fs", why, attempt + 1, self.retries, delay)
        if self.stop.wait(delay):
            raise BlockedError("crawl stopped")


def short(url: str) -> str:
    return url.split("?")[0]


def looks_blocked(html: str) -> bool:
    head = html[:5000].lower()
    return any(k in head for k in ("captcha", "too many requests", "access denied", "rate limit"))


# --------------------------------------------------------------------------- parsing


def parse_browse_page(html: str) -> tuple[list[int], bool]:
    """Return (image ids on this page, whether a next page exists)."""
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", id="content-container") or soup
    ids: list[int] = []
    for a in container.find_all("a", href=True):
        m = re.fullmatch(r"/image/(\d+)/view/", a["href"])
        if m and int(m.group(1)) not in ids:
            ids.append(int(m.group(1)))
    # CoralNet: <span>Page 1 of 389</span> <a href="?page=2" title="Next page"> &gt; </a>
    has_next = any(
        re.search(r"[?&]page=\d+", a["href"])
        and "next" in (a.get("title", "") + " " + a.get_text(" ", strip=True)).lower()
        for a in container.find_all("a", href=True)
    )
    m = re.search(r"Page\s+(\d+)\s+of\s+(\d+)", container.get_text(" ", strip=True))
    if m:
        has_next = has_next or int(m.group(1)) < int(m.group(2))
    return ids, has_next


def parse_image_page(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    box = soup.find("div", id="original_image_container")
    img = box.find("img") if box else None
    if not img or not img.get("src"):
        raise ValueError("no original image link on page")
    info: dict = {"url": img["src"]}
    for li in soup.select("div.details li"):
        text = li.get_text(" ", strip=True)
        if text.startswith("Name:"):
            info["name"] = text.split(":", 1)[1].strip()
        elif text.startswith("Full resolution:"):
            m = re.search(r"(\d+)\s*x\s*(\d+)", text)
            if m:
                info["page_width"], info["page_height"] = int(m.group(1)), int(m.group(2))
        elif text.startswith("Upload date:"):
            info["upload_date"] = text.split(":", 1)[1].strip()
    table = soup.find("table", class_="detail_table")
    if table:
        rows = table.find_all("tr")
        if len(rows) >= 2:
            keys = [th.get_text(strip=True).lower() for th in rows[0].find_all("th")]
            vals = [td.get_text(strip=True) for td in rows[1].find_all("td")]
            for k, v in zip(keys, vals):
                if k in ("date", "aux1", "aux2", "aux3", "aux4", "aux5"):
                    info[k] = "" if v == "-" else v
    return info


def safe_filename(image_id: int, name: str | None, url: str) -> str:
    ext = Path(short(url)).suffix.lower() or ".jpg"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem if name else "")[:120]
    return f"{image_id}_{stem}{ext}" if stem else f"{image_id}{ext}"


# --------------------------------------------------------------------------- uploads


class Uploader:
    """Background rclone uploader so crawling never waits on (slower) uploads.

    Sealed shards are uploaded one at a time, then marked ``.uploaded`` and deleted locally
    (unless ``keep_local``). If more than ``max_pending_bytes`` of shards are waiting, crawling
    pauses until the backlog drains, so the local disk cannot fill up.
    """

    def __init__(self, remote: str, keep_local: bool = False, max_pending_bytes: float = 10e9,
                 extra_args: tuple[str, ...] = ("--drive-chunk-size", "64M")):
        import queue

        self.remote = remote.rstrip("/")
        self.keep_local = keep_local
        self.max_pending = max_pending_bytes
        self.extra_args = list(extra_args)
        self.q: queue.Queue = queue.Queue()
        self.pending = 0
        self.cond = threading.Condition()
        self.queued: set[Path] = set()
        self.thread = threading.Thread(target=self._run, name="uploader", daemon=True)
        self.thread.start()

    def submit_shard(self, tar: Path, sid: int) -> None:
        with self.cond:
            if tar in self.queued:
                return
            self.queued.add(tar)
            self.pending += tar.stat().st_size
        self.q.put(("shard", tar, f"{self.remote}/{sid}/shards/"))

    def submit_file(self, path: Path, sid: int) -> None:
        self.q.put(("file", path, f"{self.remote}/{sid}/"))

    def wait_for_room(self, stop: threading.Event) -> None:
        with self.cond:
            while self.pending > self.max_pending and not stop.is_set():
                log.info("upload backlog %.1f GB > %.1f GB; pausing downloads", self.pending / 1e9, self.max_pending / 1e9)
                self.cond.wait(60)

    def drain(self) -> None:
        self.q.join()

    def _rclone(self, src: Path, dest: str) -> subprocess.CompletedProcess:
        cmd = ["rclone", "copy", str(src), dest, "--checksum", "--retries", "5", *self.extra_args]
        return subprocess.run(cmd, check=False, capture_output=True, text=True)

    def _run(self) -> None:
        while True:
            kind, path, dest = self.q.get()
            try:
                if kind == "file":
                    if path.exists():
                        self._rclone(path, dest)
                    continue
                for attempt in range(1, 1000):
                    t0 = time.monotonic()
                    res = self._rclone(path, dest)
                    if res.returncode == 0:
                        break
                    log.error("upload of %s failed (attempt %d), retrying in 5 min: %s",
                              path.name, attempt, res.stderr[-300:])
                    time.sleep(300)
                size = path.stat().st_size
                path.with_suffix(".uploaded").touch()
                if not self.keep_local:
                    path.unlink()
                    path.with_suffix(".tar.ok").unlink(missing_ok=True)
                log.info("uploaded %s -> %s (%.0f MB at %.2f MB/s)", path.name, dest, size / 1e6,
                         size / 1e6 / max(1e-6, time.monotonic() - t0))
                with self.cond:
                    self.pending -= size
                    self.queued.discard(path)
                    self.cond.notify_all()
            except Exception:
                log.exception("uploader error on %s", path)
            finally:
                self.q.task_done()


# --------------------------------------------------------------------------- per-source state


@dataclass
class Stats:
    images: int = 0
    bytes: int = 0
    failed: int = 0
    t0: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, nbytes: int) -> None:
        with self.lock:
            self.images += 1
            self.bytes += nbytes

    def summary(self) -> dict:
        dt = max(1e-6, time.monotonic() - self.t0)
        return {
            "images": self.images,
            "failed": self.failed,
            "total_mb": round(self.bytes / 1e6, 1),
            "avg_image_mb": round(self.bytes / 1e6 / max(1, self.images), 2),
            "elapsed_s": round(dt, 1),
            "images_per_hour": round(self.images / dt * 3600),
            "mb_per_s": round(self.bytes / 1e6 / dt, 2),
        }


class SourceCrawler:
    def __init__(self, source_id: int, root: Path, http: Http, *, shard_bytes: int,
                 uploader: Uploader | None = None):
        self.sid = source_id
        self.dir = root / str(source_id)
        self.http = http
        self.shard_bytes = shard_bytes
        self.uploader = uploader
        self.pages_path = self.dir / "pages.jsonl"
        self.manifest_path = self.dir / "manifest.csv"
        self.staging = self.dir / "staging"
        self.shards = self.dir / "shards"
        for p in (self.dir, self.staging, self.shards):
            p.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.done_ids = self._load_manifest_ids()
        self._recover_staging()
        self.shard_idx, self.shard_size = self._current_shard()
        self.stats = Stats()
        if self.uploader:  # shards sealed in an earlier run but never uploaded
            for tar in sorted(self.shards.glob("*.tar")):
                if tar.with_suffix(".tar.ok").exists() and not tar.with_suffix(".uploaded").exists():
                    log.info("[%s] queueing earlier shard %s for upload", self.sid, tar.name)
                    self.uploader.submit_shard(tar, self.sid)

    # ---- enumeration (resumable per page)

    def load_pages(self) -> tuple[dict[int, list[int]], bool]:
        pages: dict[int, list[int]] = {}
        complete = False
        if self.pages_path.exists():
            for line in self.pages_path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("complete"):
                    complete = True
                else:
                    pages[rec["page"]] = rec["ids"]
        return pages, complete

    def enumerate_ids(self, need: int | None) -> list[int]:
        pages, complete = self.load_pages()
        page = max(pages, default=0) + 1
        while not complete and (need is None or sum(map(len, pages.values())) < need):
            url = f"{BASE}/source/{self.sid}/browse/images/?page={page}"
            html = self.http.get(url, coralnet=True).text
            ids, has_next = parse_browse_page(html)
            with self.pages_path.open("a") as f:
                f.write(json.dumps({"page": page, "ids": ids}) + "\n")
                if not ids or not has_next:
                    f.write(json.dumps({"complete": True}) + "\n")
                    complete = True
            pages[page] = ids
            log.info("[%s] browse page %d: %d ids%s", self.sid, page, len(ids),
                     " (last page)" if complete else "")
            page += 1
        ordered = [(p, i) for p in sorted(pages) for i in pages[p]]
        self.page_of = {i: p for p, i in ordered}
        return [i for _, i in ordered]

    # ---- manifest / staging / shards

    def _load_manifest_ids(self) -> set[int]:
        if not self.manifest_path.exists():
            with self.manifest_path.open("w", newline="") as f:
                csv.DictWriter(f, MANIFEST_FIELDS).writeheader()
            return set()
        with self.manifest_path.open(newline="") as f:
            return {int(r["image_id"]) for r in csv.DictReader(f)}

    def _recover_staging(self) -> None:
        """Drop partial files and staged files that never reached the manifest."""
        for p in self.staging.rglob("*"):
            if p.is_file() and (p.suffix == ".part" or int(p.name.split("_")[0].split(".")[0]) not in self.done_ids):
                p.unlink()
        # A staging shard whose tar was fully written but not cleaned up: finish the job.
        for d in sorted(self.staging.iterdir()):
            tar = self.shards / f"{self.sid}-{d.name}.tar"
            if tar.exists() and tar.with_suffix(".tar.ok").exists():
                shutil.rmtree(d)

    def _current_shard(self) -> tuple[int, int]:
        existing = [int(p.name.split("-")[-1]) for p in self.staging.iterdir() if p.is_dir()]
        sealed = [int(p.stem.split("-")[-1]) for p in self.shards.glob("*.tar")]
        sealed += [int(p.name.split("-")[-1].split(".")[0]) for p in self.shards.glob("*.uploaded")]
        if existing:
            idx = max(existing)
            size = sum(f.stat().st_size for f in (self.staging / f"shard-{idx:05d}").iterdir())
            return idx, size
        return (max(sealed) + 1 if sealed else 0), 0

    def _shard_dir(self) -> Path:
        d = self.staging / f"shard-{self.shard_idx:05d}"
        d.mkdir(exist_ok=True)
        return d

    def _store(self, image_id: int, filename: str, data: bytes, row: dict) -> None:
        with self.lock:
            d = self._shard_dir()
            part = d / (filename + ".part")
            part.write_bytes(data)
            part.rename(d / filename)
            row["shard"] = f"{self.sid}-shard-{self.shard_idx:05d}.tar"
            with self.manifest_path.open("a", newline="") as f:
                csv.DictWriter(f, MANIFEST_FIELDS).writerow(row)
                f.flush()
                os.fsync(f.fileno())
            self.done_ids.add(image_id)
            self.shard_size += len(data)
            if self.shard_size >= self.shard_bytes:
                self._seal()

    def _seal(self) -> None:
        d = self.staging / f"shard-{self.shard_idx:05d}"
        if not d.exists() or not any(d.iterdir()):
            return
        tar = self.shards / f"{self.sid}-shard-{self.shard_idx:05d}.tar"
        with tarfile.open(tar, "w") as tf:
            for p in sorted(d.iterdir()):
                tf.add(p, arcname=p.name)
        tar.with_suffix(".tar.ok").touch()
        shutil.rmtree(d)
        log.info("[%s] sealed %s (%.0f MB)", self.sid, tar.name, tar.stat().st_size / 1e6)
        self.shard_idx += 1
        self.shard_size = 0
        if self.uploader:
            self.uploader.submit_shard(tar, self.sid)
            self.uploader.submit_file(self.manifest_path, self.sid)

    def finish(self, final: bool) -> None:
        """Seal the open shard only when the source is complete, then sync manifest/state."""
        with self.lock:
            if final:
                self._seal()
        if self.uploader:
            for name in ("manifest.csv", "pages.jsonl", "stats.json"):
                self.uploader.submit_file(self.dir / name, self.sid)

    # ---- downloading

    def fetch_one(self, image_id: int) -> None:
        if image_id in self.done_ids or self.http.stop.is_set():
            return
        if self.uploader:
            self.uploader.wait_for_room(self.http.stop)
        try:
            page = self.http.get(f"{BASE}/image/{image_id}/view/", coralnet=True).text
            info = parse_image_page(page)
            data = self.http.get(info["url"], coralnet=False).content
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
        except BlockedError:
            raise
        except Exception as e:
            with self.stats.lock:
                self.stats.failed += 1
                failing = self.stats.failed >= 20 and self.stats.failed > self.stats.images
            log.error("[%s] image %d failed: %s", self.sid, image_id, e)
            if failing:
                self.http.stop.set()
                raise BlockedError("more failures than successes; stopping to investigate") from e
            return
        filename = safe_filename(image_id, info.get("name"), info["url"])
        row = {
            "image_id": image_id, "filename": filename, "source": self.sid,
            "width": width, "height": height, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "date": info.get("date", ""), "upload_date": info.get("upload_date", ""),
            "browse_page": self.page_of.get(image_id, ""),
            **{f"aux{i}": info.get(f"aux{i}", "") for i in range(1, 6)},
        }
        self._store(image_id, filename, data, row)
        self.stats.add(len(data))

    retry_pause = 120  # seconds before re-trying failed images

    def _fetch_all(self, ids: list[int], workers: int, log_every: int) -> BlockedError | None:
        blocked: BlockedError | None = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.fetch_one, i) for i in ids]
            for n, fut in enumerate(futures, 1):
                try:
                    fut.result()
                except BlockedError as e:
                    blocked = blocked or e
                if n % log_every == 0 or n == len(futures):
                    log.info("[%s] %d/%d  %s", self.sid, n, len(futures), self.stats.summary())
        return blocked

    def run(self, max_images: int | None, workers: int, log_every: int = 25) -> dict:
        all_ids = self.enumerate_ids(need=None if max_images is None else len(self.done_ids) + max_images)
        todo = [i for i in all_ids if i not in self.done_ids]
        if max_images is not None:
            todo = todo[:max_images]
        log.info("[%s] %d ids known, %d already downloaded, %d to fetch",
                 self.sid, len(all_ids), len(self.done_ids), len(todo))
        _, complete = self.load_pages()
        blocked = self._fetch_all(todo, workers, log_every)
        # Images that failed (e.g. during a network drop-out) get up to two more passes, after a pause.
        for attempt in (1, 2):
            missing = [i for i in todo if i not in self.done_ids]
            if blocked or not missing:
                break
            log.info("[%s] retry pass %d for %d failed images in %ds", self.sid, attempt, len(missing),
                     self.retry_pause)
            if self.http.stop.wait(self.retry_pause):
                break
            blocked = self._fetch_all(missing, workers, log_every)
        final = complete and not blocked and all(i in self.done_ids for i in all_ids)
        if not final and not blocked and max_images is None:
            log.warning("[%s] still missing %d images; re-run later to fetch them", self.sid,
                        sum(i not in self.done_ids for i in all_ids))
        stats = {"source": self.sid, "complete": final, **self.stats.summary(),
                 "coralnet_requests": self.http.n_coralnet}
        (self.dir / "stats.json").write_text(json.dumps(stats, indent=2))
        self.finish(final)
        if blocked:
            raise blocked
        return stats


def load_contact_email(env_file: Path = Path(".env")) -> str:
    """Read VIDRUMA_CONTACT_EMAIL from the environment or a local (git-ignored) .env file."""
    email = os.environ.get("VIDRUMA_CONTACT_EMAIL", "")
    if not email and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("VIDRUMA_CONTACT_EMAIL="):
                email = line.split("=", 1)[1].strip().strip("'\"")
    if "@" not in email:
        raise SystemExit("Set VIDRUMA_CONTACT_EMAIL in .env (git-ignored) so CoralNet admins can reach you.")
    return email
