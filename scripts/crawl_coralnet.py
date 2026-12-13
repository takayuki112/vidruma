"""Crawl public CoralNet sources into tar shards + manifest CSVs.

Examples:
  # test run: 50 images from Maldives_2021
  uv run python scripts/crawl_coralnet.py 2795 --max-images 50

  # held-out Indian Ocean sources, shards moved to Google Drive as they fill
  uv run python scripts/crawl_coralnet.py 6447 6712 8436 4963 --remote gdrive:reef-ml/coralnet

Needs VIDRUMA_CONTACT_EMAIL in .env (git-ignored); it goes into the User-Agent.
Safe to stop (Ctrl-C) and restart: finished pages and images are skipped.
"""

import argparse
import logging
import sys
from pathlib import Path

from vidruma.data.coralnet import BlockedError, Http, SourceCrawler, Uploader, load_contact_email

log = logging.getLogger("vidruma.crawl")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=int, help="CoralNet source ids, crawled in order")
    ap.add_argument("--out", type=Path, default=Path("data/coralnet"))
    ap.add_argument("--max-images", type=int, default=None, help="per source, for test runs")
    ap.add_argument("--workers", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--rate", type=float, default=1.0, help="max CoralNet requests/second overall (<=1)")
    ap.add_argument("--shard-gb", type=float, default=1.5)
    ap.add_argument("--remote", default=None, help="rclone destination, e.g. gdrive:reef-ml/coralnet")
    ap.add_argument("--keep-local", action="store_true", help="keep shards locally after upload")
    ap.add_argument("--max-pending-gb", type=float, default=10.0,
                    help="pause downloads while more than this many GB of shards await upload")
    args = ap.parse_args()
    if args.rate > 1.0:
        ap.error("--rate above 1 request/s is not allowed (CoralNet is an academic server)")

    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "crawl.log")],
    )
    http = Http(load_contact_email(), rate=args.rate)
    uploader = Uploader(args.remote, args.keep_local, args.max_pending_gb * 1e9) if args.remote else None
    code = 0
    try:
        for sid in args.sources:
            crawler = SourceCrawler(sid, args.out, http, shard_bytes=int(args.shard_gb * 1e9),
                                    uploader=uploader)
            stats = crawler.run(args.max_images, args.workers)
            log.info("[%s] done: %s", sid, stats)
    except BlockedError as e:
        log.error("STOPPED: %s. Progress is saved; check before restarting.", e)
        code = 2
    except KeyboardInterrupt:
        log.warning("Interrupted; progress is saved. Re-run the same command to resume.")
        return 130
    if uploader:
        log.info("waiting for remaining uploads to finish...")
        uploader.drain()
        log.info("all uploads finished")
    return code


if __name__ == "__main__":
    sys.exit(main())
