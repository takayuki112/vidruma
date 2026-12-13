import csv
import io
import tarfile

from PIL import Image

from vidruma.data import coralnet as cn

# Pagination markup copied from a real CoralNet browse page (Dec 2026).
BROWSE = """<div id="content-container">
<a href="/image/11/view/"><img></a><a href="/image/12/view/"><img></a>
<div class="pagination-links"><span> Page 1 of 2 </span>
<a href="?page=2" class="prev-next-page" title="Next page"> &gt; </a></div></div>"""

BROWSE_LAST = """<div id="content-container"><a href="/image/13/view/"><img></a>
<div class="pagination-links"><a href="?page=1" class="prev-next-page" title="Previous page"> &lt; </a>
<span> Page 2 of 2 </span></div></div>"""

IMAGE = """<div id="original_image_container"><img src="https://s3.example/media/images/abc.JPG?Sig=1&amp;X=2" /></div>
<table class="detail_table horizontal"><tr><th>Date</th><th>Aux1</th></tr><tr><td>2021-03-28</td><td>-</td></tr></table>
<div class="details"><ul><li>Name: ADD 167/T1_01.JPG</li><li>Full resolution: 40 x 30 pixels</li>
<li>Upload date: Oct. 4, 2021</li></ul></div>"""


def test_parse_browse_pages():
    assert cn.parse_browse_page(BROWSE) == ([11, 12], True)
    assert cn.parse_browse_page(BROWSE_LAST) == ([13], False)


def test_parse_image_page():
    info = cn.parse_image_page(IMAGE)
    assert info["url"] == "https://s3.example/media/images/abc.JPG?Sig=1&X=2"
    assert info["name"] == "ADD 167/T1_01.JPG"
    assert (info["page_width"], info["page_height"]) == (40, 30)
    assert info["date"] == "2021-03-28" and info["aux1"] == ""
    assert cn.safe_filename(7, info["name"], info["url"]) == "7_T1_01.jpg"


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "white").save(buf, "JPEG")
    return buf.getvalue()


class FakeHttp(cn.Http):
    def __init__(self):
        super().__init__("test@example.org", rate=1000)
        self.pages = {1: BROWSE, 2: BROWSE_LAST}

    def get(self, url, *, coralnet):
        class R:
            pass

        r = R()
        if "browse" in url:
            r.text = self.pages[int(url.rsplit("=", 1)[1])]
        elif "/view/" in url:
            r.text = IMAGE
        else:
            r.content = _jpeg()
        return r


def test_crawl_resume_and_shards(tmp_path):
    http = FakeHttp()
    c = cn.SourceCrawler(99, tmp_path, http, shard_bytes=10**9)
    stats = c.run(max_images=2, workers=1)
    assert stats["images"] == 2 and not stats["complete"]

    # Restart: the finished browse page and images are skipped; the rest completes and is sealed.
    c2 = cn.SourceCrawler(99, tmp_path, http, shard_bytes=10**9)
    stats2 = c2.run(max_images=None, workers=1)
    assert stats2["images"] == 1 and stats2["complete"]

    rows = list(csv.DictReader((tmp_path / "99" / "manifest.csv").open()))
    assert [int(r["image_id"]) for r in rows] == [11, 12, 13]
    assert all(r["width"] == "40" and len(r["sha256"]) == 64 for r in rows)
    tars = list((tmp_path / "99" / "shards").glob("*.tar"))
    assert len(tars) == 1
    with tarfile.open(tars[0]) as tf:
        assert sorted(tf.getnames()) == sorted(r["filename"] for r in rows)


def test_uploader_runs_in_background_and_requeues_old_shards(tmp_path, monkeypatch):
    calls = []

    def fake_rclone(self, src, dest):
        calls.append((src.name, dest))

        class R:
            returncode = 0
            stderr = ""

        return R()

    monkeypatch.setattr(cn.Uploader, "_rclone", fake_rclone)
    http = FakeHttp()
    up = cn.Uploader("remote:x", keep_local=False)
    c = cn.SourceCrawler(99, tmp_path, http, shard_bytes=1, uploader=up)  # seal after every image
    c.run(max_images=None, workers=1)
    up.drain()
    shards = [n for n, d in calls if n.endswith(".tar")]
    assert len(shards) == 3 and all(d == "remote:x/99/shards/" for n, d in calls if n.endswith(".tar"))
    assert not list((tmp_path / "99" / "shards").glob("*.tar"))  # deleted after upload
    assert len(list((tmp_path / "99" / "shards").glob("*.uploaded"))) == 3

    # A sealed-but-not-uploaded shard from a crashed run is picked up on the next start.
    stale = tmp_path / "99" / "shards" / "99-shard-00009.tar"
    stale.write_bytes(b"x")
    stale.with_suffix(".tar.ok").touch()
    calls.clear()
    cn.SourceCrawler(99, tmp_path, http, shard_bytes=1, uploader=up)
    up.drain()
    assert ("99-shard-00009.tar", "remote:x/99/shards/") in calls


def test_failed_images_are_retried_before_moving_on(tmp_path):
    class Flaky(FakeHttp):
        def __init__(self):
            super().__init__()
            self.failures_left = {12: 1}

        def get(self, url, *, coralnet):
            if "/image/12/view/" in url and self.failures_left[12]:
                self.failures_left[12] -= 1
                raise RuntimeError("network drop-out")
            return super().get(url, coralnet=coralnet)

    c = cn.SourceCrawler(99, tmp_path, Flaky(), shard_bytes=10**9)
    c.retry_pause = 0
    stats = c.run(max_images=None, workers=1)
    assert stats["complete"] and stats["failed"] == 1 and stats["images"] == 3
