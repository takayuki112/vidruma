import math
import random

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from vidruma.data.point_images import GROUP_INDEX, IGNORE, PointCrops, build_cache
from vidruma.train.train_points import CLASS_TO_GROUP, balanced_weights, group_point_loss, split_sources, target_points
    CLASS_TO_GROUP,
    balanced_weights,
    group_point_loss,
    split_sources,
)


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_cache_and_crops_keep_points_on_their_pixels(tmp_path, orientation):
    raw = np.zeros((60, 80, 3), np.uint8)
    raw[:30, :40], raw[:30, 40:], raw[30:, :40], raw[30:, 40:] = 10, 80, 150, 220
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(raw).save(tmp_path / "a.png", exif=exif)
    colour = {"live_coral": 10, "bleached_coral": 80, "dead_coral": 150, "algae": 220}
    pts = pd.DataFrame({"filename": "a.png", "Row": [10, 10, 50, 50], "Column": [10, 70, 10, 70], "truth": list(colour)})
    df = build_cache(pts, tmp_path, tmp_path / "c", short_side=60)
    with Image.open(tmp_path / "c" / "a.jpg") as im:
        a = np.asarray(im)[..., 0].astype(int)
    for r in df.itertuples():
        assert abs(a[int(r.v * a.shape[0]), int(r.u * a.shape[1])] - colour[r.truth]) < 12
    ds = PointCrops(df, tmp_path / "c", short_side=60, crop=48, jitter=(0.9, 1.2))
    random.seed(0)
    seen = 0
    for _ in range(100):  # random crop, scale and flip
        x, y = ds[0]
        grey = (x[0] * 0.229 + 0.485) * 255
        for g, c in colour.items():
            for rr, cc in (y == GROUP_INDEX[g]).nonzero().tolist():
                assert abs(float(grey[rr, cc]) - c) < 15
                seen += 1
    assert seen > 20


def test_group_loss_accepts_any_class_of_the_group():
    y = torch.full((1, 2, 2), IGNORE)
    y[0, 0, 0] = GROUP_INDEX["bleached_coral"]
    n = int((CLASS_TO_GROUP == GROUP_INDEX["bleached_coral"]).sum())
    assert group_point_loss(torch.zeros(1, 40, 2, 2), y).item() == pytest.approx(math.log(40 / n))
    for cls in (4, 16, 19, 33):
        z = torch.zeros(1, 40, 2, 2)
        z[0, cls] = 30
        assert group_point_loss(z, y).item() < 1e-3
    z = torch.zeros(1, 40, 2, 2, requires_grad=True)
    group_point_loss(z, torch.full((1, 2, 2), IGNORE)).backward()
    assert z.grad.abs().sum() == 0


def test_balanced_weights_equalise_live_and_bleached():
    truth = pd.Series(["bleached_coral"] * 60 + ["live_coral"] * 20 + ["algae"] * 5)
    w = balanced_weights(truth, ["live_coral", "bleached_coral"])
    live, bleached = w[GROUP_INDEX["live_coral"]] * 20, w[GROUP_INDEX["bleached_coral"]] * 60
    assert live == pytest.approx(40) and bleached == pytest.approx(40)
    assert w[GROUP_INDEX["algae"]] == 1


def test_leave_one_out_never_contains_the_test_source():
    f = {s: pd.DataFrame({"source": s, "image": ["a.jpg", "b.jpg", "c.jpg"], "Site": ["x1", "y1", None]}) for s in (1, 2, 3)}
    rules = {1: {"column": "Site", "startswith": "x"}, 2: None, 3: {"column": "Site", "startswith": "y"}}
    d = split_sources(f, rules, leave_out=3)
    assert set(d["source"]) == {1, 2}
    assert d.loc[d["split"] == "val", "image"].tolist() == ["1/a.jpg"]
    with pytest.raises(ValueError):
        split_sources(f, rules, leave_out=9)


def test_target_photos_are_nested_and_never_include_test_areas():
    d = pd.DataFrame({"image": [f"{i}.jpg" for i in range(30)], "Region": ["tr"] * 20 + ["va"] * 5 + ["te"] * 5})
    rule = {"column": "Region", "train": ["tr"], "val": ["va"]}
    small, big = (target_points(d, rule, 7, n) for n in (5, 10))
    pick = lambda x: set(x.loc[x["split"] == "train", "image"])
    assert len(pick(small)) == 5 and pick(small) <= pick(big)
    assert not (small["Region"] == "te").any() and (small["split"] == "val").sum() == 5
    assert small["image"].str.startswith("7/").all()
    with pytest.raises(ValueError):
        target_points(d, rule, 7, 21)
