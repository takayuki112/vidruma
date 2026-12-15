import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vidruma.eval import points as pt


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_points_hit_the_right_pixel_for_every_rotation(tmp_path, orientation):
    raw = np.zeros((60, 80, 3), np.uint8)
    raw[:30, :40], raw[:30, 40:], raw[30:, :40], raw[30:, 40:] = 10, 80, 150, 220
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(raw).save(tmp_path / "a.png", exif=exif)
    img = Image.open(tmp_path / "a.png")
    seen = []

    def fake_predict(im):
        seen.append(im.size)
        return np.asarray(im)[..., 0]

    got = pt.sample_points(fake_predict, img, np.array([5, 5, 55, 55]), np.array([5, 75, 5, 75]), 30)
    assert got.tolist() == [10, 80, 150, 220]
    assert seen[0] == ((30, 40) if orientation in (6, 8) else (40, 30))


def test_match_is_one_to_one_or_fails():
    man = pd.DataFrame({"filename": ["1_a_b.jpg", "2_c.jpg"]})
    assert pt.match_images(["a (b.JPG", "c.png"], man)["filename"].tolist() == ["1_a_b.jpg", "2_c.jpg"]
    with pytest.raises(ValueError):
        pt.match_images(["missing.jpg"], man)


def test_scores_and_cover():
    df = pd.DataFrame({"Name": ["i"] * 4, "truth": ["live_coral", "live_coral", "bleached_coral", "algae"],
                       "pred": ["live_coral", "other", "live_coral", "excluded"]})
    s = pt.group_scores(pt.confusion(df["truth"], df["pred"]))
    assert s.loc["live_coral", "recall"] == 0.5 and s.loc["live_coral", "precision"] == 0.5
    c = pt.image_cover(df, min_points=1).loc["i"]
    assert c[("truth", "any_coral")] == 75 and c[("pred", "any_coral")] == 50
