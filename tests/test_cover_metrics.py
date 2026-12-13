import numpy as np

from vidruma.eval.cover import cover
from vidruma.eval.metrics import ConfusionMatrix


def test_cover_excludes_water_and_sums_to_100():
    m = np.zeros((10, 10), np.uint8)
    m[:5] = 13          # background water: excluded
    m[5:7] = 17         # massive alive  -> live coral (20 px)
    m[7, :5] = 19       # branching bleached -> bleached (5 px)
    m[7, 5:] = 10       # algae (5 px)
    m[8:] = 5           # sand -> other (20 px)
    c = cover(m)
    assert c["benthic_pixel_frac"] == 0.5
    assert c["live_coral_pct"] == 40 and c["bleached_coral_pct"] == 10
    assert c["algae_pct"] == 10 and c["other_pct"] == 40 and c["dead_coral_pct"] == 0
    assert abs(c["bleached_fraction_of_coral"] - 20) < 1e-9


def test_confusion_matrix_iou_ignores_unlabelled():
    t = np.array([0, 1, 1, 2, 2])
    p = np.array([2, 1, 2, 2, 2])
    cm = ConfusionMatrix(3, ignore_index=0)
    cm.update(t, p)
    iou = cm.iou()
    assert iou[1] == 0.5 and abs(iou[2] - 2 / 3) < 1e-9
    assert abs(cm.miou() - (0.5 + 2 / 3) / 2) < 1e-9


def test_folder_report_skips_images_without_seafloor(tmp_path):
    from vidruma.eval.cover import folder_report

    water = np.full((10, 10), 13, np.uint8)
    reef = np.full((10, 10), 17, np.uint8)
    df = folder_report([{"image": "a", **cover(water)}, {"image": "b", **cover(reef)}], tmp_path / "c.csv")
    assert list(df["usable"][:2]) == [False, True]
    assert df.iloc[-1]["live_coral_pct"] == 100 and df.iloc[-1]["usable"] == 1
