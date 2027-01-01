import cv2
import numpy as np
import pandas as pd
import pytest

from src.cdr import crop_square, disc_crop, disc_crop_box, ellipse_height, height, postprocess, vcdr
from src.metrics import auc, dice, sens_spec, youden_threshold
from src.prep.split import assign_splits


def ellipse_mask(shape, center, axes, angle=0):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, center, axes, angle, 0, 360, 1, -1)
    return m


def test_vcdr_known_ratio():
    disc = ellipse_mask((400, 400), (200, 200), (90, 100))   # vertical semi-axis 100
    cup = ellipse_mask((400, 400), (200, 205), (40, 50))     # vertical semi-axis 50
    assert vcdr(disc, cup) == pytest.approx(0.5, abs=0.02)
    assert vcdr(disc, cup, method="raw") == pytest.approx(0.5, abs=0.02)


def test_ellipse_height_rotated():
    m = ellipse_mask((400, 400), (200, 200), (100, 50), angle=90)  # rotated: vertical semi-axis 100
    assert ellipse_height(m) == pytest.approx(201, abs=3)
    assert height(m) == pytest.approx(201, abs=2)


def test_vcdr_empty():
    z = np.zeros((10, 10), np.uint8)
    assert vcdr(z, z) == 0.0


def test_disc_crop_bounds_and_padding():
    img = np.random.randint(0, 255, (300, 400, 3), np.uint8)
    disc = ellipse_mask((300, 400), (385, 30), (20, 20))  # near the right edge -> crop goes out of bounds
    y0, x0, s = disc_crop_box(disc, pad=0.6)
    assert s == 2 * int(40 * 1.6 / 2)
    crop = disc_crop(img, disc, pad=0.6)
    assert crop.shape == (s, s, 3)
    # the whole disc must be inside the crop
    cm = crop_square(disc, y0, x0, s)
    assert cm.sum() == disc.sum()


def test_postprocess_cup_inside_disc():
    disc_p = ellipse_mask((100, 100), (50, 50), (30, 30)).astype(float)
    cup_p = ellipse_mask((100, 100), (50, 50), (40, 10)).astype(float)  # pokes outside disc
    cup_p[5:8, 5:8] = 1.0  # spurious blob
    d, c = postprocess(disc_p, cup_p)
    assert (c & ~d.astype(bool)).sum() == 0
    assert c[5:8, 5:8].sum() == 0


def test_dice_edges():
    a = np.zeros((5, 5)); b = np.zeros((5, 5))
    assert dice(a, b) == 1.0
    b[0, 0] = 1
    assert dice(a, b) == 0.0
    assert dice(b, b) == pytest.approx(1.0)


def test_auc_and_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert auc(y, [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]) == 1.0
    assert auc(y, [0.8, 0.7, 0.6, 0.3, 0.2, 0.1]) == 0.0
    assert auc(y, [0.5] * 6) == 0.5
    t = youden_threshold(y, np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8]))
    assert 0.3 < t <= 0.6
    assert sens_spec(y, np.array([0, 0, 1, 1, 1, 0])) == (pytest.approx(2 / 3), pytest.approx(2 / 3))


def test_patient_split_no_leakage():
    rows = []
    for p in range(100):
        dg = ["healthy", "glaucoma", "suspect"][p % 3]
        for eye in ("OD", "OS"):
            rows.append(dict(id=f"{p}{eye}", source="papila", patient_id=f"p{p}", diagnosis=dg))
    rows.append(dict(id="x", source="rimone", patient_id="r1", diagnosis="healthy"))
    df = assign_splits(pd.DataFrame(rows), 0.15, 0.15, 0)
    pap = df[df.source == "papila"]
    assert (pap.groupby("patient_id").split.nunique() == 1).all()
    assert set(pap.split) == {"train", "val", "test"}
    assert df[df.source == "rimone"].split.eq("external").all()
    frac = pap.split.value_counts(normalize=True)
    assert 0.1 < frac["test"] < 0.2 and 0.1 < frac["val"] < 0.2
