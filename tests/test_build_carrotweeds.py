"""Geometry of the CarrotWeeds chip builder, testable without the 35 GB dataset.

The chip window and the rasterised box mask are what every CarrotWeeds localisation number is
scored against. A one-pixel rounding slip or a padded (rather than shifted) window would give
plausible numbers that do not mean what Sect. 3 says they mean, so the rules are pinned here.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_carrotweeds as bc  # noqa: E402


def test_window_is_pad_times_larger_side_and_centred():
    x0, y0, side, sx, sy, clamped = bc.chip_window(100, 200, 160, 230, 4000, 3000)
    assert side == 2 * 60 and not clamped
    assert (x0, y0) == (130 - 60, 215 - 60) and (sx, sy) == (0, 0)


def test_box_inside_window_when_not_clamped():
    rng = np.random.default_rng(0)
    for _ in range(500):
        W, H = int(rng.integers(500, 6000)), int(rng.integers(500, 6000))
        xmin, ymin = int(rng.integers(0, W - 2)), int(rng.integers(0, H - 2))
        xmax = int(rng.integers(xmin + 1, min(W, xmin + 400) + 1))
        ymax = int(rng.integers(ymin + 1, min(H, ymin + 400) + 1))
        x0, y0, side, sx, sy, clamped = bc.chip_window(xmin, ymin, xmax, ymax, W, H)
        assert 0 <= x0 and x0 + side <= W and 0 <= y0 and y0 + side <= H, "window inside photo"
        if not clamped:
            assert x0 <= xmin and xmax <= x0 + side and y0 <= ymin and ymax <= y0 + side


def test_corner_box_shifts_rather_than_pads():
    x0, y0, side, sx, sy, clamped = bc.chip_window(0, 0, 50, 40, 1000, 1000)
    assert side == 100 and (x0, y0) == (0, 0) and not clamped
    assert sx > 0 and sy > 0, "the window was shifted into the photo"


def test_oversized_box_clamps_to_photo():
    x0, y0, side, sx, sy, clamped = bc.chip_window(10, 10, 900, 300, 1000, 500)
    assert clamped and side == 500 and y0 == 0 and 0 <= x0 <= 500


def test_degenerate_box_rejected():
    with pytest.raises(ValueError):
        bc.chip_window(10, 10, 10, 20, 100, 100)


def test_mask_is_the_box_in_chip_coordinates():
    box = (100, 200, 160, 230)
    x0, y0, side, *_ = bc.chip_window(*box, 4000, 3000)
    m = bc.rasterise_mask(x0, y0, side, [box], out_side=512)
    assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 255}
    scale = 512 / side
    a, b = round((100 - x0) * scale), round((200 - y0) * scale)
    c, d = round((160 - x0) * scale), round((230 - y0) * scale)
    assert m[b:d, a:c].all() and m.sum() // 255 == (c - a) * (d - b)
    expected_ratio = (60 * 30) / side ** 2
    assert abs((m > 0).mean() - expected_ratio) < 0.01


def test_union_adds_only_intersecting_boxes():
    box = (100, 100, 200, 200)
    x0, y0, side, *_ = bc.chip_window(*box, 2000, 2000)       # window 50..250
    inside, outside = (220, 220, 240, 240), (600, 600, 700, 700)
    assert bc.intersects(inside, x0, y0, side) and not bc.intersects(outside, x0, y0, side)
    m = bc.rasterise_mask(x0, y0, side, [box, inside, outside], out_side=200)
    assert (m > 0).mean() == pytest.approx((100 * 100 + 20 * 20) / side ** 2, abs=0.005)


def test_assign_splits_groups_by_photo_and_stratifies_by_session():
    sessions = {"a": [f"a{i}" for i in range(100)], "b": [f"b{i}" for i in range(40)]}
    split = bc.assign_splits(sessions, seed=42)
    assert len(split) == 140
    for s, stems in sessions.items():
        counts = {k: sum(split[x] == k for x in stems) for k in ("train", "val", "test")}
        n = len(stems)
        assert counts["val"] == int(0.15 * n) and counts["test"] == int(0.15 * n)
        assert counts["train"] == n - counts["val"] - counts["test"]
    assert bc.assign_splits(sessions, seed=42) == split, "seeded, hence reproducible"


def test_session_prefixes():
    assert bc.session_of("image_20250519_111631_554") == "image_202505"
    assert bc.session_of("JR2025_MAR_weed_cotyledon_20250424_image_1745487536") == "JR2025"
    assert bc.session_of("mq_something") == "mq"
    assert bc.session_of("project_x") == "project"
    assert bc.session_of("JaetRobi_1") == "JaetRobi"
    assert bc.session_of("unknown_prefix") == "other"
