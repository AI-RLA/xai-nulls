"""Pins the transformer Grad-CAM collapse (results/vitgradcam_collapse.csv): it is not explained
by saturation.

The claim is narrow and easy to overstate. If someone regenerates the CSV with a different model,
a different sample, or a fixed explainer and the saturation reading becomes true, these tests
fail and the prose has to be rewritten rather than silently left wrong.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
CSV = RESULTS / "vitgradcam_collapse.csv"

needs_csv = pytest.mark.skipif(
    not CSV.exists(),
    reason="run src/experiment_vitgradcam_collapse.py first")


@pytest.fixture
def collapse():
    return pd.read_csv(CSV)


@needs_csv
def test_bracol_vit_collapses_far_more_than_any_other_arm(collapse):
    """BRACOL's ViT-B/16 collapses an order of magnitude more often than the other arms, not a few
    percent. CarrotWeeds is not in this CSV."""
    rate = collapse.groupby("dataset").collapsed.mean()
    assert rate["bracol"] > 0.5, f"BRACOL collapse rate {rate['bracol']:.3f} is no longer dominant"
    others = rate.drop("bracol")
    assert (others < 0.15).all(), f"another arm now collapses heavily: {others.to_dict()}"
    assert rate["bracol"] > 5 * others.max(), "the order-of-magnitude gap has closed"


@needs_csv
def test_saturation_does_not_explain_the_collapse(collapse):
    """The rejected hypothesis. Matched on confidence the arms must still diverge, and the most
    saturated arm must not be the worst offender - the paper's wording rests on both."""
    hi = collapse[collapse.p_true > 0.99]
    rate = hi.groupby("dataset").collapsed.mean()
    assert rate["bracol"] > 0.5, "confidence-matched BRACOL collapse vanished"
    assert (rate.drop("bracol") < 0.15).all(), "confidence-matched arms no longer separate"

    # PlantVillage is the more saturated arm overall and collapses least: that pairing is
    # exactly what kills "saturated softmax causes the collapse".
    mean_p = collapse.groupby("dataset").p_true.mean()
    assert mean_p["plantvillage"] > mean_p["bracol"], (
        "PlantVillage is no longer the more saturated arm; the refutation rests on it")
    assert rate["plantvillage"] < rate["bracol"]


@needs_csv
def test_the_discriminator_is_the_sign_asymmetry_of_the_cam(collapse):
    """What *does* separate the arms: BRACOL's pre-ReLU CAM is globally negative."""
    g = collapse.groupby("dataset")
    asym = g.cam_mean.mean() / g.cam_absmean.mean()
    assert asym["bracol"] < -0.8, f"BRACOL CAM asymmetry {asym['bracol']:.3f} is no longer extreme"
    assert g.cam_pos_frac.mean()["bracol"] < 0.2
    for arm in ("plantvillage", "plantseg"):
        assert asym[arm] > 0, f"{arm} CAM turned negative; the contrast the finding rests on is gone"


@needs_csv
def test_within_bracol_collapse_still_tracks_confidence(collapse):
    """The half of the saturation story that *did* survive - reported as a within-arm effect
    only, never as the cause. Both halves have to hold for the paper's wording to be accurate."""
    b = collapse[collapse.dataset == "bracol"]
    assert b.collapsed.nunique() == 2, "no within-BRACOL contrast left to measure"
    assert b[b.collapsed].p_true.mean() > b[~b.collapsed].p_true.mean() + 0.2


@needs_csv
def test_the_bracol_vit_gradcam_cell_is_unrankable(collapse):
    """Why the finding matters to the results table: Max-Sensitivity has no value at all, and
    two metrics average over a minority of images. Guards the caveat, not the numbers."""
    scores = pd.read_csv(RESULTS / "faithfulness_scores_bracol_vit_b16.csv")
    row = scores[(scores.method == "vit_gradcam") & (scores.metric == "max_sensitivity")]
    assert len(row) == 1 and pd.isna(row.score.iloc[0]), (
        "vit_gradcam/max_sensitivity is no longer NaN - recheck the unrankable caveat")

    per_image = pd.read_csv(RESULTS / "faithfulness_per_image_bracol_vit_b16.csv")
    vg = per_image[per_image.method == "vit_gradcam"]
    for metric in ("faithfulness_correlation", "monotonicity"):
        g = vg[vg.metric == metric]
        nonfinite = int((~g.score.apply(lambda x: pd.notna(x))).sum())
        assert nonfinite > len(g) // 2, (
            f"{metric} now keeps a majority of images ({nonfinite}/{len(g)} dropped); "
            "the cell may have become rankable")
