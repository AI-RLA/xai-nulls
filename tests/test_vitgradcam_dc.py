"""Pins the cause of the transformer Grad-CAM collapse and the variant without rectification.

  1. The DC offset is a property of the *hook site*, not of BRACOL - it is negative on every arm.
  2. Removing it removes the collapse everywhere, rather than trading one arm's empty maps for
     another's.
  3. Collapse is exactly `|const| / max(var) >= 1`; the *spread* version of that ratio orders the
     arms backwards.
  4. BRACOL is the collapsing arm because its positive tail is weak.
  5. Mean-centring is a shift of the pre-ReLU CAM, so it cannot reorder patches. Post-ReLU the
     two maps do differ in rank: the shipped map ties every discarded patch at exactly zero.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
CSV = RESULTS / "vitgradcam_dc.csv"
NODC = RESULTS / "explanations" / "bracol_vit_b16_nodc" / "attr_vit_gradcam_nodc.npy"
SHIPPED = RESULTS / "explanations" / "bracol_vit_b16" / "attr_vit_gradcam.npy"

needs_csv = pytest.mark.skipif(
    not CSV.exists(), reason="run src/experiment_vitgradcam_dc.py first")
needs_arm = pytest.mark.skipif(
    not (NODC.exists() and SHIPPED.exists()),
    reason="run explain.py --dataset bracol --arch vit_b16 --methods vit_gradcam_nodc --tag nodc")


@pytest.fixture
def dc():
    return pd.read_csv(CSV)


@needs_csv
def test_the_offset_is_negative_on_every_arm_not_just_bracol(dc):
    """The defect is in the hook site, shared by all four arms in this CSV (CarrotWeeds is not
    included), not a property of the BRACOL model."""
    frac_negative = dc.groupby("dataset")["const"].apply(lambda c: (c < 0).mean())
    assert (frac_negative > 0.85).all(), (
        f"<beta, w> is no longer reliably negative: {frac_negative.to_dict()} - if some arm has "
        "flipped, the 'this is not a BRACOL peculiarity' reading needs rewriting")


@needs_csv
def test_mean_centring_removes_the_collapse_on_every_arm(dc):
    """Mean-centring has to fix BRACOL without breaking an arm that was already fine."""
    before = dc.groupby("dataset").collapsed_shipped.mean()
    after = dc.groupby("dataset").collapsed_centred.mean()
    assert before["bracol"] > 0.5, f"BRACOL no longer collapses as shipped ({before['bracol']:.3f})"
    assert (after == 0).all(), f"mean-centring left some maps empty: {after.to_dict()}"


@needs_csv
def test_collapse_is_exactly_the_offset_clearing_the_best_patch(dc):
    """`cam = var + const`, so collapse <=> |const|/max(var) >= 1. Pins the decomposition."""
    predicted = dc.const_over_max >= 1
    assert (predicted == dc.collapsed_shipped).all(), (
        f"{int((predicted != dc.collapsed_shipped).sum())} images where the decomposition does "
        "not reconstruct the shipped CAM's collapse")


@needs_csv
def test_the_spread_statistic_is_a_decoy_and_stays_labelled_as_one(dc):
    """|const| / std(var) orders the datasets opposite to the collapse rates — BRACOL lowest,
    DeepWeeds highest — because spread is not what the ReLU compares against.
    """
    by_std = dc.groupby("dataset").const_over_std.median()
    by_max = dc.groupby("dataset").const_over_max.median()
    rate = dc.groupby("dataset").collapsed_shipped.mean()
    assert by_max.idxmax() == rate.idxmax() == "bracol", "the deciding ratio no longer tracks collapse"
    assert by_std.idxmax() != "bracol", (
        "the spread statistic now agrees with the collapse rates; the decoy warning is stale")


@needs_csv
def test_bracol_collapses_because_its_positive_tail_is_weak(dc):
    """The half of the cause that is the model's, not the hook site's."""
    tail = dc.groupby("dataset").max_over_std.median()
    assert tail["bracol"] < 1, f"BRACOL's best patch now clears the spread ({tail['bracol']:.2f})"
    assert (tail.drop("bracol") > 2).all(), f"another arm now has a weak tail too: {tail.to_dict()}"


@needs_csv
def test_the_repair_is_a_shift_and_cannot_reorder_patches(dc):
    """Spearman(cam, centred cam) = 1 exactly, per image, on the pre-ReLU CAM."""
    assert dc.rho_cam_centred.min() > 1 - 1e-9, (
        f"mean-centring reordered patches (min rho {dc.rho_cam_centred.min():.6f}); it is supposed "
        "to be subtraction of a constant, so this would make the fix a re-weighting instead")


@needs_arm
def test_the_repaired_bracol_arm_has_no_empty_maps():
    """At the full n=250 the published arm has 168 empty maps; the variant without rectification
    must have 0."""
    shipped = np.load(SHIPPED, mmap_mode="r")
    nodc = np.load(NODC, mmap_mode="r")
    assert shipped.shape == nodc.shape, "the repaired arm was explained over a different subset"
    n_shipped = int((np.abs(np.asarray(shipped)).reshape(len(shipped), -1).max(1) == 0).sum())
    n_nodc = int((np.abs(np.asarray(nodc)).reshape(len(nodc), -1).max(1) == 0).sum())
    assert n_shipped > 150, f"published BRACOL arm now has only {n_shipped} empty maps, not ~168"
    assert n_nodc == 0, f"repaired arm still emits {n_nodc} empty maps"


@needs_arm
def test_the_repaired_arm_is_not_scored_as_a_published_method():
    """The rectification-free variant is scored only under its own tag.

    `vit_gradcam_nodc` lives under its own --tag so no committed score file can pick it up; if it
    ever appears in faithfulness_scores_*.csv, a published cell has changed.
    """
    for csv in RESULTS.glob("faithfulness_scores*.csv"):
        methods = set(pd.read_csv(csv).method.unique())
        assert "vit_gradcam_nodc" not in methods, (
            f"{csv.name} scores the repaired variant - a published cell has changed silently")
