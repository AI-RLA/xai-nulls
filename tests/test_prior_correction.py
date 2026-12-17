"""Acceptance tests for the null family and the permutation correction.

The correction's whole claim is that a content-free explanation scores zero *by construction*,
not by luck on this dataset. That is a property provable on synthetic inputs, so it is pinned
here rather than left to the empirical run in prior_correction.py.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import explain as ex  # noqa: E402
import prior_correction as pc  # noqa: E402

SIZE = 32
N = 24


def _masks(n=N, size=SIZE, seed=0):
    """Off-centre blocks of varying position and size, so a centred prior is not secretly right."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, size, size), dtype=bool)
    for i in range(n):
        h = rng.integers(size // 5, size // 2)
        w = rng.integers(size // 5, size // 2)
        y = rng.integers(0, size - h)
        x = rng.integers(0, size - w)
        out[i, y:y + h, x:x + w] = True
    return out


def _perfect_attributions(masks):
    """The oracle explanation: all mass exactly on this image's own object."""
    return masks.astype(np.float64)


# --------------------------------------------------------------------------------------
# The null family
# --------------------------------------------------------------------------------------

def test_default_gaussian_is_unchanged_by_the_sigma_suffix():
    """The default blob (sigma 56) must keep its exact values, or its scores stop being
    comparable."""
    imgs, lbl = torch.zeros(2, 3, 224, 224), torch.zeros(2, dtype=torch.long)
    default = ex.compute_attributions(None, "resnet50", imgs, lbl, "centred_gaussian",
                                      torch.device("cpu"))
    explicit = ex.compute_attributions(None, "resnet50", imgs, lbl,
                                       f"centred_gaussian{ex.SIGMA_SEP}{ex.GAUSSIAN_SIGMA}",
                                       torch.device("cpu"))
    assert np.array_equal(default, explicit)


def test_sigma_sweep_is_ordered_and_content_free():
    """Bigger sigma spreads more mass outward, and no null depends on the image."""
    lbl = torch.zeros(2, dtype=torch.long)
    a = torch.zeros(2, 3, 224, 224)
    b = torch.rand(2, 3, 224, 224)
    masses = []
    for s in (20, 40, 56, 70, 100):
        m = f"centred_gaussian{ex.SIGMA_SEP}{s}"
        on_zeros = ex.compute_attributions(None, "resnet50", a, lbl, m, torch.device("cpu"))
        on_noise = ex.compute_attributions(None, "resnet50", b, lbl, m, torch.device("cpu"))
        assert np.array_equal(on_zeros, on_noise), f"{m} depends on the input"
        masses.append(on_zeros.sum())
    assert masses == sorted(masses), "mass should grow monotonically with sigma"


def test_band_limit_parsing_untouched_by_sigma_suffix():
    """parse_method must keep leaving '@s' alone, or band-limited derivation would misfire."""
    assert ex.parse_method("gradcam@bl7") == ("gradcam", 7)
    assert ex.parse_method("centred_gaussian@s40") == ("centred_gaussian@s40", None)


def test_constant_is_flat():
    out = ex.constant_batch(3, SIZE)
    assert out.shape == (3, SIZE, SIZE)
    assert out.min() == out.max() == 1.0


# --------------------------------------------------------------------------------------
# The correction
# --------------------------------------------------------------------------------------

def test_off_mask_matrix_matches_the_scalar_implementation():
    """The vectorised pair matrix must agree with analysis_lib's off_mask_mass, or the speed-up
    would have silently changed the quantity being reported."""
    import analysis_lib as al
    masks = _masks()
    attrs = np.random.default_rng(1).random((N, SIZE, SIZE))
    m = pc.off_mask_matrix(attrs, masks)
    for i in (0, 5, N - 1):
        for j in (0, 3, N - 1):
            assert m[i, j] == pytest.approx(al.off_mask_mass(attrs[i], masks[j]), abs=1e-12)


def test_constant_attribution_scores_exactly_zero():
    """The analytic case: an identical map for every image cannot prefer its own target."""
    masks = _masks()
    attrs = np.ones((N, SIZE, SIZE))
    raw, perm = pc.delta_from_matrix(pc.off_mask_matrix(attrs, masks))
    assert float(np.mean(perm - raw)) == pytest.approx(0.0, abs=1e-12)


def test_every_null_in_the_family_scores_at_chance():
    """The gate, on synthetic masks the nulls have never seen."""
    masks = _masks(size=224, n=N)
    imgs, lbl = torch.zeros(N, 3, 224, 224), torch.zeros(N, dtype=torch.long)
    for method in ex.NULL_METHODS:
        if method == "dataset_mean":
            continue  # needs the stored dataset attributions; covered by the empirical run
        attrs = ex.compute_attributions(None, "resnet50", imgs, lbl, method,
                                        torch.device("cpu"))
        raw, perm = pc.delta_from_matrix(pc.off_mask_matrix(attrs, masks))
        delta = float(np.nanmean(perm - raw))
        assert abs(delta) <= pc.GATE_TOL, f"{method} scored delta={delta:+.4f}, above the gate"


def test_a_perfect_explanation_scores_well_above_chance():
    """The correction must not be so strict that nothing survives it."""
    masks = _masks()
    raw, perm = pc.delta_from_matrix(pc.off_mask_matrix(_perfect_attributions(masks), masks))
    assert float(np.mean(raw)) == pytest.approx(0.0, abs=1e-12)   # nothing outside its own object
    assert float(np.mean(perm - raw)) > 0.5


def test_correction_ignores_a_centred_prior_that_the_raw_score_rewards():
    """The headline, in miniature: a tight centred blob wins on the raw metric and scores zero
    once corrected, while a genuine (noisier) explanation loses on raw and wins on delta."""
    size, n = 64, 32
    rng = np.random.default_rng(7)
    # Objects always overlap the centre, so a centred blob looks like a great localiser.
    masks = np.zeros((n, size, size), dtype=bool)
    for i in range(n):
        r = rng.integers(12, 22)
        yy, xx = np.mgrid[0:size, 0:size]
        cy, cx = size // 2 + rng.integers(-4, 5), size // 2 + rng.integers(-4, 5)
        masks[i] = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2

    blob = np.repeat(pc.ex.centred_gaussian_batch(1, size, sigma=6), n, axis=0)
    honest = masks.astype(np.float64) + 0.35 * rng.random((n, size, size))

    raw_b, perm_b = pc.delta_from_matrix(pc.off_mask_matrix(blob, masks))
    raw_h, perm_h = pc.delta_from_matrix(pc.off_mask_matrix(honest, masks))

    assert np.mean(raw_b) < np.mean(raw_h), "the blob should win the uncorrected metric"
    assert abs(np.mean(perm_b - raw_b)) <= pc.GATE_TOL, "the blob must score at chance"
    assert np.mean(perm_h - raw_h) > 0.05, "the honest map must survive the correction"


# --------------------------------------------------------------------------------------
# Image-only maps: image-dependent, model-free
# --------------------------------------------------------------------------------------

def _normalised(rgb01):
    """[0, 1] RGB (B, 3, H, W) -> the network input explain.py sees."""
    mean = np.asarray(ex.IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = np.asarray(ex.IMAGENET_STD).reshape(1, 3, 1, 1)
    return torch.as_tensor(((rgb01 - mean) / std).astype(np.float32))


def test_content_nulls_are_not_in_the_gated_family():
    """The gate asserts every NULL_METHODS member scores zero once corrected. The image-only maps
    are there precisely because they need not, so they must never be counted among them."""
    assert not set(ex.CONTENT_NULL_METHODS) & set(ex.NULL_METHODS)
    assert ex.RANDOM_MODEL_NULL not in ex.NULL_METHODS


def test_content_nulls_read_the_image_and_nothing_else():
    """A green square on a grey field: excess green is the square, Sobel is its outline, and both
    follow the square when it moves - which a content-free null by definition cannot."""
    rgb = np.full((2, 3, SIZE, SIZE), 0.5)
    rgb[0, :, 4:12, 4:12] = np.array([0.1, 0.8, 0.1]).reshape(3, 1, 1)
    rgb[1, :, 18:26, 18:26] = np.array([0.1, 0.8, 0.1]).reshape(3, 1, 1)
    x, lbl, cpu = _normalised(rgb), torch.zeros(2, dtype=torch.long), torch.device("cpu")
    exg = ex.compute_attributions(None, "resnet50", x, lbl, "excess_green", cpu)
    assert exg[0, 4:12, 4:12] == pytest.approx(1.4, abs=1e-5)
    assert exg[0].sum() == pytest.approx(exg[0, 4:12, 4:12].sum())     # grey scores 0
    sob = ex.compute_attributions(None, "resnet50", x, lbl, "sobel", cpu)
    assert sob[0, 7:9, 7:9].max() == 0 and sob[0, 3:13, 3:13].max() > 0  # edges, not interior
    assert sob[0, 18:26, 18:26].max() == 0 and sob[1, 18:26, 18:26].max() > 0
    bl = ex.compute_attributions(None, "resnet50", x, lbl, "sobel@bl7", cpu)
    assert bl.shape == sob.shape
