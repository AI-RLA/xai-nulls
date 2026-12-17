"""Tests for src/experiment_quantus_localisation.py — the six shipping localisation metrics.

The experiment's whole value is that the numbers are Quantus's own, so the tests that matter are
the ones pinning fidelity to the library:

  * preprocess() must reproduce Metric.general_preprocess's attribution handling for every metric;
  * the fast path must equal the full Metric.__call__ path;
  * screen() must drop exactly the unusable masks and degenerate maps, and nothing else;
  * the correction must be *exactly* zero for a map identical across images — the algebraic
    guarantee the whole correction rests on.

The last test pins a finding rather than a behaviour: Quantus's Pointing Game awards a perfect
1.0 to a constant map, and the guard that hides this is bypassable.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import experiment_quantus_localisation as ql  # noqa: E402
import prior_correction as pc  # noqa: E402


@pytest.fixture(scope="module")
def metrics():
    return ql.build_metrics()


def _data(n=6, size=32, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((n, size, size))
    x = rng.random((n, 3, size, size))
    s = np.zeros((n, size, size), dtype=bool)
    for i in range(n):                       # a centred square of varying size, never empty/full
        h = 4 + i
        s[i, size // 2 - h:size // 2 + h, size // 2 - h:size // 2 + h] = True
    return a, x, s


def test_all_six_metrics_are_present(metrics):
    assert set(metrics) == {"pointing_game", "attribution_localisation", "relevance_mass_accuracy",
                            "relevance_rank_accuracy", "top_k_intersection", "auc"}


def test_fast_path_matches_the_full_metric_call(metrics):
    """The reason the experiment may use evaluate_instance at all: it is the same number."""
    a, x, s = _data()
    y = np.zeros(len(a), dtype=int)
    for name, metric in metrics.items():
        ref = np.asarray(metric(model=None, x_batch=x, y_batch=y, a_batch=a.copy(),
                                s_batch=s[:, None], channel_first=True, device="cpu"),
                         dtype=np.float64)
        a_pre = ql.preprocess(metric, a)
        fast = np.array([ql.score_pair(metric, name, a_pre[i], s[i][None], x[i])
                         for i in range(len(a))])
        assert np.allclose(ref, fast, equal_nan=True), f"{name} diverged: {ref} vs {fast}"


def test_preprocess_applies_normalise_then_abs_in_that_order(metrics):
    """preprocess() must apply normalise *then* abs, the order general_preprocess uses.

    Quantus's default `normalise_by_max` divides by max|a|, so it happens to commute with abs and
    the two orders coincide today — asserted here, so that if a future default stops commuting the
    test starts distinguishing them instead of silently passing either way.
    """
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 16, 16))
    m = metrics["attribution_localisation"]
    assert m.normalise and m.abs, "this test assumes AttributionLocalisation's defaults"
    assert np.allclose(ql.preprocess(m, a), np.abs(m.normalise_func(a)))
    assert np.allclose(np.abs(m.normalise_func(a)), m.normalise_func(np.abs(a))), (
        "normalise_by_max no longer commutes with abs; preprocess() must be re-checked against "
        "Metric.general_preprocess, which normalises first")


def test_preprocess_respects_each_metrics_own_abs_flag(metrics):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(3, 8, 8))
    assert (ql.preprocess(metrics["pointing_game"], a) < 0).any(), "abs=False must keep signs"
    assert (ql.preprocess(metrics["attribution_localisation"], a) >= 0).all()


# --------------------------------------------------------------------------------------
# Screening
# --------------------------------------------------------------------------------------

def test_screen_drops_bad_column_and_bad_row_only():
    stack = np.zeros((3, 6, 6))
    stack[:, :, 2] = np.nan          # mask 2 is unusable for every arm
    stack[1, 4, :] = np.nan          # arm 1's attribution 4 is degenerate
    keep, n_mask, n_map = ql.screen(stack)
    assert list(keep) == [0, 1, 3, 5]
    assert (n_mask, n_map) == (1, 1)


def test_screen_keeps_everything_when_clean():
    keep, n_mask, n_map = ql.screen(np.zeros((2, 5, 5)))
    assert list(keep) == [0, 1, 2, 3, 4] and (n_mask, n_map) == (0, 0)


def test_screen_does_not_collapse_on_a_single_bad_column():
    """Testing for *any* NaN in a row would screen out the whole dataset, because one bad column
    puts a NaN in every row; only the bad column may go."""
    stack = np.zeros((1, 8, 8))
    stack[:, :, 3] = np.nan
    keep, _, _ = ql.screen(stack)
    assert len(keep) == 7


# --------------------------------------------------------------------------------------
# The correction's algebraic guarantee
# --------------------------------------------------------------------------------------

def test_correction_is_exactly_zero_for_a_map_identical_across_images(metrics):
    """A map that ignores its input scores zero *by construction, not by luck*. Any deviation
    beyond float noise means the pair matrix or the leave-one-out mean is wrong."""
    _, x, s = _data(n=12, seed=3)
    blob = np.zeros((32, 32))
    yy, xx = np.mgrid[0:32, 0:32]
    blob[:] = np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / (2 * 6.0 ** 2))
    a = np.repeat(blob[None], 12, axis=0)          # identical for every image
    for name, metric in metrics.items():
        a_pre = ql.preprocess(metric, a)
        m = np.array([[ql.score_pair(metric, name, a_pre[i], s[j][None], x[i])
                       for j in range(12)] for i in range(12)])
        if np.isnan(m).any():
            continue
        raw, perm = pc.delta_from_matrix(m)
        assert abs(float(np.mean(raw - perm))) < 1e-10, f"{name} delta is not zero"


def test_pointing_game_awards_a_constant_map_a_perfect_score(metrics):
    """A finding, pinned so it cannot quietly stop being true.

    PointingGame takes the argmax of the attribution and asks whether *any* argmax index falls
    inside the mask. A constant map's argmax is every pixel, so the answer is yes for any non-empty
    mask: a perfect 1.0 for an explanation containing no information at all. The metric itself has
    no protection against this — `evaluate_instance` returns True.

    The protection lives entirely in `assert_attributions`, and it is a **batch-global** uniformity
    check: `len(set(a_batch.flatten())) > 1`. So a globally constant batch is refused, which is why
    the null family's `constant` arm cannot be scored through the public API. A batch that is
    constant *within each image* but differs *across* images has more than one distinct value, sails
    through, and scores 1.0 on every image. That shape is not contrived: `normalise_by_max`
    normalises per instance, so any per-image-scaled map that degenerates to a constant lands
    exactly there.
    """
    from quantus.metrics.localisation import pointing_game

    _, x, s = _data(n=5, seed=4)
    y = np.zeros(5, dtype=int)

    def call(a, **kw):
        m = pointing_game.PointingGame(disable_warnings=True, **kw)
        return m(model=None, x_batch=x, y_batch=y, a_batch=a.copy(), s_batch=s[:, None],
                 channel_first=True, device="cpu")

    # The metric itself awards a constant map a hit.
    assert bool(pointing_game.PointingGame(disable_warnings=True).evaluate_instance(
        a=np.full((32, 32), 0.5), s=s[0])) is True

    # A globally constant batch is refused - and not because of the all-ones rule, so turning
    # normalisation off does not get past it either.
    for kwargs in ({}, {"normalise": False}):
        with pytest.raises(AssertionError):
            call(np.full((5, 32, 32), 0.5), **kwargs)

    # Constant within each image, different across images: accepted, and a perfect score.
    per_image = np.stack([np.full((32, 32), 0.1 * (i + 1)) for i in range(5)])
    for kwargs in ({}, {"normalise": False}):
        assert np.allclose(np.asarray(call(per_image, **kwargs), dtype=float), 1.0), (
            "the batch-global uniformity guard is expected not to catch per-image-constant maps")
