"""The released package must reproduce the paper's committed numbers, not merely run.

xai_nulls is a re-packaging of the project's own controls for other people to use. If it drifts from
src/, the tool and the paper stop agreeing and the tool becomes a liability. These tests pin the
equivalence against the committed CSVs, so any future divergence fails the suite.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import analysis_lib as al  # noqa: E402
import experiment_quantus_localisation as ql  # noqa: E402
import explain as ex  # noqa: E402
import masks as mk  # noqa: E402
import prior_correction as pc  # noqa: E402
from xai_nulls import admissibility, correction, nulls  # noqa: E402


# --------------------------------------------------------------------------------------
# The nulls must be the same objects the paper scored
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("sigma", [20, 40, 56, 70, 100])
def test_packaged_gaussian_is_byte_identical_to_the_scored_one(sigma):
    mine = nulls.centred_gaussian(3, 224, sigma)
    theirs = ex.centred_gaussian_batch(3, 224, sigma)
    assert np.array_equal(mine, theirs)


def test_packaged_constant_matches():
    assert np.array_equal(nulls.constant(4, 64), ex.constant_batch(4, 64))


def test_packaged_random_uniform_is_the_per_image_noise_the_paper_scored():
    """The default noise is explain.random_uniform_image_batch ("random_uniform@img")."""
    imgs = torch.rand(5, 3, 32, 32)
    mine = nulls.random_uniform(imgs.numpy())
    assert mine.dtype == np.float32 and mine.shape == (5, 32, 32)
    assert np.array_equal(mine, ex.random_uniform_image_batch(imgs))
    assert np.array_equal(mine, nulls.random_uniform(imgs)), "torch input must give the same maps"
    assert np.array_equal(mine, nulls.random_uniform(imgs.numpy())), "must be deterministic"
    # Hashed as float32, as src does: a float64 copy of the same image gets the same map.
    assert np.array_equal(mine, nulls.random_uniform(imgs.numpy().astype(np.float64)))


def test_per_image_noise_does_not_depend_on_batch_composition():
    """Image i's map alone, in a reordered batch, or next to other images must be identical -
    the property the batch-seeded variant lacks and Random Logit needs."""
    imgs = torch.rand(6, 3, 32, 32).numpy()
    whole = nulls.random_uniform(imgs)
    alone = np.concatenate([nulls.random_uniform(imgs[i:i + 1]) for i in range(len(imgs))])
    order = np.array([4, 0, 5, 2])
    other = np.concatenate([imgs[order], torch.rand(3, 3, 32, 32).numpy()])
    assert np.array_equal(whole, alone)
    assert np.array_equal(nulls.random_uniform(other)[:len(order)], whole[order])
    assert not np.array_equal(whole[0], whole[1]), "different images must get different noise"
    # family() and the Quantus wrapper use the per-image default: one image re-explained alone
    # (as RandomLogit does) gets the map it had inside the batch.
    assert np.array_equal(nulls.family(32)["random_uniform"](imgs), whole)
    qf = nulls.as_quantus_explain_func(nulls.family(32)["random_uniform"])
    assert np.array_equal(qf(model=None, inputs=imgs[2:3], targets=[0]), whole[2:3])


def test_batch_seeded_noise_is_kept_byte_identical_and_is_batch_dependent():
    imgs = torch.rand(3, 3, 32, 32)
    mine = nulls.random_uniform_batch(imgs.numpy())
    assert np.array_equal(mine, ex.random_uniform_batch(imgs))
    assert not np.array_equal(mine[:1], nulls.random_uniform_batch(imgs.numpy()[:1])), \
        "the batch variant is a function of the batch - that is why it is not the default"


def test_family_covers_the_sigmas_that_break_metrics():
    fam = nulls.family(64)
    # 20 and 100 are the two that break Sparseness and Max-Sensitivity respectively; a family
    # missing either reports a clean bill of health it has not earned.
    assert "centred_gaussian@s20" in fam and "centred_gaussian@s100" in fam
    for name, fn in fam.items():
        out = fn(np.zeros((5, 3, 64, 64), dtype=np.float32))
        assert out.shape == (5, 64, 64), name


def test_packaged_image_nulls_match_the_scored_ones():
    """Image-only maps: the numpy re-implementations must reproduce explain.py's (scipy / torch)
    maps."""
    imgs = torch.randn(3, 3, 224, 224)
    fam = nulls.image_family()
    for name in ("sobel", "excess_green", "sobel@bl7", "excess_green@bl7"):
        theirs = ex.compute_attributions(None, "resnet50", imgs, None, name, torch.device("cpu"))
        np.testing.assert_allclose(fam[name](imgs.numpy()), theirs, rtol=1e-5, atol=1e-5,
                                   err_msg=name)


def test_quantus_wrapper_ignores_model_and_targets():
    fn = nulls.as_quantus_explain_func(nulls.family(32)["centred_gaussian@s20"])
    a = fn(model="anything", inputs=np.zeros((2, 3, 32, 32), dtype=np.float32), targets=[0, 1])
    b = fn(model=None, inputs=np.ones((2, 3, 32, 32), dtype=np.float32), targets=[5, 5])
    assert np.array_equal(a, b), "a null must not depend on model, input or target"


# --------------------------------------------------------------------------------------
# The correction must agree with src/ and with the committed results
# --------------------------------------------------------------------------------------

def test_off_mask_matrix_agrees_with_the_project_implementation():
    rng = np.random.default_rng(3)
    attrs = rng.random((12, 24, 24))
    masks = rng.random((12, 24, 24)) > 0.6
    assert np.allclose(correction.off_mask_matrix(attrs, masks),
                       pc.off_mask_matrix(attrs, masks), atol=1e-12)


def test_geometry_mismatch_is_an_error_not_a_silent_broadcast():
    with pytest.raises(ValueError, match="geometry differ"):
        correction.off_mask_matrix(np.ones((4, 8, 8)), np.ones((4, 16, 16), dtype=bool))


def test_constant_attribution_scores_exactly_zero():
    rng = np.random.default_rng(1)
    masks = rng.random((30, 16, 16)) > 0.7
    res = correction.delta(np.ones((30, 16, 16)), masks)
    assert res["delta"] == pytest.approx(0.0, abs=1e-12)
    assert not res["localises"]


def test_gate_rejects_a_null_that_survives():
    passed, bad = correction.gate({"ok": {"delta": 0.001}, "bad": {"delta": 0.25}})
    assert not passed and bad == [("bad", 0.25)]
    assert correction.gate({"ok": {"delta": -0.002}})[0]


@pytest.mark.skipif(not ((al.ROOT / "results" / "prior_corrected_localisation.csv").exists()
                         and (al.EXPL_DIR / "plantvillage_resnet50" / "images.npy").exists()
                         and mk.ds.DATASET_ROOTS["plantvillage"].exists()),
                    reason="localisation results, attributions or dataset not on disk")
def test_package_reproduces_the_committed_localisation_deltas():
    """The headline numbers, recomputed through the packaged code path."""
    committed = pd.read_csv(al.ROOT / "results" / "prior_corrected_localisation.csv")
    dataset, arch = "plantvillage", "resnet50"
    rows = committed[(committed.dataset == dataset) & (committed.arch == arch)]
    if rows.empty:
        pytest.skip("no committed rows for this combo")

    masks, keep = mk.load_eval_masks(dataset, arch, al.N_STATS)
    methods = al.COMBO_METHODS[(dataset, arch)]
    _, _, attrs = al.load_combo(dataset, arch, methods=methods, n=al.N_STATS)
    for method in methods:
        want = rows[rows.method == method]
        if want.empty:
            continue
        got = correction.delta(np.asarray(attrs[method])[keep], masks,
                               n_boot=pc.N_BOOT, seed=pc.BOOT_SEED)
        assert got["delta"] == pytest.approx(float(want.delta.iloc[0]), abs=5e-4), method
        assert got["raw"] == pytest.approx(float(want.raw_off_mask.iloc[0]), abs=5e-4), method


# --------------------------------------------------------------------------------------
# Admissibility
# --------------------------------------------------------------------------------------

def test_admissible_flags_a_null_that_beats_every_real_method():
    rng = np.random.default_rng(5)
    real = {"m": rng.normal(0.2, 0.05, 200)}
    null = {"blob": rng.normal(0.5, 0.05, 200)}
    res = admissibility.admissible(real, null, higher_is_better=True)
    assert res["null_wins"] and not res["admissible"]


def test_admissible_respects_metric_direction():
    rng = np.random.default_rng(6)
    real = {"m": rng.normal(0.2, 0.02, 200)}     # lower is better -> real should win
    null = {"blob": rng.normal(0.5, 0.02, 200)}
    assert admissibility.admissible(real, null, higher_is_better=False)["admissible"]
    assert not admissibility.admissible(real, null, higher_is_better=True)["admissible"]


def test_hardest_null_is_used_not_the_average():
    """Adding one strong null must be able to flip the verdict; averaging would hide it."""
    rng = np.random.default_rng(7)
    real = {"m": rng.normal(0.50, 0.02, 300)}
    weak = {"w": rng.normal(0.10, 0.02, 300)}
    strong = {"w": weak["w"], "s": rng.normal(0.55, 0.02, 300)}
    assert admissibility.admissible(real, weak, True)["admissible"]
    assert not admissibility.admissible(real, strong, True)["admissible"]


# --------------------------------------------------------------------------------------
# The general correction (Eq. 1) must agree with the benchmark's Quantus localisation path
# --------------------------------------------------------------------------------------

QUANTUS_METRICS = ["attribution_localisation", "auc", "pointing_game", "relevance_mass_accuracy",
                   "relevance_rank_accuracy", "top_k_intersection"]

HAVE_BRACOL = ((al.ROOT / "results" / "bracol_manifest.csv").exists()
               and (al.EXPL_DIR / "bracol_resnet50" / "images.npy").exists())


def _src_corrected(stack, masks, images, metric_name):
    """What experiment_quantus_localisation.main does for one arm and metric: the full pair
    matrix through its own fast path, screening with the residual-NaN fallback, then
    prior_correction.delta_from_matrix. Copied, not reimplemented, so the comparison is to src."""
    ql._init_worker({"arm": stack}, masks, images)
    _, _, m = ql._unit(("arm", metric_name))
    keep, _, _ = ql.screen(m[None])
    if np.isnan(m[np.ix_(keep, keep)]).sum():
        sub = np.isnan(m[None][:, keep][:, :, keep]).any(axis=0)
        keep = keep[~(sub.any(axis=0) | sub.any(axis=1))]
    raw, perm = pc.delta_from_matrix(m[np.ix_(keep, keep)])
    return m, keep, raw, perm


@pytest.fixture(scope="module")
def bracol_small():
    """The annotated images among BRACOL/ResNet50's first 40 eval images, with their masks."""
    if not HAVE_BRACOL:
        pytest.skip("BRACOL masks or explanations not available")
    masks, keep = mk.load_eval_masks("bracol", "resnet50", 40)
    images, _, attrs = al.load_combo("bracol", "resnet50",
                                     methods=["gradcam", "integrated_gradients"], n=40)
    stacks = {m: np.asarray(a)[keep] for m, a in attrs.items()}
    stacks["centred_gaussian@s56"] = nulls.centred_gaussian(len(keep), masks.shape[-1], 56)
    return np.asarray(masks, dtype=bool), np.asarray(images)[keep], stacks


@pytest.mark.parametrize("metric_name", QUANTUS_METRICS)
def test_general_correction_equals_src_on_saved_bracol_images(bracol_small, metric_name):
    """Every Quantus localisation metric, real maps (one signed) and a null: the package's pair
    matrix, screened image set, raw, permuted and corrected scores are src's, exactly."""
    masks, images, stacks = bracol_small
    assert len(masks) >= 5
    metric = ql.build_metrics()[metric_name]
    for arm, stack in stacks.items():
        m, keep, raw, perm = _src_corrected(stack, masks, images, metric_name)
        got = correction.quantus_corrected_scores(metric, stack, masks, images)
        np.testing.assert_array_equal(got["matrix"], m, err_msg=f"{metric_name}/{arm}")
        np.testing.assert_array_equal(got["index"], keep, err_msg=f"{metric_name}/{arm}")
        np.testing.assert_array_equal(got["raw"], raw, err_msg=f"{metric_name}/{arm}")
        np.testing.assert_array_equal(got["permuted"], perm, err_msg=f"{metric_name}/{arm}")
        np.testing.assert_array_equal(got["corrected"], raw - perm)
        assert got["delta"] == pytest.approx(float(np.nanmean(raw - perm)), abs=1e-15)


@pytest.mark.skipif(not (al.ROOT / "results" / "controls" /
                         "quantus_localisation_per_image_bracol_resnet50.csv").exists(),
                    reason="committed per-image localisation scores not present")
@pytest.mark.parametrize("metric_name", ["pointing_game", "attribution_localisation",
                                         "relevance_mass_accuracy"])
def test_general_correction_reproduces_committed_bracol_per_image_scores(metric_name):
    """End to end against the shipped CSV: Grad-CAM on all scored BRACOL/ResNet50 images.

    BRACOL's screened images are the empty symptom masks, which no arm can score, so screening one
    arm selects the same images as the published all-arm screen; the test asserts that too."""
    if not HAVE_BRACOL:
        pytest.skip("BRACOL masks or explanations not available")
    pi = pd.read_csv(al.ROOT / "results" / "controls" /
                     "quantus_localisation_per_image_bracol_resnet50.csv")
    want = pi[(pi.metric == metric_name) & (pi.method == "gradcam")].sort_values("image")
    masks, keep = mk.load_eval_masks("bracol", "resnet50", al.N_STATS)
    images, _, attrs = al.load_combo("bracol", "resnet50", methods=["gradcam"], n=al.N_STATS)
    got = correction.quantus_corrected_scores(
        ql.build_metrics()[metric_name], np.asarray(attrs["gradcam"])[keep],
        np.asarray(masks, dtype=bool), np.asarray(images)[keep])
    np.testing.assert_array_equal(got["index"], want.image.to_numpy())
    np.testing.assert_allclose(got["raw"], want.raw.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["permuted"], want.permuted.to_numpy(), rtol=0, atol=1e-12)


def _synthetic_masks(n=12, size=32, seed=1):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, size, size), dtype=bool)
    for i in range(n):
        h = int(rng.integers(3, 10))
        cy, cx = rng.integers(h, size - h, size=2)
        s[i, cy - h:cy + h, cx - h:cx + h] = True
    return s


@pytest.mark.parametrize("metric_name", QUANTUS_METRICS)
def test_corrected_mean_is_exactly_zero_for_a_constant_or_blob_map(metric_name):
    """The algebraic guarantee: a map identical across images has mean(raw) == mean(permuted)."""
    assert set(QUANTUS_METRICS) == set(ql.build_metrics())
    s = _synthetic_masks()
    x = np.random.default_rng(2).random((len(s), 3, 32, 32))
    metric = ql.build_metrics()[metric_name]
    for name, a in (("constant", nulls.constant(len(s), 32)),
                    ("blob", nulls.centred_gaussian(len(s), 32, 8))):
        res = correction.quantus_corrected_scores(metric, a, s, x)
        assert res["delta"] == pytest.approx(0.0, abs=1e-12), (metric_name, name, res["delta"])
        assert not res["localises"]
    res = correction.corrected_scores(correction.off_mask_mass,
                                      nulls.centred_gaussian(len(s), 32, 8), s,
                                      higher_is_better=False)
    assert res["delta"] == pytest.approx(0.0, abs=1e-12)


def test_general_correction_rewards_a_map_that_localises_and_screens_empty_masks():
    s = _synthetic_masks(n=10)
    s[3] = False                                      # an empty mask: a NaN column for Quantus
    a = s + 0.1 * np.random.default_rng(3).random(s.shape)
    pg = ql.build_metrics()["pointing_game"]
    res = correction.quantus_corrected_scores(pg, a, s)
    assert 3 not in res["index"] and len(res["index"]) == 9
    assert res["delta"] > 0 and np.isfinite(res["corrected"]).all()
    passed, bad = correction.gate({"real": res})
    assert not passed and bad[0][0] == "real", "gate must read the general result's 'delta'"


def test_quantus_call_path_agrees_with_the_instance_path():
    """via='call' scores each row through the public Metric.__call__; it must give the same matrix
    (scale-invariant metrics, so per-row normalisation cannot move a score)."""
    s = _synthetic_masks(n=6)
    a = np.random.default_rng(4).normal(size=s.shape)
    x = np.random.default_rng(5).random((len(s), 3, 32, 32))
    for name in ("pointing_game", "relevance_rank_accuracy", "relevance_mass_accuracy"):
        metric = ql.build_metrics()[name]
        inst = correction.quantus_corrected_scores(metric, a, s, x, via="instance")
        call = correction.quantus_corrected_scores(metric, a, s, x, via="call")
        np.testing.assert_allclose(call["matrix"], inst["matrix"], rtol=0, atol=1e-12,
                                   err_msg=name)


def test_score_fn_that_returns_the_wrong_length_is_an_error():
    s = _synthetic_masks(n=4)
    with pytest.raises(ValueError, match="scores for 4 pairs"):
        correction.corrected_scores(lambda a, m, x: np.zeros(1), np.ones(s.shape), s)


# --------------------------------------------------------------------------------------
# delta is the closed form of the general correction for off-annotation mass
# --------------------------------------------------------------------------------------

def test_delta_still_works_and_equals_the_general_path():
    rng = np.random.default_rng(8)
    masks = rng.random((20, 16, 16)) > 0.6
    attrs = masks * rng.random((20, 16, 16)) + 0.2 * rng.random((20, 16, 16))
    attrs[7] = 0.0                                    # a degenerate map: NaN row, dropped by both
    d = correction.delta(attrs, masks, n_boot=500, seed=3)
    assert set(d) == {"delta", "ci_lo", "ci_hi", "raw", "permuted", "n", "localises"}
    assert d["localises"] and d["delta"] > 0 and d["n"] == 19
    g = correction.corrected_scores(correction.off_mask_mass, attrs, masks,
                                    higher_is_better=False, screen_nan=False, n_boot=500, seed=3)
    np.testing.assert_allclose(g["matrix"], correction.off_mask_matrix(attrs, masks),
                               rtol=0, atol=1e-12, equal_nan=True)
    for k in ("delta", "ci_lo", "ci_hi"):
        assert g[k] == pytest.approx(d[k], abs=1e-12), k
    assert g["n"] == d["n"] and g["localises"] == d["localises"]
