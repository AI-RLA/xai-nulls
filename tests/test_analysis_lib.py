"""Pins analysis_lib.py against results/qualitative_summary.csv.

The synthetic checks run anywhere. The reproduction tests re-derive the summary through the
library and compare it to the committed file; they need the stored attributions
(results/explanations/*.npy) and skip if those are absent.

Run from the repo root:
    python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import analysis_lib as al  # noqa: E402
from metric_meta import HIGHER_IS_BETTER, POINT_METRIC_NAMES, ROBUSTNESS_METRIC_NAMES  # noqa: E402

HAVE_ATTRIBUTIONS = (al.EXPL_DIR / "plantvillage_resnet50" / "attr_gradcam.npy").exists()
needs_attrs = pytest.mark.skipif(not HAVE_ATTRIBUTIONS,
                                 reason="results/explanations/*.npy not present")


# --------------------------------------------------------------------------------------
# Synthetic behaviour checks - these run anywhere
# --------------------------------------------------------------------------------------

def test_spatial_autocorr_smooth_vs_noise():
    """A constant-gradient ramp is near-maximally autocorrelated; iid noise is not.
    The ramp lands at ~0.984 rather than 1.0 - a finite-size effect of the 64x64 grid."""
    ramp = np.tile(np.linspace(0, 1, 64), (64, 1))
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((64, 64))
    assert al.spatial_autocorr(ramp) > 0.98
    assert abs(al.spatial_autocorr(noise)) < 0.1


def test_spatial_autocorr_is_resolution_confounded():
    """Spatial autocorrelation is confounded with resolution: bilinearly upsampling *noise* from a
    coarse grid makes it look 'coherent' without adding any information."""
    from skimage.transform import resize
    rng = np.random.default_rng(1)
    coarse = rng.standard_normal((7, 7))
    upsampled = resize(coarse, (224, 224), order=1, anti_aliasing=False, preserve_range=True)
    assert al.spatial_autocorr(upsampled) > 0.95, "bilinear upsampling should look smooth"
    # ...and the coarse source it came from is not smooth at its own scale.
    assert al.spatial_autocorr(coarse) < 0.5


def test_top_k_mass_bounds():
    """A one-hot map puts all mass in the top k; a uniform map puts exactly frac there."""
    onehot = np.zeros((1, 10, 10)); onehot[0, 5, 5] = 1.0
    uniform = np.ones((1, 10, 10))
    assert al.top_k_mass(onehot, frac=0.05)[0] == pytest.approx(1.0)
    assert al.top_k_mass(uniform, frac=0.20)[0] == pytest.approx(0.20, abs=1e-6)


def test_cross_image_r_identical_vs_independent():
    rng = np.random.default_rng(2)
    same = np.repeat(rng.standard_normal((1, 16, 16)), 8, axis=0)
    indep = rng.standard_normal((8, 16, 16))
    assert al.cross_image_r(same) == pytest.approx(1.0, abs=1e-6)
    assert abs(al.cross_image_r(indep)) < 0.2


def test_reconstruction_r_separates_scales():
    """A map that IS a coarse upsample reconstructs perfectly; pixel noise does not."""
    rng = np.random.default_rng(3)
    from skimage.transform import resize
    coarse_up = resize(rng.standard_normal((7, 7)), (224, 224), order=1,
                       anti_aliasing=False, preserve_range=True)[None]
    pixel = rng.standard_normal((1, 224, 224))
    # 0.89 rather than ~1.0: reconstruction_r anti-aliases on the way down, which costs a
    # little even for a map that really is a 7x7 upsample. The separation is what matters.
    assert al.reconstruction_r(coarse_up, 7) > 0.85
    assert al.reconstruction_r(pixel, 7) < 0.15


def test_centred_gaussian_is_centred_and_content_free():
    g = al.centred_gaussian(40)
    assert g.shape == (224, 224)
    assert np.unravel_index(g.argmax(), g.shape) in [(111, 111), (111, 112), (112, 111), (112, 112)]
    assert g[0, 0] < g[112, 112]


def test_off_mask_mass_extremes():
    mask = np.zeros((10, 10), dtype=bool); mask[:5] = True
    all_in = np.zeros((10, 10)); all_in[:5] = 1.0
    all_out = np.zeros((10, 10)); all_out[5:] = 1.0
    assert al.off_mask_mass(all_in, mask) == pytest.approx(0.0)
    assert al.off_mask_mass(all_out, mask) == pytest.approx(1.0)


def test_metric_meta_consistency():
    """HIGHER_IS_BETTER must only name metrics that actually exist."""
    known = set(POINT_METRIC_NAMES) | set(ROBUSTNESS_METRIC_NAMES)
    assert set(HIGHER_IS_BETTER) <= known
    # pixel_flipping and max_sensitivity are lower-is-better; guard against a silent flip.
    assert "pixel_flipping" not in HIGHER_IS_BETTER
    assert "max_sensitivity" not in HIGHER_IS_BETTER


# --------------------------------------------------------------------------------------
# The one that matters: does the library reproduce the published table?
# --------------------------------------------------------------------------------------

@needs_attrs
@pytest.mark.parametrize("dataset,arch", al.COMBOS)
def test_reproduces_published_coherence(dataset, arch):
    published = pd.read_csv(ROOT / "results" / "qualitative_summary.csv")
    published = published[published.combo == f"{dataset}/{arch}"]
    _, _, attrs = al.load_combo(dataset, arch, n=al.N_STATS)
    for method, a in attrs.items():
        a = np.abs(np.asarray(a).astype(np.float64))
        got_ac = float(np.mean([al.spatial_autocorr(h) for h in a]))
        got_t5 = float(al.top_k_mass(a, 0.05).mean())
        row = published[published.method == method].iloc[0]
        assert got_ac == pytest.approx(row.spatial_autocorr, abs=5e-4), f"{method} autocorr"
        assert got_t5 == pytest.approx(row.top5pct_mass, abs=5e-4), f"{method} top5pct"


@needs_attrs
@pytest.mark.parametrize("dataset,arch", al.COMBOS)
def test_reproduces_published_cross_image_r(dataset, arch):
    published = pd.read_csv(ROOT / "results" / "qualitative_summary.csv")
    published = published[published.combo == f"{dataset}/{arch}"]
    _, _, attrs = al.load_combo(dataset, arch, n=al.N_PAIRS)
    for method, a in attrs.items():
        a = np.abs(np.asarray(a).astype(np.float64))
        got = float(al.cross_image_r(a))
        row = published[published.method == method].iloc[0]
        assert got == pytest.approx(row.cross_image_r, abs=5e-4), f"{method} cross_image_r"
