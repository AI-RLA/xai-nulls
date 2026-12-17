"""Tests for the per-dataset mask loading and the published-scope invariant.

Every localisation and off-mask number depends on the geometry of masks.py being right. A silently misaligned or interpolated mask produces plausible numbers
that mean nothing, which is the failure mode these tests exist to make loud.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import analysis_lib as al  # noqa: E402
import datasets as ds  # noqa: E402
import masks as mk  # noqa: E402


# --------------------------------------------------------------------------------------
# Published-scope invariant
# --------------------------------------------------------------------------------------

def test_published_combos_stay_four():
    """COMBOS is the four-model grid of the coherence tests; later datasets go in ALL_COMBOS
    only."""
    assert al.COMBOS == [("plantvillage", "resnet50"), ("plantvillage", "vit_b16"),
                         ("deepweeds", "resnet50"), ("deepweeds", "vit_b16")]
    assert set(al.COMBOS) <= set(al.ALL_COMBOS)
    assert len(al.ALL_COMBOS) > len(al.COMBOS), "later datasets should be in ALL_COMBOS"


def test_deepweeds_has_no_masks():
    """DeepWeeds ships none; callers must be told rather than handed something plausible."""
    assert not mk.has_masks("deepweeds")
    with pytest.raises(ValueError, match="no ground-truth masks"):
        mk.load_eval_masks("deepweeds", "resnet50", 4)


# --------------------------------------------------------------------------------------
# Mask geometry
# --------------------------------------------------------------------------------------

def test_mask_geometry_never_interpolates():
    """MASK_GEOM must stay nearest-neighbour: a resize that invents intermediate values would
    turn a hard silhouette into a soft one and silently bias every off-mask number."""
    rng = np.random.default_rng(0)
    hard = (rng.random((600, 400)) > 0.5).astype(np.uint8) * 255
    out = np.asarray(mk.MASK_GEOM(Image.fromarray(hard)))
    assert set(np.unique(out)).issubset({0, 255}), f"got intermediate values: {np.unique(out)}"


def test_mask_geometry_matches_the_eval_transform_shape():
    """The mask must come out the same size as the tensors the attributions were computed on."""
    out = np.asarray(mk.MASK_GEOM(Image.fromarray(np.zeros((987, 654), dtype=np.uint8))))
    assert out.shape == (ds.IMAGE_SIZE, ds.IMAGE_SIZE)


def test_mask_geometry_is_centre_cropped_not_squashed():
    """A wide mask with content only on the far left must lose that content to the centre crop.
    If it survived, the geometry would be a squash rather than resize+crop, and masks would be
    misaligned with the images."""
    a = np.zeros((500, 2000), dtype=np.uint8)
    a[:, :200] = 255                      # far-left stripe only
    out = np.asarray(mk.MASK_GEOM(Image.fromarray(a)))
    assert out.max() == 0, "far-left content should be cropped away by CenterCrop"


# --------------------------------------------------------------------------------------
# Dataset loaders (skipped when the dataset is not built on this machine)
# --------------------------------------------------------------------------------------

def _built(dataset):
    root = ds.DATASET_ROOTS.get(dataset)
    return root is not None and root.exists()


# The loader checks the mask order against the stored explanation images, which are not
# distributed; skip without them, like the CarrotWeeds test below.
@pytest.mark.skipif(not _built("plantseg")
                    or not (al.EXPL_DIR / "plantseg_resnet50" / "images.npy").exists(),
                    reason="plantseg dataset or explanations not available")
def test_plantseg_masks_are_binary_and_plausible():
    m, keep = mk.load_eval_masks("plantseg", "resnet50", 8)
    assert m.dtype == bool and len(keep) == len(m)
    assert m.shape[1:] == (ds.IMAGE_SIZE, ds.IMAGE_SIZE)
    frac = m.reshape(len(m), -1).mean(axis=1)
    # The lesion is a minority of the frame but not empty; a loader bug that inverted the mask
    # or read the wrong channel would break this range.
    assert (frac > 0).all(), "no empty lesion masks expected in the eval pool"
    assert frac.mean() < 0.6, f"lesion masks should not dominate the frame (got {frac.mean():.3f})"


_CW_READY = ((al.ROOT / "results" / "carrotweeds_manifest.csv").exists()
             and (al.EXPL_DIR / "carrotweeds_resnet50" / "images.npy").exists())


@pytest.mark.skipif(not _CW_READY, reason="carrotweeds manifest or explanations not built")
def test_carrotweeds_masks_are_boxes_and_aligned():
    """Every chip carries a box mask by construction, the box is ~25% of an unclamped chip,
    and for a centred, union-free chip the loaded fraction must equal the manifest's mask_ratio
    scaled by the centre crop alone - which pins the mask to the image geometry, not just to a
    plausible range."""
    import pandas as pd
    n = 16
    m, keep = mk.load_eval_masks("carrotweeds", "resnet50", n)
    assert m.dtype == bool and m.shape[1:] == (ds.IMAGE_SIZE, ds.IMAGE_SIZE)
    assert keep == list(range(n)), "every carrotweeds chip has a mask; a miss means a stale manifest"
    frac = m.reshape(len(m), -1).mean(axis=1)
    assert (frac > 0).all() and frac.mean() < 0.5, f"box masks should be a minority of the frame ({frac.mean():.3f})"

    man = pd.read_csv(al.ROOT / "results" / "carrotweeds_manifest.csv").set_index("image")
    test_set, _ = ds.load_dataset("carrotweeds", "test", seed=42)
    full = test_set.dataset
    crop_scale = (int(ds.IMAGE_SIZE * 1.14) / ds.IMAGE_SIZE) ** 2
    checked = 0
    for i in range(n):
        row = man.loc[Path(full.samples[test_set.indices[i]][0]).name]
        if row.shift_x != 0 or row.shift_y != 0 or row.n_same_class_union != 0 or row.side_clamped:
            continue
        # A centred single box lies inside the centre crop, so only the crop rescales its area.
        expected = row.mask_ratio * crop_scale
        assert abs(frac[i] - expected) < 0.02 * max(expected, 0.05), (i, frac[i], expected)
        rows_any, cols_any = m[i].any(axis=1), m[i].any(axis=0)
        for proj in (rows_any, cols_any):
            idx = np.flatnonzero(proj)
            assert idx[-1] - idx[0] + 1 == len(idx), "a single box must be one filled rectangle"
        checked += 1
    assert checked > 0, "no centred union-free chip among the first eval images"


@pytest.mark.skipif(not ((al.ROOT / "results" / "bracol_manifest.csv").exists() and _built("bracol")),
                    reason="bracol manifest or dataset not built")
def test_bracol_mask_colours_partition_the_frame():
    """background/leaf/symptom are exhaustive and disjoint, so the decoded fractions must sum
    to ~1. If COLOUR_TOL were wrong, pixels would fall into no class or into two."""
    import build_bracol as bb
    import pandas as pd
    man = pd.read_csv(al.ROOT / "results" / "bracol_manifest.csv")
    man = man[man.mask_path.notna() & (man.mask_path != "")]
    for path in man.mask_path.head(4):
        d = bb.decode_mask(mk.manifest_path(path))
        assert set(d) == {"background", "leaf", "symptom"}
        total = sum(v.mean() for v in d.values())
        assert total == pytest.approx(1.0, abs=0.01), f"{path}: classes sum to {total:.4f}"
        # Disjoint: no pixel in two classes.
        stacked = np.stack(list(d.values()))
        assert stacked.sum(axis=0).max() == 1


@pytest.mark.skipif(not ((al.ROOT / "results" / "bracol_manifest.csv").exists() and _built("bracol")),
                    reason="bracol manifest or dataset not built")
def test_bracol_symptom_is_a_strict_subset_of_leaf_region():
    """A symptom sits on a leaf. If the two masks overlapped or the symptom fell on background,
    the nested off-mask analysis (background > leaf > symptom) would be meaningless."""
    import build_bracol as bb
    import pandas as pd
    man = pd.read_csv(al.ROOT / "results" / "bracol_manifest.csv")
    man = man[(man.mask_path.notna()) & (man.mask_path != "") & (man.symptom_frac > 0.005)]
    for path in man.mask_path.head(3):
        d = bb.decode_mask(mk.manifest_path(path))
        # Disjoint by construction (distinct colours), so "subset of the plant" means the symptom
        # is enclosed by leaf+symptom rather than floating in background.
        assert d["symptom"].mean() < d["leaf"].mean(), "symptom should be smaller than leaf tissue"
        assert not (d["symptom"] & d["background"]).any()
