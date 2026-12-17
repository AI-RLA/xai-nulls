"""Canonical implementations of the input-dependence controls.

Shared statistics; tests/test_analysis_lib.py checks them against results/qualitative_summary.csv.

Pure numpy/scipy/skimage - no torch, so this stays importable without a CUDA library path
(see metric_meta.py for the same reasoning).
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, disk, remove_small_objects
from skimage.transform import resize

ROOT = Path(__file__).resolve().parent.parent
EXPL_DIR = ROOT / "results" / "explanations"
DATA_ROOTS = {
    "plantvillage": ROOT / "data" / "plantvillage_raw" / "raw" / "color",
    "deepweeds": ROOT / "data" / "deepweeds_raw" / "by_class",
    # PlantSeg ships its own partition, so its classes live one level down (see
    # datasets.OFFICIAL_SPLIT_DATASETS); class_names() handles that.
    "plantseg": ROOT / "data" / "plantseg",
    "bracol": ROOT / "data" / "bracol",
    # Per-plant chips cut from a detection dataset, split by photograph; official layout.
    "carrotweeds": ROOT / "data" / "carrotweeds",
}

# Method sets differ by architecture - see explain.py CNN_METHODS / VIT_METHODS.
COMBO_METHODS = {
    ("plantvillage", "resnet50"): ["gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("plantvillage", "vit_b16"): ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("deepweeds", "resnet50"): ["gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("deepweeds", "vit_b16"): ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("plantseg", "resnet50"): ["gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("plantseg", "vit_b16"): ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("bracol", "resnet50"): ["gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("bracol", "vit_b16"): ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("carrotweeds", "resnet50"): ["gradcam", "integrated_gradients", "kernelshap", "lime"],
    ("carrotweeds", "vit_b16"): ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"],
}

# COMBOS = the original four combos, which tests pin; use ALL_COMBOS for every dataset.
COMBOS = [("plantvillage", "resnet50"), ("plantvillage", "vit_b16"),
          ("deepweeds", "resnet50"), ("deepweeds", "vit_b16")]
ALL_COMBOS = list(COMBO_METHODS)

# Sample sizes the paper's numbers use. Kept here so experiments cannot silently
# disagree with each other.
N_STATS = 200   # coherence, top-5% mass, off-leaf mass
N_PAIRS = 80    # cross-image r (O(n^2) pairs)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)


def denorm(image_chw):
    """Undo datasets.py's Normalize -> displayable HxWx3 in [0, 1]."""
    return np.clip(image_chw * IMAGENET_STD + IMAGENET_MEAN, 0, 1).transpose(1, 2, 0)


def class_names(dataset):
    """ImageFolder assigns labels in sorted-directory order; re-deriving the names from the
    class directories reproduces the training-time mapping exactly."""
    root = DATA_ROOTS[dataset]
    if (root / "train").is_dir():          # dataset with an official split
        root = root / "train"
    if not root.exists():
        return None
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def load_combo(dataset, arch, methods=None, n=None):
    """Returns (images, labels, {method: attributions}), memory-mapped."""
    d = EXPL_DIR / f"{dataset}_{arch}"
    sl = slice(None) if n is None else slice(0, n)
    images = np.load(d / "images.npy", mmap_mode="r")[sl]
    labels = np.load(d / "labels.npy")[sl]
    methods = methods or COMBO_METHODS[(dataset, arch)]
    attrs = {m: np.load(d / f"attr_{m}.npy", mmap_mode="r")[sl] for m in methods}
    return images, labels, attrs


# --------------------------------------------------------------------------------------
# Coherence / concentration
# --------------------------------------------------------------------------------------

def spatial_autocorr(attr_hw):
    """Mean lag-1 Pearson autocorrelation, averaged over the two axes.

    NOTE: this is scale-dependent by construction - a map upsampled from a coarse grid
    scores near 1.0 whatever it contains. Use resample() to put methods on a common grid
    before comparing them as "readability".
    """
    x = (attr_hw - attr_hw.mean()) / (attr_hw.std() + 1e-12)
    return 0.5 * ((x[:, :-1] * x[:, 1:]).mean() + (x[:-1, :] * x[1:, :]).mean())


def top_k_mass(attr_stack, frac=0.05):
    """Share of total |attribution| carried by the strongest `frac` of cells."""
    flat = np.abs(attr_stack).reshape(len(attr_stack), -1)
    share = flat / (flat.sum(axis=1, keepdims=True) + 1e-12)
    k = max(1, int(frac * share.shape[1]))
    return np.sort(share, axis=1)[:, ::-1][:, :k].sum(axis=1)


def cross_image_r(stack):
    """Mean pairwise Pearson r between the flattened maps of *different* images."""
    flat = stack.reshape(len(stack), -1)
    z = (flat - flat.mean(axis=1, keepdims=True)) / (flat.std(axis=1, keepdims=True) + 1e-12)
    corr = (z @ z.T) / flat.shape[1]
    iu = np.triu_indices(len(flat), k=1)
    return corr[iu].mean()


def normalised_abs(attr_stack):
    """|attr| with each map summing to 1 - the form the cross-image statistics use."""
    flat = np.abs(np.asarray(attr_stack, dtype=np.float64)).reshape(len(attr_stack), -1)
    return flat / (flat.sum(axis=1, keepdims=True) + 1e-12)


def display_norm(attr_hw, pct=99.0):
    """|attr| scaled to [0, 1] by its `pct`-th percentile and clipped - for *rendering only*.

    p99 scaling is for display only: dividing by the maximum blacks out heavy-tailed maps, whose
    structure is there but sits far below a single outlier. Percentile scaling costs the top ~1%
    of pixels their relative ordering, so it is never used for statistics; use normalised_abs for
    anything measured.
    """
    a = np.abs(np.asarray(attr_hw, dtype=np.float64))
    hi = np.percentile(a, pct)
    if hi <= 0:                       # all-zero map, or one so sparse the percentile misses it
        hi = a.max()
    return np.clip(a / (hi + 1e-12), 0, 1)


# --------------------------------------------------------------------------------------
# Resolution handling
# --------------------------------------------------------------------------------------

def resample(attr_stack, grid):
    """Area-average each map down to `grid` x `grid`. Anti-aliased, so this is a genuine
    band-limit rather than subsampling."""
    out = np.empty((len(attr_stack), grid, grid), dtype=np.float64)
    for i, m in enumerate(attr_stack):
        out[i] = resize(np.asarray(m, dtype=np.float64), (grid, grid),
                        order=1, anti_aliasing=True, preserve_range=True)
    return out


def reconstruction_r(attr_stack, grid):
    """Correlation between each map and its own coarse-grid reconstruction.

    ~1.0 means the map carries no detail finer than `grid`, i.e. its apparent smoothness is
    an upsampling artifact. ~0.0 means genuinely pixel-level structure.
    """
    rs = []
    for m in attr_stack:
        m = np.asarray(m, dtype=np.float64)
        small = resize(m, (grid, grid), order=1, anti_aliasing=True, preserve_range=True)
        back = resize(small, m.shape, order=1, anti_aliasing=False, preserve_range=True)
        if m.std() < 1e-12 or back.std() < 1e-12:
            continue
        rs.append(np.corrcoef(m.ravel(), back.ravel())[0, 1])
    return float(np.mean(rs)) if rs else float("nan")


# --------------------------------------------------------------------------------------
# PlantVillage leaf masks
# --------------------------------------------------------------------------------------

def leaf_mask(image_hwc):
    """Rough leaf silhouette: the PlantVillage backdrop is grey, so saturation separates it."""
    saturation = rgb2hsv(image_hwc)[..., 1]
    mask = saturation > threshold_otsu(saturation)
    mask = binary_closing(mask, disk(5))
    mask = binary_fill_holes(mask)
    return remove_small_objects(mask, 500)


def usable(image_hwc, mask):
    """Keep only 'discrete object on a uniform backdrop' images - the ones where
    'attribution outside the leaf' actually means something."""
    background = ~mask
    return (0.08 < mask.mean() < 0.85 and background.sum() > 2000
            and image_hwc[background].std() < 0.10)


def off_mask_mass(attr_hw, mask):
    """Share of |attribution| landing outside `mask`."""
    h = np.abs(np.asarray(attr_hw, dtype=np.float64))
    total = h.sum()
    return float(h[~mask].sum() / total) if total > 0 else float("nan")


def centred_gaussian(sigma, size=224):
    """The content-free control: a fixed blob that never sees the image."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    return np.exp(-(((yy - c) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2)))
