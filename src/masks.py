"""Ground-truth masks for the evaluation subset, per dataset, with verified path recovery.

Localisation scoring needs "the mask for eval image i", and each dataset stores that differently:

    plantvillage  the shipped segmented/ composites -> a *leaf silhouette*, ~60% of the frame.
                  Delegated to experiment_masks.py (verified recovery).
    plantseg      per-image PNG label maps -> the *diseased region*, ~14% of the frame at the
                  median. Keyed through results/plantseg_manifest.csv.
    bracol        one RGB map with background/leaf/symptom classes; scored against the symptom
                  by default (see BRACOL_DEFAULT_REGION). Keyed through results/bracol_manifest.csv.
    carrotweeds   per-chip PNG masks -> the *bounding box* of the labelled plant inside a chip
                  padded to twice the box, ~25% of the frame, unioned with same-class
                  neighbours. Keyed through results/carrotweeds_manifest.csv like PlantSeg.
    deepweeds     none. Callers must handle an empty return rather than assume masks exist.

The distinction matters for reading any off-mask number: on PlantVillage "off-mask" means off the
*plant*, on PlantSeg it means off the *lesion*. Their chance off-mask masses differ, so the two
are not comparable as numbers - only as answers to their own question.

Path recovery is verified, not assumed: every recovered file is re-loaded through the
eval transform and compared against the stored images.npy, and the loader raises unless the match
is bit-exact. A silently misaligned mask would produce plausible off-mask numbers that mean nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import datasets as ds  # noqa: E402

MANIFEST = al.ROOT / "results" / "plantseg_manifest.csv"
BRACOL_MANIFEST = al.ROOT / "results" / "bracol_manifest.csv"
CARROTWEEDS_MANIFEST = al.ROOT / "results" / "carrotweeds_manifest.csv"


def manifest_path(p) -> Path:
    """A manifest stores paths relative to the repo root; an absolute one passes unchanged."""
    return al.ROOT / p

# BRACOL annotates background/leaf/symptom in one RGB map (build_bracol.MASK_COLOURS), so it is the
# only dataset where "off-mask" can mean off-the-plant *or* off-the-lesion on the same images. That
# makes it the cleanest test of whether an explanation finds the plant or the diagnosis: the two
# questions differ only in which mask you score against, with the model and images held fixed.
BRACOL_DEFAULT_REGION = "symptom"

# "plant" is leaf | symptom. The mask's `leaf` class covers only *asymptomatic* tissue - symptom
# pixels are a separate class - so `leaf` alone is the wrong target for a background-vs-plant test:
# it would count lesions as off-plant. Anything asking "is this attribution on the plant at all?"
# (off-plant mass) wants this; anything asking "is it on the diagnosis?" wants "symptom".
BRACOL_COMPOSITE_REGIONS = {"plant": ("leaf", "symptom")}

# Same geometry as datasets.build_transforms(train=False) but nearest-neighbour: the label map is
# thresholded at native resolution first, so resampling must not invent intermediate values.
MASK_GEOM = transforms.Compose([
    transforms.Resize(int(ds.IMAGE_SIZE * 1.14),
                      interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(ds.IMAGE_SIZE),
])


def _verify_paths(dataset: str, arch: str, paths: list[Path], n: int) -> None:
    """Abort unless the recovered files re-load bit-exactly to the stored attribution inputs."""
    d = al.EXPL_DIR / f"{dataset}_{arch}"
    stored = np.load(d / "images.npy", mmap_mode="r")
    tf = ds.build_transforms(False)
    worst = 0.0
    for i in range(n):
        t = tf(Image.open(paths[i]).convert("RGB")).numpy()
        worst = max(worst, float(np.abs(t - np.asarray(stored[i])).max()))
    if worst > 0:
        raise SystemExit(f"[ABORT] recovered paths for {dataset}/{arch} do not match "
                         f"{d / 'images.npy'} (max abs {worst:.3e}); mask alignment would be wrong")
    print(f"  {dataset}/{arch}: {n} paths recovered, pixel-exact against images.npy", flush=True)


def _plantseg(arch: str, n: int) -> tuple[np.ndarray, list[int]]:
    if not MANIFEST.exists():
        raise SystemExit(f"[ABORT] {MANIFEST} not found - run src/build_plantseg.py first")
    manifest = pd.read_csv(MANIFEST).set_index("image")

    test_set, _ = ds.load_dataset("plantseg", "test", seed=42)
    full = test_set.dataset
    paths = [Path(full.samples[test_set.indices[i]][0]) for i in range(n)]
    _verify_paths("plantseg", arch, paths, n)

    masks, keep = [], []
    for i, p in enumerate(paths):
        # The ImageFolder entry is a symlink whose basename is the manifest key.
        row = manifest.loc[p.name] if p.name in manifest.index else None
        if row is None:
            continue
        label = np.asarray(Image.open(manifest_path(row.mask_path)))
        if label.ndim == 3:                      # defensive: some releases ship RGB label maps
            label = label.max(axis=2)
        # Label maps are class-index encoded (a single non-zero id per disease), so ">0" is the
        # lesion and is what reproduces the manifest's own mask_ratio.
        fg = Image.fromarray(((label > 0).astype(np.uint8) * 255))
        masks.append(np.asarray(MASK_GEOM(fg)) > 127)
        keep.append(i)
    return np.asarray(masks), keep


def _bracol(arch: str, n: int, region: str = BRACOL_DEFAULT_REGION) -> tuple[np.ndarray, list[int]]:
    import build_bracol as bb
    if not BRACOL_MANIFEST.exists():
        raise SystemExit(f"[ABORT] {BRACOL_MANIFEST} not found - run src/build_bracol.py first")
    man = pd.read_csv(BRACOL_MANIFEST)
    man = man[man.mask_path.notna() & (man.mask_path != "")].set_index("id")

    test_set, _ = ds.load_dataset("bracol", "test", seed=42)
    full = test_set.dataset
    paths = [Path(full.samples[test_set.indices[i]][0]) for i in range(n)]
    _verify_paths("bracol", arch, paths, n)

    masks, keep = [], []
    for i, p in enumerate(paths):
        leaf_id = int(p.stem)
        if leaf_id not in man.index:
            continue          # only a subset of the leaves is annotated
        decoded = bb.decode_mask(manifest_path(man.loc[leaf_id, "mask_path"]))
        if region in BRACOL_COMPOSITE_REGIONS:
            parts = BRACOL_COMPOSITE_REGIONS[region]
            combined = np.logical_or.reduce([decoded[p] for p in parts])
        else:
            combined = decoded[region]
        fg = Image.fromarray((combined.astype(np.uint8) * 255))
        masks.append(np.asarray(MASK_GEOM(fg)) > 127)
        keep.append(i)
    return np.asarray(masks), keep


def _carrotweeds(arch: str, n: int) -> tuple[np.ndarray, list[int]]:
    """Box masks, one per chip, rasterised by build_carrotweeds.py at the chip's own pixel size
    so MASK_GEOM applies the same Resize+CenterCrop geometry as the image transform."""
    if not CARROTWEEDS_MANIFEST.exists():
        raise SystemExit(f"[ABORT] {CARROTWEEDS_MANIFEST} not found - run src/build_carrotweeds.py first")
    manifest = pd.read_csv(CARROTWEEDS_MANIFEST).set_index("image")

    test_set, _ = ds.load_dataset("carrotweeds", "test", seed=42)
    full = test_set.dataset
    paths = [Path(full.samples[test_set.indices[i]][0]) for i in range(n)]
    _verify_paths("carrotweeds", arch, paths, n)

    masks, keep = [], []
    for i, p in enumerate(paths):
        if p.name not in manifest.index:
            continue          # every chip has a mask by construction; a miss is a stale manifest
        label = np.asarray(Image.open(manifest_path(manifest.loc[p.name, "mask_path"])))
        if label.ndim == 3:
            label = label.max(axis=2)
        fg = Image.fromarray(((label > 0).astype(np.uint8) * 255))
        masks.append(np.asarray(MASK_GEOM(fg)) > 127)
        keep.append(i)
    return np.asarray(masks), keep


def _plantvillage(arch: str, n: int) -> tuple[np.ndarray, list[int]]:
    import experiment_masks as em
    index = em.segmented_index()
    paths = em.eval_paths(arch)
    masks, keep = [], []
    for i in range(n):
        p = paths[i]
        seg = index.get((p.parent.name, p.stem.split("___")[-1]))
        if seg is not None:
            masks.append(em.ground_truth_mask(seg))
            keep.append(i)
    return np.asarray(masks), keep


LOADERS = {"plantvillage": _plantvillage, "plantseg": _plantseg, "bracol": _bracol,
           "carrotweeds": _carrotweeds}


def has_masks(dataset: str) -> bool:
    return dataset in LOADERS


def load_eval_masks(dataset: str, arch: str, n: int | None = None, **kwargs):
    """(masks, kept_indices) for the first n eval images. kept_indices indexes the eval subset,
    so callers must select attributions with it rather than assuming alignment."""
    if dataset not in LOADERS:
        raise ValueError(f"{dataset} has no ground-truth masks; check masks.has_masks() first")
    return LOADERS[dataset](arch, al.N_STATS if n is None else n, **kwargs)
