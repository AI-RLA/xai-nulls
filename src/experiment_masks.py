"""Does the off-leaf mass result survive ground-truth leaf masks?

Checks off-leaf mass against PlantVillage's ground-truth leaf masks and the usable() filter.
The off-leaf numbers in `results/qualitative_summary.csv` (`background_mass`) rest on two
heuristics:

    1. the mask itself - Otsu on HSV saturation (`analysis_lib.leaf_mask`);
    2. the `usable()` filter, which drops images whose backdrop is not uniform enough.

PlantVillage ships its own `segmented/` masks, so both can be replaced with ground truth.
This script crosses the two changes rather than making them at once:

              | subset=usable          subset=all
    ----------+-------------------------------------------
    otsu      | Otsu, usable            filter's effect
    gt        | mask's effect           both replaced

`usable` is *always* evaluated against the Otsu mask, so that "subset" stays orthogonal to
"mask" and the four cells differ in exactly one factor each.

Recovering which files the eval subset contains
-----------------------------------------------
`explain.py` stores `images.npy` but not the source paths, so they are re-derived: the split
is a seeded `random_split` (datasets.py), and explain.py takes `range(n_eval)` of the test
subset in order. That reconstruction is *verified*, not assumed - every recovered file is
re-loaded through the eval transform and compared against the stored tensor, and the script
aborts unless all 500 match bit-exactly.

Usage (from the repo root, CPU only, ~2 min):
    python src/experiment_masks.py
Writes results/mask_control.csv and results/mask_agreement.csv.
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

SEG_ROOT = al.ROOT / "data" / "plantvillage_raw" / "raw" / "segmented"
DATASET = "plantvillage"                     # the only dataset with leaf-silhouette masks
ARCHES = ["resnet50", "vit_b16"]
N_EVAL = 500                                 # explain.py --n-eval

# Off-leaf mass is monotone in sigma, so all three are reported.
GAUSSIAN_SIGMAS = [40, 56, 70]

# The segmented JPEGs are the leaf composited on black. A hard >0 test would keep JPEG
# ringing around the silhouette; the foreground fraction is flat from ~8 to ~32 (see
# threshold_sensitivity()), so 8 sits on the plateau rather than on either cliff.
FG_THRESHOLD = 8
SENSITIVITY_THRESHOLDS = [4, 8, 16, 32]

# Same geometry as datasets.build_transforms(train=False), but nearest-neighbour: the mask is
# thresholded at native resolution first, so resizing must not interpolate new values.
_MASK_GEOM = transforms.Compose([
    transforms.Resize(int(ds.IMAGE_SIZE * 1.14),
                      interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(ds.IMAGE_SIZE),
])


def segmented_index() -> dict[tuple[str, str], Path]:
    """Map (class dir, image key) -> segmented file.

    Keyed on the part after '___' because the two directories disagree on prefixes: in
    Corn_(maize)___Common_rust_ the color/ files have lost their UUID while the segmented/
    ones kept it (1192 files either way). Matching on the trailing 'RS_Rust NNNN' recovers
    those; every other class matches on the full stem anyway.
    """
    index: dict[tuple[str, str], Path] = {}
    for class_dir in sorted(p for p in SEG_ROOT.iterdir() if p.is_dir()):
        for f in class_dir.iterdir():
            stem = f.stem.replace("_final_masked", "")
            index[(class_dir.name, stem.split("___")[-1])] = f
    return index


def eval_paths(arch: str) -> list[Path]:
    """The source files behind results/explanations/{DATASET}_{arch}/images.npy, verified."""
    test_set, _ = ds.load_dataset(DATASET, "test", seed=42)
    full = test_set.dataset
    paths = [Path(full.samples[test_set.indices[i]][0]) for i in range(N_EVAL)]
    labels = np.array([full.samples[test_set.indices[i]][1] for i in range(N_EVAL)])

    d = al.EXPL_DIR / f"{DATASET}_{arch}"
    stored_images = np.load(d / "images.npy", mmap_mode="r")
    stored_labels = np.load(d / "labels.npy")
    if not np.array_equal(labels, stored_labels[:N_EVAL]):
        raise SystemExit(f"[ABORT] recovered labels disagree with {d/'labels.npy'}")

    tf = ds.build_transforms(False)
    worst = 0.0
    for i, p in enumerate(paths):
        t = tf(Image.open(p).convert("RGB")).numpy()
        worst = max(worst, float(np.abs(t - np.asarray(stored_images[i])).max()))
    if worst > 0:
        raise SystemExit(f"[ABORT] re-loaded pixels differ from {d/'images.npy'} "
                         f"(max abs {worst:.3e}); the path reconstruction is wrong")
    print(f"  {arch}: {N_EVAL} paths recovered, pixel-exact against images.npy")
    return paths


def ground_truth_mask(seg_path: Path, threshold: int = FG_THRESHOLD) -> np.ndarray:
    """Leaf silhouette from PlantVillage's own segmented/ image, cropped like the input."""
    seg = np.asarray(Image.open(seg_path).convert("RGB"))
    fg = (seg.max(axis=2) > threshold).astype(np.uint8) * 255
    return np.asarray(_MASK_GEOM(Image.fromarray(fg))) > 127


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def build_masks(paths: list[Path], images: np.ndarray, index: dict) -> tuple[list, list]:
    """Per image: (otsu mask, gt mask or None, usable flag, rgb). Returns (records, missing)."""
    records, missing = [], []
    for i in range(al.N_STATS):
        p = paths[i]
        rgb = al.denorm(np.asarray(images[i]))
        otsu = al.leaf_mask(rgb)
        seg = index.get((p.parent.name, p.stem.split("___")[-1]))
        if seg is None:
            missing.append(f"{p.parent.name}/{p.name}")
        records.append({
            "i": i, "rgb": rgb, "otsu": otsu,
            "ground_truth": ground_truth_mask(seg) if seg else None,
            "usable": bool(al.usable(rgb, otsu)),
        })
    return records, missing


def off_leaf_rows(arch: str, records: list[dict]) -> list[dict]:
    """The 2x2 (mask x subset), plus the full n=200 Otsu/usable pool, for every method."""
    methods = al.COMBO_METHODS[(DATASET, arch)]
    _, _, attrs = al.load_combo(DATASET, arch, methods=methods, n=al.N_STATS)
    maps = {m: np.abs(np.asarray(attrs[m], dtype=np.float64)) for m in methods}
    # Content-free controls: one fixed blob per sigma, reused for every image.
    maps.update({f"centred_gaussian_s{s}":
                 np.broadcast_to(al.centred_gaussian(s, size=ds.IMAGE_SIZE),
                                 (al.N_STATS, ds.IMAGE_SIZE, ds.IMAGE_SIZE))
                 for s in GAUSSIAN_SIGMAS})
    all_methods = methods + [f"centred_gaussian_s{s}" for s in GAUSSIAN_SIGMAS]

    have_gt = [r for r in records if r["ground_truth"] is not None]
    cells = [
        # pool,            mask,           subset,   records
        ("all_200",        "otsu",         "usable", [r for r in records if r["usable"]]),
        ("mask_available", "otsu",         "usable", [r for r in have_gt if r["usable"]]),
        ("mask_available", "otsu",         "all",    have_gt),
        ("mask_available", "ground_truth", "usable", [r for r in have_gt if r["usable"]]),
        ("mask_available", "ground_truth", "all",    have_gt),
    ]

    rows = []
    for pool, mask_kind, subset, sel in cells:
        if not sel:
            continue
        chance = float(np.mean([(~r[mask_kind]).mean() for r in sel]))
        for method in all_methods:
            vals = np.array([al.off_mask_mass(maps[method][r["i"]], r[mask_kind])
                             for r in sel])
            # An all-zero attribution map has no mass to place, so off_mask_mass is NaN.
            # nanmean drops those silently; n_degenerate says how many were dropped, which
            # is the difference between "mean over 84" and "mean over 81".
            rows.append({
                "dataset": DATASET, "arch": arch, "method": method, "pool": pool,
                "mask": mask_kind, "subset": subset,
                "off_leaf_mass": round(float(np.nanmean(vals)), 4),
                "chance_off_leaf": round(chance, 4), "n": len(sel),
                "n_degenerate": int(np.isnan(vals).sum()),
            })
    return rows


def threshold_sensitivity(arch: str, records: list[dict], index: dict,
                          paths: list[Path]) -> pd.DataFrame:
    """Is the ground-truth answer an artifact of where we cut the JPEG background?"""
    methods = al.COMBO_METHODS[(DATASET, arch)]
    _, _, attrs = al.load_combo(DATASET, arch, methods=methods, n=al.N_STATS)
    head = "gradcam" if arch == "resnet50" else "vit_gradcam"
    head_maps = np.abs(np.asarray(attrs[head], dtype=np.float64))
    gauss = al.centred_gaussian(GAUSSIAN_SIGMAS[0], size=ds.IMAGE_SIZE)

    rows = []
    for t in SENSITIVITY_THRESHOLDS:
        masks = [(r["i"], ground_truth_mask(index[(paths[r["i"]].parent.name,
                                                   paths[r["i"]].stem.split("___")[-1])], t))
                 for r in records if r["ground_truth"] is not None]
        rows.append({
            "threshold": t,
            "fg_fraction": round(float(np.mean([m.mean() for _, m in masks])), 4),
            # nanmean: vit_gradcam emits some all-zero maps (reported separately).
            head: round(float(np.nanmean([al.off_mask_mass(head_maps[i], m)
                                          for i, m in masks])), 4),
            f"gaussian_s{GAUSSIAN_SIGMAS[0]}": round(
                float(np.mean([al.off_mask_mass(gauss, m) for _, m in masks])), 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    if not SEG_ROOT.exists():
        raise SystemExit(f"[ABORT] {SEG_ROOT} not found")
    index = segmented_index()
    print(f"segmented/ index: {len(index)} masks across "
          f"{len(set(k[0] for k in index))} classes\n")

    all_rows, agreement = [], []
    for arch in ARCHES:
        paths = eval_paths(arch)
        images, _, _ = al.load_combo(DATASET, arch, methods=[], n=al.N_STATS)
        records, missing = build_masks(paths, images, index)
        n_gt = sum(r["ground_truth"] is not None for r in records)
        n_usable = sum(r["usable"] for r in records)
        print(f"  {arch}: ground-truth mask for {n_gt}/{al.N_STATS}; "
              f"usable() keeps {n_usable}/{al.N_STATS} "
              f"({100 * (1 - n_usable / al.N_STATS):.1f}% rejected)")
        if missing:
            print(f"    no segmented/ counterpart: {len(missing)} "
                  f"(e.g. {missing[0]})")

        ious = [iou(r["otsu"], r["ground_truth"]) for r in records if r["ground_truth"] is not None]
        ious_u = [iou(r["otsu"], r["ground_truth"]) for r in records
                  if r["ground_truth"] is not None and r["usable"]]
        agreement.append({"arch": arch, "n_ground_truth": n_gt, "n_usable": n_usable,
                          "usable_rejection_rate": round(1 - n_usable / al.N_STATS, 4),
                          "iou_all": round(float(np.mean(ious)), 4),
                          "iou_usable": round(float(np.mean(ious_u)), 4),
                          "gt_fg_fraction": round(
                              float(np.mean([r["ground_truth"].mean() for r in records
                                             if r["ground_truth"] is not None])), 4),
                          "otsu_fg_fraction": round(
                              float(np.mean([r["otsu"].mean() for r in records])), 4)})
        all_rows += off_leaf_rows(arch, records)

        print(f"\n  --- {arch}: threshold sensitivity (ground-truth mask) ---")
        print(threshold_sensitivity(arch, records, index, paths).to_string(index=False))
        print()

    df = pd.DataFrame(all_rows)
    out = al.ROOT / "results" / "mask_control.csv"
    df.to_csv(out, index=False)
    agree = pd.DataFrame(agreement)
    agree_out = al.ROOT / "results" / "mask_agreement.csv"
    agree.to_csv(agree_out, index=False)

    print("=== Otsu vs ground truth: mask agreement ===")
    print(agree.to_string(index=False))

    for arch in ARCHES:
        print(f"\n=== off-leaf mass, {DATASET}/{arch} (lower = more mass on the leaf) ===")
        sub = df[(df.arch == arch) & (df.pool == "mask_available")]
        print(sub.pivot_table(index="method", columns=["mask", "subset"],
                              values="off_leaf_mass", sort=False).to_string())
        pub = df[(df.arch == arch) & (df.pool == "all_200")]
        print(f"  chance level: otsu {sub[sub['mask'] == 'otsu'].chance_off_leaf.iloc[0]:.3f}"
              f" / ground truth "
              f"{sub[sub['mask'] == 'ground_truth'].chance_off_leaf.iloc[0]:.3f}")
        print("  published-pool (n=200, otsu, usable) reproduction: "
              + ", ".join(f"{r.method}={r.off_leaf_mass:.3f}" for r in pub.itertuples()))
        degen = pub[pub.n_degenerate > 0]
        for r in degen.itertuples():
            print(f"  [WARN] {r.method}: {r.n_degenerate} of {r.n} maps are all-zero, so this "
                  f"mean is over {r.n - r.n_degenerate}, not {r.n}")

    print(f"\nSaved -> {out}\n         {agree_out}")


if __name__ == "__main__":
    main()
