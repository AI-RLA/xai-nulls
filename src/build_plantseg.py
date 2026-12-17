"""Turn the PlantSeg release into an ImageFolder dataset with a mask manifest.

PlantSeg (Wei et al., Scientific Data 2025; CC-BY-4.0, https://zenodo.org/records/14935094).
Masks cover the diseased region; in-the-wild images without a uniform backdrop.

Design decisions:

  Official splits are preserved. The authors partition a web-scraped dataset, which is exactly the
  situation where re-pooling and re-splitting would scatter near-duplicates across the boundary.

  Symlinks, not copies.

  Class selection is by *training* count only, so the choice cannot be informed by the test set.

Usage (CPU, seconds):
    python src/build_plantseg.py
    python src/build_plantseg.py --n-classes 20
Writes data/plantseg/{train,val,test}/<class>/ and results/plantseg_manifest.csv.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "plantseg_raw" / "plantsegv3"
OUT = ROOT / "data" / "plantseg"
SPLIT_DIRS = {"Training": "train", "Validation": "val", "Test": "test"}

# 114 diseases with a median of 53 training images is a long tail, not a classification task.
# 15 keeps every retained class above ~115 training images while still spanning several hosts
# and symptom types. Everything dropped is reported, never silently.
DEFAULT_N_CLASSES = 15


def slug(name: str) -> str:
    """'wheat stripe rust' -> 'wheat_stripe_rust'. ImageFolder sorts on this, so it also fixes
    the class ordering; the checkpoint stores the class list either way."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-classes", type=int, default=DEFAULT_N_CLASSES)
    ap.add_argument("--force", action="store_true", help="rebuild even if data/plantseg exists")
    args = ap.parse_args()

    meta_path = RAW / "Metadatav2.csv"
    if not meta_path.exists():
        raise SystemExit(f"[ABORT] {meta_path} not found - unzip plantsegv3.zip first")
    # 'Label file' and 'Mask ratio' contain spaces, which itertuples() renames to positional
    # _N attributes - brittle against any column reordering upstream. Rename once, up front.
    meta = pd.read_csv(meta_path).rename(columns={"Label file": "label_file",
                                                  "Mask ratio": "mask_ratio"})

    if OUT.exists() and not args.force:
        raise SystemExit(f"[ABORT] {OUT} exists; pass --force to rebuild")

    train_counts = meta[meta.Split == "Training"].Disease.value_counts()
    keep = list(train_counts.head(args.n_classes).index)
    dropped = train_counts.iloc[args.n_classes:]
    print(f"[INFO] {meta.Disease.nunique()} diseases in the release; keeping the "
          f"{len(keep)} with the most training images "
          f"({train_counts.head(args.n_classes).min()}-{train_counts.max()} each)")
    print(f"[INFO] dropped {len(dropped)} classes / {int(dropped.sum())} training images "
          f"(largest dropped: {dropped.index[0]!r} at {int(dropped.iloc[0])})")

    sel = meta[meta.Disease.isin(keep)].copy()
    # "class" is a Python keyword, so itertuples() would rename it positionally.
    sel["cls"] = sel.Disease.map(slug)
    sel["split"] = sel.Split.map(SPLIT_DIRS)

    rows, missing = [], []
    for r in sel.itertuples():
        img = RAW / "images" / r.split / r.Name
        mask = RAW / "annotations" / r.split / r.label_file
        if not img.exists() or not mask.exists():
            missing.append(r.Name)
            continue
        link_dir = OUT / r.split / r.cls
        link_dir.mkdir(parents=True, exist_ok=True)
        link = link_dir / r.Name
        if not link.exists():
            link.symlink_to(img.resolve())
        rows.append({"split": r.split, "class": r.cls, "image": r.Name,
                     "image_path": str(img.resolve().relative_to(ROOT)),
                     "mask_path": str(mask.resolve().relative_to(ROOT)),
                     "mask_ratio": r.mask_ratio, "resolution": r.Resolution,
                     "plant": r.Plant, "disease": r.Disease})

    if missing:
        print(f"[WARN] {len(missing)} rows had no file on disk (e.g. {missing[0]}) - skipped")

    manifest = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "plantseg_manifest.csv"
    manifest.to_csv(out_csv, index=False)

    print("\n=== built dataset ===")
    print(manifest.groupby("split").size().to_string())
    print(f"\nclasses: {manifest['class'].nunique()}")
    print(manifest.groupby(["split", "class"]).size().unstack(0).fillna(0).astype(int).to_string())
    mr = manifest.mask_ratio
    print(f"\nmask ratio (the diseased fraction of the frame): mean {mr.mean():.4f}  "
          f"median {mr.median():.4f}  p10 {mr.quantile(.1):.4f}  p90 {mr.quantile(.9):.4f}")
    print(f"=> chance off-mask mass is {1 - mr.mean():.3f} on average")
    print(f"\nSaved -> {OUT}\n         {out_csv}")


if __name__ == "__main__":
    main()
