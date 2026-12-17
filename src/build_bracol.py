"""Turn the BRACOL release into an ImageFolder dataset with a leaf+symptom mask manifest.

BRACOL (Esgario et al.; CC-BY-4.0, DOI 10.17632/yy2k5y8mxg.1). Its 500 annotated pairs carry a
three-class mask:

    background (0,0,0)    leaf (0,176,0)    symptom (255,0,0)

Acquire it from the authors' Google Drive mirror, not from Mendeley - the Mendeley archive is
truncated. src/recover_bracol.py is a fallback for that archive.

    gdown 15YHebAGrx1Vhv8-naave-R5o3Uo70jsm
    unzip -q coffee-datasets.zip -d data/bracol_raw/

Verified before building: segmentation/images/* are bit-identical to the corresponding
leaf/images/* (maxdiff 0), so a mask may be applied to the classification image directly.

Usage (CPU, seconds):
    python src/build_bracol.py
Writes data/bracol/<class>/ and results/bracol_manifest.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "bracol_raw" / "coffee-datasets"
OUT = ROOT / "data" / "bracol"

# From leaf/legend.txt. 5 = "undetermined", which is not a class - it is the annotator declining to
# choose - so it is dropped rather than trained on, and the count is reported.
STRESS_NAMES = {0: "healthy", 1: "miner", 2: "rust", 3: "phoma", 4: "cercospora"}
UNDETERMINED = 5

# From segmentation/annotations-info.txt. Matched with a tolerance because the PNGs are stored
# as RGB and a strict equality would be brittle to any re-encoding.
MASK_COLOURS = {"background": (0, 0, 0), "leaf": (0, 176, 0), "symptom": (255, 0, 0)}
COLOUR_TOL = 30


def decode_mask(path: Path) -> dict[str, np.ndarray]:
    """{class name: boolean mask} from the RGB-coded annotation."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return {name: (np.abs(a - np.array(c)).sum(axis=2) < COLOUR_TOL)
            for name, c in MASK_COLOURS.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if data/bracol exists")
    args = ap.parse_args()

    csv = RAW / "leaf" / "dataset.csv"
    if not csv.exists():
        raise SystemExit(f"[ABORT] {csv} not found - see this module's docstring for acquisition")
    if OUT.exists() and not args.force:
        raise SystemExit(f"[ABORT] {OUT} exists; pass --force to rebuild")

    d = pd.read_csv(csv)
    n_undet = int((d.predominant_stress == UNDETERMINED).sum())
    d = d[d.predominant_stress != UNDETERMINED].copy()
    d["cls"] = d.predominant_stress.map(STRESS_NAMES)
    print(f"[INFO] {len(d)} labelled leaves across {d.cls.nunique()} classes; "
          f"dropped {n_undet} 'undetermined'")

    # Index the 500 annotated pairs by leaf id.
    ann = {int(p.name.split("_")[0]): p
           for p in (RAW / "segmentation" / "annotations").rglob("*.png")}
    print(f"[INFO] {len(ann)} segmentation masks found")

    rows, missing = [], []
    for r in d.itertuples():
        img = RAW / "leaf" / "images" / f"{r.id}.jpg"
        if not img.exists():
            missing.append(r.id)
            continue
        link_dir = OUT / r.cls
        link_dir.mkdir(parents=True, exist_ok=True)
        link = link_dir / f"{r.id}.jpg"
        if not link.exists():
            link.symlink_to(img.resolve())

        row = {"id": r.id, "class": r.cls, "severity": r.severity,
               "image_path": str(img.resolve().relative_to(ROOT)), "mask_path": "",
               "leaf_frac": np.nan, "symptom_frac": np.nan}
        if r.id in ann:
            m = decode_mask(ann[r.id])
            accounted = sum(v.mean() for v in m.values())
            if accounted < 0.99:
                print(f"[WARN] id {r.id}: mask colours account for only {accounted:.3f} "
                      f"of pixels; check COLOUR_TOL")
            row.update(mask_path=str(ann[r.id].resolve().relative_to(ROOT)),
                       leaf_frac=float(m["leaf"].mean()),
                       symptom_frac=float(m["symptom"].mean()))
        rows.append(row)

    if missing:
        print(f"[WARN] {len(missing)} labelled ids had no image file - skipped")

    man = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "bracol_manifest.csv"
    man.to_csv(out_csv, index=False)

    print("\n=== built dataset ===")
    print(man.groupby("class").size().to_string())
    seg = man[man.mask_path != ""]
    print(f"\nwith ground-truth masks: {len(seg)}")
    print(f"leaf fraction    mean {seg.leaf_frac.mean():.4f}  median {seg.leaf_frac.median():.4f}")
    print(f"symptom fraction mean {seg.symptom_frac.mean():.4f}  "
          f"median {seg.symptom_frac.median():.4f}  p90 {seg.symptom_frac.quantile(.9):.4f}")
    print(f"=> chance off-symptom mass {1 - seg.symptom_frac.mean():.4f}, "
          f"chance off-leaf mass {1 - seg.leaf_frac.mean():.4f}")
    print("   (full-frame fractions; the eval centre-crop changes both - masks.py reports the "
          "post-crop values it actually scores)")
    print(f"\nSaved -> {OUT}\n         {out_csv}")


if __name__ == "__main__":
    main()
