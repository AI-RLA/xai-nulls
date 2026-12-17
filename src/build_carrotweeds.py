"""Turn the CarrotWeeds detection release into an ImageFolder dataset of per-plant chips with box masks.

CarrotWeeds (Koch, Suhr, Schütte et al., ATB Potsdam / TU Berlin; CC-BY-4.0,
DOI 10.5281/zenodo.22875347, v1.0.0, 2026-09-28) is a *detection* dataset: 3,266 top-down field
photographs of carrot rows, every plant annotated with a Pascal-VOC bounding box and a keypoint on
its apical meristem, 19,339 instances in 21 classes. It is the only weed dataset in the project with
localisation ground truth (DeepWeeds has none), and the only one where the object is not centred in
the frame by construction.

The pipeline wants one label and one binary mask per 224 px image, so each annotated plant becomes a
**chip**: a square window of side PAD x the larger box dimension, centred on the box, shifted (never
padded) to stay inside the photograph. The mask is the box in chip coordinates, ~25% of the frame
for an unclamped chip, unioned with any other box of the *same* class that intersects the window
(so a neighbouring carrot inside a carrot chip is not scored as off-mask). Boxes of other classes
in the window are counted, not masked: they are the distractors a field classifier actually faces.

Design decisions worth their cost:

  Shift, don't pad. Edge replication would manufacture texture at the border that both the model
  and the image-only maps (Sobel, excess green) could lock onto. A shifted window keeps every
  chip pixel real; the price is that a plant near the photograph's edge is off-centre in its chip,
  which this project wants to see rather than hide (shift_x/shift_y are in the manifest).

  Real files, not symlinks. Chips are crops, so there is nothing to link to. They are written as
  JPEG q95 without chroma subsampling at a fixed OUT_SIDE to keep training I/O low. The mask
  is rasterised directly at OUT_SIDE from the box coordinates, so it is exact, and it has the same
  pixel size as the chip, which masks.MASK_GEOM requires.

  Split by photograph, stratified by acquisition session. ~6 plants per photograph and five
  sessions on consecutive days: a chip-level split would put neighbours from one photo on both
  sides of the boundary. The split is written to disk as
  <root>/<split>/<class>/ and registered in datasets.OFFICIAL_SPLIT_DATASETS.

  Five classes with >= 500 instances. The other sixteen are below 1% each (several below 12
  instances) and cannot be trained on; they are reported, never silently dropped.

Acquisition (login node for curl only; everything else through src/slurm/carrotweeds_build.sbatch):

    curl -L -C - -o data/CarrotWeeds.zip "https://zenodo.org/records/22875347/files/CarrotWeeds.zip?download=1"
    sbatch src/slurm/carrotweeds_build.sbatch data     # md5, unzip to data/carrotweeds_raw/, rm zip
    sbatch src/slurm/carrotweeds_build.sbatch build    # this script

Writes data/carrotweeds/{train,val,test}/<class>/, data/carrotweeds_masks/, results/carrotweeds_manifest.csv
and results/carrotweeds_build_report.txt.
"""
import argparse
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "carrotweeds_raw" / "CarrotWeeds"
OUT = ROOT / "data" / "carrotweeds"
MASK_OUT = ROOT / "data" / "carrotweeds_masks"
MANIFEST = ROOT / "results" / "carrotweeds_manifest.csv"
REPORT = ROOT / "results" / "carrotweeds_build_report.txt"

# Class code in the XML -> ImageFolder directory. Lower-case so the directory order (which fixes
# the label order) does not depend on the annotators' capitalisation. From metadata/classes.csv:
# DAUCS = Daucus carota (carrot), CHEAL = Chenopodium album, SPRAR = Spergula arvensis,
# weed_cot = cotyledon-stage weed not identified to species, grasses = monocot weeds.
KEEP = {"DAUCS": "daucs", "weed_cot": "weed_cot", "CHEAL": "cheal", "SPRAR": "sprar",
        "grasses": "grasses"}
MIN_INSTANCES = 500        # the rule KEEP implements; reported, not re-derived, so the set is fixed

PAD = 2.0                  # chip side = PAD x max(box w, h)
OUT_SIDE = 512             # chip and mask pixel size; Resize(255)+CenterCrop(224) downsamples from here
SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
MIN_TEST_CHIPS = 200       # masks._verify_paths and the localisation pool both loop range(200)

# Acquisition sessions, from the filename prefixes in the archive index. Stratifying the split on
# these keeps every session on both sides of the boundary; the report prints the table so an
# unrecognised prefix is visible rather than silently pooled under "other".
SESSION_PATTERNS = [
    (re.compile(r"^image_(\d{6})\d{2}_"), lambda m: f"image_{m.group(1)}"),
    (re.compile(r"^JR2025"), lambda m: "JR2025"),
    (re.compile(r"^JaetRobi"), lambda m: "JaetRobi"),
    (re.compile(r"^mq"), lambda m: "mq"),
    (re.compile(r"^project"), lambda m: "project"),
]
KEYPOINT_TAGS = ("keypoint", "keypoints", "point", "apex", "meristem", "apical_meristem")


# ----------------------------------------------------------------------------------------------
# Pure functions (unit-tested without data)
# ----------------------------------------------------------------------------------------------

def session_of(stem: str) -> str:
    for pat, name in SESSION_PATTERNS:
        m = pat.match(stem)
        if m:
            return name(m)
    return "other"


def chip_window(xmin: int, ymin: int, xmax: int, ymax: int, W: int, H: int, pad: float = PAD):
    """Square window around a box. Returns (x0, y0, side, shift_x, shift_y, clamped).

    side = pad x max(w, h), clamped to the photograph. The window is centred on the box and then
    shifted - not padded - so that it lies inside the photograph; shift_x/shift_y are the pixel
    offsets that shifting applied (0 for a chip that stayed centred). The box lies entirely inside
    the window whenever side was not clamped, because side >= pad * max(w, h) >= w, h for pad >= 1.
    """
    w, h = xmax - xmin, ymax - ymin
    if w <= 0 or h <= 0:
        raise ValueError(f"degenerate box {(xmin, ymin, xmax, ymax)}")
    side = int(round(pad * max(w, h)))
    clamped = side > min(W, H)
    side = max(1, min(side, W, H))
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0c = int(np.clip(x0, 0, W - side))
    y0c = int(np.clip(y0, 0, H - side))
    return x0c, y0c, side, x0c - x0, y0c - y0, clamped


def rasterise_mask(x0: int, y0: int, side: int, boxes, out_side: int = OUT_SIDE) -> np.ndarray:
    """uint8 (out_side, out_side) mask, 255 inside any of `boxes` (photo coordinates), else 0.

    Rasterised straight into chip-output coordinates, so there is no resampling step that could
    blur or shift an edge: the mask is the box, scaled by out_side / side and rounded to a pixel.
    """
    m = np.zeros((out_side, out_side), dtype=np.uint8)
    scale = out_side / side
    for xmin, ymin, xmax, ymax in boxes:
        a = int(np.clip(round((xmin - x0) * scale), 0, out_side))
        c = int(np.clip(round((xmax - x0) * scale), 0, out_side))
        b = int(np.clip(round((ymin - y0) * scale), 0, out_side))
        d = int(np.clip(round((ymax - y0) * scale), 0, out_side))
        if a < c and b < d:
            m[b:d, a:c] = 255
    return m


def intersects(box, x0: int, y0: int, side: int) -> bool:
    xmin, ymin, xmax, ymax = box
    return xmin < x0 + side and xmax > x0 and ymin < y0 + side and ymax > y0


def parse_voc(xml_path: Path):
    """(W, H, objects, n_degenerate). objects: dicts with name, box (clipped to the image) and an
    optional keypoint. Tolerant of the keypoint element's name (see KEYPOINT_TAGS)."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    W, H = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    objects, n_degenerate = [], 0
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            n_degenerate += 1
            continue
        xmin = int(np.clip(round(float(bb.findtext("xmin"))), 0, W))
        ymin = int(np.clip(round(float(bb.findtext("ymin"))), 0, H))
        xmax = int(np.clip(round(float(bb.findtext("xmax"))), 0, W))
        ymax = int(np.clip(round(float(bb.findtext("ymax"))), 0, H))
        if xmax <= xmin or ymax <= ymin:
            n_degenerate += 1
            continue
        kp = (np.nan, np.nan)
        for tag in KEYPOINT_TAGS:
            el = obj.find(tag)
            if el is None:
                continue
            pt = el.find("point") if el.find("point") is not None else el
            x, y = pt.findtext("x"), pt.findtext("y")
            if x is not None and y is not None:
                kp = (float(x), float(y))
                break
        objects.append({"name": name, "box": (xmin, ymin, xmax, ymax), "apex": kp,
                        "tags": tuple(child.tag for child in obj)})
    return W, H, objects, n_degenerate


def assign_splits(stems_by_session: dict, seed: int = SEED) -> dict:
    """{stem: split}. Within each session the photographs are shuffled with a seeded generator
    and cut 70/15/15; remainders go to train. Grouping is by photograph, so no chip of one photo
    can land on both sides of the boundary."""
    rng = np.random.default_rng(seed)
    out = {}
    for session in sorted(stems_by_session):
        stems = sorted(stems_by_session[session])
        rng.shuffle(stems)
        n = len(stems)
        n_val = int(SPLIT_FRACS["val"] * n)
        n_test = int(SPLIT_FRACS["test"] * n)
        n_train = n - n_val - n_test
        for i, s in enumerate(stems):
            out[s] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


# ----------------------------------------------------------------------------------------------
# Worker: one photograph decoded once, all its chips cut
# ----------------------------------------------------------------------------------------------

def cut_image(job: dict) -> list[dict]:
    im = Image.open(job["source_path"]).convert("RGB")
    W, H = im.size
    rows = []
    for chip in job["chips"]:
        x0, y0, side = chip["chip_x0"], chip["chip_y0"], chip["chip_side"]
        crop = im.crop((x0, y0, x0 + side, y0 + side))
        if crop.size != (OUT_SIDE, OUT_SIDE):
            crop = crop.resize((OUT_SIDE, OUT_SIDE), Image.LANCZOS)
        Path(chip["image_path"]).parent.mkdir(parents=True, exist_ok=True)
        crop.save(chip["image_path"], "JPEG", quality=95, subsampling=0)
        m = rasterise_mask(x0, y0, side, chip["mask_boxes"], OUT_SIDE)
        Image.fromarray(m).save(chip["mask_path"])
        row = {k: v for k, v in chip.items() if k != "mask_boxes"}
        row["mask_ratio"] = float((m > 0).mean())
        row["src_w"], row["src_h"] = W, H
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="rebuild even if data/carrotweeds exists")
    ap.add_argument("--min-box-px", type=int, default=0,
                    help="drop (and report) boxes whose larger side is below this many pixels")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="cap chips per class by dropping whole photographs' surplus (0 = off)")
    ap.add_argument("--dry-run", action="store_true", help="parse, split and report; write nothing")
    args = ap.parse_args()

    ann_dir = RAW / "data" / "annotations" / "labeled"
    img_dir = RAW / "data" / "images" / "labeled"
    if not ann_dir.exists():
        raise SystemExit(f"[ABORT] {ann_dir} not found - run carrotweeds_build.sbatch data first")
    if OUT.exists() and not args.force and not args.dry_run:
        raise SystemExit(f"[ABORT] {OUT} exists; pass --force to rebuild")

    # ---- parse every annotation ---------------------------------------------------------------
    xmls = sorted(ann_dir.glob("*.xml"))
    print(f"[INFO] {len(xmls)} annotation files in {ann_dir}")
    photos, instances, n_degenerate, missing_img = {}, Counter(), 0, []
    object_tags = Counter()
    for xp in xmls:
        stem = xp.stem
        img = img_dir / f"{stem}.png"
        if not img.exists():
            missing_img.append(stem)
            continue
        W, H, objects, nd = parse_voc(xp)
        n_degenerate += nd
        for o in objects:
            instances[o["name"]] += 1
            object_tags[o["tags"]] += 1
        photos[stem] = {"xml": xp, "img": img, "W": W, "H": H, "objects": objects,
                        "session": session_of(stem)}
    if missing_img:
        print(f"[WARN] {len(missing_img)} annotations had no image (e.g. {missing_img[0]}) - skipped")
    print(f"[INFO] object child tags seen: {dict(object_tags)}")
    n_with_apex = sum(1 for p in photos.values() for o in p["objects"] if np.isfinite(o["apex"][0]))

    # ---- class report ------------------------------------------------------------------------
    lines = ["=== CarrotWeeds build report ===", f"photographs with annotations: {len(photos)}",
             f"instances: {sum(instances.values())}  (degenerate boxes skipped: {n_degenerate}; "
             f"with keypoint: {n_with_apex})", "", "instances per class (kept = >= "
             f"{MIN_INSTANCES} instances; the KEEP table in this file):"]
    for name, n in instances.most_common():
        lines.append(f"  {'KEEP' if name in KEEP else 'drop'}  {name:<12} {n:>6}")
    dropped = {k: v for k, v in instances.items() if k not in KEEP}
    lines.append(f"dropped: {len(dropped)} classes / {sum(dropped.values())} instances")
    bad_keep = [k for k in KEEP if instances.get(k, 0) < MIN_INSTANCES]
    if bad_keep:
        lines.append(f"[WARN] KEEP classes below {MIN_INSTANCES} instances: {bad_keep}")

    # ---- split by photograph, stratified by session --------------------------------------------
    by_session = defaultdict(list)
    for stem, p in photos.items():
        if any(o["name"] in KEEP for o in p["objects"]):
            by_session[p["session"]].append(stem)
    split_of = assign_splits(by_session)
    lines += ["", "photographs per session x split:"]
    tab = pd.Series(split_of).to_frame("split")
    tab["session"] = [photos[s]["session"] for s in tab.index]
    lines.append(tab.groupby(["session", "split"]).size().unstack(1).fillna(0).astype(int).to_string())

    # ---- build the chip list -----------------------------------------------------------------
    jobs, n_small, n_shift, n_clamp = [], 0, 0, 0
    per_class_photo = defaultdict(lambda: defaultdict(int))
    for stem in sorted(split_of):
        p = photos[stem]
        chips = []
        kept = [o for o in p["objects"] if o["name"] in KEEP]
        for k, o in enumerate(kept):
            xmin, ymin, xmax, ymax = o["box"]
            if args.min_box_px and max(xmax - xmin, ymax - ymin) < args.min_box_px:
                n_small += 1
                continue
            x0, y0, side, sx, sy, clamped = chip_window(xmin, ymin, xmax, ymax, p["W"], p["H"])
            n_shift += int(sx != 0 or sy != 0)
            n_clamp += int(clamped)
            same = [q["box"] for q in kept if q is not o and q["name"] == o["name"]
                    and intersects(q["box"], x0, y0, side)]
            other = [q for q in p["objects"] if q["name"] != o["name"]
                     and intersects(q["box"], x0, y0, side)]
            cls = KEEP[o["name"]]
            name = f"{stem}__{k:02d}.jpg"
            chips.append({
                "split": split_of[stem], "class": cls, "class_code": o["name"], "image": name,
                "image_path": str(OUT / split_of[stem] / cls / name),
                "mask_path": str(MASK_OUT / f"{stem}__{k:02d}.png"),
                "source_image": stem, "source_path": str(p["img"]), "xml_path": str(p["xml"]),
                "session": p["session"], "object_index": k,
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                "box_w": xmax - xmin, "box_h": ymax - ymin,
                "chip_x0": x0, "chip_y0": y0, "chip_side": side, "out_side": OUT_SIDE,
                "shift_x": sx, "shift_y": sy, "side_clamped": clamped,
                "n_same_class_union": len(same), "n_other_class_boxes": len(other),
                "apex_x": o["apex"][0], "apex_y": o["apex"][1],
                "mask_boxes": [o["box"]] + same,
            })
            per_class_photo[cls][stem] += 1
        if chips:
            jobs.append({"source_path": str(p["img"]), "chips": chips})

    if args.max_per_class:
        # Drop whole photographs' chips of a class, train split only, until under the cap.
        rng = np.random.default_rng(SEED + 1)
        for cls, counts in per_class_photo.items():
            total = sum(counts.values())
            if total <= args.max_per_class:
                continue
            stems = [s for s in counts if split_of[s] == "train"]
            rng.shuffle(stems)
            removed = 0
            for s in stems:
                if total - removed <= args.max_per_class:
                    break
                for job in jobs:
                    if job["chips"] and job["chips"][0]["source_image"] == s:
                        before = len(job["chips"])
                        job["chips"] = [c for c in job["chips"] if c["class"] != cls]
                        removed += before - len(job["chips"])
            lines.append(f"[INFO] --max-per-class: {cls} capped {total} -> {total - removed}")
        jobs = [j for j in jobs if j["chips"]]

    flat = [c for j in jobs for c in j["chips"]]
    names = [c["image"] for c in flat]
    assert len(names) == len(set(names)), "chip basenames must be unique (manifest key)"
    n_test = sum(c["split"] == "test" for c in flat)
    lines += ["", f"chips: {len(flat)} from {len(jobs)} photographs; shifted {n_shift}, "
              f"side clamped {n_clamp}, dropped below --min-box-px {n_small}"]
    cnt = pd.DataFrame([{"split": c["split"], "class": c["class"]} for c in flat])
    lines.append(cnt.groupby(["class", "split"]).size().unstack(1).fillna(0).astype(int)
                 .reindex(columns=["train", "val", "test"]).to_string())
    sides = np.array([c["chip_side"] for c in flat])
    lines.append(f"chip side px: p5 {np.percentile(sides, 5):.0f}  p50 {np.median(sides):.0f}  "
                 f"p95 {np.percentile(sides, 95):.0f}  below 64 px: {(sides < 64).sum()}  "
                 f"below {OUT_SIDE} px (upsampled): {(sides < OUT_SIDE).sum()}")
    lines.append(f"other-class boxes inside the chip: mean "
                 f"{np.mean([c['n_other_class_boxes'] for c in flat]):.2f}; chips with >= 1: "
                 f"{np.mean([c['n_other_class_boxes'] > 0 for c in flat]):.3f}")
    if n_test < MIN_TEST_CHIPS:
        raise SystemExit(f"[ABORT] test split has {n_test} chips < {MIN_TEST_CHIPS}")

    if args.dry_run:
        print("\n".join(lines))
        return

    # ---- write chips and masks ---------------------------------------------------------------
    if args.force:
        for d in (OUT, MASK_OUT):
            if d.exists():
                shutil.rmtree(d)
    MASK_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(cut_image, jobs, chunksize=4), 1):
            rows.extend(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} photographs cut", flush=True)
    man = pd.DataFrame(rows).sort_values(["split", "class", "image"]).reset_index(drop=True)
    MANIFEST.parent.mkdir(exist_ok=True)
    # Paths relative to the repo root keep the manifest portable; masks.py resolves them.
    for col in ("image_path", "mask_path", "source_path", "xml_path"):
        man[col] = man[col].map(lambda p: str(Path(p).relative_to(ROOT)))
    man.to_csv(MANIFEST, index=False)

    mr = man.mask_ratio
    lines += ["", f"mask ratio (box fraction of the chip): mean {mr.mean():.4f}  median "
              f"{mr.median():.4f}  p10 {mr.quantile(.1):.4f}  p90 {mr.quantile(.9):.4f}",
              f"=> chance off-mask mass {1 - mr.mean():.3f}",
              f"chips with a same-class union: {(man.n_same_class_union > 0).sum()}",
              f"\nSaved -> {OUT.relative_to(ROOT)}\n         {MASK_OUT.relative_to(ROOT)}"
              f"\n         {MANIFEST.relative_to(ROOT)}"]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
