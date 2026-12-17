"""Show what the ground-truth masks actually are, per dataset.

Every localisation number in this project is only as readable as the mask it is scored
against, and the five datasets do not agree on what a mask means:

    plantvillage  the shipped segmented/ composite -> a *leaf silhouette*
    plantseg      a per-image label map           -> the *diseased region* only
    bracol        an RGB tri-class annotation     -> *leaf* and *symptom* separately
    carrotweeds   the detection annotation        -> the *bounding box* of the labelled plant
    deepweeds     nothing ships with the dataset   -> no localisation question can be asked

So "off-mask" means off-the-plant on PlantVillage and off-the-lesion on PlantSeg, and the two
are not comparable as numbers. These figures make that concrete by drawing the masks the
evaluation actually loads - masks.load_eval_masks(), the same call the evaluation makes, on
the same eval images - rather than re-deriving anything for display.

Two figures, written to results/:

  fig_datasets_masks.png         three image/mask pairs per dataset, with coverage per example
  fig_datasets_mask_anatomy.png  image | mask | inside | outside, plus coverage distributions

One table is written alongside them:

  results/dataset_mask_coverage.csv   per-image mask fraction for every annotated eval image

Usage (from the repo root):
    unset LD_LIBRARY_PATH && .venv/bin/python src/figures_masks.py
    .venv/bin/python src/figures_masks.py --arch vit_b16     # same images, other eval subset
    .venv/bin/python src/figures_masks.py --n 40             # quick look, fewer images verified

~1 minute cold: masks.py re-loads each recovered file through the eval transform and aborts
unless it is pixel-exact against images.npy, so the drawn mask is provably the image's own.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import datasets as ds  # noqa: E402
import masks as mk  # noqa: E402

COVERAGE_CSV = RESULTS / "dataset_mask_coverage.csv"
N_EVAL = al.N_STATS   # eval images considered; --n overrides it in main()

# Palette, names and ordering follow figures_datasets.py.
CORPORA = ["plantvillage", "deepweeds", "plantseg", "bracol", "carrotweeds"]
CORPUS_NICE = {"plantvillage": "PlantVillage", "deepweeds": "DeepWeeds",
               "plantseg": "PlantSeg", "bracol": "BRACOL", "carrotweeds": "CarrotWeeds"}
CORPUS_COLOR = dict(zip(CORPORA, sns.color_palette("Dark2", len(CORPORA))))

# What the mask delineates, and therefore what "off-mask" means on that dataset.
MASK_KIND = {
    "plantvillage": "leaf silhouette, from the shipped segmented/ composites",
    "deepweeds": "no ground-truth masks ship with the dataset",
    "plantseg": "diseased region only - healthy leaf counts as background",
    "bracol": "tri-class RGB annotation: leaf vs symptom vs background",
    "carrotweeds": "bounding box of the labelled plant, from the detection annotation;\n"
                   "chip padded to 2x the box, so soil inside the box corners counts as 'on-mask'",
}

# Region colours. BRACOL is the only dataset that separates the two questions on one image, so
# it gets both; the single-region datasets take the colour of the question they can answer.
REGION_COLOR = {"leaf": "#00c000", "plant": "#00c000", "lesion": "#ff2d2d", "symptom": "#ff2d2d",
                "box": "#ff9f1c"}
REGION_LABEL = {"leaf": "leaf", "plant": "plant (leaf + symptom)",
                "lesion": "lesion", "symptom": "symptom", "box": "bounding box"}

# Which regions to draw per dataset. BRACOL's "plant" is leaf|symptom (masks.py), so drawing
# plant *and* symptom shows the nesting that makes it the cleanest off-plant/off-lesion test.
REGIONS = {
    "plantvillage": [("leaf", {})],
    "plantseg": [("lesion", {})],
    "bracol": [("plant", {"region": "plant"}), ("symptom", {"region": "symptom"})],
    "carrotweeds": [("box", {})],
    "deepweeds": [],
}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.titlesize": 11, "font.size": 9})


# ----------------------------------------------------------------------------------------
# Loading - the eval images and the masks the metrics are scored against
# ----------------------------------------------------------------------------------------

def load_corpus(corpus, arch, n):
    """(images HWC in [0,1], labels, class names, {region: (masks, kept_indices)}).

    Images come from the stored attribution inputs, so what is drawn is literally the tensor
    the explainers saw - not a re-decode that might differ by a resample.
    """
    d = al.EXPL_DIR / f"{corpus}_{arch}"
    if not d.exists():
        raise SystemExit(f"[ABORT] {d} not found - run src/explain.py for {corpus}/{arch} first")
    raw = np.load(d / "images.npy", mmap_mode="r")
    n = min(n, len(raw))
    images = np.stack([al.denorm(np.asarray(raw[i])) for i in range(n)])
    labels = np.load(d / "labels.npy")[:n]
    _, classes = ds.load_dataset(corpus, "test", seed=42)

    regions = {}
    for name, kwargs in REGIONS[corpus]:
        m, keep = mk.load_eval_masks(corpus, arch, n, **kwargs)
        regions[name] = (np.asarray(m), list(keep))
    return images, labels, classes, regions


def coverage_table(loaded, arch):
    """Per-image mask fraction for every annotated eval image, every dataset and region.

    Derived from the already-loaded masks rather than a second pass: loading is dominated by
    masks.py's pixel-exact path verification, which is not worth paying for twice.
    """
    rows = []
    for corpus in CORPORA:
        _, _, _, regions = loaded[corpus]
        for name, (m, keep) in regions.items():
            for j, i in enumerate(keep):
                rows.append((corpus, name, arch, int(i), float(m[j].mean())))
    return pd.DataFrame(rows, columns=["dataset", "region", "arch", "eval_index", "coverage"])


# ----------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------

def _blank(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def draw_overlay(ax, image, region_masks, dim=0.42):
    """Image with everything outside the outermost mask dimmed, each region outlined.

    Dimming rather than tinting keeps the leaf's own colour intact, which matters when the
    point of the panel is that the lesion is a small, low-contrast part of a green frame.
    """
    if region_masks:
        outer = np.logical_or.reduce([m for m in region_masks.values()])
        shown = image.copy()
        shown[~outer] *= dim
    else:
        # No mask ships for this dataset. Dimming the whole frame says that visually, so the
        # cell cannot be misread as "the mask happens to cover everything".
        shown = image * dim
    ax.imshow(shown)
    if not region_masks:
        ax.text(.5, .5, "no ground-truth mask", transform=ax.transAxes, ha="center",
                va="center", fontsize=9.5, color="white")
    for name, m in region_masks.items():
        if m.any():
            ax.contour(m.astype(float), levels=[.5], colors=[REGION_COLOR[name]],
                       linewidths=1.6)
    _blank(ax)


def _reference_region(regions):
    """The region a dataset should be judged 'typical' on - the smallest one it annotates.

    On BRACOL that is the symptom, which is what makes an example informative: a leaf picked
    for a typical *plant* mask can easily carry no symptom at all, and a symptom panel of an
    empty mask shows nothing.
    """
    return min(regions.items(), key=lambda kv: float(np.median(kv[1][0].mean(axis=(1, 2)))))


def pick_examples(labels, regions, k):
    """k eval indices annotated in *every* region, spread across the coverage distribution.

    Two rules, both deterministic - no seed decides what the figure shows:

    * the k images sit at evenly spaced quantiles of the dataset's own mask coverage, so a row
      shows a typical mask *and* how far coverage travels rather than k copies of the median;
    * ties go to an unused class, so a row is not one leaf three times.

    With k=1 this is exactly the median-coverage image, which is what the anatomy panels want.
    """
    if regions:
        common = sorted(set.intersection(*[set(keep) for _, keep in regions.values()]))
        _, (m, keep) = _reference_region(regions)
        frac = {i: float(m[keep.index(i)].mean()) for i in common}
        targets = np.quantile(list(frac.values()), [(j + .5) / k for j in range(k)])
    else:
        common = list(range(len(labels)))
        frac = {i: 0.0 for i in common}
        targets = [0.0] * k

    chosen, used_classes = [], set()
    for t in targets:
        order = sorted(common, key=lambda i: (abs(frac[i] - t), i))
        pick = next((i for i in order
                     if i not in chosen and int(labels[i]) not in used_classes), None)
        if pick is None:                   # fewer classes than slots - repeat a class instead
            pick = next((i for i in order if i not in chosen), None)
        if pick is None:
            break
        chosen.append(pick); used_classes.add(int(labels[pick]))
    return sorted(chosen, key=lambda i: frac[i])


def nice_class(classes, label):
    return classes[int(label)].replace("___", " / ").replace("_", " ")[:30]


# ----------------------------------------------------------------------------------------
# Figure 1 - image/mask pairs, three per dataset
# ----------------------------------------------------------------------------------------

def fig_pairs(loaded, cov, k=3):
    """One row per dataset: k (image, mask) pairs plus what the mask delineates."""
    fig = plt.figure(figsize=(15.0, 10.6))
    gs = fig.add_gridspec(len(CORPORA), 1 + 2 * k, width_ratios=[2.0] + [1] * (2 * k),
                          hspace=.30, wspace=.07, top=.885, bottom=.02,
                          left=.015, right=.985)

    for row, corpus in enumerate(CORPORA):
        images, labels, classes, regions = loaded[corpus]
        idx = pick_examples(labels, regions, k)
        colour = CORPUS_COLOR[corpus]

        for slot, i in enumerate(idx):
            region_masks = {}
            for name, (m, keep) in regions.items():
                region_masks[name] = m[keep.index(i)]

            ax_img = fig.add_subplot(gs[row, 1 + 2 * slot])
            ax_img.imshow(images[i]); _blank(ax_img)
            ax_img.set_title(nice_class(classes, labels[i]), fontsize=7.5, pad=2)

            ax_msk = fig.add_subplot(gs[row, 2 + 2 * slot])
            draw_overlay(ax_msk, images[i], region_masks)
            if region_masks:
                bits = "  ".join(f"{REGION_LABEL[n].split(' ')[0]} {m.mean():.0%}"
                                 for n, m in region_masks.items())
            else:
                bits = "no mask"
            ax_msk.set_title(bits, fontsize=7.5, pad=2,
                             color="0.25" if region_masks else "0.6")

            for ax in (ax_img, ax_msk):
                for spine in ax.spines.values():
                    spine.set_edgecolor(colour); spine.set_linewidth(2.0)
            if row == 0:
                ax_img.text(.5, 1.22, "image", transform=ax_img.transAxes, ha="center",
                            fontsize=9, color="0.4")
                ax_msk.text(.5, 1.22, "mask", transform=ax_msk.transAxes, ha="center",
                            fontsize=9, color="0.4")

        ax = fig.add_subplot(gs[row, 0]); ax.axis("off")
        ax.text(0, .92, CORPUS_NICE[corpus], fontsize=14, weight="bold", color=colour,
                va="top", transform=ax.transAxes)
        ax.text(0, .76, textwrap.fill(MASK_KIND[corpus], 32), fontsize=8.5, style="italic",
                color="0.35", va="top", linespacing=1.45, transform=ax.transAxes)
        c = cov[cov.dataset == corpus]
        if c.empty:
            ax.text(0, .40, textwrap.fill("localisation metrics cannot be run on this "
                                          "dataset at all", 32),
                    fontsize=8.5, color="0.45", va="top", linespacing=1.45,
                    transform=ax.transAxes)
        else:
            y = .46
            for name, g in c.groupby("region", sort=False):
                ax.text(0, y, REGION_LABEL[name], fontsize=8.5, weight="bold",
                        color=REGION_COLOR[name], va="top", transform=ax.transAxes)
                body = textwrap.fill(f"{g.coverage.median():.0%} of frame (median), "
                                     f"{len(g)} of {N_EVAL} eval images annotated", 32)
                ax.text(0, y - .10, body, fontsize=8.5, color="0.25", va="top",
                        linespacing=1.45, transform=ax.transAxes)
                y -= .25

    fig.suptitle("What the ground-truth masks are, per dataset - drawn from the same "
                 "masks.load_eval_masks() call the localisation metrics make", y=.975,
                 fontsize=12)
    fig.savefig(RESULTS / "fig_datasets_masks.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Figure 2 - anatomy of one mask per dataset, and the coverage distributions
# ----------------------------------------------------------------------------------------

def fig_anatomy(loaded, cov):
    """image | mask | inside | outside for one example per region, then coverage per dataset.

    The inside/outside split is the figure that makes an off-mask number readable: on PlantSeg
    "outside" is most of a healthy leaf, on PlantVillage it is a grey backdrop.
    """
    panels = [(c, name) for c in CORPORA for name, _ in REGIONS[c]]
    fig = plt.figure(figsize=(13.4, 3.05 * len(panels) + 3.4))
    gs = fig.add_gridspec(len(panels) + 1, 4, hspace=.26, wspace=.06,
                          top=.955, bottom=.045, left=.055, right=.985,
                          height_ratios=[1] * len(panels) + [1.25])

    # One example per dataset, reused across its regions: on BRACOL the whole point is that
    # off-plant and off-lesion differ only in which mask you score, with the image held fixed.
    example = {}
    for corpus, _ in panels:
        _, labels, _, regions = loaded[corpus]
        example[corpus] = pick_examples(labels, regions, 1)[0]

    for row, (corpus, name) in enumerate(panels):
        images, labels, classes, regions = loaded[corpus]
        m_all, keep = regions[name]
        i = example[corpus]
        m = m_all[keep.index(i)]
        img = images[i]
        colour = CORPUS_COLOR[corpus]

        cells = [
            (img, f"{CORPUS_NICE[corpus]} - {nice_class(classes, labels[i])}"),
            (np.where(m[..., None], np.array(matplotlib.colors.to_rgb(REGION_COLOR[name])),
                      np.zeros(3)), f"{REGION_LABEL[name]} mask ({m.mean():.0%} of frame)"),
            (img * m[..., None], "inside the mask - what the metric rewards"),
            (img * ~m[..., None], "outside - what 'off-mask mass' counts"),
        ]
        for col, (pic, title) in enumerate(cells):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(np.clip(pic, 0, 1)); _blank(ax)
            ax.set_title(title, fontsize=8.5, pad=3,
                         color=colour if col == 0 else "0.25")
            for spine in ax.spines.values():
                spine.set_edgecolor(colour); spine.set_linewidth(2.0)

    ax = fig.add_subplot(gs[len(panels), :])
    order, ticks = [], []
    for corpus, name in panels:
        g = cov[(cov.dataset == corpus) & (cov.region == name)]
        order.append(g.coverage.values)
        ticks.append(f"{CORPUS_NICE[corpus]}\n{REGION_LABEL[name]}")
    parts = ax.violinplot(order, showextrema=False, widths=.85)
    for body, (corpus, _) in zip(parts["bodies"], panels):
        body.set_facecolor(CORPUS_COLOR[corpus]); body.set_alpha(.55)
    for pos, vals in enumerate(order, start=1):
        med = float(np.median(vals))
        ax.scatter([pos], [med], color="0.15", zorder=3, s=22)
        # Chance off-mask mass is 1 - coverage: what a mask-blind attribution scores by default.
        ax.annotate(f"median {med:.0%}\nchance off-mask {1 - med:.2f}", (pos, med),
                    textcoords="offset points", xytext=(14, -4), fontsize=8.5, color="0.25")
    ax.set_xticks(range(1, len(panels) + 1)); ax.set_xticklabels(ticks, fontsize=9)
    ax.set_ylabel("mask coverage (share of frame)")
    ax.set_ylim(0, 1)
    meds = [float(np.median(v)) for v in order]
    ax.set_title(f"Coverage spans {max(meds) / min(meds):.0f}x across these masks, so off-mask "
                 f"numbers are only comparable within a dataset and region", fontsize=10.5)

    fig.suptitle("Anatomy of a ground-truth mask: what 'inside' and 'outside' mean on each "
                 "dataset", y=.985, fontsize=12)
    fig.savefig(RESULTS / "fig_datasets_mask_anatomy.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="resnet50", help="which eval subset to draw from")
    ap.add_argument("--n", type=int, default=al.N_STATS,
                    help="eval images considered (default: the N_STATS the metrics use)")
    ap.add_argument("--examples", type=int, default=3, help="image/mask pairs per dataset")
    args = ap.parse_args()

    global N_EVAL
    N_EVAL = args.n

    loaded = {c: load_corpus(c, args.arch, args.n) for c in CORPORA}
    cov = coverage_table(loaded, args.arch)
    if COVERAGE_CSV.exists():              # keep the other arch's rows rather than clobber them
        old = pd.read_csv(COVERAGE_CSV)
        old = old[old.arch != args.arch]
        pd.concat([old, cov], ignore_index=True).to_csv(COVERAGE_CSV, index=False)
    else:
        cov.to_csv(COVERAGE_CSV, index=False)
    print(f"[INFO] wrote {COVERAGE_CSV} ({len(cov)} annotated images)")
    for corpus, name in [(c, n) for c in CORPORA for n, _ in REGIONS[c]]:
        g = cov[(cov.dataset == corpus) & (cov.region == name)]
        print(f"  {CORPUS_NICE[corpus]:<13} {name:<8} {len(g):>3} annotated  "
              f"median coverage {g.coverage.median():.1%}")

    fig_pairs(loaded, cov, k=args.examples)
    fig_anatomy(loaded, cov)
    print(f"[DONE] results/fig_datasets_masks.png, results/fig_datasets_mask_anatomy.png")


if __name__ == "__main__":
    main()
