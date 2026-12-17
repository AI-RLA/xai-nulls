"""Measure and visualise what distinguishes the five datasets from each other.

Measures the datasets on the axes that decide how an explanation behaves on them, and then
asks the differentiating question quantitatively - *can you tell which dataset an image came
from, and which property gives it away?*

Seven figures, written to results/fig_datasets_*.png:

  1  card          one-page dataset card per dataset - thumbnails plus the headline numbers
  2  imbalance     Lorenz curves + effective class count, on one common axis
  3  appearance    colour / detail / backdrop distributions, per dataset
  4  fingerprint   annotated median table + radar - the whole profile in one view
  5  separability  PCA embedding, dataset-vs-dataset confusability, and which property carries it
  6  spatial       mean image, mean foreground occupancy, radial mass - the centre-prior axis
  7  similarity    exact near-duplicate rates and pair-similarity baselines, every image

Everything is CPU-only and reads the raw image directories. It writes these measurement
caches; they are not shipped with this release, so a first run needs the datasets on disk:

  results/dataset_class_counts.csv   exact per-class image counts (all images)
  results/dataset_properties.csv     per-image appearance features on a stratified sample
  results/dataset_duplicates.csv     near-duplicate + homogeneity summary, every image
  results/dataset_similarity_hist.csv  exact histogram of all pairwise image similarities
  results/dataset_dup_sensitivity.csv  duplicate rate as a function of the threshold
  results/dataset_dup_examples.json    the largest verified duplicate cluster per dataset
  results/dataset_spatial.npz        mean image + mean foreground map per dataset

Usage (from the repo root):
    unset LD_LIBRARY_PATH && .venv/bin/python src/figures_datasets.py
    .venv/bin/python src/figures_datasets.py --sample 1500       # bigger feature sample

Several minutes - the similarity pass decodes every image and then does every pairwise
comparison inside each dataset (1.5e9 for PlantVillage alone).
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from scipy.ndimage import center_of_mass, laplace

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_lib import DATA_ROOTS, leaf_mask  # noqa: E402

CORPORA = ["plantvillage", "deepweeds", "plantseg", "bracol", "carrotweeds"]
CORPUS_NICE = {"plantvillage": "PlantVillage", "deepweeds": "DeepWeeds",
               "plantseg": "PlantSeg", "bracol": "BRACOL", "carrotweeds": "CarrotWeeds"}
CORPUS_KIND = {"plantvillage": "studio, uniform backdrop", "deepweeds": "field, in-situ",
               "plantseg": "in-the-wild, web-scraped", "bracol": "studio + fine masks",
               "carrotweeds": "field, from above, per-plant chip"}
CORPUS_COLOR = dict(zip(CORPORA, sns.color_palette("Dark2", len(CORPORA))))
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

SIZE = 224          # features are measured at the size the model actually sees
RNG = np.random.default_rng(0)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.titlesize": 11, "font.size": 9})


# ----------------------------------------------------------------------------------------
# Enumeration
# ----------------------------------------------------------------------------------------

def class_dirs(name):
    """[(class, split, dir)] - datasets with an official partition keep classes one level down."""
    root = DATA_ROOTS[name]
    if (root / "train").is_dir():
        return [(p.name, split, p) for split in ("train", "val", "test")
                for p in sorted((root / split).iterdir()) if p.is_dir()]
    return [(p.name, "pooled", p) for p in sorted(root.iterdir()) if p.is_dir()]


def list_images(path, limit=None):
    # scandir's is_file() follows symlinks, which is what the class dirs are made of.
    out = []
    for e in os.scandir(path):
        if Path(e.name).suffix in IMG_SUFFIXES:
            out.append(Path(e.path))
            if limit and len(out) >= limit:
                break
    return sorted(out)


def enumerate_all():
    """Every image in every dataset, as (dataset, class, split, path). No decoding."""
    rows = []
    for corpus in CORPORA:
        for cls, split, path in class_dirs(corpus):
            for f in list_images(path):
                rows.append((corpus, cls, split, str(f)))
    return pd.DataFrame(rows, columns=["dataset", "class", "split", "path"])


# ----------------------------------------------------------------------------------------
# Per-image appearance features
# ----------------------------------------------------------------------------------------

def _radial_hf_ratio(gray):
    """Share of FFT power above a quarter of Nyquist - a scale-free 'how much fine detail'.

    Measured after the resize to 224, i.e. on the detail that survives into the model, not on
    the detail the camera captured. Those are very different quantities for a dataset whose
    native frames are several megapixels.
    """
    f = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())) ** 2)
    n = gray.shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2) / (n / 2)
    total = f.sum()
    return float(f[r > 0.25].sum() / total) if total > 0 else np.nan


def appearance_features(path):
    with Image.open(path) as im:
        w, h = im.size                        # native size, read before draft() rescales it
        im.draft("RGB", (SIZE * 2, SIZE * 2))  # JPEG-only fast path; a no-op on PNG
        rgb = np.asarray(im.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32) / 255.0

    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    # Backdrop ring / centre.
    ring = np.ones((SIZE, SIZE), bool)
    ring[27:-27, 27:-27] = False
    centre = np.zeros((SIZE, SIZE), bool)
    centre[70:-70, 70:-70] = True

    # Hasler-Susstrunk colourfulness: one number for "how saturated and how varied the hues".
    rg, yb = R - G, 0.5 * (R + G) - B
    colourfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                          + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    # Saturation-Otsu foreground. On the studio datasets this is the leaf silhouette and the
    # numbers below mean what they say; on DeepWeeds and PlantSeg there is no single object to
    # segment, so read fg_frac/fg_disp there as "where the saturated mass sits", not as an
    # object.
    try:
        mask = leaf_mask(rgb)
    except Exception:
        mask = np.zeros((SIZE, SIZE), bool)
    fg_frac = float(mask.mean())
    if mask.any():
        cy, cx = center_of_mass(mask)
        half = (SIZE - 1) / 2
        fg_disp = float(np.hypot(cy - half, cx - half) / (half * np.sqrt(2)))
    else:
        fg_disp = np.nan

    return {
        "w": w, "h": h, "mp": w * h / 1e6, "aspect": w / h,
        # Bytes per native pixel: a studio JPEG of a leaf on a sheet compresses far harder
        # than a re-encoded web image, so this is a cheap provenance signal.
        "bpp": os.path.getsize(path) * 8 / (w * h),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sat_mean": float(sat.mean()),
        "colourfulness": colourfulness,
        "sharpness": float(laplace(gray).var()),
        "hf_ratio": _radial_hf_ratio(gray),
        "border_std": float(rgb[ring].std()),
        "sat_ratio": float((sat[ring].mean() + 1e-3) / (sat[centre].mean() + 1e-3)),
        "green_frac": float((2 * G - R - B > 0.05).mean()),
        "fg_frac": fg_frac,
        "fg_disp": fg_disp,
    }, rgb, mask


FEATURES = ["mp", "aspect", "bpp", "brightness", "contrast", "sat_mean", "colourfulness",
            "sharpness", "hf_ratio", "border_std", "sat_ratio", "green_frac", "fg_frac",
            "fg_disp"]
FEATURE_NICE = {
    "mp": "native size (MP)", "aspect": "aspect ratio (w/h)", "bpp": "file bits / native px",
    "brightness": "brightness", "contrast": "contrast (grey std)", "sat_mean": "saturation",
    "colourfulness": "colourfulness", "sharpness": "detail at 224px (Laplacian var)",
    "hf_ratio": "high-freq. power share", "border_std": "border pixel std",
    "sat_ratio": "border / centre saturation", "green_frac": "green-excess pixel share",
    "fg_frac": "foreground frame share", "fg_disp": "foreground offset from centre",
}


def compute_properties(inventory, n_per_corpus):
    """Stratified sample per dataset (equal per class, so the majority class cannot dominate)."""
    rows, spatial = [], {}
    for corpus in CORPORA:
        sub = inventory[inventory.dataset == corpus]
        classes = sorted(sub["class"].unique())
        per_class = max(1, int(np.ceil(n_per_corpus / len(classes))))
        picks = pd.concat([g.sample(min(len(g), per_class), random_state=0)
                           for _, g in sub.groupby("class")])
        if len(picks) > n_per_corpus:
            picks = picks.sample(n_per_corpus, random_state=0)
        acc_rgb = np.zeros((SIZE, SIZE, 3), np.float64)
        acc_mask = np.zeros((SIZE, SIZE), np.float64)
        n_ok = 0
        for path, cls in zip(picks.path, picks["class"]):
            try:
                feat, rgb, mask = appearance_features(path)
            except Exception as exc:                      # a handful of PlantSeg files are odd
                print(f"  [skip] {path}: {exc}")
                continue
            rows.append({"dataset": corpus, "class": cls, "path": path, **feat})
            acc_rgb += rgb
            acc_mask += mask
            n_ok += 1
        spatial[f"{corpus}_rgb"] = (acc_rgb / max(n_ok, 1)).astype(np.float32)
        spatial[f"{corpus}_mask"] = (acc_mask / max(n_ok, 1)).astype(np.float32)
        print(f"  {CORPUS_NICE[corpus]}: {n_ok} images featurised")
    return pd.DataFrame(rows), spatial


# ----------------------------------------------------------------------------------------
# Near-duplicates and within-dataset homogeneity, over every image
# ----------------------------------------------------------------------------------------
# Both come out of one exact all-pairs comparison: 32x32 grey thumbnails, per-image
# standardised, correlated with every other image in the same dataset. Exact rather than hashed
# because a difference-hash prefilter turned out to be unusable here - BRACOL is a single
# centred leaf on a white sheet, so *any* two of its images already agree on the coarse
# gradient pattern, and the hash reported half the dataset as duplicated. The full distribution
# is what shows that, so it is worth the 1.5e9 dot products (~3 min for PlantVillage, BLAS).

THUMB = 32
DUP_R = 0.97        # calibrated by eye on sampled pairs
SENS_THRESHOLDS = [0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 0.995]
HIST_BINS = np.linspace(-1, 1, 201)


def thumbnail(path):
    with Image.open(path) as im:
        im.draft("L", (THUMB * 2, THUMB * 2))
        return np.asarray(im.convert("L").resize((THUMB, THUMB), Image.Resampling.LANCZOS),
                          np.float32)


class _Union:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _clusters(n, pairs, thresh):
    uf = _Union(n)
    for i, j, r in pairs:
        if r >= thresh:
            uf.union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def _pair_similarities(Z, block=2048, keep_above=0.85):
    """Accumulate the exact histogram of all pairwise r, and keep the high-r pairs."""
    hist = np.zeros(len(HIST_BINS) - 1)
    pairs = []
    n = len(Z)
    for i0 in range(0, n, block):
        sim = Z[i0:i0 + block] @ Z.T
        for row_idx, i in enumerate(range(i0, min(i0 + block, n))):
            row = sim[row_idx]
            row[:i + 1] = -2.0                      # upper triangle only, no self-pairs
            valid = row[row > -1.5]
            hist += np.histogram(valid, bins=HIST_BINS)[0]
            for j in np.flatnonzero(row >= keep_above):
                pairs.append((i, int(j), float(row[j])))
    return hist, pairs


def compute_duplicates(inventory):
    summary, hist_out, sens_out, examples = [], [], [], {}
    for corpus in CORPORA:
        sub = inventory[inventory.dataset == corpus].reset_index(drop=True)
        thumbs, keep = [], []
        for i, path in enumerate(sub.path):
            try:
                thumbs.append(thumbnail(path))
                keep.append(i)
            except Exception as exc:
                print(f"  [skip] {path}: {exc}")
        sub = sub.loc[keep].reset_index(drop=True)
        T = np.stack(thumbs)
        Z = (T - T.mean((1, 2), keepdims=True)) / (T.std((1, 2), keepdims=True) + 1e-6)
        Z = (Z.reshape(len(Z), -1) / np.sqrt(THUMB * THUMB)).astype(np.float32)

        hist, pairs = _pair_similarities(Z)
        total = hist.sum()
        cdf = np.cumsum(hist) / total
        quant = lambda q: float(np.interp(q, cdf, HIST_BINS[1:]))   # noqa: E731

        clusters = _clusters(len(sub), pairs, DUP_R)
        in_dup = sum(len(c) for c in clusters)
        sizes = pd.Series([len(c) for c in clusters], dtype=int)
        cross = sum(1 for c in clusters if sub["class"].iloc[c].nunique() > 1)
        summary.append({
            "dataset": corpus, "n_images": len(sub), "n_pairs": float(total),
            # The baseline: how similar two *unrelated* images of this dataset already are.
            # A dataset with a high baseline is one where a fixed, content-free explanation has
            # an easier time, which is why this belongs next to the duplicate rate.
            "median_r": round(quant(.5), 4), "p99_r": round(quant(.99), 4),
            "p999_r": round(quant(.999), 4),
            "n_clusters": len(clusters), "images_in_clusters": in_dup,
            "dup_rate": in_dup / max(len(sub), 1),
            "max_cluster": int(sizes.max()) if len(sizes) else 0,
            "cross_class_clusters": cross,
        })
        for left, right, count in zip(HIST_BINS[:-1], HIST_BINS[1:], hist):
            if count:
                hist_out.append({"dataset": corpus, "bin_left": round(float(left), 3),
                                 "bin_right": round(float(right), 3), "n_pairs": float(count)})
        for t in SENS_THRESHOLDS:
            c = _clusters(len(sub), pairs, t)
            n_in = sum(len(g) for g in c)
            sens_out.append({"dataset": corpus, "threshold": t, "n_clusters": len(c),
                             "images_in_clusters": n_in, "dup_rate": n_in / max(len(sub), 1)})
        if clusters:
            big = max(clusters, key=len)[:4]
            examples[corpus] = [{"path": sub.path.iloc[i], "class": sub["class"].iloc[i]}
                                for i in big]
        print(f"  {CORPUS_NICE[corpus]}: {len(sub)} images, {in_dup} in {len(clusters)} "
              f"clusters at r>={DUP_R} ({in_dup / max(len(sub),1):.2%}); "
              f"baseline median r {quant(.5):+.3f}, p99.9 {quant(.999):.3f}")
    return (pd.DataFrame(summary), pd.DataFrame(hist_out), pd.DataFrame(sens_out), examples)


# ----------------------------------------------------------------------------------------
# Derived per-dataset summary
# ----------------------------------------------------------------------------------------

def corpus_summary(counts, props, dups):
    rows = []
    for corpus in CORPORA:
        c = counts[counts.dataset == corpus].groupby("class")["n"].sum()
        p = c / c.sum()
        entropy = -(p * np.log(p)).sum()
        # Gini over class sizes, for the Lorenz curve's headline number.
        s = np.sort(c.values)
        k = len(s)
        gini = float((2 * np.arange(1, k + 1) - k - 1) @ s / (k * s.sum())) if k > 1 else 0.0
        pr = props[props.dataset == corpus]
        d = dups[dups.dataset == corpus].iloc[0]
        rows.append({
            "dataset": corpus, "images": int(c.sum()), "classes": int(k),
            "smallest": int(c.min()), "largest": int(c.max()),
            "imbalance": round(c.max() / c.min(), 1),
            "eff_classes": round(float(np.exp(entropy)), 1), "gini": round(gini, 3),
            "median_mp": round(float(pr.mp.median()), 3),
            "median_bpp": round(float(pr.bpp.median()), 3),
            "sat_ratio": round(float(pr.sat_ratio.median()), 3),
            "sharpness": round(float(pr.sharpness.median()), 5),
            "fg_frac": round(float(pr.fg_frac.median()), 3),
            "fg_disp": round(float(pr.fg_disp.median()), 3),
            "dup_rate": round(float(d.dup_rate), 4),
            "baseline_r": round(float(d.median_r), 3),
        })
    return pd.DataFrame(rows).set_index("dataset").reindex(CORPORA)


# ----------------------------------------------------------------------------------------
# Figure 1 - the dataset card
# ----------------------------------------------------------------------------------------

def fig_card(summary, props):
    """One row per dataset: three sample images and the headline numbers beside them."""
    fig = plt.figure(figsize=(15.5, 2.45 * len(CORPORA)))
    gs = fig.add_gridspec(len(CORPORA), 5, width_ratios=[1, 1, 1, 2.15, 2.15],
                          hspace=.22, wspace=.14)
    for row, corpus in enumerate(CORPORA):
        s = summary.loc[corpus]
        pr = props[props.dataset == corpus]
        # Three images from three different classes, so the strip is not one leaf three times.
        shown = (pr.groupby("class").head(1).sample(min(3, pr["class"].nunique()),
                                                    random_state=1))
        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if col < len(shown):
                with Image.open(shown.path.iloc[col]) as im:
                    ax.imshow(im.convert("RGB").resize((SIZE, SIZE)))
                ax.set_title(shown["class"].iloc[col].replace("___", " / ")
                             .replace("_", " ")[:34], fontsize=7, pad=2)
            else:
                ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor(CORPUS_COLOR[corpus]); spine.set_linewidth(2.5)
        ax = fig.add_subplot(gs[row, 3:])
        ax.axis("off")
        ax.text(0, 1.0, CORPUS_NICE[corpus], fontsize=15, weight="bold",
                color=CORPUS_COLOR[corpus], va="top", transform=ax.transAxes)
        ax.text(0, .855, CORPUS_KIND[corpus], fontsize=9.5, style="italic", color="0.35",
                va="top", transform=ax.transAxes)
        left = [
            ("images", f"{int(s.images):,}"),
            ("classes", f"{int(s.classes)}  (effective {s.eff_classes:g})"),
            ("class sizes", f"{int(s.smallest):,} - {int(s.largest):,}  "
                            f"({s.imbalance:g}x, Gini {s.gini:.2f})"),
            ("native size", f"{s.median_mp:g} MP median"),
        ]
        right = [
            ("near-duplicates", f"{s.dup_rate:.2%} of images"),
            ("pair similarity", f"median r {s.baseline_r:+.2f} between any two images"),
            ("backdrop", f"border/centre sat. {s.sat_ratio}"),
            ("foreground", f"{s.fg_frac:.0%} of frame, {s.fg_disp:.2f} off centre"),
        ]
        for i, (label, value) in enumerate(left):
            y = .66 - i * .175
            ax.text(0, y, label, fontsize=8.5, color="0.45", transform=ax.transAxes)
            ax.text(0, y - .075, value, fontsize=10.5, transform=ax.transAxes)
        for i, (label, value) in enumerate(right):
            y = .66 - i * .175
            ax.text(.5, y, label, fontsize=8.5, color="0.45", transform=ax.transAxes)
            ax.text(.5, y - .075, value, fontsize=10.5, transform=ax.transAxes)
    fig.suptitle("The five datasets, measured: every number below is computed from the raw "
                 "image directories by src/figures_datasets.py", y=.925, fontsize=12)
    fig.savefig(RESULTS / "fig_datasets_card.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Figure 2 - imbalance on a common axis
# ----------------------------------------------------------------------------------------

def fig_imbalance(counts, summary):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    ax = axes[0]
    for corpus in CORPORA:
        c = np.sort(counts[counts.dataset == corpus].groupby("class")["n"].sum().values)
        x = np.arange(1, len(c) + 1) / len(c)
        y = np.cumsum(c) / c.sum()
        ax.plot(np.r_[0, x], np.r_[0, y], marker="o", ms=3.5, lw=1.8,
                color=CORPUS_COLOR[corpus],
                label=f"{CORPUS_NICE[corpus]} (Gini {summary.loc[corpus, 'gini']:.2f})")
    ax.plot([0, 1], [0, 1], color="0.4", ls="--", lw=1)
    ax.text(.52, .44, "perfect balance", fontsize=8, color="0.4", rotation=38)
    ax.set_xlabel("fraction of classes, smallest first")
    ax.set_ylabel("fraction of all images")
    ax.set_title("Lorenz curve of class sizes\n(a class count of 5 vs 45 is normalised away)")
    ax.legend(fontsize=8, loc="upper left")

    # Effective class count: exp(Shannon entropy). The number of classes a balanced dataset
    # would need to be as diverse as this one - it says what the 38 in "38 classes" is worth.
    ax = axes[1]
    x = np.arange(len(CORPORA))
    ax.bar(x - .2, summary.classes, .38, color="0.75", label="nominal classes")
    ax.bar(x + .2, summary.eff_classes, .38,
           color=[CORPUS_COLOR[c] for c in CORPORA], label="effective classes  exp(H)")
    for i, corpus in enumerate(CORPORA):
        s = summary.loc[corpus]
        ax.text(i + .2, s.eff_classes + .6, f"{s.eff_classes:g}", ha="center", fontsize=8.5)
        ax.text(i - .2, s.classes + .6, f"{s.classes:.0f}", ha="center", fontsize=8.5,
                color="0.35")
    ax.set_xticks(x); ax.set_xticklabels([CORPUS_NICE[c] for c in CORPORA], fontsize=9)
    ax.set_ylabel("classes")
    ax.set_title("Nominal vs effective class count")
    ax.legend(fontsize=8)

    # Why it matters here specifically: the metrics are averaged over a 100-image test sample,
    # so a dataset's mass distribution decides which classes the score is actually about.
    ax = axes[2]
    for corpus in CORPORA:
        c = np.sort(counts[counts.dataset == corpus].groupby("class")["n"].sum().values)[::-1]
        share = np.cumsum(c) / c.sum()
        ax.plot(np.arange(1, len(c) + 1), share, marker="o", ms=3.5, lw=1.8,
                color=CORPUS_COLOR[corpus], label=CORPUS_NICE[corpus])
        k = int(np.searchsorted(share, .5) + 1)
        ax.plot([k], [share[k - 1]], marker="*", ms=15, color=CORPUS_COLOR[corpus])
    ax.axhline(.5, color="0.4", ls="--", lw=1)
    ax.text(.98, .52, "half the dataset", fontsize=8, color="0.4", ha="right",
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlabel("number of largest classes (log)")
    ax.set_ylabel("cumulative share of images")
    ax.set_title("A 100-image sample is mostly the head\n(star = classes holding half the mass)")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Every dataset is long-tailed, but by very different amounts - and the "
                 "nominal class count overstates all five", y=1.03)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_datasets_imbalance.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Figure 3 - appearance distributions
# ----------------------------------------------------------------------------------------

APPEARANCE_PANELS = [
    ("colourfulness", False, "Colour: how saturated and varied"),
    ("sat_ratio", False, "Backdrop: border / centre saturation"),
    ("sharpness", True, "Detail surviving the 224px resize"),
    ("hf_ratio", False, "Share of power above quarter-Nyquist"),
    ("bpp", True, "File bits per native pixel"),
    ("mp", True, "Native size (megapixels)"),
]


def fig_appearance(props):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    for ax, (feat, logscale, title) in zip(axes.ravel(), APPEARANCE_PANELS):
        sns.violinplot(data=props, x="dataset", y=feat, order=CORPORA, hue="dataset",
                       palette=CORPUS_COLOR, legend=False, cut=0, inner="quart", ax=ax,
                       density_norm="width")
        if logscale:
            ax.set_yscale("log")
        if feat == "sat_ratio":
            ax.axhline(1.0, color="0.35", ls="--", lw=1)
            ax.text(len(CORPORA) - 0.55, 1.0, "edge as\ncolourful\nas centre", fontsize=7, color="0.35",
                    va="center")
        if feat == "mp":
            ax.axhline(SIZE * SIZE / 1e6, color="0.35", ls="--", lw=1)
            ax.text(.99, SIZE * SIZE / 1e6 * 1.25, "224x224", fontsize=7.5, color="0.35",
                    ha="right", transform=ax.get_yaxis_transform())
        ax.set_xticks(range(len(CORPORA)))
        ax.set_xticklabels([CORPUS_NICE[c] for c in CORPORA], fontsize=8.5)
        ax.set_xlabel(""); ax.set_ylabel(FEATURE_NICE[feat], fontsize=8.5)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Appearance: the two studio datasets are desaturated at the edge and low in "
                 "native detail; the two field datasets are not", y=1.01)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_datasets_appearance.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Figure 4 - the fingerprint
# ----------------------------------------------------------------------------------------

FINGERPRINT = ["mp", "bpp", "colourfulness", "sat_mean", "sharpness", "hf_ratio",
               "border_std", "sat_ratio", "green_frac", "fg_frac", "fg_disp", "contrast"]
RADAR = ["mp", "bpp", "colourfulness", "sharpness", "border_std", "sat_ratio", "fg_frac",
         "fg_disp"]


def fig_fingerprint(props):
    med = props.groupby("dataset")[FINGERPRINT].median().reindex(CORPORA)
    # Min-max across the five medians. This is a *within-figure* normalisation: it says which
    # dataset is highest on an axis, and says nothing about absolute magnitude - which is why
    # the real medians are printed in the cells.
    lo, hi = med.min(), med.max()
    norm = (med - lo) / (hi - lo).replace(0, np.nan)

    fig = plt.figure(figsize=(15.8, 5.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=.22, top=.87, bottom=.12)

    ax = fig.add_subplot(gs[0, 0])
    sns.heatmap(norm.T, annot=med.T.map(lambda v: f"{v:.3g}"), fmt="", cmap="RdYlBu_r",
                cbar_kws={"label": "rank within row (min -> max)"}, linewidths=.6,
                linecolor="white", annot_kws={"fontsize": 8.5}, vmin=0, vmax=1, ax=ax)
    ax.set_yticklabels([FEATURE_NICE[f] for f in FINGERPRINT], rotation=0, fontsize=8.5)
    ax.set_xticklabels([CORPUS_NICE[c] for c in CORPORA], rotation=0, fontsize=9.5)
    ax.set_xlabel("")
    ax.set_title("Median per dataset (cell text = real value, colour = position in row)")

    # The radar takes a subset: twelve spokes are unreadable, and the pairs that measure the
    # same thing twice (saturation/colourfulness, sharpness/high-frequency share) can drop.
    ax = fig.add_subplot(gs[0, 1], polar=True)
    ang = np.linspace(0, 2 * np.pi, len(RADAR), endpoint=False)
    closed = np.r_[ang, ang[:1]]
    for corpus in CORPORA:
        v = norm.loc[corpus, RADAR].fillna(.5).values
        ax.plot(closed, np.r_[v, v[:1]], lw=2, color=CORPUS_COLOR[corpus],
                label=CORPUS_NICE[corpus])
        ax.fill(closed, np.r_[v, v[:1]], color=CORPUS_COLOR[corpus], alpha=.13)
    ax.set_xticks(ang)
    ax.set_xticklabels([FEATURE_NICE[f].split(" (")[0] for f in RADAR], fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([.25, .5, .75, 1.0]); ax.set_yticklabels([])
    ax.tick_params(axis="x", pad=9)
    ax.text(.5, -.13, "Eight of the same axes, one polygon per dataset\n"
            "outer ring = highest of the five, centre = lowest", fontsize=9, color="0.3",
            ha="center", va="top", transform=ax.transAxes)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.28, 1.1))

    fig.suptitle("Dataset fingerprints: no two datasets sit on the same profile, and no single "
                 "axis orders all five", y=.97)
    fig.savefig(RESULTS / "fig_datasets_fingerprint.png")
    plt.close(fig)
    return med


# ----------------------------------------------------------------------------------------
# Figure 5 - separability: can you tell the datasets apart, and on what?
# ----------------------------------------------------------------------------------------

def fig_separability(props):
    """The differentiating question, asked as a classification problem.

    A dataset classifier scoring near 100% is not a finding on its own - five datasets collected
    by five different projects *should* be distinguishable. Two things here are findings: which
    single property does the separating (right panel), and which pair of datasets is the one a
    model cannot cleanly split (middle panel). The second is the honest answer to "are these
    five really five different domains, or two studio plus three field?".
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = props.dropna(subset=FEATURES)
    X, y = df[FEATURES].values, df.dataset.values
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def model():
        return make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=1.0))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))

    ax = axes[0]
    emb = make_pipeline(StandardScaler(), PCA(2, random_state=0)).fit(X)
    Z = emb.transform(X)
    evr = emb.named_steps["pca"].explained_variance_ratio_
    for corpus in CORPORA:
        m = y == corpus
        ax.scatter(Z[m, 0], Z[m, 1], s=11, alpha=.5, color=CORPUS_COLOR[corpus],
                   label=CORPUS_NICE[corpus], edgecolor="none")
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.0%})")
    ax.set_title("Fourteen appearance features, projected\n(one point = one image)")
    ax.legend(fontsize=8, markerscale=1.6)

    ax = axes[1]
    pred = cross_val_predict(model(), X, y, cv=cv)
    cm = confusion_matrix(y, pred, labels=CORPORA, normalize="true")
    acc = cross_val_score(model(), X, y, cv=cv).mean()
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, linewidths=.6,
                linecolor="white", cbar=False, ax=ax,
                xticklabels=[CORPUS_NICE[c] for c in CORPORA],
                yticklabels=[CORPUS_NICE[c] for c in CORPORA])
    ax.set_xlabel("predicted dataset"); ax.set_ylabel("true dataset")
    ax.set_title(f"5-fold dataset classifier: {acc:.1%} accurate\n"
                 "(off-diagonal = genuinely similar images)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.5)

    # One feature at a time, same classifier, same folds. The bar height is how much of the
    # k-way distinction that single property carries on its own; 1/k is chance.
    ax = axes[2]
    single = pd.Series({f: cross_val_score(model(), df[[f]].values, y, cv=cv).mean()
                        for f in FEATURES}).sort_values()
    ax.barh([FEATURE_NICE[f] for f in single.index], single.values, color="0.72")
    top = single.index[-1]
    ax.barh([FEATURE_NICE[top]], [single.iloc[-1]], color=sns.color_palette("Dark2", 8)[5])
    ax.axvline(1 / len(CORPORA), color="0.35", ls="--", lw=1)
    ax.text(1 / len(CORPORA) + .01, .99, "chance", fontsize=8, color="0.35", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{len(CORPORA)}-way accuracy from this feature alone")
    ax.set_ylabel("")
    ax.tick_params(labelsize=8.5)
    ax.set_title("Which property gives the dataset away")

    fig.suptitle("Dataset identity is almost perfectly readable off low-level appearance - "
                 "which is the confound every cross-dataset claim has to survive", y=1.04)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_datasets_separability.png")
    plt.close(fig)
    return acc, cm, single


# ----------------------------------------------------------------------------------------
# Figure 6 - where the content sits in the frame
# ----------------------------------------------------------------------------------------

def fig_spatial(spatial, props):
    """The centre-prior axis, at the level of the dataset rather than the explanation.

    How centred is the data? A dataset whose object sits mid-frame rewards a centred map for
    free.
    """
    fig, axes = plt.subplots(3, len(CORPORA), figsize=(4.05 * len(CORPORA), 11.4))
    half = (SIZE - 1) / 2
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    radius = np.hypot(yy - half, xx - half) / (half * np.sqrt(2))

    for col, corpus in enumerate(CORPORA):
        mean_rgb = spatial[f"{corpus}_rgb"]
        mean_mask = spatial[f"{corpus}_mask"]

        ax = axes[0, col]
        ax.imshow(np.clip(mean_rgb, 0, 1))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"{CORPUS_NICE[corpus]}\n{CORPUS_KIND[corpus]}", fontsize=10)
        if col == 0:
            ax.set_ylabel("mean image\n(sample average)", fontsize=9.5)
        # A mean image that still shows a recognisable object means the object is always in
        # the same place; a mean image that washes out to flat colour means it is not.
        ax.text(.03, .03, f"spatial std {mean_rgb.std():.3f}", transform=ax.transAxes,
                fontsize=8, color="white", bbox=dict(fc="black", alpha=.45, pad=1.6))

        ax = axes[1, col]
        im = ax.imshow(mean_mask, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.contour(mean_mask, levels=[.5], colors="cyan", linewidths=1.2)
        if col == 0:
            ax.set_ylabel("P(saturated foreground)\nper pixel", fontsize=9.5)
        plt.colorbar(im, ax=ax, fraction=.046, pad=.02)

        ax = axes[2, col]
        # Foreground probability against eccentricity: flat = no centre bias, falling = the
        # object lives in the middle.
        bins = np.linspace(0, 1, 21)
        idx = np.digitize(radius.ravel(), bins) - 1
        prof = pd.Series(mean_mask.ravel()).groupby(idx).mean()
        prof = prof[(prof.index >= 0) & (prof.index < len(bins) - 1)]
        centres = (bins[:-1] + bins[1:]) / 2
        ax.plot(centres[prof.index], prof.values, lw=2.2, color=CORPUS_COLOR[corpus])
        ax.fill_between(centres[prof.index], prof.values, alpha=.22,
                        color=CORPUS_COLOR[corpus])
        ax.axhline(mean_mask.mean(), color="0.4", ls="--", lw=1)
        ax.set_ylim(0, 1); ax.set_xlim(0, 1)
        ax.set_xlabel("distance from frame centre\n(1 = corner)", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("P(foreground)", fontsize=9.5)
        pr = props[props.dataset == corpus]
        centre_p, corner_p = prof.values[:5].mean(), prof.values[-5:].mean()
        ratio = (f"{centre_p / corner_p:.1f}x" if corner_p > .01 else ">100x")
        ax.set_title(f"centre P={centre_p:.2f} vs corner P={corner_p:.2f}  ({ratio})\n"
                     f"median offset {pr.fg_disp.median():.2f}", fontsize=9)

    fig.suptitle("Where the content sits: how much of a centre prior each dataset hands a "
                 "method for free", y=.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_datasets_spatial.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Figure 7 - repetition and homogeneity
# ----------------------------------------------------------------------------------------

def fig_similarity(dups, hist, sens, examples):
    """How much each dataset repeats itself, and how similar two unrelated images already are.

    The second is the part that matters for the benchmark. A dataset whose arbitrary image pairs
    already correlate at 0.7 is a dataset where a fixed, content-free attribution has an easy
    time. The duplicate rate is the narrower question of leakage.
    """
    d = dups.set_index("dataset").reindex(CORPORA)
    fig = plt.figure(figsize=(15.8, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, .24], hspace=.34, wspace=.24)

    # (a) the full pairwise-similarity distribution - every pair, not a sample.
    ax = fig.add_subplot(gs[0, 0])
    for corpus in CORPORA:
        h = hist[hist.dataset == corpus]
        centres = (h.bin_left + h.bin_right) / 2
        ax.plot(centres, h.n_pairs / h.n_pairs.sum(), lw=1.8, color=CORPUS_COLOR[corpus],
                label=f"{CORPUS_NICE[corpus]} (median {d.loc[corpus, 'median_r']:+.2f})")
    ax.axvline(DUP_R, color="0.3", ls="--", lw=1)
    ax.annotate(f"duplicate cut\nr={DUP_R}", xy=(DUP_R, .02), xycoords=("data", "axes fraction"),
                xytext=(-24, 26), textcoords="offset points", fontsize=7.5, color="0.3",
                ha="right", arrowprops=dict(arrowstyle="-", color="0.3", lw=.8))
    ax.set_yscale("log")
    ax.set_xlabel("correlation between two images of the same dataset")
    ax.set_ylabel("share of all pairs (log)")
    ax.set_title(f"Within-dataset homogeneity\n(exact, all {d.n_pairs.sum():.2g} pairs)")
    ax.legend(fontsize=7.5, loc="upper left")

    # (b) sensitivity - the reader should not have to trust one threshold.
    ax = fig.add_subplot(gs[0, 1])
    for corpus in CORPORA:
        s_ = sens[sens.dataset == corpus].sort_values("threshold")
        ax.plot(s_.threshold, s_.dup_rate * 100, marker="o", ms=4.5, lw=1.8,
                color=CORPUS_COLOR[corpus], label=CORPUS_NICE[corpus])
    ax.axvline(DUP_R, color="0.3", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("near-duplicate threshold r")
    ax.set_ylabel("% of images in a duplicate cluster (log)")
    ax.set_title("Where the rate comes from\n(BRACOL's rise below 0.97 is its own baseline)")
    ax.legend(fontsize=8)

    # (c) the rate at the chosen cut.
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(range(len(CORPORA)), d.dup_rate * 100,
           color=[CORPUS_COLOR[c] for c in CORPORA])
    for i, corpus in enumerate(CORPORA):
        r = d.loc[corpus]
        ax.text(i, r.dup_rate * 100 * 1.08 + .02,
                f"{r.dup_rate:.2%}\n{int(r.images_in_clusters):,} of {int(r.n_images):,}",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(len(CORPORA)))
    ax.set_xticklabels([CORPUS_NICE[c] for c in CORPORA], fontsize=9)
    ax.set_ylabel("% of images with a near-duplicate")
    ax.set_yscale("log")
    ax.set_ylim(top=max(d.dup_rate * 100) * 4)
    ax.set_title(f"Near-duplicate rate at r>={DUP_R}\n(a lower bound; log scale)")

    # (d) the evidence: the largest verified cluster in each dataset.
    n_show = 4
    sub = gs[1, :].subgridspec(1, len(CORPORA), wspace=.12)
    for col, corpus in enumerate(CORPORA):
        inner = sub[0, col].subgridspec(1, n_show, wspace=.04)
        members = examples.get(corpus, [])
        for j in range(n_show):
            ax = fig.add_subplot(inner[0, j])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j < len(members):
                with Image.open(members[j]["path"]) as im:
                    ax.imshow(im.convert("RGB").resize((128, 128)))
                for spine in ax.spines.values():
                    spine.set_edgecolor(CORPUS_COLOR[corpus]); spine.set_linewidth(2)
            else:
                ax.axis("off")
            if j == 0:
                classes = sorted({m["class"] for m in members})
                tag = "+".join(classes)[:26] if classes else "none found"
                ax.set_ylabel(f"{CORPUS_NICE[corpus]}\n{tag}", fontsize=8)
    fig.suptitle("Repetition and homogeneity: PlantSeg repeats itself image for image, BRACOL "
                 "repeats itself in style\nBottom row: the largest verified duplicate cluster "
                 "in each dataset, up to four members", y=1.03, fontsize=12)
    fig.savefig(RESULTS / "fig_datasets_similarity.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------

COUNTS_CSV = RESULTS / "dataset_class_counts.csv"
PROPS_CSV = RESULTS / "dataset_properties.csv"
DUPS_CSV = RESULTS / "dataset_duplicates.csv"
HIST_CSV = RESULTS / "dataset_similarity_hist.csv"
SENS_CSV = RESULTS / "dataset_dup_sensitivity.csv"
SPATIAL_NPZ = RESULTS / "dataset_spatial.npz"
EXAMPLES_JSON = RESULTS / "dataset_dup_examples.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=800,
                    help="images per dataset for the appearance features (default 800)")
    ap.add_argument("--figures-only", action="store_true",
                    help="replot from the committed caches, no image decoding")
    ap.add_argument("--skip-duplicates", action="store_true",
                    help="reuse the cached similarity pass (the slow part) if it is present")
    args = ap.parse_args()

    cached = all(p.exists() for p in (COUNTS_CSV, PROPS_CSV, DUPS_CSV, HIST_CSV,
                                      SENS_CSV, SPATIAL_NPZ, EXAMPLES_JSON))
    if args.figures_only and not cached:
        raise SystemExit("--figures-only needs the caches; run once without it first")

    if args.figures_only:
        counts = pd.read_csv(COUNTS_CSV)
        props = pd.read_csv(PROPS_CSV)
        dups = pd.read_csv(DUPS_CSV)
        hist = pd.read_csv(HIST_CSV)
        sens = pd.read_csv(SENS_CSV)
        spatial = dict(np.load(SPATIAL_NPZ))
        examples = json.loads(EXAMPLES_JSON.read_text())
    else:
        missing = [c for c in CORPORA if not DATA_ROOTS[c].exists()]
        if missing:
            raise SystemExit(f"datasets not on disk: {missing} - see src/download_data.py")

        print("[1/3] enumerating images")
        inventory = enumerate_all()
        counts = (inventory.groupby(["dataset", "class"], as_index=False)
                  .size().rename(columns={"size": "n"}))
        counts.to_csv(COUNTS_CSV, index=False)
        print(f"      {len(inventory):,} images, "
              f"{counts.groupby('dataset').size().to_dict()} classes")

        print(f"[2/3] appearance features on {args.sample} images per dataset")
        props, spatial = compute_properties(inventory, args.sample)
        props.to_csv(PROPS_CSV, index=False)
        np.savez_compressed(SPATIAL_NPZ, **spatial)

        if args.skip_duplicates and all(f.exists() for f in (DUPS_CSV, HIST_CSV, SENS_CSV,
                                                            EXAMPLES_JSON)):
            dups = pd.read_csv(DUPS_CSV)
            hist, sens = pd.read_csv(HIST_CSV), pd.read_csv(SENS_CSV)
            examples = json.loads(EXAMPLES_JSON.read_text())
        else:
            print("[3/3] all-pairs image similarity over every image (the slow pass)")
            dups, hist, sens, examples = compute_duplicates(inventory)
            dups.to_csv(DUPS_CSV, index=False)
            hist.to_csv(HIST_CSV, index=False)
            sens.to_csv(SENS_CSV, index=False)
            EXAMPLES_JSON.write_text(json.dumps(examples, indent=1))

    summary = corpus_summary(counts, props, dups)
    print("\n=== dataset summary ===")
    print(summary.to_string())

    print("\ndrawing figures")
    fig_card(summary, props)
    fig_imbalance(counts, summary)
    fig_appearance(props)
    med = fig_fingerprint(props)
    acc, cm, single = fig_separability(props)
    fig_spatial(spatial, props)
    fig_similarity(dups, hist, sens, examples)

    print(f"\ndataset classifier: {acc:.1%} (chance {1 / len(CORPORA):.0%})")
    print("single-feature accuracy, best five:")
    print(single.sort_values(ascending=False).head(5).round(3).to_string())
    pv = dups.set_index("dataset").loc["plantvillage"]
    print(f"\nPlantVillage: {pv.dup_rate:.2%} of images near-identical at r>={DUP_R}")
    print("figures written:", ", ".join(sorted(
        p.name for p in RESULTS.glob("fig_datasets_*.png"))))


if __name__ == "__main__":
    main()
