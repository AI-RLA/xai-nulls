"""The paper's figures, at LNI text width, legible in greyscale print.

LNI's text block is 12.6 cm wide, so every figure here is drawn at that width (4.96 in) with
7-8 pt type - drawn small, not shrunk. Written as PDF and 300 dpi PNG. The proceedings are read
on paper as often as on screen, so no figure relies on hue alone: the verdict states carry a
symbol, and the palette (blue #2a78d6 / orange #eb6834 on a near-white surface) keeps a clear
lightness difference when desaturated.

Reads result CSVs and, for the null-map gallery, the stored attributions. Re-scores nothing.
The dataset gallery additionally recovers the ground-truth masks through masks.py, which
re-reads the raw images to verify alignment - still CPU-only and seconds.

    fig_null_maps.pdf     Fig. 1: the eight null maps beside one real saliency map
    fig_datasets.pdf      Fig. 2: one test image per dataset, annotation outlined where one exists
    fig_overview.pdf      Fig. 3: where the 168 tests go: an alluvial Sankey from category over
                          predetermined / excluded / open to the verdicts, the seed check and the
                          correction
    fig_verdicts.pdf      Fig. 4: 18 metrics x 10 models, one cell per test in the four verdicts,
                          with the per-metric counts at the right

Usage (CPU, seconds - schedule it; name figures to draw only those):
    sbatch src/slurm/verdicts.sbatch figures
    sbatch src/slurm/verdicts.sbatch run src/figures_paper.py fig_verdicts fig_overview
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402

OUT = al.ROOT / "paper" / "figures"
RESULTS = al.ROOT / "results"
WIDTH = 4.96                      # inches = 12.6 cm, the LNI text width

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d2", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "pdf.fonttype": 42,
})

# Category order of Fig. 3 and Fig. 4: predetermined-only, Axiomatic, then the open ones
# (Sect. 5, 6).
CATEGORY_ORDER = ["robustness", "complexity", "randomisation", "axiomatic", "faithfulness",
                  "localisation"]
# Mask-bearing datasets by falling annotation coverage, the order of Tab. 1,
# DeepWeeds (no masks) last. Every per-dataset loop below derives from this list.
MODELS = [("plantvillage", "resnet50"), ("plantvillage", "vit_b16"),
          ("carrotweeds", "resnet50"), ("carrotweeds", "vit_b16"),
          ("plantseg", "resnet50"), ("plantseg", "vit_b16"), ("bracol", "resnet50"),
          ("bracol", "vit_b16"), ("deepweeds", "resnet50"), ("deepweeds", "vit_b16")]
DATASETS = list(dict.fromkeys(d for d, _ in MODELS))
DATASET_LABEL = {"plantvillage": "PlantVillage", "bracol": "BRACOL", "plantseg": "PlantSeg",
                 "carrotweeds": "CarrotWeeds", "deepweeds": "DeepWeeds"}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved paper/figures/{name}.pdf / .png")


VERDICT_ROWS = [  # (category, metric, label, leading null map), categories in CATEGORY_ORDER;
    # inside Axiomatic, Non-Sensitivity (excluded) last, next to the open block, as in Fig. 3
    ("Robustness", "max_sensitivity", "Max-Sensitivity", "any, tied"),
    ("Complexity", "sparseness", "Sparseness", "blob σ = 20"),
    ("Complexity", "complexity", "Complexity", "blob σ = 20"),
    ("Complexity", "effective_complexity", "Effective Complexity", "blob σ = 20"),
    ("Randomization", "mprt", "Model Param. Rand. (R)", "—"),
    ("Randomization", "random_logit", "Random Logit", "—"),
    ("Axiomatic", "input_invariance", "Input Invariance (R)", "any, tied"),
    ("Axiomatic", "completeness", "Completeness (R)", "—"),
    ("Axiomatic", "non_sensitivity", "Non-Sensitivity", "—"),
    ("Faithfulness", "faithfulness_correlation", "Faithfulness Correlation", "mean Grad-CAM"),
    ("Faithfulness", "pixel_flipping", "Pixel-Flipping", "noise"),
    ("Faithfulness", "monotonicity", "Monotonicity Correlation", "mean Grad-CAM"),
    ("Localization", "pointing_game", "Pointing Game", "constant, blob"),
    ("Localization", "attribution_localisation", "Attribution Localization", "blob σ = 20"),
    ("Localization", "relevance_mass_accuracy", "Relevance Mass Accuracy", "blob σ = 20"),
    ("Localization", "auc", "AUC", "blob"),
    ("Localization", "top_k_intersection", "Top-K Intersection", "blob"),
    ("Localization", "relevance_rank_accuracy", "Relevance Rank Accuracy", "blob"),
]
# Labels in American spelling; the result files keep British keys.
CATEGORY_LABEL = {"localisation": "Localization", "randomisation": "Randomization"}
EXPECTED = {"max_sensitivity": "null wins", "input_invariance": "null wins",
            "sparseness": "null wins", "complexity": "null wins",
            "effective_complexity": "null wins", "mprt": "null loses",
            "random_logit": "null loses", "completeness": "null loses",
            "non_sensitivity": "excluded"}
# The four verdicts: fill, hatch, symbol, symbol colour.
VERDICT_STYLE = {"pass": (BLUE, None, "✓", SURFACE), "real": ("#cfcec8", None, "", INK),
                 "null": ("#f7c9b4", "//////", "×", INK), "sep": (ORANGE, None, "×", SURFACE)}


def _assert_texts_clear(fig, texts, width=WIDTH) -> None:
    """No two texts overlap and none runs past the figure width (in inches from the left)."""
    fig.canvas.draw()
    boxes = [(t, t.get_window_extent()) for t in texts]
    for i, (a, ba) in enumerate(boxes):
        assert ba.x1 / fig.dpi <= width + 1e-6, (a.get_text(), ba.x1 / fig.dpi)
        assert ba.x0 >= -1e-6, (a.get_text(), ba.x0 / fig.dpi)   # nor past the left edge
        for b, bb in boxes[i + 1:]:
            assert not ba.overlaps(bb), (a.get_text(), b.get_text())


def fig_verdicts() -> None:
    """Fig. 4: the verdict of every test, metric by model; a dark corner marks a verdict that
    changes on seed 43 or 44; at the right, Expected, the pass and null-ahead counts and the
    leading null map (blob = any width, where the widths tie)."""
    v = pd.read_csv(RESULTS / "metric_verdicts.csv")
    v = v[v.primary]
    assert len(v) == 168 and set(EXPECTED) - {"non_sensitivity"} == PREDETERMINED
    state = np.where(v.passes, "pass", np.where(v.null_wins & (v.ci_hi < 0), "sep",
                                                np.where(v.null_wins, "null", "real")))
    cell = dict(zip(zip(v.metric, v.dataset, v.arch), state))
    sv = pd.read_csv(RESULTS / "seed_verdicts.csv", keep_default_na=False)
    sv = sv[(sv.category == "faithfulness") | (sv.variant == "shipped")]
    per = sv.groupby(KEY).outcome.nunique()
    assert len(per) == 78
    changed = {(m, d, a) for (d, a, m), n in per.items() if n > 1}
    assert len(changed) == 29

    rh, hh, top = 0.128, 0.10, 0.46             # row and category-header height, header band
    FS = 6.4                                     # body text and row labels
    cw, dgap, x0 = 0.15, 0.04, 1.28              # cell width, gap between datasets, first cell
    x_lab, x_exp, x_pass, x_null, x_lead = 1.22, 2.975, 3.79, 4.0, 4.22
    x_bar = 0.012                                # the open block's left rule
    row_cats = list(dict.fromkeys(c for c, *_ in VERDICT_ROWS))
    assert row_cats == [CATEGORY_LABEL.get(c, c.capitalize()) for c in CATEGORY_ORDER], row_cats
    n_cat = len(row_cats)
    y_end = top + n_cat * hh + len(VERDICT_ROWS) * rh
    height = y_end + 0.40
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    texts = []

    def cx(c):
        return x0 + c * cw + (c // 2) * dgap

    short = {"plantvillage": "Plant\nVillage", "carrotweeds": "Carrot\nWeeds",
             "plantseg": "Plant\nSeg", "bracol": "BRACOL", "deepweeds": "Deep\nWeeds"}
    for i, d in enumerate(DATASETS):
        texts.append(ax.text(cx(2 * i) + cw, 0.28, short[d], ha="center", va="bottom",
                             fontsize=5.6, fontweight="bold", linespacing=1.0))  # smaller, or the labels collide
    for c, (_, a) in enumerate(MODELS):
        texts.append(ax.text(cx(c) + cw / 2, top - 0.03, {"resnet50": "R50", "vit_b16": "ViT"}[a],
                             ha="center", va="bottom", fontsize=5.4, color=INK2))  # smaller, or the labels collide
    for x, ha, text in ((x_exp, "left", "Expected"), (x_pass, "right", "Pass"),
                        (x_null, "center", "Null\nahead"), (x_lead, "left", "Leading\nnull map")):
        texts.append(ax.text(x, top - 0.03, text, ha=ha, va="bottom", fontsize=FS,
                             fontweight="bold", linespacing=1.0))

    # The open rows, faithfulness and localisation, stand out as in Fig. 3. They sit
    # on a shaded block whose group headings name their sections; the predetermined and excluded
    # rows are drawn pale.
    open_head = {"Faithfulness": "Faithfulness, Sect. 5.2",
                 "Localization": "Localization, Sect. 6"}
    y, group, block, row_labels = top, None, [], []
    for cat, m, label, lead in VERDICT_ROWS:
        if cat != group:
            if cat in open_head:
                block.append(y)
                texts.append(ax.text(0.06, y + hh / 2 + 0.01, open_head[cat], ha="left",
                                     va="center", fontsize=FS, fontweight="bold"))
            else:
                texts.append(ax.text(0.02, y + hh / 2 + 0.01, cat, ha="left", va="center",
                                     fontsize=FS, fontstyle="italic", color=INK2))
            y, group = y + hh, cat
        is_open = m not in EXPECTED
        alpha, tone = (1.0, INK) if is_open else (0.45, INK2)
        yc = y + rh / 2
        texts.append(ax.text(x_lab, yc, label, ha="right", va="center", fontsize=FS, color=tone))
        row_labels.append(texts[-1])
        for c, (d, a) in enumerate(MODELS):
            s = cell.get((m, d, a))
            if s is None:                        # localisation needs annotations
                ax.plot([cx(c) + 0.05, cx(c) + cw - 0.05], [yc, yc], color=GRID, lw=0.7)
                continue
            fill, hatch, sym, ink = VERDICT_STYLE[s]
            ax.add_patch(Rectangle((cx(c) + 0.008, y + 0.008), cw - 0.016, rh - 0.016, fc=fill,
                                   hatch=hatch, ec=SURFACE, lw=0, alpha=alpha))
            if sym:
                ax.text(cx(c) + cw / 2, yc + 0.005, sym, ha="center", va="center", fontsize=6.0,
                        fontweight="bold", color=ink if is_open else INK2,
                        alpha=1.0 if is_open else 0.6)
            if (m, d, a) in changed:
                r, t = cx(c) + cw - 0.008, y + 0.008
                ax.add_patch(Polygon([(r - 0.055, t), (r, t), (r, t + 0.055)], closed=True,
                                     fc=INK, ec="none"))
        rows = v[v.metric == m]
        expected = EXPECTED.get(m, "open")
        texts += [ax.text(x_exp, yc, expected, ha="left", va="center", fontsize=FS, color=tone,
                          fontweight="bold" if is_open else "normal"),
                  ax.text(x_pass, yc, f"{int(rows.passes.sum())} / {len(rows)}", ha="right",
                          va="center", fontsize=FS, color=tone),
                  ax.text(x_null, yc, str(int(rows.null_wins.sum())), ha="center", va="center",
                          fontsize=FS, color=tone),
                  ax.text(x_lead, yc, lead, ha="left", va="center", fontsize=FS, color=tone)]
        y += rh
        if m == "relevance_rank_accuracy":     # the last localisation row
            block.append(y)
    assert len(block) == 3                       # faithfulness top, localisation top, its bottom
    ax.add_patch(Rectangle((0.0, block[0] + 0.005), WIDTH, block[2] - block[0] + 0.01,
                           fc="#ecebe4", ec="none", zorder=0))
    ax.plot([x_bar, x_bar], [block[0] + 0.03, block[2] - 0.02], color=INK, lw=1.2,
            solid_capstyle="butt")
    # _assert_texts_clear does not see this rule; keep every row label at least 0.02 in right of it
    fig.canvas.draw()
    first = min(t.get_window_extent().x0 / fig.dpi for t in row_labels)
    assert first >= x_bar + 0.02, ("row label meets the open block's rule", first)

    # Legend: the four verdicts in one row, the seed mark below.
    lx, ly = 0.02, y_end + 0.14                # clear of the shaded open block above
    for s, text in (("pass", "Pass"), ("real", "Real ahead, not separably"),
                    ("null", "Null ahead, not separably"), ("sep", "Null ahead, separably")):
        fill, hatch, sym, ink = VERDICT_STYLE[s]
        ax.add_patch(Rectangle((lx, ly - 0.05), 0.15, 0.1, fc=fill, hatch=hatch, ec=SURFACE,
                               lw=0))
        if sym:
            ax.text(lx + 0.075, ly, sym, ha="center", va="center", fontsize=6.0,
                    fontweight="bold", color=ink)
        t = ax.text(lx + 0.2, ly, text, ha="left", va="center", fontsize=FS)
        texts.append(t)
        fig.canvas.draw()
        lx = t.get_window_extent().x1 / fig.dpi + 0.16
    ly += 0.16
    ax.add_patch(Rectangle((0.02, ly - 0.05), 0.15, 0.1, fc=GRID, ec="none"))
    ax.add_patch(Polygon([(0.17 - 0.055, ly - 0.05), (0.17, ly - 0.05), (0.17, ly + 0.005)],
                         closed=True, fc=INK, ec="none"))
    texts.append(ax.text(0.22, ly, "Verdict changes on training seed 43 or 44, open tests only",
                         ha="left", va="center", fontsize=FS))
    _assert_texts_clear(fig, texts)
    save(fig, "fig_verdicts")


def _panel(ax, title: str, fontsize: float = 6.6) -> None:
    ax.set_title(title, fontsize=fontsize, pad=2, linespacing=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color(INK2)


def _show_map(ax, path: Path, idx: int) -> None:
    a = np.abs(np.asarray(np.load(path, mmap_mode="r")[idx], dtype=np.float32)).squeeze()
    ax.imshow(a, cmap="Blues", vmin=0, vmax=a.max() if a.max() > 0 else 1)


def _outline(ax, mask: np.ndarray) -> None:
    """The annotation as an orange line on a white halo, legible on brown lesions and on blue
    maps alike. The mask is padded by one empty pixel so that an annotation reaching the frame is
    drawn closed along it (an unpadded contour stops at the image edge)."""
    h, w = mask.shape
    z = np.pad(mask.astype(float), 1)
    xs, ys = np.arange(-1, w + 1), np.arange(-1, h + 1)
    for colour, lw in ((SURFACE, 1.5), (ORANGE, 0.75)):
        ax.contour(xs, ys, z, levels=[0.5], colors=[colour], linewidths=lw, zorder=3)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)


def showcase_index() -> int:
    """The PlantVillage test image of Fig. 1: the first diseased-class evaluation image on which
    every method returns a non-zero map."""
    names = al.class_names("plantvillage")
    labels = np.load(al.EXPL_DIR / "plantvillage_resnet50" / "labels.npy")
    maps = [np.load(al.EXPL_DIR / f"plantvillage_{arch}" / f"attr_{m}.npy", mmap_mode="r")
            for arch in ("resnet50", "vit_b16") for m in al.COMBO_METHODS[("plantvillage", arch)]]
    for i in range(len(labels)):
        if "healthy" in names[int(labels[i])].lower():
            continue
        if all(np.abs(np.asarray(m[i], dtype=np.float32)).max() > 0 for m in maps):
            return i
    raise SystemExit("[ABORT] no PlantVillage eval image with non-zero maps from every method")


def fig_null_maps() -> None:
    """Fig. 1: the eight null maps beside the image and its Grad-CAM map, the image's annotation
    outlined on every panel, and under each map its mean Pointing Game and Relevance Rank
    Accuracy as Quantus ships them on this model (quantus_localisation.csv `raw`): the worked
    example of the caption, read off the figure."""
    import masks as mk
    base = al.EXPL_DIR / "plantvillage_resnet50"
    nulls = al.EXPL_DIR / "plantvillage_resnet50_nulls"
    idx = showcase_index()
    print(f"  null-map / XAI galleries use plantvillage eval image {idx}")
    rgb = al.denorm(np.asarray(np.load(base / "images.npy", mmap_mode="r")[idx], dtype=np.float32))
    masks, kept = mk.load_eval_masks("plantvillage", "resnet50", n=idx + 1)
    mask = masks[kept.index(idx)] if idx in kept else None
    if mask is None:
        print(f"  [WARN] eval image {idx} has no annotation; Fig. 1 drawn without outline")
    loc = pd.read_csv(RESULTS / "quantus_localisation.csv")
    loc = loc[(loc.dataset == "plantvillage") & (loc.arch == "resnet50")]
    score = loc.set_index(["metric", "method"]).raw
    panels = [("Image", None, None), ("Grad-CAM", base / "attr_gradcam.npy", "gradcam"),
              ("Constant", nulls / "attr_constant.npy", "constant"),
              ("Noise", nulls / "attr_random_uniform.npy", "random_uniform"),
              ("Mean Grad-CAM", nulls / "attr_dataset_mean.npy", "dataset_mean")] + [
        (f"σ = {s}", nulls / f"attr_centred_gaussian@s{s}.npy", f"centred_gaussian@s{s}")
        for s in (20, 40, 56, 70, 100)]
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH * 0.75, 2.18))
    for ax, (title, path, method) in zip(axes.ravel(), panels):
        if path is None:
            ax.imshow(rgb)
        else:
            _show_map(ax, path, idx)
        if mask is not None:
            _outline(ax, mask)
        _panel(ax, title, fontsize=7)
        if method is not None:
            pg = score[("pointing_game", method)]
            rra = score[("relevance_rank_accuracy", method)]
            ax.set_xlabel(f"{pg:.2f} / {rra:.2f}", fontsize=6.5, labelpad=1.5)
            print(f"  {method}: PG {pg:.4f} RRA {rra:.4f}")
    fig.subplots_adjust(wspace=0.06, hspace=0.2)
    save(fig, "fig_null_maps")


def _short_class(dataset: str, name: str) -> str:
    """Class-directory name -> a one- or two-line label that fits a one-inch panel. A label that
    does not fit ends in "…"; fig_datasets skips those images rather than print a truncation."""
    def clean(t: str) -> str:
        t = re.sub(r"[(),]", " ", t.replace("_", " "))
        t = " ".join(t.split())
        t = t[0].upper() + t[1:] if t else t
        return t if len(t) <= 18 else t[:17].rstrip() + "…"
    if dataset == "plantvillage" and "___" in name:      # "Tomato___Tomato_Bacterial_spot"
        crop, disease = name.split("___", 1)
        crop = clean(crop).split()[0]                    # "Corn_(maize)" -> "Corn"
        disease = clean(re.sub(rf"^{re.escape(crop)}[ _]*", "", disease, flags=re.I))
        return f"{crop}\n{disease}"
    if dataset == "carrotweeds":                         # EPPO codes (build_carrotweeds.KEEP)
        return {"daucs": "Carrot\n(D. carota)", "weed_cot": "Weed,\ncotyledon stage",
                "cheal": "C. album", "sprar": "S. arvensis", "grasses": "Grasses"}.get(name, clean(name))
    return clean(name)


# Eval-subset indices left out of the dataset gallery: web images that are composites of
# several photographs (panel letters, white dividers), which misrepresent what a model sees.
GALLERY_SKIP = {"plantseg": {1}}         # 1: bean rust, two photographs side by side, letter "B"


def fig_datasets() -> None:
    """Fig. 2: test images from each dataset as the models see them, with the annotation outlined: one
    column per dataset (in the order of Tab. 1), one image each."""
    import masks as mk
    n_rows = 1
    fig, axes = plt.subplots(n_rows, len(DATASETS), figsize=(WIDTH, 1.5), squeeze=False)
    for col, dataset in enumerate(DATASETS):
        # Probe the whole stored eval subset: PlantSeg's official split is ordered by class,
        # so the first few dozen images would all show one disease.
        n_probe = len(np.load(al.EXPL_DIR / f"{dataset}_resnet50" / "labels.npy"))
        images, labels, _ = al.load_combo(dataset, "resnet50", methods=["gradcam"], n=n_probe)
        names = al.class_names(dataset)
        if mk.has_masks(dataset):
            masks, kept = mk.load_eval_masks(dataset, "resnet50", n=n_probe)
            by_index = dict(zip(kept, masks))
        else:
            by_index = {}
        candidates = kept if by_index else list(range(n_probe))
        # First n_rows images of distinct classes whose label fits the panel and, where the
        # dataset is annotated, whose annotation is not empty (BRACOL's healthy leaves have no
        # symptom and are screened out of scoring).
        chosen, seen = [], set()
        for i in candidates:
            label = _short_class(dataset, names[int(labels[i])]) if names else ""
            if (int(labels[i]) in seen or "…" in label or i in GALLERY_SKIP.get(dataset, ())
                    or (by_index and not by_index[i].any())):
                continue
            chosen.append(i)
            seen.add(int(labels[i]))
            print(f"  {dataset}: eval image {i} {names[int(labels[i])] if names else ''}")
            if len(chosen) == n_rows:
                break
        for row, i in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(al.denorm(np.asarray(images[i], dtype=np.float32)))
            if i in by_index:
                _outline(ax, by_index[i])
            _panel(ax, _short_class(dataset, names[int(labels[i])]) if names else "")
        axes[0, col].annotate(DATASET_LABEL[dataset], (0.5, 1), xycoords="axes fraction",
                              xytext=(0, 18), textcoords="offset points", ha="center",
                              va="bottom", fontsize=7.5, fontweight="bold")
    fig.subplots_adjust(wspace=0.06, hspace=0.34, left=0.0, right=1.0, top=0.72, bottom=0.0)
    save(fig, "fig_datasets")


PREDETERMINED = {"max_sensitivity", "input_invariance", "sparseness", "complexity",
                 "effective_complexity", "mprt", "random_logit", "completeness"}
KEY = ["dataset", "arch", "metric"]
# Real ahead darker than the light grey of Fig. 4, so that it stands apart from the grey bands.
STATE_FILL_OVERVIEW = {"pass": BLUE, "real": "#9a9993", "null": ORANGE}


def _state(v: pd.DataFrame) -> pd.Series:
    """The three verdicts of Fig. 3, separable and not separable null leads together."""
    return pd.Series(np.where(v.passes, "pass", np.where(v.null_wins, "null", "real")),
                     index=v.index)


def overview_flows() -> tuple[dict, dict]:
    """Node sizes and link sizes of the overview Sankey, from the published verdicts: the 168
    primary tests by category and kind, the 30 faithfulness tests by shipped verdict and seed
    stability, the 48 localisation tests through shipped -> corrected -> corrected against the
    image-only maps (per test, so the bands are the real transitions)."""
    v = pd.read_csv(RESULTS / "metric_verdicts.csv")
    prim = v[v.primary].copy()
    prim["state"] = _state(prim)
    prim["kind"] = np.where(prim.metric.isin(PREDETERMINED), "pred",
                            np.where(prim.metric == "non_sensitivity", "excl", "open"))
    faith = prim[prim.category == "faithfulness"]
    sv = pd.read_csv(RESULTS / "seed_verdicts.csv", keep_default_na=False)
    per = sv[sv.category == "faithfulness"].groupby(KEY).outcome.agg(["nunique", "size"])
    assert (per["size"] == 3).all() and len(per) == 30
    faith = faith.merge((per["nunique"] == 1).rename("kept").reset_index(), on=KEY,
                        validate="1:1")
    loc = prim[prim.category == "localisation"][KEY + ["state"]]
    for variant, col in (("corrected", "corr"), ("corrected_content", "cont")):
        w = v[(v.variant == variant) & (v.category == "localisation")]
        loc = loc.merge(w[KEY].assign(**{col: _state(w).values}), on=KEY, validate="1:1")

    nodes = {"all": len(prim)}
    links = {}

    def add(src, dst, n):
        if n:
            links[(src, dst)] = links.get((src, dst), 0) + int(n)

    for (cat, kind), n in prim.groupby(["category", "kind"]).size().items():
        add("all", cat, n)
        add(cat, kind, n)
    for (s, k), n in faith.groupby(["state", "kept"]).size().items():
        add("open", "f_" + s, n)
        add("f_" + s, "kept" if k else "changed", n)
    for (s, c, x), n in loc.groupby(["state", "corr", "cont"]).size().items():
        add("open", "l_" + s, n)
        add("l_" + s, "c_" + c, n)
        add("c_" + c, "x_" + x, n)
    for (src, dst), n in links.items():
        nodes[dst] = nodes.get(dst, 0) + n
    # The counts the paper states (Sect. 5 and 6, Tab. 2).
    assert nodes["all"] == 168 and (nodes["pred"], nodes["excl"], nodes["open"]) == (80, 10, 78)
    assert (nodes["faithfulness"], nodes["localisation"]) == (30, 48)
    assert (nodes["f_pass"], nodes["f_real"], nodes["f_null"]) == (18, 7, 5), nodes
    assert (nodes["l_pass"], nodes["l_real"], nodes["l_null"]) == (13, 8, 27), nodes
    assert (nodes["c_pass"], nodes["c_real"], nodes.get("c_null", 0)) == (45, 3, 0), nodes
    assert (nodes["x_pass"], nodes["x_real"], nodes["x_null"]) == (16, 9, 23), nodes
    assert (nodes["kept"], nodes["changed"]) == (12, 18), nodes
    return nodes, links


def _ribbon(ax, x0, y0, x1, y1, h, colour) -> PathPatch:
    """A band of height h from top (x0, y0) to top (x1, y1), S-shaped in between."""
    xm = (x0 + x1) / 2
    c = MplPath.CURVE4
    path = MplPath([(x0, y0), (xm, y0), (xm, y1), (x1, y1), (x1, y1 - h), (xm, y1 - h),
                    (xm, y0 - h), (x0, y0 - h), (x0, y0)],
                   [MplPath.MOVETO, c, c, c, MplPath.LINETO, c, c, c, MplPath.CLOSEPOLY])
    return ax.add_patch(PathPatch(path, fc=colour, ec="none", lw=0, alpha=0.5))


def fig_overview() -> None:
    """Fig. 3: where the 168 tests go, as an alluvial Sankey. The predetermined and excluded
    tests end at the second column; the 78 open tests run on, the faithfulness ones to the seed
    check of Sect. 5.3, the localisation ones through the correction of Sect. 6.2 to the
    image-only maps of Sect. 6.3. Band widths count tests.

    Readability: every node is a bar plus a label lane, and its bands start
    only after the lane, so no text sits on a band; the assert at the end checks this and that no
    two texts overlap. One heading row carries the section references. Nodes keep the order pass,
    real ahead, null ahead in every column."""
    nodes, links = overview_flows()
    fs = 6.6
    x = [0.02, 1.18, 2.08, 3.04, 4.00]            # left edge of each column's bar, in inches
    lane = [0.89, 0.62, 0.70, 0.70, None]         # label lane after the bar; bands start after it
    # bar width; gaps in tests (big: gap above the faithfulness block, in tests)
    w, gap, big = 0.05, 6, 20
    cats = CATEGORY_ORDER
    spec = {}                                    # id -> (column, label, fill)
    for c in cats:
        spec[c] = (0, f"{CATEGORY_LABEL.get(c, c.capitalize())} {nodes[c]}", INK2)
    spec["pred"] = (1, f"Predetermined {nodes['pred']}\nverdict by definition", INK2)
    spec["excl"] = (1, f"Excluded {nodes['excl']}", INK2)
    spec["open"] = (1, f"Open {nodes['open']}", INK2)
    names = {"pass": "Pass", "real": "Real ahead", "null": "Null ahead"}
    for p, col in (("f_", 2), ("l_", 2), ("c_", 3), ("x_", 4)):
        for s in ("pass", "real", "null"):
            if p + s in nodes:
                spec[p + s] = (col, f"{names[s]} {nodes[p + s]}", STATE_FILL_OVERVIEW[s])
    spec["x_null"] = (4, f"Null or image-\nonly ahead {nodes['x_null']}", ORANGE)
    spec["kept"] = (3, f"Same on all\nthree seeds {nodes['kept']}", INK2)
    spec["changed"] = (3, f"Changed {nodes['changed']}", SURFACE)

    top = {}

    def stack(ids, bottom, g=gap):
        y = bottom + sum(nodes[i] for i in ids) + g * (len(ids) - 1)
        for i in ids:
            top[i] = y
            y -= nodes[i] + g

    loc_h = nodes["localisation"] + 2 * gap
    stack(cats, 0)
    stack(["pred", "excl", "open"], 0, 2.5 * gap)
    stack(["l_pass", "l_real", "l_null"], 0)
    stack(["f_pass", "f_real", "f_null"], loc_h + big)
    stack(["c_pass", "c_real"], 0)
    stack(["kept", "changed"], loc_h + big)
    stack(["x_pass", "x_real", "x_null"], 0)

    fig = plt.figure(figsize=(WIDTH, 1.78))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    # k scales offsets given in tests to the figure height.
    k = 1.4
    head = top["robustness"] + 6 * k
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(-2, head + 19 * k)

    # A band takes the colour of the verdict it leaves or, before the verdicts, enters; the bands
    # of the open tests are darker than those that end at the second column.
    def colour(src, dst):
        if spec[src][0] >= 2:
            return spec[src][2] if src.startswith(("f_", "l_", "c_")) else GRID
        if spec[dst][0] == 2:
            return spec[dst][2]
        return "#b8b7b1" if dst in ("open", "faithfulness", "localisation") else GRID

    def band_start(col):
        return x[col] + w + lane[col]

    links = {k: n for k, n in links.items() if k[0] != "all"}
    out_y, in_y, start = dict(top), dict(top), {}
    for src, dst in sorted(links, key=lambda k: (-top[k[0]], -top[k[1]])):
        start[(src, dst)] = out_y[src]
        out_y[src] -= links[(src, dst)]
    bands = []
    for src, dst in sorted(links, key=lambda k: (-top[k[1]], -top[k[0]])):
        n = links[(src, dst)]
        bands.append(_ribbon(ax, band_start(spec[src][0]), start[(src, dst)], x[spec[dst][0]],
                             in_y[dst], n, colour(src, dst)))
        in_y[dst] -= n

    labels = {}
    for i, (col, label, fill) in spec.items():
        if i not in nodes:
            continue
        if any(src == i for src, _ in links):     # faint strip joining the bar to its bands
            ax.add_patch(Rectangle((x[col] + w, top[i] - nodes[i]), lane[col], nodes[i],
                                   fc=GRID if fill == INK2 else fill, ec="none", alpha=0.25))
        ax.add_patch(Rectangle((x[col], top[i] - nodes[i]), w, nodes[i], fc=fill,
                               ec=INK2 if fill == SURFACE else fill, lw=0.6))
        labels[i] = ax.text(x[col] + w + 0.04, top[i] - nodes[i] / 2, label, ha="left",
                            va="center", fontsize=fs, linespacing=1.1)

    others = []
    for col, title, sub in ((0, "168 tests", "by category, Sect. 4.3"),
                            (1, "Kind of test", "Sect. 5"),
                            # Fig. 4 is fixed in the image; redraw if figures are renumbered.
                            (2, "As shipped", "Fig. 4, Sect. 5.2, 6.1"),
                            (3, "Seeds, correction", "Sect. 5.3, 6.2"),
                            (4, "Image-only maps", "Tab. 2, Sect. 6.3")):
        others.append(ax.text(x[col], head + 9 * k, title, ha="left", va="bottom", fontsize=fs,
                              fontweight="bold"))
        others.append(ax.text(x[col], head, sub, ha="left", va="bottom", fontsize=fs - 0.2,
                              color=INK2))
    for i, text in (("f_pass", "Faithfulness"), ("l_pass", "Localization")):
        others.append(ax.text(x[2], top[i] + 2 * k, text, ha="left", va="bottom", fontsize=fs - 0.2,
                              fontstyle="italic", color=INK2))
    # Legend of the verdict colours in the empty space above the seed and correction columns,
    # worded as the legend of Fig. 4; null ahead counts separable and not separable leads.
    for row, (s, text) in enumerate((("pass", "Pass"), ("real", "Real ahead, not separably"),
                                   ("null", "Null ahead, separably or not"))):
        y = top["robustness"] - (12 + 13 * row) * k
        ax.add_patch(Rectangle((x[3], y - 3.5 * k), 0.12, 7 * k, fc=STATE_FILL_OVERVIEW[s],
                               ec="none"))
        others.append(ax.text(x[3] + 0.17, y, text, ha="left", va="center", fontsize=fs))

    # No text touches a band, and no two texts overlap. Each text's box is sampled on a grid.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    ext = {t: t.get_window_extent() for t in [*labels.values(), *others]}
    box = {t: inv.transform(e) for t, e in ext.items()}
    for t, e in ext.items():
        for px in np.linspace(e.x0, e.x1, 12):
            for py in np.linspace(e.y0, e.y1, 4):
                assert not any(b.contains_point((px, py)) for b in bands), t.get_text()
    ts = list(box)
    for a in range(len(ts)):
        for b in range(a + 1, len(ts)):
            (ax0, ay0), (ax1, ay1) = box[ts[a]]
            (bx0, by0), (bx1, by1) = box[ts[b]]
            assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0, \
                (ts[a].get_text(), ts[b].get_text())
    widest = max(box, key=lambda t: box[t][1][0])
    assert box[widest][1][0] <= WIDTH, (widest.get_text(), box[widest][1][0],
                                        {i: round(box[t][1][0], 3) for i, t in labels.items()})
    save(fig, "fig_overview")


if __name__ == "__main__":
    figs = (fig_verdicts, fig_null_maps, fig_datasets, fig_overview)
    chosen = set(sys.argv[1:])
    for f in figs:
        if not chosen or f.__name__ in chosen:
            f()
