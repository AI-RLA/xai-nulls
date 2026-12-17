"""Quantus's own localisation metrics against the null family, raw and corrected.

Runs the null-map test and the permutation correction on Quantus's six shipped localisation
metrics, at the same n, on the same attributions and the same ground-truth masks as
`src/prior_correction.py`:

    PointingGame  AttributionLocalisation  RelevanceMassAccuracy
    RelevanceRankAccuracy  TopKIntersection  AUC

Two questions per (dataset, backbone, metric):

  1. **Raw.** Does the best real method beat the best member of the null family? Same
     admissibility criterion as `src/admissibility.py`, but with the selection priced in
     (`src/selective_inference.py`) rather than frozen on the sample it is tested against.
  2. **Corrected.** Does the permutation correction drive every null to zero on these metrics, as
     it does on ours, and do real methods keep a non-zero score? That is the acceptance gate: a
     correction a content-free map survives is not a correction.

Fidelity to the shipping implementation. The scores come from Quantus's own `evaluate_instance`, and
the `normalise`/`abs` preprocessing each metric applies in `general_preprocess` is replicated
exactly (per metric, from its own attributes) so a diagonal entry is the number the toolkit returns.
`--validate` asserts that against the full `Metric.__call__` path on a subsample and aborts on any
mismatch; the sbatch runs it. The fast path exists because the correction needs the full n x n pair
matrix - 40,000 metric calls per method per metric - and `__call__` cannot be asked for off-diagonal
pairs at all.

Orientation: all six are higher-is-better, so delta = raw - permuted, the opposite sign convention
to `prior_correction.py`, where off-mask mass is lower-is-better. Both mean "positive = the
explanation localises its own image better than someone else's".

Usage (CPU only; ~25 min per combo with 8 workers, full permutation):
    python src/experiment_quantus_localisation.py \
        --dataset plantvillage --arch resnet50 --workers 8 --validate
Writes results/quantus_localisation.csv (appending per combo),
results/controls/quantus_localisation_per_image_<dataset>_<arch>.csv.
"""
import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import explain as ex  # noqa: E402
import masks as mk  # noqa: E402
import prior_correction as pc  # noqa: E402

GATE_TOL = 0.01          # same band as prior_correction.GATE_TOL, for the same O(1/n) reason
N_VALIDATE = 20          # images checked against the full Metric.__call__ path


def build_metrics() -> dict:
    """The six shipping localisation metrics, at library defaults. Defaults are the point: this
    measures what a practitioner gets, not what a tuned configuration could give."""
    from quantus.metrics.localisation import (
        attribution_localisation, auc, pointing_game, relevance_mass_accuracy,
        relevance_rank_accuracy, top_k_intersection)
    return {
        "pointing_game": pointing_game.PointingGame(disable_warnings=True),
        "attribution_localisation":
            attribution_localisation.AttributionLocalisation(disable_warnings=True),
        "relevance_mass_accuracy":
            relevance_mass_accuracy.RelevanceMassAccuracy(disable_warnings=True),
        "relevance_rank_accuracy":
            relevance_rank_accuracy.RelevanceRankAccuracy(disable_warnings=True),
        "top_k_intersection": top_k_intersection.TopKIntersection(disable_warnings=True),
        "auc": auc.AUC(disable_warnings=True),
    }


def preprocess(metric, attrs: np.ndarray) -> np.ndarray:
    """Replicate Metric.general_preprocess's attribution handling for this metric, exactly.

    Order matters and is taken from the source: normalise the whole batch with the metric's own
    normalise_func, then take absolute value if the metric asks for it. Both are per-instance
    operations, so doing them on the stack is what __call__ does.
    """
    a = np.asarray(attrs, dtype=np.float64)
    if metric.normalise:
        # normalise_func_kwargs are folded into normalise_func by functools.partial in
        # Metric.__init__, so calling the attribute is the whole of what __call__ does.
        a = metric.normalise_func(a)
    if metric.abs:
        a = np.abs(a)
    return a


def score_pair(metric, name: str, a: np.ndarray, s: np.ndarray, x: np.ndarray) -> float:
    """One (attribution, mask) evaluation through Quantus's own instance-level code."""
    if name == "attribution_localisation":
        return float(metric.evaluate_instance(x=x, a=a, s=s))
    return float(metric.evaluate_instance(a=a, s=s))


def screen(stack: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Which images every arm can score. Returns (keep_idx, n_unusable_masks, n_degenerate_maps).

    `stack` is (n_arms, i, j) of pair scores. Two causes of NaN are all-or-nothing, and those are
    what this function removes:

      * a mask no attribution can be scored against blanks an entire **column** — empty, or (for
        AUC) covering the whole frame, where sklearn's roc_curve has no negative samples;
      * an all-zero attribution map blanks an entire **row**.

    Testing for "any NaN" in a row or column would be wrong: one bad column puts a NaN in every
    row, which screens out the whole dataset. An unscreened run shows exactly that failure — every
    null appears to *survive* the correction on AUC, because NaNs break the identity that makes a
    content-free map score zero.

    **The two causes are not exhaustive, and the exception is a finding.**
    `AttributionLocalisation` returns NaN whenever inside / total > 1.0. It takes |a| by default
    (abs=True), so signed values are not the cause: the ratio exceeds 1 only by floating-point
    rounding when a map's whole mass lies inside the annotation it is scored against, which
    depends on the (a_i, s_j) *pair*. The caller therefore keeps a residual-NaN fallback that drops
    any row or column still carrying a NaN, reports how many, and computes on a fully finite
    submatrix. Read the consequence: the images dropped are those where some map lies entirely inside some annotation, and whether
    `AttributionLocalisation` can score an image at all depends on which mask it is scored
    against, which is awkward for a localisation metric and worse for a permutation of one.
    """
    nan = np.isnan(stack)
    bad_col = nan.all(axis=1).any(axis=0)
    bad_row = nan.all(axis=2).any(axis=0)
    keep = np.flatnonzero(~(bad_col | bad_row))
    return keep, int(bad_col.sum()), int(bad_row.sum())


_STATE: dict = {}


def _init_worker(stacks, masks, images):
    _STATE["stacks"] = stacks
    _STATE["masks"] = masks
    _STATE["images"] = images
    _STATE["metrics"] = build_metrics()


def _unit(job):
    """One (method, metric) cell: the full n x n pair matrix. Returns per-image raw and permuted."""
    method, metric_name = job
    metric = _STATE["metrics"][metric_name]
    a_pre = preprocess(metric, _STATE["stacks"][method])
    masks, images = _STATE["masks"], _STATE["images"]
    n = len(masks)
    m = np.empty((n, n))
    for i in range(n):
        ai = a_pre[i]
        for j in range(n):
            m[i, j] = score_pair(metric, metric_name, ai, masks[j], images[i])
    return method, metric_name, m


def validate(stacks, masks, images, labels, metrics, n=N_VALIDATE) -> set:
    """Assert the fast path reproduces Metric.__call__ on the diagonal, per method and metric.

    Returns the set of arms Quantus's public API *refuses* to score. That set is not an
    inconvenience, it is a finding: `assert_attributions` rejects an attribution batch whose
    elements are all 1.0, which after `normalise_by_max` is exactly what a constant map becomes.
    So the toolkit declines the one null whose corrected score is analytically zero, while
    accepting every null that actually beats real methods. The fast path scores it anyway, via the
    same `evaluate_instance` the accepted arms use, and the CSV records which arms were refused.
    """
    x = np.asarray(images[:n], dtype=np.float64)
    y = np.asarray(labels[:n])
    s = np.asarray(masks[:n], dtype=bool)[:, None, :, :]
    worst, refused = 0.0, set()
    for metric_name, metric in metrics.items():
        for method, stack in stacks.items():
            a = np.asarray(stack[:n], dtype=np.float64)
            try:
                ref = np.asarray(metric(model=None, x_batch=x, y_batch=y, a_batch=a.copy(),
                                        s_batch=s, channel_first=True, device="cpu"),
                                 dtype=np.float64)
            except AssertionError as e:
                refused.add(method)
                print(f"[REFUSED] Quantus declines {method} on {metric_name}: "
                      f"{str(e).splitlines()[0]}")
                continue
            a_pre = preprocess(metric, a)
            fast = np.array([score_pair(metric, metric_name, a_pre[i], s[i], x[i])
                             for i in range(n)], dtype=np.float64)
            both_nan = np.isnan(ref) & np.isnan(fast)
            d = np.abs(np.where(both_nan, 0.0, ref - fast))
            if not np.all(np.isnan(ref) == np.isnan(fast)) or np.nanmax(d) > 1e-9:
                raise SystemExit(
                    f"[ABORT] fast path disagrees with Metric.__call__ for {metric_name}/{method}: "
                    f"max |diff| = {np.nanmax(d):.3e}, nan pattern match "
                    f"{np.all(np.isnan(ref) == np.isnan(fast))}. The preprocessing replica in "
                    f"preprocess() no longer matches this Quantus version - fix it before "
                    f"trusting any number here.")
            worst = max(worst, float(np.nanmax(d)))
    print(f"[VALIDATED] fast path matches Metric.__call__ on {n} images for all "
          f"{len(metrics)} x {len(stacks) - len(refused)} scoreable cells "
          f"(max |diff| {worst:.2e})"
          + (f"; {len(refused)} arm(s) refused by Quantus: {', '.join(sorted(refused))}"
             if refused else ""))
    return refused


def is_content(method: str) -> bool:
    """An image-only map: uses the image, not the trained model."""
    return (ex.parse_method(method)[0] in ex.CONTENT_NULL_METHODS
            or method == ex.RANDOM_MODEL_NULL)


def content_nulls(dataset: str, arch: str, images: np.ndarray, n: int,
                  keep: np.ndarray) -> dict[str, np.ndarray]:
    """The image-only arms for the kept images. `images` is already restricted to `keep`.

    random_model is read, not computed: it needs the network on a GPU, so explain.py writes it
    (content_nulls.sbatch). The ViT uses the repaired Grad-CAM, because shipped vit_gradcam's
    all-zero maps would screen images out of every arm and move a verdict.
    """
    import torch
    x = torch.as_tensor(np.asarray(images, dtype=np.float32))
    out = {}
    for base in ex.CONTENT_NULL_METHODS:
        for m in (base, f"{base}{ex.BAND_LIMIT_SEP}7"):
            out[m] = np.asarray(ex.compute_attributions(None, arch, x, None, m, "cpu"))
    src_dir = al.EXPL_DIR / f"{dataset}_{arch}_randominit"
    src_arm = "gradcam" if arch == "resnet50" else ex.VIT_GRADCAM_NODC
    src_images = np.load(src_dir / "images.npy", mmap_mode="r")[:n][keep]
    if not np.array_equal(np.asarray(src_images), np.asarray(images)):
        raise SystemExit(f"[ABORT] {src_dir.name} was explained on different images")
    out[ex.RANDOM_MODEL_NULL] = np.asarray(np.load(src_dir / f"attr_{src_arm}.npy",
                                                   mmap_mode="r")[:n])[keep]
    zero = {m: int((np.abs(a).reshape(len(a), -1).sum(axis=1) == 0).sum()) for m, a in out.items()}
    print(f"[INFO] image-only maps: {', '.join(out)}; all-zero maps: "
          + ", ".join(f"{m} {z}" for m, z in zero.items() if z) if any(zero.values())
          else f"[INFO] image-only maps: {', '.join(out)}; no all-zero maps", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(pc.MASK_MEANING))
    ap.add_argument("--arch", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--n", type=int, default=al.N_STATS)
    ap.add_argument("--validate", action="store_true",
                    help="assert the fast path against Quantus's full Metric.__call__ first")
    ap.add_argument("--metrics", default="",
                    help="comma-separated subset, for debugging; default all six")
    ap.add_argument("--tag", default=None,
                    help="swap in the repaired arms of results/explanations/<combo>_<tag> for the "
                         "arms they replace (explain.REPLACES), e.g. --tag nodc. A swap, not "
                         "an addition: screen() drops an image for every arm when any one arm's "
                         "map is degenerate there, so the cell must be re-run with the arm set it "
                         "would have had. Writes a tagged per-image file; the summary is untouched.")
    ap.add_argument("--content-nulls", action="store_true",
                    help="add the image-only maps (explain."
                         "CONTENT_NULL_METHODS, native and @bl7, plus random_model: the combo's "
                         "Grad-CAM on random weights from results/explanations/<combo>_randominit). "
                         "The null family goes to zero under the correction by construction; these "
                         "do not, so they are what keeps the corrected test from reducing to "
                         "'above zero'. Writes _content-suffixed files; the summary is untouched.")
    ap.add_argument("--ckpt-tag", default=None,
                    help="score a seed variant: every real arm from results/explanations/<combo>_<TAG> "
                         "(explain.py --ckpt-tag TAG --tag TAG) and the dataset_mean null from the same "
                         "run, on the published images and masks. Writes <TAG>-suffixed files (with "
                         "--content-nulls, <TAG>_content); the summary is untouched.")
    args = ap.parse_args()
    if args.tag and args.content_nulls:
        ap.error("--tag and --content-nulls each re-run a published cell with a different arm set; "
                 "run them separately")
    if args.tag and args.ckpt_tag:
        ap.error("--tag swaps arms into the published run, --ckpt-tag replaces the run; pick one")
    dataset, arch = args.dataset, args.arch

    masks, keep = mk.load_eval_masks(dataset, arch, args.n)
    if not len(keep):
        raise SystemExit(f"[ABORT] {dataset}/{arch}: no masks recovered")
    methods = al.COMBO_METHODS[(dataset, arch)]
    images, labels, attrs = al.load_combo(dataset, arch, methods=methods, n=args.n)
    if args.ckpt_tag:
        seed_dir = al.EXPL_DIR / f"{dataset}_{arch}_{args.ckpt_tag}"
        if not np.array_equal(np.asarray(images), np.load(seed_dir / "images.npy", mmap_mode="r")[:args.n]):
            raise SystemExit(f"[ABORT] {seed_dir.name} was explained on different images")
        attrs = {m: np.load(seed_dir / f"attr_{m}.npy", mmap_mode="r")[:args.n] for m in methods}
        ex.DATASET_MEAN_SRC_TAG = args.ckpt_tag
        print(f"[INFO] --ckpt-tag {args.ckpt_tag}: real arms and dataset_mean from {seed_dir.name}",
              flush=True)
    if args.tag:
        extra = al.EXPL_DIR / f"{dataset}_{arch}_{args.tag}"
        if not np.array_equal(np.asarray(images), np.load(extra / "images.npy")[:args.n]):
            raise SystemExit(f"[ABORT] {extra.name} was explained on different images")
        for p in sorted(extra.glob("attr_*.npy")):
            arm = p.stem.removeprefix("attr_")
            old = ex.REPLACES[arm]
            methods = [arm if m == old else m for m in methods]
            attrs[arm] = np.load(p, mmap_mode="r")[:args.n]
            print(f"[INFO] --tag {args.tag}: {arm} replaces {old}", flush=True)
    images = np.asarray(images)[keep]
    labels = np.asarray(labels)[keep]
    masks = np.asarray(masks, dtype=bool)
    stacks = {m: np.asarray(attrs[m])[keep] for m in methods}
    nulls = pc.build_nulls(args.n, masks.shape[-1], dataset, arch)
    stacks.update({m: np.asarray(a)[keep] for m, a in nulls.items()})
    if args.content_nulls:
        stacks.update(content_nulls(dataset, arch, images, args.n, keep))

    metrics = build_metrics()
    if args.metrics:
        want = set(args.metrics.split(","))
        metrics = {k: v for k, v in metrics.items() if k in want}
    chance = float(masks.reshape(len(masks), -1).mean())
    print(f"=== {dataset}/{arch}: {len(masks)} images, mask = {pc.MASK_MEANING[dataset]}, "
          f"mask covers {chance:.4f} of frame, {len(stacks)} arms, {len(metrics)} metrics ===",
          flush=True)

    refused: set = set()
    if args.validate:
        refused = validate(stacks, masks, images, labels, metrics)

    jobs = list(product(stacks, metrics))
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(stacks, masks, images)) as pool:
            done = []
            for k, res in enumerate(pool.imap_unordered(_unit, jobs), 1):
                done.append(res)
                print(f"  [{k}/{len(jobs)}] {res[1]}/{res[0]} "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)
    else:
        _init_worker(stacks, masks, images)
        done = [_unit(j) for j in jobs]

    # Screen unusable masks per metric, across every arm, before computing anything. For a map
    # identical across images the correction is exactly zero by algebra - perm_i = (S - raw_i)/(n-1)
    # gives mean(perm) = mean(raw) - and NaNs break that identity, manufacturing a non-zero delta
    # out of nothing. Screening also has the side effect of putting every arm on an identical image
    # set, which is what makes the raw comparison across arms paired. See screen().
    mats: dict = {}
    for method, metric_name, m in done:
        mats.setdefault(metric_name, {})[method] = m
    per_image, rows, screened = [], [], {}
    for metric_name, by_method in mats.items():
        stack = np.stack(list(by_method.values()))            # (n_arms, i, j)
        n_img = stack.shape[1]
        keep_idx, n_bad_mask, n_bad_map = screen(stack)
        residual = int(np.isnan(stack[:, keep_idx][:, :, keep_idx]).sum())
        if residual:
            # AttributionLocalisation's rounding NaNs (see screen()): drop whatever is left rather
            # than average over NaN, and say so loudly.
            sub = np.isnan(stack[:, keep_idx][:, :, keep_idx]).any(axis=0)
            ok2 = ~(sub.any(axis=0) | sub.any(axis=1))
            print(f"[WARN] {metric_name}: {residual} residual NaN pair(s) after screening; "
                  f"dropping {int((~ok2).sum())} further image(s)")
            keep_idx = keep_idx[ok2]
        screened[metric_name] = int(n_img - len(keep_idx))
        if screened[metric_name]:
            print(f"[SCREENED] {metric_name}: {n_bad_mask} unusable mask(s), "
                  f"{n_bad_map} degenerate attribution(s) -> "
                  f"{len(keep_idx)} of {n_img} images scored")
        if len(keep_idx) < 4:
            print(f"[SKIP] {metric_name}: only {len(keep_idx)} images scoreable by every arm")
            continue
        for method, m in by_method.items():
            raw, perm = pc.delta_from_matrix(m[np.ix_(keep_idx, keep_idx)])
            delta = raw - perm                 # all six are higher-is-better
            finite = np.isfinite(delta)
            # pc.bootstrap_delta(a, b) returns the CI for mean(b - a); these metrics are
            # higher-is-better, so the quantity wanted is mean(raw - permuted), hence the swap.
            lo, hi = pc.bootstrap_delta(perm, raw)
            is_null = ex.parse_method(method)[0] in ex.NULL_METHODS
            is_content_null = is_content(method)
            rows.append({"dataset": dataset, "arch": arch, "metric": metric_name,
                         "method": method, "is_null": is_null,
                         "is_content_null": is_content_null, "n": int(finite.sum()),
                         "n_screened_out": screened[metric_name],
                         "mask_fraction": round(chance, 4),
                         "raw": round(float(np.nanmean(raw)), 4),
                         "permuted": round(float(np.nanmean(perm)), 4),
                         "delta": round(float(np.nanmean(delta)), 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "quantus_refuses": method in refused,
                         "null_at_zero": (bool(abs(np.nanmean(delta)) <= GATE_TOL)
                                          if is_null else None),
                         "localises": bool(lo > 0) if not (is_null or is_content_null) else None})
            for i, img in enumerate(keep_idx):
                per_image.append({"dataset": dataset, "arch": arch, "metric": metric_name,
                                  "method": method, "image": int(img),
                                  "raw": raw[i], "permuted": perm[i]})

    df = pd.DataFrame(rows).sort_values(["metric", "is_null", "delta"],
                                        ascending=[True, True, False])
    tag = "_".join(p for p in (args.ckpt_tag, args.tag, "content" if args.content_nulls else None)
                   if p) or None
    suffix = f"_{tag}" if tag else ""
    out = al.ROOT / "results" / "quantus_localisation.csv"
    if tag:
        out = al.ROOT / "results" / "controls" / f"quantus_localisation_{dataset}_{arch}{suffix}.csv"
        df_all = df
    elif out.exists():
        old = pd.read_csv(out)
        old = old[~((old.dataset == dataset) & (old.arch == arch))]
        df_all = pd.concat([old, df], ignore_index=True)
    else:
        df_all = df
    df_all.to_csv(out, index=False)
    pi_out = (al.ROOT / "results" / "controls" /
              f"quantus_localisation_per_image_{dataset}_{arch}{suffix}.csv")
    pi_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_image).to_csv(pi_out, index=False)

    print(f"\n=== raw vs corrected, {dataset}/{arch} "
          f"({time.time() - t0:.0f}s, {len(jobs)} cells) ===")
    print("images screened out per metric (no arm could score the mask): "
          + ", ".join(f"{k} {v}" for k, v in sorted(screened.items())))
    for metric_name, g in df.groupby("metric"):
        real = g[~g.is_null & ~g.is_content_null]
        nul = g[g.is_null]
        con = g[g.is_content_null]
        br = real.loc[real.raw.idxmax()]
        bn = nul.loc[nul.raw.idxmax()]
        print(f"\n--- {metric_name} ---")
        print(f"  RAW      best real {br.method:24s} {br.raw:.4f} | "
              f"best null {bn.method:22s} {bn.raw:.4f} | "
              f"{'NULL WINS' if bn.raw >= br.raw else 'real wins'}")
        surv = nul[nul.delta.abs() > GATE_TOL]
        print(f"  CORRECTED  nulls within +/-{GATE_TOL} of zero: "
              f"{len(nul) - len(surv)}/{len(nul)}"
              + (f"  [SURVIVED: {', '.join(surv.method)}]" if len(surv) else ""))
        loc = real[real.localises.astype(bool)]
        print(f"             real methods localising above chance: {len(loc)}/{len(real)}"
              + (f"  best {real.loc[real.delta.idxmax()].method} "
                 f"{real.delta.max():+.4f}" if len(real) else ""))
        if len(con):
            bc = con.loc[con.delta.idxmax()]
            print(f"  CONTENT  best image-only null {bc.method:18s} corrected {bc.delta:+.4f} "
                  f"[{bc.ci_lo:+.4f},{bc.ci_hi:+.4f}] vs best real {real.delta.max():+.4f}")
    print(f"\nSaved -> {out}\n         {pi_out}")


if __name__ == "__main__":
    main()
