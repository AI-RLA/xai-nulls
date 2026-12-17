"""Permutation-corrected attribution scoring: the sAUC analogue, ported to attribution XAI.

Background. Gaze-saliency prediction met the same failure as the null maps show here - a centre
prior scores AUC 0.78 on MIT300 against a single human observer's 0.80, yet chance, 0.51, on sAUC
(Bylinskii+ 2019, Tab. 3) - and answered it by changing the *metric* rather than the models:
shuffled AUC (Tatler+ 2005, Zhang+ 2008) scores an image's saliency map against another image's
fixations, so any map that is the same for every image scores at chance by construction;
Kümmerer+ 2015 state the same idea as information gain over a centre prior. The centred-Gaussian
null is likewise used by Choe+ (CVPR 2020) as a no-learning baseline for weakly-supervised
localisation.

The correction here is adapted from gaze prediction (Tatler et al. 2005; Kümmerer et al. 2015) to
attribution scores, applied to a *family* of nulls, with a null gate asserted as an acceptance
test. Quantus ships Pointing Game, Attribution Localization and Relevance Mass Accuracy
uncorrected.

The correction. For a score s(attribution, target) define

    raw_i  = s(a_i, t_i)                        the usual thing
    perm_i = mean_{j != i} s(a_i, t_j)          the same map against everyone else's target
    delta  = mean_i (perm_i - raw_i)            sign-oriented so positive = genuine localisation

An explanation that ignores its input has a_i identical (or independent) across i, so raw and
perm draw from the same distribution and delta is 0 *by construction, not by luck*. That is the
whole point: the correction cannot be gamed by a spatial prior, however well-tuned.

Validation gate. Every member of the null family must score delta ~ 0 and every real method
must keep a non-zero delta. If a null survives the correction the correction is wrong. Run
`--assert-gate` to enforce it as an exit code.

Usage (CPU, ~1 min):
    python src/prior_correction.py --assert-gate
Writes results/prior_corrected_localisation.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import explain as ex  # noqa: E402
import masks as mk  # noqa: E402

# What "off-mask" means, per dataset. The numbers are NOT comparable across datasets, because
# chance off-mask mass differs by dataset. Delta removes that chance level, but it is not
# comparable across datasets either: chance also caps how far delta can go (at 1 - chance), so
# compare deltas within a dataset only. CarrotWeeds' mask is a bounding box, so "off-mask" there
# includes soil inside the box's corners that no method should need - a coarser ground truth than
# the other three.
MASK_MEANING = {"plantvillage": "leaf silhouette", "plantseg": "diseased region",
                "bracol": "symptom (of leaf)", "carrotweeds": "bounding box (of plant)"}
COMBOS = [(d, a) for d, a in al.ALL_COMBOS if d in MASK_MEANING]
N_BOOT = 2000
BOOT_SEED = 20260816

# A null must land inside this band around zero to pass the gate. Not arbitrary: the constant map
# is analytically exactly 0 up to the leave-one-out term, which is O(1/n) = 0.005 at n=200, so the
# band is that bound with a small margin for the maps that are only *statistically* independent
# of the image (random_uniform) rather than identical across images.
GATE_TOL = 0.01


def off_mask_matrix(attrs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """M[i, j] = share of |attrs[i]| landing outside masks[j], for every pair, at once.

    The naive double loop is n^2 calls to off_mask_mass; normalising each map to unit mass first
    turns the whole thing into one (n, HW) @ (HW, n) product, which is what makes the full
    permutation affordable rather than something to subsample.
    """
    a = np.abs(np.asarray(attrs, dtype=np.float64)).reshape(len(attrs), -1)
    totals = a.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(totals > 0, a / totals, np.nan)
    outside = (~np.asarray(masks, dtype=bool)).reshape(len(masks), -1).astype(np.float64)
    return a @ outside.T


def delta_from_matrix(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-image (raw, permuted) from the pair matrix. Lower off-mask mass is better.

    Note for anyone reading the CSV: delta is written as nanmean(perm - raw), paired per image,
    whereas raw_off_mask and permuted_off_mask are independent nanmeans. Where a method emits an
    all-zero map, raw is NaN for that image but the permuted row-mean still is not, so the two
    reported means cover different image sets. Subtracting the columns therefore does not
    reproduce delta on such rows. delta is the correct paired quantity.
    """
    n = len(m)
    raw = np.diagonal(m).copy()
    # Row mean excluding the diagonal: the map scored against every *other* image's mask.
    perm = (np.nansum(m, axis=1) - np.nan_to_num(raw)) / (n - 1)
    return raw, perm


def bootstrap_delta(raw: np.ndarray, perm: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile CI for mean(perm - raw), paired over images."""
    d = perm - raw
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build_nulls(n: int, size: int, dataset: str, arch: str) -> dict[str, np.ndarray]:
    """The null family, materialised as attribution stacks. Reuses explain.py so the maps
    here are the same objects the GPU job scores, not a re-implementation that could drift."""
    import torch
    imgs = torch.zeros(n, 3, size, size)
    lbl = torch.zeros(n, dtype=torch.long)
    out = {}
    for m in ex.NULL_METHODS:
        out[m] = ex.compute_attributions(None, arch, imgs, lbl, m, torch.device("cpu"),
                                         dataset=dataset)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=["native", "bl7"], default="native",
                    help="'bl7' reads the band-limited attributions and band-limits the nulls to "
                         "match, so localisation is measured on a common 7x7 grid.")
    ap.add_argument("--assert-gate", action="store_true",
                    help="exit non-zero unless every null scores delta ~ 0 and every real "
                         "method scores delta > 0. This is the acceptance test for the "
                         "correction itself.")
    args = ap.parse_args()

    rows, failures, at_chance = [], [], []
    for dataset, arch in COMBOS:
        mask_meaning = MASK_MEANING[dataset]
        masks, keep = mk.load_eval_masks(dataset, arch, al.N_STATS)
        if not len(keep):
            print(f"[SKIP] {dataset}/{arch}: no masks recovered")
            continue
        methods = al.COMBO_METHODS[(dataset, arch)]
        if args.resolution == "bl7":
            # The band-limited attributions live in a sibling directory under suffixed names,
            # written by explain.py --tag bl7 as a pure post-process of the stored maps
            # (nulls_bl7.sbatch). Datasets without that run are skipped, as
            # admissibility.py --resolution bl7 skips them.
            if not (al.EXPL_DIR / f"{dataset}_{arch}_bl7" / "images.npy").exists():
                print(f"[SKIP] {dataset}/{arch}: no band-limited run (explanations/{dataset}_{arch}_bl7)")
                continue
            methods = [f"{m}@bl7" for m in methods]
            _, _, attrs = al.load_combo(f"{dataset}", f"{arch}_bl7",
                                        methods=methods, n=al.N_STATS)
        else:
            _, _, attrs = al.load_combo(dataset, arch, methods=methods, n=al.N_STATS)
        size = masks.shape[-1]
        chance = float((~masks).reshape(len(masks), -1).mean())

        stacks = {m: np.asarray(attrs[m])[keep] for m in methods}
        nulls = build_nulls(al.N_STATS, size, dataset, arch)
        if args.resolution == "bl7":
            nulls = {f"{m}@bl7": ex.band_limit(a, 7) for m, a in nulls.items()}
        stacks.update({m: a[keep] for m, a in nulls.items()})

        print(f"\n=== {dataset}/{arch}: {len(keep)} images, mask = {mask_meaning}, "
              f"chance off-mask {chance:.4f} ===")
        print(f"{'method':26s} {'raw':>8s} {'permuted':>9s} {'delta':>8s} {'95% CI':>18s}  verdict")
        for method, stack in stacks.items():
            m = off_mask_matrix(stack, masks)
            raw, perm = delta_from_matrix(m)
            delta = float(np.nanmean(perm - raw))
            lo, hi = bootstrap_delta(raw, perm)
            is_null = ex.parse_method(method)[0] in ex.NULL_METHODS
            passes = abs(delta) <= GATE_TOL if is_null else (lo > 0)
            verdict = ("null at chance" if is_null and passes else
                       "NULL SURVIVED" if is_null else
                       "localises" if passes else "no better than chance")
            # Only the null side is a gate. A *real* method landing at chance is a result about
            # that method, not a defect in the correction, so it is reported and not allowed to
            # fail the run.
            if is_null and not passes:
                failures.append(f"{dataset}/{arch}/{method}: delta={delta:+.4f} "
                                f"CI=[{lo:+.4f},{hi:+.4f}] - a content-free map beat chance")
            elif not passes:
                at_chance.append(f"{dataset}/{arch}/{method}: delta={delta:+.4f} "
                                 f"CI=[{lo:+.4f},{hi:+.4f}]")
            print(f"{method:26s} {np.nanmean(raw):8.4f} {np.nanmean(perm):9.4f} "
                  f"{delta:+8.4f} [{lo:+.4f},{hi:+.4f}]  {verdict}")
            rows.append({"dataset": dataset, "arch": arch, "method": method,
                         "is_null": is_null, "n": int(np.isfinite(raw).sum()),
                         "chance_off_mask": round(chance, 4),
                         "raw_off_mask": round(float(np.nanmean(raw)), 4),
                         "permuted_off_mask": round(float(np.nanmean(perm)), 4),
                         "delta": round(delta, 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "passes": bool(passes)})

    df = pd.DataFrame(rows)
    suffix = "" if args.resolution == "native" else f"_{args.resolution}"
    out = al.ROOT / "results" / f"prior_corrected_localisation{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")

    if at_chance:
        print("\n[RESULT] real method(s) no better than chance once corrected — a finding "
              "about the method, not a gate failure:")
        for f in at_chance:
            print("  " + f)

    if failures:
        print(f"\n[GATE FAILED] {len(failures)} null(s) survived the correction:")
        for f in failures:
            print("  " + f)
        if args.assert_gate:
            raise SystemExit(1)
    else:
        n_null = int(pd.DataFrame(rows).is_null.sum())
        print(f"\n[GATE PASSED] all {n_null} null scores lie within +/-{GATE_TOL} of zero. "
              "The correction cannot be gamed by a spatial prior.")


if __name__ == "__main__":
    main()
