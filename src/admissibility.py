"""Which metrics can rank explanations at all? The admissibility table.

Consumes the per-image scores of the null family and of the real methods.

Definition. A metric is **admissible** on a dataset iff its best real method beats the *entire*
null family, with a paired bootstrap CI over images excluding zero. Beating the average null is
not enough: the family is a set of things none of which contain information, so the relevant
comparison is against the best of them. A metric that a practitioner could beat by submitting a
blob is not one they can use to choose between real methods.

The bar rises with the family size on purpose.

Usage (CPU, seconds; run after src/slurm/nulls.sbatch lands):
    python src/admissibility.py
Writes results/metric_admissibility.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
from metric_meta import ALL_HIGHER_IS_BETTER  # noqa: E402

CONTROLS = al.ROOT / "results" / "controls"
N_BOOT = 5000
BOOT_SEED = 20260816
NULL_TAG = "nulls"
REAL_TAG = "ci"

# bl7: every map, null maps included, band-limited to a 7x7 grid, so a smooth blob is not compared
# with pixel-level maps.
TAG_SETS = {
    "native": {"null": ["nulls"], "real": ["ci", "rep"]},
    "bl7": {"null": ["nullsbl7"], "real": ["bl7"]},
}


# The complexity, axiomatic and randomisation metrics. Their per-image scores use the same schema
# as the files above but keep real methods and nulls in one file, split by an is_null column, so
# they are loaded separately and concatenated on. Native resolution only: these metrics score the
# maps as delivered, and there is no band-limited counterpart to fold into the bl7 table.
COVERAGE_CATEGORIES = ("complexity", "axiomatic", "randomisation")


def _load(dataset: str, arch: str, tag: str) -> pd.DataFrame | None:
    p = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def _load_coverage(dataset: str, arch: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """(nulls, real) from results/controls/coverage_per_image_*, or (None, None) if not run."""
    frames = [pd.read_csv(p) for p in
              (CONTROLS / f"coverage_per_image_{dataset}_{arch}_{c}.csv"
               for c in COVERAGE_CATEGORIES) if p.exists()]
    if not frames:
        return None, None
    df = pd.concat(frames, ignore_index=True)
    return df[df.is_null].drop(columns="is_null"), df[~df.is_null].drop(columns="is_null")


def oriented(scores: pd.Series, metric: str) -> pd.Series:
    """Flip lower-is-better metrics so that 'bigger is better' holds everywhere below."""
    return scores if metric in ALL_HIGHER_IS_BETTER else -scores


def paired_bootstrap(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """CI for mean(a - b), paired over images. Returns (margin, lo, hi)."""
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def first_tag(dataset: str, arch: str, tags: list[str]) -> pd.DataFrame | None:
    for t in tags:
        d = _load(dataset, arch, t)
        if d is not None:
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=list(TAG_SETS), default="native",
                    help="'native' scores methods as delivered; 'bl7' band-limits everything - "
                         "nulls included - to a common 7x7 grid first.")
    ap.add_argument("--with-coverage", action="store_true",
                    help="also score the complexity/axiomatic/randomisation metrics (writes "
                         "metric_admissibility_all*.csv).")
    args = ap.parse_args()
    tags = TAG_SETS[args.resolution]

    rows, skipped = [], []
    for dataset, arch in al.ALL_COMBOS:
        nulls = first_tag(dataset, arch, tags["null"])
        real = first_tag(dataset, arch, tags["real"])
        if args.resolution == "native" and args.with_coverage:
            cov_null, cov_real = _load_coverage(dataset, arch)
            if cov_null is not None:
                # Concatenate rather than fall back: the coverage metrics are disjoint from the
                # five original ones, so this widens the table by metric without ever duplicating
                # a (metric, method, image) cell.
                nulls = cov_null if nulls is None else pd.concat([nulls, cov_null],
                                                                 ignore_index=True)
                real = cov_real if real is None else pd.concat([real, cov_real],
                                                               ignore_index=True)
        if nulls is None or real is None:
            skipped.append(f"{dataset}/{arch}")
            continue

        for metric in sorted(set(nulls.metric) & set(real.metric)):
            n_g = nulls[nulls.metric == metric]
            r_g = real[real.metric == metric]

            # Hardest null and best real method, both chosen on the dataset mean rather than
            # per image - picking per image would be taking the max of a noisy sample.
            null_means = n_g.groupby("method").score.apply(lambda s: oriented(s, metric).mean())
            real_means = r_g.groupby("method").score.apply(lambda s: oriented(s, metric).mean())
            if null_means.empty or real_means.empty:
                continue
            best_null, best_real = null_means.idxmax(), real_means.idxmax()

            nn = oriented(n_g[n_g.method == best_null].set_index("image").score, metric)
            rr = oriented(r_g[r_g.method == best_real].set_index("image").score, metric)
            common = nn.index.intersection(rr.index)
            margin, lo, hi = paired_bootstrap(rr[common].to_numpy(), nn[common].to_numpy())

            rows.append({
                "dataset": dataset, "arch": arch, "metric": metric,
                "best_real": best_real, "best_null": best_null,
                "n_nulls": int(null_means.size), "n": len(common),
                "margin": round(margin, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "admissible": bool(lo > 0),
                "null_wins": bool(margin < 0),
            })

    if not rows:
        raise SystemExit("[ABORT] no null-family scores found yet - run src/slurm/nulls.sbatch "
                         f"first (looked for *_{NULL_TAG}.csv in {CONTROLS})")

    df = pd.DataFrame(rows)
    suffix = "" if args.resolution == "native" else f"_{args.resolution}"
    stem = "metric_admissibility_all" if args.with_coverage else "metric_admissibility"
    out = al.ROOT / "results" / f"{stem}{suffix}.csv"
    df.to_csv(out, index=False)

    if skipped:
        print(f"[INFO] no null scores yet for: {', '.join(skipped)}\n")
    print(f"=== metric admissibility ({args.resolution}): can the best real method beat the "
          f"whole null family? ===")
    print("(margin is oriented so positive = the real method wins; admissible needs ci_lo > 0)\n")
    for (dataset, arch), g in df.groupby(["dataset", "arch"]):
        print(f"--- {dataset}/{arch} ---")
        print(g[["metric", "best_real", "best_null", "margin", "ci_lo", "ci_hi",
                 "admissible"]].to_string(index=False))
        print()

    n_ok = int(df.admissible.sum())
    print(f"admissible in {n_ok} of {len(df)} metric x combination cells; "
          f"the null outright wins in {int(df.null_wins.sum())}")
    worst = df[df.null_wins]
    for r in worst.itertuples():
        print(f"  [FAIL] {r.dataset}/{r.arch}/{r.metric}: {r.best_null} beats {r.best_real} "
              f"by {-r.margin:+.4f}")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
