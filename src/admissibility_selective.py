"""Admissibility again, with the selection put inside the inference.

`src/admissibility.py` answers "may I rank explanation methods on this metric?" by asking whether
the best real method beats the whole null family with a bootstrap CI excluding zero. The question is
right; the interval is not. Both arms of that comparison are argmax-selected on the *same* n=100
images the CI is then computed from, so the naive interval has unknown coverage.

This module recomputes the same table three ways over the same per-image scores:

    naive        what admissibility.py reports - argmaxes frozen on the full sample
    selective    the whole select-then-compare procedure resampled (basic bootstrap interval)
    split        argmaxes chosen on half the images, margin estimated on the held-out half

and adds the sensitivity analysis the criterion invites: admissibility as a function of null-family
size, over every subset of the family, so "you grew the family until the metrics failed" becomes a
curve rather than an argument. Family size 1 is the single-baseline test the field actually runs.

Nothing here re-scores anything: it is pure numpy over the committed per-image CSVs, so it cannot
touch the published scores. Verdict changes, if any, are changes of *inference*, not of data.

Usage (CPU, ~2 min for both resolutions):
    python src/admissibility_selective.py
    python src/admissibility_selective.py --resolution bl7
Writes results/admissibility_selective{,_bl7}.csv, results/admissibility_family_size{,_bl7}.csv
and results/admissibility_leave_one_out{,_bl7}.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as ad  # noqa: E402
import analysis_lib as al  # noqa: E402
import selective_inference as si  # noqa: E402


def arm_matrix(long: pd.DataFrame, metric: str, images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(n_images, n_methods) oriented score matrix for one metric, rows aligned to `images`."""
    g = long[long.metric == metric]
    wide = g.pivot_table(index="image", columns="method", values="score", aggfunc="mean")
    wide = wide.reindex(images)
    return ad.oriented(wide, metric).to_numpy(dtype=np.float64), list(wide.columns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", choices=list(ad.TAG_SETS), default="native")
    ap.add_argument("--n-boot", type=int, default=si.N_BOOT)
    ap.add_argument("--n-splits", type=int, default=si.N_SPLITS)
    ap.add_argument("--missing", choices=["complete", "pairwise"], default="complete",
                    help="'pairwise' reproduces admissibility.py's missing-data handling; "
                         "'complete' keeps only images finite in every arm. Run both - one cell "
                         "changes verdict between them, which is a result about the table.")
    args = ap.parse_args()
    tags = ad.TAG_SETS[args.resolution]

    rows, fam_rows, loo_rows, skipped = [], [], [], []
    for dataset, arch in al.ALL_COMBOS:
        nulls = ad.first_tag(dataset, arch, tags["null"])
        real = ad.first_tag(dataset, arch, tags["real"])
        if nulls is None or real is None:
            skipped.append(f"{dataset}/{arch}")
            continue

        for metric in sorted(set(nulls.metric) & set(real.metric)):
            common = np.intersect1d(nulls.loc[nulls.metric == metric, "image"].unique(),
                                    real.loc[real.metric == metric, "image"].unique())
            if len(common) < 4:
                continue
            R, real_names = arm_matrix(real, metric, common)
            N, null_names = arm_matrix(nulls, metric, common)
            R, N, n_dropped = si.prepare(R, N, nan_policy=args.missing)
            if len(R) < 4:
                continue

            sel = si.selection_aware(R, N, n_boot=args.n_boot)
            spl = si.split_sample(R, N, n_splits=args.n_splits)
            adm_naive = bool(sel["naive_lo"] > 0)
            adm_sel = bool(sel["sel_lo"] > 0)
            rows.append({
                "dataset": dataset, "arch": arch, "metric": metric,
                "best_real": real_names[sel["best_real"]],
                "best_null": null_names[sel["best_null"]],
                "n": int(np.isfinite(R).all(axis=1).sum()), "n_rows": len(R),
                "n_dropped": n_dropped, "nan_policy": args.missing,
                "n_real": R.shape[1], "n_nulls": N.shape[1],
                "margin": round(sel["margin"], 4),
                "naive_lo": round(sel["naive_lo"], 4), "naive_hi": round(sel["naive_hi"], 4),
                "sel_lo": round(sel["sel_lo"], 4), "sel_hi": round(sel["sel_hi"], 4),
                "pct_lo": round(sel["pct_lo"], 4), "pct_hi": round(sel["pct_hi"], 4),
                "selection_bias": round(sel["bias"], 4),
                "split_margin": round(spl["split_margin"], 4),
                "split_frac_positive": round(spl["split_frac_positive"], 3),
                "split_lo": round(spl["split_lo"], 4),
                "admissible_naive": adm_naive,
                "admissible_selective": adm_sel,
                "admissible_split": bool(spl["split_lo"] > 0),
                "verdict_changed": adm_naive != adm_sel,
            })

            curve = si.family_size_curve(R, N, n_boot=args.n_boot)
            cdf = pd.DataFrame(curve)
            for m, g in cdf.groupby("family_size"):
                fam_rows.append({"dataset": dataset, "arch": arch, "metric": metric,
                                 "family_size": int(m), "n_subsets": len(g),
                                 "n_admissible": int(g.admissible.sum()),
                                 "frac_admissible": round(float(g.admissible.mean()), 3),
                                 "mean_margin": round(float(g.margin.mean()), 4),
                                 "worst_margin": round(float(g.margin.min()), 4)})
            # Leave-one-out: which single null is responsible for the verdict?
            full = len(null_names)
            for g in cdf[cdf.family_size == full - 1].itertuples():
                dropped = [n for i, n in enumerate(null_names) if i not in g.subset]
                loo_rows.append({"dataset": dataset, "arch": arch, "metric": metric,
                                 "dropped_null": dropped[0],
                                 "margin": round(g.margin, 4), "sel_lo": round(g.sel_lo, 4),
                                 "admissible": bool(g.admissible),
                                 "flips_verdict": bool(g.admissible) != adm_sel})

    if not rows:
        raise SystemExit("[ABORT] no per-image score files found; run src/slurm/nulls.sbatch first")

    suffix = ("" if args.resolution == "native" else f"_{args.resolution}") + \
             ("" if args.missing == "complete" else f"_{args.missing}")
    df = pd.DataFrame(rows)
    out = al.ROOT / "results" / f"admissibility_selective{suffix}.csv"
    df.to_csv(out, index=False)
    fam = pd.DataFrame(fam_rows)
    fam_out = al.ROOT / "results" / f"admissibility_family_size{suffix}.csv"
    fam.to_csv(fam_out, index=False)
    loo = pd.DataFrame(loo_rows)
    loo_out = al.ROOT / "results" / f"admissibility_leave_one_out{suffix}.csv"
    loo.to_csv(loo_out, index=False)

    if skipped:
        print(f"[INFO] no null scores for: {', '.join(skipped)}\n")
    print(f"=== admissibility with the selection inside the inference "
          f"({args.resolution}, missing={args.missing}) ===\n")
    for (dataset, arch), g in df.groupby(["dataset", "arch"]):
        print(f"--- {dataset}/{arch} ---")
        print(g[["metric", "best_real", "best_null", "margin", "naive_lo", "sel_lo",
                 "split_margin", "split_frac_positive", "admissible_naive",
                 "admissible_selective"]].to_string(index=False))
        print()

    n_naive = int(df.admissible_naive.sum())
    n_sel = int(df.admissible_selective.sum())
    n_split = int(df.admissible_split.sum())
    print(f"admissible cells: naive {n_naive}/{len(df)}, selection-aware {n_sel}/{len(df)}, "
          f"split-sample {n_split}/{len(df)}")
    print(f"median winner's-curse bias in the margin: {df.selection_bias.median():+.4f}")
    changed = df[df.verdict_changed]
    if len(changed):
        print(f"\n[VERDICT CHANGED] {len(changed)} cell(s) move when the selection is priced in:")
        for r in changed.itertuples():
            direction = "naive-only" if r.admissible_naive else "newly admissible"
            print(f"  {r.dataset}/{r.arch}/{r.metric}: {direction} "
                  f"(margin {r.margin:+.4f}, naive_lo {r.naive_lo:+.4f}, sel_lo {r.sel_lo:+.4f})")
    else:
        print("\nNo cell changes verdict — the naive interval was optimistic but not decisive.")

    print("\n=== admissibility vs null-family size (pooled over cells) ===")
    pooled = fam.groupby("family_size")[["n_admissible", "n_subsets"]].sum()
    pooled["frac"] = (pooled.n_admissible / pooled.n_subsets).round(3)
    print(pooled.to_string())
    print("\nfamily size 1 is the single-baseline control the field actually reports; the drop "
          "from there to the full family is the cost of testing honestly.")

    flips = loo[loo.flips_verdict]
    if len(flips):
        print(f"\n=== the {len(flips)} cell-null pairs where dropping ONE null flips the verdict ===")
        print(flips[["dataset", "arch", "metric", "dropped_null", "margin", "sel_lo"]]
              .to_string(index=False))
    print(f"\nSaved -> {out}\n         {fam_out}\n         {loo_out}")


if __name__ == "__main__":
    main()
