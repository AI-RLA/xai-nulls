"""One verdict table for all eighteen metrics, decided by one gate: the best real method must
beat the best null map, paired bootstrap CI over images excluding zero. Inputs: the per-image CSVs
in results/controls/ (nothing is re-scored). The rows shared with metric_admissibility_all.csv are
asserted to reproduce that file exactly.

Three things the summary has to carry, because a bare pass count would mislead:

  * **variant** - MPRT, Completeness and Input Invariance do not run correctly at Quantus's
    shipping defaults. Each appears as shipped (what a user gets, where it runs) and as repaired
    (what the definition says once it is computable). `primary` marks the row the paper quotes.
  * **null family** - the family has eight null maps. `constant` is the eighth, and Quantus's
    `assert_attributions` refuses it on most metrics, so most rows carry seven. `n_nulls` and
    `constant_scored` say which, per row, rather than leaving the reader to guess.
  * **random_logit** is reported three ways. `explain.random_uniform_batch` seeds per batch, not
    per image, so it is not a valid null for a metric that re-invokes the explainer one image at
    a time. The primary row swaps in per-image-seeded noise and keeps the family whole; `shipped`
    is the row with the batch-seeded null (4 of 10), and `shipped_excl_random_uniform` drops it.

Usage (CPU, under a minute - but schedule it, do not run it on the login node):
    sbatch src/slurm/verdicts.sbatch
Writes results/metric_verdicts.csv and results/metric_verdicts_summary.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
import explain as ex  # noqa: E402

CONTROLS = al.ROOT / "results" / "controls"

# (category, metric as the paper names it) -> list of (source metric name, variant, primary).
# Order: the paper's metric order.
METRICS = [
    ("faithfulness", "faithfulness_correlation", [("faithfulness_correlation", "shipped", True)]),
    ("faithfulness", "pixel_flipping", [("pixel_flipping", "shipped", True)]),
    ("faithfulness", "monotonicity", [("monotonicity", "shipped", True)]),
    ("robustness", "max_sensitivity", [("max_sensitivity", "shipped", True)]),
    ("localisation", "pointing_game", None),
    ("localisation", "attribution_localisation", None),
    ("localisation", "top_k_intersection", None),
    ("localisation", "relevance_rank_accuracy", None),
    ("localisation", "relevance_mass_accuracy", None),
    ("localisation", "auc", None),
    ("complexity", "sparseness", [("sparseness", "shipped", True)]),
    ("complexity", "complexity", [("complexity", "shipped", True)]),
    ("complexity", "effective_complexity", [("effective_complexity", "shipped", True)]),
    ("randomisation", "mprt", [("mprt", "shipped", False),
                               ("mprt_repaired_last", "repaired", True),
                               ("mprt_repaired_mean", "repaired_mean", False)]),
    ("randomisation", "random_logit", [("random_logit", "shipped_noise_per_image", True),
                                       ("random_logit", "shipped", False),
                                       ("random_logit", "shipped_excl_random_uniform", False)]),
    ("axiomatic", "completeness", [("completeness", "shipped", False),
                                   ("completeness_error", "repaired", True)]),
    ("axiomatic", "non_sensitivity", [("non_sensitivity", "shipped", True)]),
    ("axiomatic", "input_invariance", [("input_invariance_repaired", "repaired", True),
                                       ("input_invariance_dev", "repaired_dev", False)]),
]

# What a pass count cannot say. Each of these is pinned by a test; this table only carries the
# pointer so the summary is not read bare.
NOTES = {
    "mprt": "shipped metric raises on 1-2 arms per cell (assert on its own randomised maps); "
            "the shipped row is the cascade on the arms where the assert never fired",
    "random_logit": "primary row scores uniform noise seeded per image; the batch-seeded "
                    "noise is invalid for a metric that re-explains single images and "
                    "is kept as the non-primary `shipped` row (4 of 10)",
    "completeness": "shipped metric is float == and returns 0.0 for every arm; repaired = "
                    "relative completeness error",
    "non_sensitivity": "SPURIOUS PASS: shipped code reads a single corner pixel; "
                       "not usable. Passing the null test is necessary, not sufficient",
    "input_invariance": "shipped metric crashes on every cell (device, bias=None, PatchEmbed); "
                        "only repaired variants can be scored",
    "effective_complexity": "the passing cells (bracol/vit_b16, carrotweeds/vit_b16) reward all-zero vit_gradcam "
                            "maps (the transformer Grad-CAM map is empty on many images, Sect. 5.1); "
                            "do not count them as passes",
}


def gate(real: pd.DataFrame, nulls: pd.DataFrame, metric: str, higher: bool | None = None) -> dict | None:
    """The admissibility gate on two per-image frames (method, image, score). Same arithmetic
    as admissibility.main(), factored so localisation can go through it unchanged. `higher`
    overrides the direction lookup for metrics metric_meta does not list."""
    def orient(s: pd.Series) -> pd.Series:
        if higher is None:
            return adm.oriented(s, metric)
        return s if higher else -s

    null_means = nulls.groupby("method").score.apply(lambda s: orient(s).mean())
    real_means = real.groupby("method").score.apply(lambda s: orient(s).mean())
    null_means, real_means = null_means.dropna(), real_means.dropna()
    if null_means.empty or real_means.empty:
        return None
    best_null, best_real = null_means.idxmax(), real_means.idxmax()
    nn = orient(nulls[nulls.method == best_null].set_index("image").score)
    rr = orient(real[real.method == best_real].set_index("image").score)
    common = nn.index.intersection(rr.index)
    margin, lo, hi = adm.paired_bootstrap(rr[common].to_numpy(), nn[common].to_numpy())
    return {"best_real": best_real, "best_null": best_null,
            "n_nulls": int(null_means.size), "constant_scored": "constant" in null_means.index,
            "n": len(common), "margin": round(margin, 4), "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4), "passes": bool(lo > 0), "null_wins": bool(margin < 0)}


def score_frames(dataset: str, arch: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(nulls, real) for the twelve non-localisation metrics, loaded exactly as
    `admissibility.py --with-coverage` loads them."""
    tags = adm.TAG_SETS["native"]
    nulls, real = adm.first_tag(dataset, arch, tags["null"]), adm.first_tag(dataset, arch, tags["real"])
    cov_null, cov_real = adm._load_coverage(dataset, arch)
    if cov_null is not None:
        nulls = pd.concat([nulls, cov_null], ignore_index=True)
        real = pd.concat([real, cov_real], ignore_index=True)
    return nulls, real


def localisation_frames(dataset: str, arch: str) -> pd.DataFrame | None:
    p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}.csv"
    return pd.read_csv(p) if p.exists() else None


def is_content_null(method: str) -> bool:
    """An image-only map: uses the image but not the trained model (explain.CONTENT_NULL_METHODS)."""
    return (ex.parse_method(method)[0] in ex.CONTENT_NULL_METHODS
            or method == ex.RANDOM_MODEL_NULL)


def content_frames(dataset: str, arch: str) -> pd.DataFrame | None:
    """Per-image localisation scores with the image-only maps in the arm set, or None if not yet run.
    A separate file because screen() works per arm set: the published cells are left as they are."""
    p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_content.csv"
    return pd.read_csv(p) if p.exists() else None


def swapped_frames(dataset: str, arch: str, tag: str) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                 pd.DataFrame | None]:
    """(nulls, real, localisation) for one combo with each replacement arm of the `tag` run standing
    in for the arm it replaces (explain.REPLACES). The nulls are the published ones, untouched.

    Every scorer must have delivered the replacement arm: a metric left holding neither arm would
    quietly be decided without it, so a gap aborts rather than falls back.
    """
    nulls, real = score_frames(dataset, arch)
    new = [CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}.csv"]
    new += [al.ROOT / "results" / "partial" / f"coverage_per_image_{dataset}_{arch}_{c}_{tag}.csv"
            for c in adm.COVERAGE_CATEGORIES]
    missing = [p.name for p in new if not p.exists()]
    if missing:
        raise SystemExit(f"[ABORT] --swap {tag}: not scored yet: {missing}")
    rep = pd.concat([pd.read_csv(p).drop(columns="is_null", errors="ignore") for p in new],
                    ignore_index=True)
    arms = set(rep.method)
    old = {ex.REPLACES[a] for a in arms}
    for metric, g in real.groupby("metric"):
        if old & set(g.method) and not arms & set(rep[rep.metric == metric].method):
            raise SystemExit(f"[ABORT] --swap {tag}: {metric} has no score for {sorted(arms)}")
    real = pd.concat([real[~real.method.isin(old)], rep], ignore_index=True)

    p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{tag}.csv"
    loc = localisation_frames(dataset, arch)
    if loc is not None:
        if not p.exists():
            raise SystemExit(f"[ABORT] --swap {tag}: not scored yet: {p.name}")
        loc = pd.read_csv(p)
    return nulls, real, loc


def report_swap(df: pd.DataFrame, tag: str) -> None:
    """Published verdict vs swapped verdict, per cell and variant, for the combos `--swap` ran."""
    out = al.ROOT / "results" / f"metric_verdicts_{tag}.csv"
    df.to_csv(out, index=False)
    pub = pd.read_csv(al.ROOT / "results" / "metric_verdicts.csv")
    keys = ["dataset", "arch", "category", "metric", "source_metric", "variant", "primary"]
    m = pub.merge(df, on=keys, suffixes=("_pub", f"_{tag}"), how="right")
    m["changed"] = m[f"passes_{tag}"] != m.passes_pub
    cols = keys[:2] + ["metric", "variant", "best_real_pub", f"best_real_{tag}", "margin_pub",
                       f"margin_{tag}", "ci_lo_pub", f"ci_lo_{tag}", "n_pub", f"n_{tag}",
                       "passes_pub", f"passes_{tag}", "changed"]
    pd.set_option("display.width", 250, "display.max_colwidth", 40)
    print(f"=== --swap {tag}: primary rows, published vs swapped ===\n")
    print(m[m.primary][cols].to_string(index=False))
    other = m[~m.primary & m.changed]
    print(f"\n=== non-primary variants whose verdict changed: {len(other)} ===\n")
    if len(other):
        print(other[cols].to_string(index=False))
    prim = m[m.primary]
    print(f"\nprimary verdicts changed: {int(prim.changed.sum())} of {len(prim)}")
    print(f"Saved -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", default=None, metavar="TAG",
                    help="re-decide every cell that has results/explanations/<combo>_<TAG> with "
                         "its replacement arm swapped in (e.g. --swap nodc), and "
                         "print the verdicts that change. Needs the stored attributions in "
                         "results/explanations/, which are not distributed. Writes "
                         "results/metric_verdicts_<TAG>.csv; the published table is never rewritten.")
    args = ap.parse_args()

    summary_src = pd.read_csv(al.ROOT / "results" / "quantus_localisation.csv")
    # A per-image constant map passes assert_attributions and scores 1.0 on the Pointing Game, so
    # it is a null map; shipped_excl_constant is the seven-null reading.
    refused = set(summary_src[summary_src.is_null & summary_src.quantus_refuses].method)

    combos = al.ALL_COMBOS
    if args.swap:
        combos = [(d, a) for d, a in combos if (al.EXPL_DIR / f"{d}_{a}_{args.swap}").is_dir()]

    rows = []
    for dataset, arch in combos:
        if args.swap:
            nulls, real, loc = swapped_frames(dataset, arch, args.swap)
        else:
            nulls, real = score_frames(dataset, arch)
            loc = localisation_frames(dataset, arch)
        for category, metric, variants in METRICS:
            if category == "localisation":
                if loc is None:
                    continue  # DeepWeeds carries no masks
                g = loc[loc.metric == metric]
                is_null = g.method.isin(set(summary_src[summary_src.is_null].method))
                for variant, col, primary, drop in (("shipped", "raw", True, set()),
                                                    ("shipped_excl_constant", "raw", False, refused),
                                                    ("corrected", None, False, set())):
                    f = g.assign(score=g.raw if col else g.raw - g.permuted)
                    n_f = f[is_null & ~f.method.isin(drop)]
                    res = gate(f[~is_null], n_f, metric, higher=True)  # all six: higher is better
                    if res:
                        rows.append({"dataset": dataset, "arch": arch, "category": category,
                                     "metric": metric, "source_metric": metric,
                                     "variant": variant, "primary": primary, **res})
                content = content_frames(dataset, arch) if not args.swap else None
                if content is not None:
                    # The same gate with the image-only maps added to the family. The eight null
                    # maps are zero by construction once corrected; image-only maps are not, so
                    # the corrected row stops being a one-sample test against zero.
                    g = content[content.metric == metric]
                    in_family = (g.method.isin(set(summary_src[summary_src.is_null].method))
                                 | g.method.map(is_content_null))
                    for variant, col in (("shipped_content", "raw"), ("corrected_content", None)):
                        f = g.assign(score=g.raw if col else g.raw - g.permuted)
                        res = gate(f[~in_family], f[in_family], metric, higher=True)
                        if res:
                            rows.append({"dataset": dataset, "arch": arch, "category": category,
                                         "metric": metric, "source_metric": metric,
                                         "variant": variant, "primary": False, **res})
                continue
            for source, variant, primary in variants:
                n_g, r_g = nulls[nulls.metric == source], real[real.metric == source]
                if variant == "shipped_noise_per_image":
                    # The batch-seeded noise is not a valid null for a metric that re-explains
                    # one image at a time; swap in the per-image-seeded one, keep the family whole.
                    noise = pd.read_csv(CONTROLS / f"random_logit_noise_per_image_{dataset}_{arch}.csv")
                    n_g = pd.concat([n_g[n_g.method != "random_uniform"],
                                     noise.drop(columns="is_null")], ignore_index=True)
                if variant.endswith("excl_random_uniform"):
                    n_g = n_g[n_g.method != "random_uniform"]
                res = gate(r_g, n_g, source)
                if res:
                    rows.append({"dataset": dataset, "arch": arch, "category": category,
                                 "metric": metric, "source_metric": source, "variant": variant,
                                 "primary": primary, **res})

    df = pd.DataFrame(rows)

    if args.swap:
        report_swap(df, args.swap)
        return

    # Guard: the rows shared with metric_admissibility_all.csv must reproduce it exactly.
    ref = pd.read_csv(al.ROOT / "results" / "metric_admissibility_all.csv")
    mine = df[df.variant.isin(["shipped", "repaired", "repaired_mean", "repaired_dev"])
              & (df.category != "localisation")]
    m = ref.merge(mine, left_on=["dataset", "arch", "metric"],
                  right_on=["dataset", "arch", "source_metric"], suffixes=("_ref", ""))
    assert len(m) == len(ref), f"coverage mismatch: {len(m)} merged rows vs {len(ref)} published"
    for c_ref, c in (("margin_ref", "margin"), ("ci_lo_ref", "ci_lo"), ("best_null_ref", "best_null"),
                     ("best_real_ref", "best_real")):
        bad = m[~((m[c_ref] == m[c]) | (m[c_ref].isna() & m[c].isna()))]
        assert bad.empty, f"{c} differs from metric_admissibility_all.csv:\n{bad}"
    assert (m.admissible == m.passes).all()

    out = al.ROOT / "results" / "metric_verdicts.csv"
    df.to_csv(out, index=False)

    # One row per metric per variant.
    def summarise(g: pd.DataFrame) -> pd.Series:
        wins = g[g.null_wins].best_null
        return pd.Series({
            "n_cells": len(g), "n_pass": int(g.passes.sum()), "n_null_wins": int(g.null_wins.sum()),
            "n_nulls": "/".join(str(v) for v in sorted(g.n_nulls.unique())),
            "winning_nulls": ", ".join(f"{k} x{v}" for k, v in wins.value_counts().items()),
            "best_real_methods": ", ".join(f"{k} x{v}" for k, v in
                                           g.best_real.value_counts().items()),
        })

    order = {m: i for i, (_, m, _) in enumerate(METRICS)}
    s = (df.groupby(["category", "metric", "variant", "primary"], sort=False)
           .apply(summarise, include_groups=False).reset_index())
    s["verdict"] = np.select([s.n_pass == s.n_cells, s.n_pass == 0], ["passes", "fails"], "mixed")
    s["note"] = s.metric.map(NOTES).fillna("")
    s = s.sort_values(by=["metric", "primary"], key=lambda c: c.map(order) if c.name == "metric"
                      else ~c, kind="stable").reset_index(drop=True)
    s_out = al.ROOT / "results" / "metric_verdicts_summary.csv"
    s.to_csv(s_out, index=False)

    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print("=== verdicts, primary variant per metric (the row the paper quotes) ===\n")
    print(s[s.primary][["category", "metric", "variant", "n_pass", "n_cells", "n_null_wins",
                        "n_nulls", "verdict", "winning_nulls"]].to_string(index=False))
    print("\n=== all other variants ===\n")
    print(s[~s.primary][["category", "metric", "variant", "n_pass", "n_cells", "n_null_wins",
                         "verdict"]].to_string(index=False))
    prim = df[df.primary]
    print(f"\nprimary rows: {int(prim.passes.sum())} of {len(prim)} metric x cell combinations "
          f"pass; a null wins outright in {int(prim.null_wins.sum())}")
    for cat, g in prim.groupby("category", sort=False):
        print(f"  {cat:14s} {int(g.passes.sum()):3d} / {len(g):3d} pass, "
              f"null wins {int(g.null_wins.sum()):3d}")

    # Tab. 2: the same six metrics before and after the permutation correction.
    loc = df[df.category == "localisation"]
    tab4 = (loc[loc.variant.isin(["shipped", "corrected"])]
            .groupby(["metric", "variant"], sort=False)
            .agg(n_pass=("passes", "sum"), n_cells=("passes", "size"), n_null_wins=("null_wins", "sum"))
            .unstack("variant"))
    tab4 = tab4.loc[[m for _, m, _ in METRICS if m in tab4.index]]
    tab4.loc["all"] = tab4.sum()
    print("\n=== Tab. 2: localisation metrics as shipped vs corrected ===\n")
    print(tab4.astype(int).to_string())
    con = loc[loc.variant.isin(["shipped_content", "corrected_content"])]
    if len(con):
        tab_c = (con.groupby(["metric", "variant"], sort=False)
                 .agg(n_pass=("passes", "sum"), n_cells=("passes", "size"),
                      n_null_wins=("null_wins", "sum"))
                 .unstack("variant"))
        tab_c = tab_c.loc[[m for _, m, _ in METRICS if m in tab_c.index]]
        tab_c.loc["all"] = tab_c.sum()
        print("\n=== the same, with the image-only nulls in the family ===\n")
        print(tab_c.astype(int).to_string())
        c = con[con.variant == "corrected_content"]
        print("\ncorrected, image-only family - best null per cell:\n"
              + c[["dataset", "arch", "metric", "best_real", "best_null", "margin", "ci_lo",
                   "passes"]].to_string(index=False))
    pg = loc[(loc.metric == "pointing_game") & (loc.variant == "shipped_excl_constant")]
    print(f"\nTab. 2 caption: Pointing Game without the constant map passes "
          f"{int(pg.passes.sum())} of {len(pg)}; null wins: "
          + ", ".join(f"{r.dataset}/{r.arch} by {r.best_null}" for r in pg[pg.null_wins].itertuples()))
    print(f"\nSaved -> {out}\nSaved -> {s_out}")


if __name__ == "__main__":
    main()
