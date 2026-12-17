"""Do some XAI methods always beat others? Method-vs-method comparison over every cell.

A cell is one (dataset, arch, metric, variant). Within a cell the real methods are ranked by their
oriented mean (bigger is better everywhere, adm.oriented), every pair is compared with the same
paired bootstrap over images as the null gate, and every method is put through the gate *alone*
against the null family, so "which method passes the null test" is answered per method rather
than only for the best one.

Re-scores nothing: reads the per-image CSVs behind results/metric_verdicts.csv (verdict_table's
loaders), plus the repeat draws (_k1/_k2), the band-limited arms (_bl7) and
results/seed_winners.csv for stability. Non-Sensitivity is left out (spurious: the shipped code
reads a single corner pixel).

Writes results/method_comparison_cells.csv (one row per method per cell),
results/method_comparison_pairs.csv (one row per method pair per cell) and
results/method_comparison.json (the aggregates, plus the verdict rows).
Run via `sbatch --time=01:00:00 src/slurm/verdicts.sbatch run src/method_comparison.py`.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
FAMILY = {"gradcam": "Grad-CAM", "vit_gradcam": "Grad-CAM", "integrated_gradients": "IG",
          "kernelshap": "KernelSHAP", "lime": "LIME", "attention_rollout": "Attention Rollout"}
# vit_gradcam returns all-zero maps on many images of these two; its "wins" there are artefacts.
COLLAPSED = {("bracol", "vit_b16"), ("carrotweeds", "vit_b16")}
FIXED = {"max_sensitivity", "input_invariance", "sparseness", "complexity", "effective_complexity",
         "mprt", "random_logit", "completeness"}
LOC = ["pointing_game", "attribution_localisation", "top_k_intersection", "relevance_rank_accuracy",
       "relevance_mass_accuracy", "auc"]
PRIMARY = {metric: (cat, src) for cat, metric, variants in vt.METRICS if variants
           for src, _, primary in variants if primary and metric != "non_sensitivity"}


def cells():
    """Yield (meta, real, nulls) for every cell; scores in 'score', direction in meta['higher']."""
    loc_nulls = set(pd.read_csv(RES / "quantus_localisation.csv").query("is_null").method)
    for d, a in al.ALL_COMBOS:
        nulls, real = vt.score_frames(d, a)
        for metric, (cat, src) in PRIMARY.items():
            n = nulls[nulls.metric == src]
            if metric == "random_logit":  # per-image-seeded noise, as verdict_table's primary row
                noise = pd.read_csv(CONTROLS / f"random_logit_noise_per_image_{d}_{a}.csv")
                n = pd.concat([n[n.method != "random_uniform"], noise.drop(columns="is_null")])
            yield (dict(dataset=d, arch=a, category=cat, metric=metric, variant="primary",
                        src=src, higher=None), real[real.metric == src], n)
        loc = vt.localisation_frames(d, a)
        if loc is not None:
            for metric in LOC:
                g = loc[loc.metric == metric]
                isn = g.method.isin(loc_nulls)
                for variant, score in (("primary", g.raw), ("corrected", g.raw - g.permuted)):
                    f = g.assign(score=score)
                    yield (dict(dataset=d, arch=a, category="localisation", metric=metric,
                                variant=variant, src=metric, higher=True), f[~isn], f[isn])
        content = vt.content_frames(d, a)
        if content is not None:
            for metric in LOC:
                g = content[content.metric == metric]
                fam = g.method.isin(loc_nulls) | g.method.map(vt.is_content_null)
                f = g.assign(score=g.raw - g.permuted)
                yield (dict(dataset=d, arch=a, category="localisation", metric=metric,
                            variant="corrected_content", src=metric, higher=True), f[~fam], f[fam])


def orient(s, meta):
    return adm.oriented(s, meta["src"]) if meta["higher"] is None else s


def analyse(meta, real, nulls):
    r = real.assign(o=orient(real.score, meta))
    piv = r.pivot_table(index="image", columns="method", values="o", aggfunc="mean")
    piv = piv[[m for m in piv.columns if piv[m].notna().any()]]
    means = piv.mean()
    ranks = means.rank(ascending=False, method="average")
    k = len(means)
    key = {c: meta[c] for c in ("dataset", "arch", "category", "metric", "variant")}
    collapsed = (meta["dataset"], meta["arch"]) in COLLAPSED
    mrows, prows = [], []
    for m in means.index:
        g = vt.gate(real[real.method == m], nulls, meta["src"], higher=meta["higher"])
        se = (g["ci_hi"] - g["ci_lo"]) / 3.92 if g else np.nan
        mrows.append({**key, "method": m, "family": FAMILY[m], "mean": means[m], "rank": ranks[m],
                      "n_methods": k, "rank_score": (k - ranks[m]) / (k - 1) if k > 1 else np.nan,
                      "is_best": ranks[m] == ranks.min(),
                      "artefact": collapsed and m == "vit_gradcam",
                      "best_null": g and g["best_null"], "margin_null": g and g["margin"],
                      "z_null": g["margin"] / se if g and se > 0 else np.nan,
                      "passes_null": bool(g and g["passes"]), "null_ahead": bool(g and g["null_wins"])})
    for A, B in itertools.combinations(means.index, 2):
        c = piv[[A, B]].dropna()
        margin, lo, hi = adm.paired_bootstrap(c[A].to_numpy(), c[B].to_numpy())
        prows.append({**key, "a": A, "b": B, "fa": FAMILY[A], "fb": FAMILY[B], "n": len(c),
                      "margin": margin, "ci_lo": lo, "ci_hi": hi,
                      "outcome": "a" if lo > 0 else ("b" if hi < 0 else "tie"),
                      "artefact": collapsed and "vit_gradcam" in (A, B)})
    return mrows, prows


def winner(df, metric):
    s = df[df.metric == metric]
    if s.empty:
        return None
    return adm.oriented(s.groupby("method").score.mean(), metric).idxmax().split("@")[0]  # strip @bl7


def stability():
    """Winner per cell across repeat draws, native vs band-limited, and across training seeds."""
    rows = []
    for d, a in al.ALL_COMBOS:
        nat = adm.first_tag(d, a, adm.TAG_SETS["native"]["real"])
        k1, k2 = adm._load(d, a, "k1"), adm._load(d, a, "k2")
        bl7 = adm._load(d, a, "bl7")
        for metric in sorted(nat.metric.unique()):
            w0 = winner(nat, metric)
            row = {"dataset": d, "arch": a, "metric": metric, "native": w0,
                   "k1": winner(k1, metric) if k1 is not None else None,
                   "k2": winner(k2, metric) if k2 is not None else None,
                   "bl7": winner(bl7, metric) if bl7 is not None else None}
            rows.append(row)
    st = pd.DataFrame(rows)
    # results/seed_winners.csv is a shipped input; the script that wrote it is not part of this
    # repository.
    seeds = pd.read_csv(RES / "seed_winners.csv")
    return st, seeds


def kendall_w(ranks: pd.DataFrame) -> float:
    """Rows = raters (cells), columns = methods, values = ranks (1 = best)."""
    r = ranks.dropna()
    m, n = r.shape
    if m < 2 or n < 2:
        return np.nan
    s = ((r.sum() - m * (n + 1) / 2) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def n_passing(M: pd.DataFrame, verdicts: pd.DataFrame) -> dict:
    """How many XAI methods pass the null gate alone, per open primary test (the paper's 78).

    A ranking orders explanations rather than imitations only where at least two methods beat
    every null map. Artefact maps (empty vit_gradcam) are not counted as passing. Cross-check:
    the best-ranked method passes exactly where metric_verdicts.csv says the test passes."""
    o = M[(M.variant == "primary") & M.open]
    per = o.assign(passing=o.passes_null & ~o.artefact, best_passes=o.is_best & o.passes_null) \
        .groupby(["dataset", "arch", "category", "metric"]).agg(passing=("passing", "sum"),
                                                               best_passes=("best_passes", "any"))
    v = verdicts[verdicts.primary & ~verdicts.metric.isin(FIXED | {"non_sensitivity"})]
    assert len(per) == len(v), (len(per), len(v))
    assert int(per.best_passes.sum()) == int(v.passes.sum()), (per.best_passes.sum(), v.passes.sum())
    bins = per.passing.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    tab = pd.crosstab(per.index.get_level_values("category"), bins)
    return {"tests": len(per), "best_passes": int(per.best_passes.sum()),
            "any_passes": int((per.passing >= 1).sum()), "two_or_more": int((per.passing >= 2).sum()),
            "by_category": {c: {k: int(tab.loc[c].get(k, 0)) for k in ("0", "1", "2+")}
                            for c in tab.index}}


def main():
    mrows, prows = [], []
    for meta, real, nulls in cells():
        a, b = analyse(meta, real, nulls)
        mrows += a
        prows += b
    M, P = pd.DataFrame(mrows), pd.DataFrame(prows)
    M.round(5).to_csv(RES / "method_comparison_cells.csv", index=False)
    P.round(5).to_csv(RES / "method_comparison_pairs.csv", index=False)
    M["open"] = ~M.metric.isin(FIXED)

    out = {}
    # Every cell, compact.
    out["cells"] = M[["dataset", "arch", "category", "metric", "variant", "family", "method", "mean",
                      "rank", "n_methods", "is_best", "artefact", "passes_null", "null_ahead",
                      "z_null", "best_null"]].round(4).replace({np.nan: None, np.inf: None, -np.inf: None}).to_dict("records")
    pairs = P.copy()
    out["pairs"] = P[["dataset", "arch", "metric", "variant", "a", "b", "outcome", "artefact"]] \
        .to_dict("records")
    # Ordered family-pair tallies per (variant, category, arch), artefacts in and out.
    tallies = []
    for excl in (False, True):
        q = pairs[~pairs.artefact] if excl else pairs
        for (var, cat, arch), g in q.groupby(["variant", "category", "arch"]):
            fams = sorted(set(g.fa) | set(g.fb))
            for x, y in itertools.permutations(fams, 2):
                xy = g[(g.fa == x) & (g.fb == y)]
                yx = g[(g.fa == y) & (g.fb == x)]
                win = int((xy.outcome == "a").sum() + (yx.outcome == "b").sum())
                loss = int((xy.outcome == "b").sum() + (yx.outcome == "a").sum())
                n = len(xy) + len(yx)
                if n:
                    tallies.append({"excl_artefact": excl, "variant": var, "category": cat,
                                    "arch": arch, "x": x, "y": y, "win": win, "loss": loss,
                                    "tie": n - win - loss, "n": n})
    out["tallies"] = tallies

    # Kendall's W: do the cells of one (variant, category, arch) agree on the method order?
    W = []
    for (var, cat, arch), g in M.groupby(["variant", "category", "arch"]):
        r = g.pivot_table(index=["dataset", "metric"], columns="family", values="rank")
        W.append({"variant": var, "category": cat, "arch": arch, "W": kendall_w(r),
                  "cells": len(r.dropna())})
        for dim, other in (("dataset", "metric"), ("metric", "dataset")):
            # agreement across `dim` holding `other` fixed, averaged over `other`
            ws = [kendall_w(gg.pivot_table(index=dim, columns="family", values="rank"))
                  for _, gg in g.groupby(other)]
            W[-1][f"W_across_{dim}"] = float(np.nanmean(ws)) if ws else np.nan
    out["kendall"] = pd.DataFrame(W).round(3).replace({np.nan: None}).to_dict("records")

    # Metric x metric agreement on the method order: mean Spearman over combos (primary rows).
    pr = M[M.variant == "primary"]
    mets = list(dict.fromkeys(pr.metric))
    corr = []
    for m1, m2 in itertools.combinations(mets, 2):
        rs = []
        for (d, a), g in pr.groupby(["dataset", "arch"]):
            x = g[g.metric == m1].set_index("method")["mean"]
            y = g[g.metric == m2].set_index("method")["mean"]
            common = x.index.intersection(y.index)
            if len(common) >= 3:
                rs.append(x[common].rank().corr(y[common].rank()))
        if rs:
            corr.append({"m1": m1, "m2": m2, "rho": float(np.nanmean(rs)), "n": len(rs)})
    out["metric_corr"] = pd.DataFrame(corr).round(3).replace({np.nan: None}).to_dict("records")

    st, seeds = stability()
    out["stability"] = st.replace({np.nan: None}).to_dict("records")
    out["seeds"] = seeds.replace({np.nan: None}).to_dict("records")

    # Verdict rows behind the dataset analysis, so the JSON carries one data source.
    v = pd.read_csv(RES / "metric_verdicts.csv")
    keep = v.primary | ((v.category == "localisation")
                        & v.variant.isin(["corrected", "corrected_content", "shipped_content"]))
    out["verdicts"] = v[keep][["dataset", "arch", "category", "metric", "variant", "primary",
                               "best_real", "best_null", "n", "margin", "ci_lo", "ci_hi",
                               "passes", "null_wins"]].replace({np.nan: None}).to_dict("records")
    out["n_passing"] = n_passing(M, v)
    (RES / "method_comparison.json").write_text(json.dumps(out, separators=(",", ":")))

    # ---- console summary ------------------------------------------------------------------
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    T = pd.DataFrame(tallies)
    print(f"{len(M)} method rows, {len(P)} pairs, {M.groupby(['dataset','arch','metric','variant']).ngroups} cells")
    for var in ["primary", "corrected", "corrected_content"]:
        mm = M[(M.variant == var) & ~M.artefact]
        print(f"\n=== {var}: best-method counts (artefact maps excluded) ===")
        print(pd.crosstab([mm[mm.is_best].category, mm[mm.is_best].arch], mm[mm.is_best].family))
        print(f"\n=== {var}: mean rank score (1 = always best, 0 = always worst) ===")
        print(mm.pivot_table(index=["category", "arch"], columns="family", values="rank_score").round(2))
        print(f"\n=== {var}: passes the null gate alone / cells ===")
        print(mm.groupby(["category", "family"]).agg(cells=("passes_null", "size"),
                                                    passes=("passes_null", "sum"),
                                                    null_ahead=("null_ahead", "sum")).unstack(0))
    print("\n=== dominance: family x never significantly loses to family y (primary, excl artefacts) ===")
    t = T[T.excl_artefact & (T.variant == "primary")]
    dom = t[(t.loss == 0) & (t.win > 0)].sort_values(["category", "arch", "win"], ascending=[1, 1, 0])
    print(dom.to_string(index=False))
    print("\n=== pooled over categories (primary, excl artefacts) ===")
    print(t.groupby(["arch", "x", "y"])[["win", "loss", "tie", "n"]].sum().to_string())
    print("\n=== Kendall W ===")
    print(pd.DataFrame(W).round(3).to_string(index=False))
    print("\n=== metric x metric Spearman of method order (lowest 15, highest 10) ===")
    c = pd.DataFrame(corr).sort_values("rho")
    print(c.head(15).round(2).to_string(index=False))
    print(c.tail(10).round(2).to_string(index=False))
    print("\n=== stability of the winner ===")
    for col in ["k1", "k2", "bl7"]:
        s = st.dropna(subset=[col])
        print(f"  native vs {col}: same winner {int((s.native == s[col]).sum())} of {len(s)}")
        print(s[s.native != s[col]][["dataset", "arch", "metric", "native", col]].to_string(index=False))
    print(f"  seeds: stable {int(seeds.stable.sum())} of {len(seeds)}")
    print("\n=== methods passing the null gate per open test (primary) ===")
    print(json.dumps(out["n_passing"]))


if __name__ == "__main__":
    main()
