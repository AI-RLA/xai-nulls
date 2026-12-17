"""Robustness of the 78 open verdicts to the inference choices behind the gate.

Decides every open test (30 faithfulness + 48 localisation) four further ways, from the same
per-image scores, and reports what moves. RMA is also clipped, since its scores are heavy-tailed
on the few BRACOL test images:

  naive        the published gate (verdict_table.gate): argmaxes frozen, percentile interval
  separable    the same interval read symmetrically: null wins only if ci_hi < 0
  selective    selection-aware basic bootstrap (selective_inference.selection_aware), both argmaxes
               re-run inside every resample, nan_policy "complete"
  signflip     exact-style sign-flip permutation test on the frozen pair's paired differences
               (20,000 flips, two-sided); distribution-free, so it does not care about tails
  clipped      RMA only: scores clipped to [0, 1] before the naive gate

CPU only, seconds. Run through `sbatch src/slurm/verdicts.sbatch gate`.
Writes results/gate_robustness.csv and prints the summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
import selective_inference as si  # noqa: E402
import verdict_table as vt  # noqa: E402

N_FLIPS = 20_000
FLIP_SEED = 20260923
OPEN = {"faithfulness": ["faithfulness_correlation", "pixel_flipping", "monotonicity"],
        "localisation": ["pointing_game", "attribution_localisation", "relevance_mass_accuracy",
                         "auc", "top_k_intersection", "relevance_rank_accuracy"]}


def sign_flip_p(d: np.ndarray, seed: int = FLIP_SEED) -> float:
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(N_FLIPS, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (N_FLIPS + 1))


def wide(frame: pd.DataFrame, higher: bool) -> pd.DataFrame:
    w = frame.pivot_table(index="image", columns="method", values="score", aggfunc="mean")
    return w if higher else -w


def decide(real: pd.DataFrame, nulls: pd.DataFrame, metric: str, higher: bool | None) -> dict:
    res = vt.gate(real, nulls, metric, higher=higher)
    h = (metric in adm.ALL_HIGHER_IS_BETTER) if higher is None else bool(higher)
    rw, nw = wide(real, h), wide(nulls, h)
    common = rw.index.intersection(nw.index)
    rw, nw = rw.loc[common], nw.loc[common]
    r_mat, n_mat, dropped = si.prepare(rw.to_numpy(), nw.to_numpy(), "complete")
    sel = si.selection_aware(r_mat, n_mat)
    d = (rw[res["best_real"]] - nw[res["best_null"]]).to_numpy(dtype=float)
    p = sign_flip_p(d)
    return {**res, "n_complete": len(r_mat), "n_dropped_complete": dropped,
            "sel_margin": round(sel["margin"], 4), "sel_lo": round(sel["sel_lo"], 4),
            "sel_hi": round(sel["sel_hi"], 4), "sel_bias": round(sel["bias"], 4),
            "signflip_p": round(p, 4),
            "pass_separable": bool(res["ci_lo"] > 0), "nullwin_separable": bool(res["ci_hi"] < 0),
            "pass_selective": bool(sel["sel_lo"] > 0), "nullwin_selective": bool(sel["sel_hi"] < 0),
            "pass_signflip": bool(res["margin"] > 0 and p < 0.05),
            "nullwin_signflip": bool(res["margin"] < 0 and p < 0.05)}


def main() -> None:
    summary_src = pd.read_csv(al.ROOT / "results" / "quantus_localisation.csv")
    loc_nulls = set(summary_src[summary_src.is_null].method)
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        nulls, real = vt.score_frames(dataset, arch)
        for m in OPEN["faithfulness"]:
            r = decide(real[real.metric == m], nulls[nulls.metric == m], m, None)
            rows.append({"dataset": dataset, "arch": arch, "category": "faithfulness", "metric": m,
                         "variant": "shipped", **r})
        loc = vt.localisation_frames(dataset, arch)
        if loc is None:
            continue
        for m in OPEN["localisation"]:
            g = loc[loc.metric == m].assign(score=lambda f: f.raw)
            is_null = g.method.isin(loc_nulls)
            r = decide(g[~is_null], g[is_null], m, True)
            rows.append({"dataset": dataset, "arch": arch, "category": "localisation", "metric": m,
                         "variant": "shipped", **r})
            if m == "relevance_mass_accuracy":
                gc = g.assign(score=g.raw.clip(0, 1))
                r = decide(gc[~is_null], gc[is_null], m, True)
                rows.append({"dataset": dataset, "arch": arch, "category": "localisation",
                             "metric": m, "variant": "clipped", **r})
    df = pd.DataFrame(rows)
    out = al.ROOT / "results" / "gate_robustness.csv"
    df.to_csv(out, index=False)

    pub = pd.read_csv(al.ROOT / "results" / "metric_verdicts.csv")
    pub = pub[(pub.variant == "shipped") & pub.category.isin(OPEN)]
    chk = df[df.variant == "shipped"].merge(pub, on=["dataset", "arch", "category", "metric"],
                                            suffixes=("", "_pub"))
    # 10 models x 3 + 8 annotated models x 6 = 78.
    assert len(chk) == 78, len(chk)
    assert (chk.passes == chk.passes_pub).all() and (chk.null_wins == chk.null_wins_pub).all(), \
        "naive gate does not reproduce metric_verdicts.csv"

    s = df[df.variant == "shipped"]
    pd.set_option("display.width", 250)
    print(f"=== {len(s)} open tests: passes / null wins under each inference rule ===")
    for name, pc, nc in (("naive (published)", "passes", "null_wins"),
                         ("separable both ways", "pass_separable", "nullwin_separable"),
                         ("selection-aware bootstrap", "pass_selective", "nullwin_selective"),
                         ("sign-flip permutation", "pass_signflip", "nullwin_signflip")):
        for cat, g in s.groupby("category"):
            print(f"{name:28s} {cat:13s} pass {int(g[pc].sum()):2d} / {len(g)}   "
                  f"null wins {int(g[nc].sum()):2d}")
        print(f"{name:28s} {'all':13s} pass {int(s[pc].sum()):2d} / {len(s)}   "
              f"null wins {int(s[nc].sum()):2d}")
    ch = s[(s.passes != s.pass_selective) | (s.passes != s.pass_signflip)
           | (s.null_wins != s.nullwin_selective) | (s.null_wins != s.nullwin_signflip)]
    print(f"\n=== cells whose verdict differs under any rule: {len(ch)} ===")
    cols = ["dataset", "arch", "metric", "best_real", "best_null", "n", "margin", "ci_lo", "ci_hi",
            "sel_lo", "sel_hi", "signflip_p", "passes", "pass_selective", "pass_signflip",
            "null_wins", "nullwin_selective", "nullwin_signflip"]
    print(ch[cols].to_string(index=False))
    print("\n=== marginal passes (ci_lo < 0.01) ===")
    print(s[s.passes & (s.ci_lo < 0.01)][cols[:9]].to_string(index=False))
    print("\n=== Pointing Game null wins: upper bound exactly zero ===")
    print(s[(s.metric == "pointing_game") & s.null_wins][cols[:9]].to_string(index=False))
    rma = df[df.metric == "relevance_mass_accuracy"].pivot_table(
        index=["dataset", "arch"], columns="variant", values=["passes", "null_wins", "margin", "ci_lo"],
        aggfunc="first")
    print("\n=== Relevance Mass Accuracy: shipped vs clipped to [0, 1] ===")
    print(rma.to_string())
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
