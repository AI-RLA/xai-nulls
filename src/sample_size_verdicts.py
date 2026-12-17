"""The 30 faithfulness tests at n = 400 instead of 100.

Reads the n400 / nulls_n400 per-image files of src/slurm/n400.sbatch (the published attributions,
first 400 test images; BRACOL 250) and decides every test with verdict_table.gate, as at
n = 100. Provenance check first: Sparseness is deterministic in the attribution alone, so on the
first 100 images it must reproduce the published n = 100 files exactly, or the n = 400 run scored
something else.

Then Holm and Benjamini-Hochberg over the 30 tests on gate_robustness.sign_flip_p, as
src/threats_checks.py does for the 78 at n = 100.

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/sample_size_verdicts.py`.
Writes results/metric_verdicts_n400.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
import gate_robustness as gr  # noqa: E402
import threats_checks as tc  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
FAITH = ["faithfulness_correlation", "pixel_flipping", "monotonicity"]


def check_sparseness(dataset: str, arch: str, new: pd.DataFrame, old: pd.DataFrame) -> float:
    a = new[(new.metric == "sparseness") & (new.image < 100)].set_index(["method", "image"]).score
    b = old[old.metric == "sparseness"].set_index(["method", "image"]).score
    common = a.index.intersection(b.index)
    assert len(common) >= 0.9 * len(b), f"{dataset}/{arch}: sparseness overlap {len(common)} of {len(b)}"
    d = (a[common] - b[common]).abs()
    worst = float(np.nanmax(d)) if len(common) else 0.0
    per = d.groupby(level="method").max()
    if worst > 1e-5:
        print(f"  {dataset}/{arch} sparseness |diff| per method: "
              + ", ".join(f"{m} {v:.1e}" for m, v in per.items() if v > 1e-6), flush=True)
    # float32 noise is far below 1e-2; a re-scoring error is not.
    assert worst < 1e-2, f"{dataset}/{arch}: n400 sparseness differs from n100 by {worst:.2e}"
    return worst


def main() -> None:
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        p_real = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_n400.csv"
        p_null = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_nulls_n400.csv"
        missing = [p.name for p in (p_real, p_null) if not p.exists()]
        if missing:
            raise SystemExit(f"[ABORT] not scored yet: {missing}")
        real, nulls = pd.read_csv(p_real), pd.read_csv(p_null)
        old_null, old_real = vt.score_frames(dataset, arch)
        worst = max(check_sparseness(dataset, arch, real, old_real),
                    check_sparseness(dataset, arch, nulls, old_null))
        print(f"{dataset}/{arch}: sparseness on images 0-99 reproduces n = 100 (max |diff| {worst:.1e})")
        for m in FAITH:
            r, nl = real[real.metric == m], nulls[nulls.metric == m]
            res = vt.gate(r, nl, m)
            h = m in adm.ALL_HIGHER_IS_BETTER
            rw, nw = gr.wide(r, h), gr.wide(nl, h)
            common = rw.index.intersection(nw.index)
            d = (rw.loc[common, res["best_real"]] - nw.loc[common, res["best_null"]]).to_numpy(float)
            rows.append({"dataset": dataset, "arch": arch, "metric": m, **res,
                         "signflip_p": round(gr.sign_flip_p(d), 4)})
    df = pd.DataFrame(rows)
    p = df.signflip_p.to_numpy(float)
    df["p_holm"], df["p_bh"] = tc.holm(p).round(4), tc.bh(p).round(4)
    df["pass_holm"] = df.passes & (df.p_holm < tc.ALPHA)
    df["pass_bh"] = df.passes & (df.p_bh < tc.ALPHA)

    pub = pd.read_csv(RES / "metric_verdicts.csv")
    pub = pub[pub.primary & (pub.category == "faithfulness")]
    m = pub.merge(df, on=["dataset", "arch", "metric"], suffixes=("_100", "_400"))
    assert len(m) == 30, len(m)
    for c in ("passes", "null_wins"):
        df[f"{c}_100"] = m[f"{c}_100"].to_numpy()
    out = RES / "metric_verdicts_n400.csv"
    df.to_csv(out, index=False)

    def tally(passes, null, lo_hi):
        return (f"pass {int(passes.sum()):2d}  null ahead {int(null.sum()):2d} "
                f"(separably {int(lo_hi.sum()):2d})  real ahead, not separable "
                f"{int((~passes & ~null).sum()):2d}")
    print("\n=== faithfulness, 30 tests ===")
    print(f"n = 100  {tally(m.passes_100, m.null_wins_100, m.ci_hi_100 < 0)}")
    print(f"n = 400  {tally(m.passes_400, m.null_wins_400, m.ci_hi_400 < 0)}")
    print(f"n = 400 passes surviving Holm {int(df.pass_holm.sum())}, BH {int(df.pass_bh.sum())}")
    moved = m[(m.passes_100 != m.passes_400) | (m.null_wins_100 != m.null_wins_400)]
    cols = ["dataset", "arch", "metric", "n_100", "n_400", "margin_100", "margin_400", "ci_lo_100",
            "ci_lo_400", "ci_hi_400", "passes_100", "passes_400", "null_wins_100", "null_wins_400"]
    pd.set_option("display.width", 250)
    print(f"\n=== verdicts that move: {len(moved)} ===\n{moved[cols].to_string(index=False)}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
