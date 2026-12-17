"""Is any verdict owed to gate() testing only the best-by-mean null?

Re-decides every row of results/metric_verdicts.csv with the strict rule - the best real method
must beat EVERY null in the family, paired CI lo > 0 - and prints the rows that change.
CPU, ~1 min; schedule it:  sbatch src/slurm/verdicts.sbatch run src/strict_gate_check.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import verdict_table as vt, admissibility as adm, analysis_lib as al

def strict(real, nulls, metric, higher=None):
    res = vt.gate(real, nulls, metric, higher)
    if res is None:
        return None
    orient = (lambda s: adm.oriented(s, metric)) if higher is None else (lambda s: s if higher else -s)
    rr = orient(real[real.method == res["best_real"]].set_index("image").score)
    ok, worst = True, None
    for m, g in nulls.groupby("method"):
        if orient(g.score).mean() != orient(g.score).mean():   # all-NaN null, as vt.gate drops it
            continue
        nn = orient(g.set_index("image").score)
        c = rr.index.intersection(nn.index)
        _, lo, _ = adm.paired_bootstrap(rr[c].to_numpy(), nn[c].to_numpy())
        if not (lo > 0):
            ok, worst = False, m
    return res["passes"], ok, worst

summary_src = pd.read_csv(al.ROOT / "results" / "quantus_localisation.csv")
null_names = set(summary_src[summary_src.is_null].method)
out = []
for d, a in al.ALL_COMBOS:
    nulls, real = vt.score_frames(d, a)
    loc, con = vt.localisation_frames(d, a), vt.content_frames(d, a)
    for cat, metric, variants in vt.METRICS:
        if cat == "localisation":
            for frame, fam, vs in ((loc, lambda g: g.method.isin(null_names), ("shipped", "corrected")),
                                   (con, lambda g: g.method.isin(null_names) | g.method.map(vt.is_content_null),
                                    ("shipped_content", "corrected_content"))):
                if frame is None:
                    continue
                g = frame[frame.metric == metric]
                isn = fam(g)
                for v in vs:
                    f = g.assign(score=g.raw if not v.startswith("corrected") else g.raw - g.permuted)
                    r = strict(f[~isn], f[isn], metric, higher=True)
                    if r: out.append((d, a, metric, v, True if v == "shipped" else False, *r))
            continue
        for source, v, primary in variants:
            n_g, r_g = nulls[nulls.metric == source], real[real.metric == source]
            if v == "shipped_noise_per_image":
                noise = pd.read_csv(vt.CONTROLS / f"random_logit_noise_per_image_{d}_{a}.csv")
                n_g = pd.concat([n_g[n_g.method != "random_uniform"], noise.drop(columns="is_null")],
                                ignore_index=True)
            if v.endswith("excl_random_uniform"):
                n_g = n_g[n_g.method != "random_uniform"]
            r = strict(r_g, n_g, source)
            if r: out.append((d, a, metric, v, primary, *r))
df = pd.DataFrame(out, columns=["dataset", "arch", "metric", "variant", "primary", "passes",
                                "passes_vs_all", "blocking_null"])
flip = df[df.passes != df.passes_vs_all]
pd.set_option("display.width", 250)
print(f"rows: {len(df)}; verdicts that change under the strict rule: {len(flip)}")
print(flip.to_string(index=False))
prim = df[df.primary]
print(f"\nprimary: {int(prim.passes.sum())} pass as published, {int(prim.passes_vs_all.sum())} strict")
for v in ("shipped", "corrected", "shipped_content", "corrected_content"):
    g = df[(df.variant == v) & df.metric.isin([m for c, m, _ in vt.METRICS if c == "localisation"])]
    print(f"localisation {v:18s}: {int(g.passes.sum())} / {len(g)} published gate, "
          f"{int(g.passes_vs_all.sum())} strict")
