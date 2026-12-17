"""The open tests on three seeds per model (Sect. 5.3).

Seed 42 is the published table (results/metric_verdicts.csv, primary rows, plus the
corrected_content rows of Sect. 6.3). Seeds 43 and 44 come from src/slurm/seeds_nulltest.sbatch
(faithfulness: <combo>_s4x real, <combo>_s4xnulls nulls) and src/slurm/seeds_localisation.sbatch
(quantus_localisation_per_image_<combo>_s4x[_content].csv), decided by the same gate
(verdict_table.gate) and the same family rules as verdict_table.py.

Data split: for the seeded-split datasets
(PlantVillage, DeepWeeds, BRACOL) the s43/s44 models were trained with `--seed`, which also moved
their split, so ~70% of the seed-42 images they are scored on were in their training set. Those
three datasets are therefore read from the t43/t44 runs (src/slurm/seeds_fixedsplit.sbatch,
`train.py --split-seed 42`), which vary initialisation and batch order only, as s43/s44 do for the
fixed-split PlantSeg and CarrotWeeds. The seed label stays s43/s44; column `tag` says which run.

Outcome per test: "pass" (CI above zero), "null" (mean favours the null map), "real" (mean favours
the real map, CI includes zero). A test is stable if all three seeds give the same outcome.
Readers of the CSV must pass keep_default_na=False: pandas otherwise turns "null" into NaN.

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/seed_verdicts.py`.
Writes results/seed_verdicts.csv (one row per test per seed) and prints the summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
FAITH = ["faithfulness_correlation", "pixel_flipping", "monotonicity"]
SEEDS = ("s43", "s44")
# Datasets whose s4x runs share training images with the seed-42 test pool; read t4x instead.
SPLIT_MOVED_WITH_SEED = frozenset({"plantvillage", "deepweeds", "bracol"})


def run_tag(dataset: str, seed: str) -> str:
    """File tag of the seed run for `dataset`: t43/t44 (split held at 42) where s43/s44 moved it."""
    return "t" + seed[1:] if dataset in SPLIT_MOVED_WITH_SEED else seed


def outcome(df: pd.DataFrame) -> np.ndarray:
    return np.select([df.passes, df.null_wins], ["pass", "null"], "real")


def seed_rows(dataset: str, arch: str, tag: str, e12: set) -> list[dict]:
    rows = []
    real_p = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}.csv"
    null_p = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}nulls.csv"
    missing = [p.name for p in (real_p, null_p) if not p.exists()]
    if missing:
        raise SystemExit(f"[ABORT] not scored yet: {missing}")
    real, nulls = pd.read_csv(real_p), pd.read_csv(null_p)
    # Provenance: every null but dataset_mean is the same map whatever the model, and Sparseness
    # depends on the map alone, so it must reproduce the seed-42 scores exactly.
    pub_nulls, _ = vt.score_frames(dataset, arch)
    key = ["method", "image"]
    a = nulls[(nulls.metric == "sparseness") & (nulls.method != "dataset_mean")].set_index(key).score
    b = pub_nulls[pub_nulls.metric == "sparseness"].set_index(key).score
    common = a.index.intersection(b.index)
    assert len(common) and float((a[common] - b[common]).abs().max()) < 1e-9, \
        f"{dataset}/{arch} {tag}: model-free nulls do not reproduce seed-42 Sparseness"
    for m in FAITH:
        res = vt.gate(real[real.metric == m], nulls[nulls.metric == m], m)
        rows.append({"category": "faithfulness", "metric": m, "variant": "shipped", **res})
    loc_p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{tag}.csv"
    if vt.localisation_frames(dataset, arch) is None:
        return rows  # DeepWeeds carries no masks
    con_p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{tag}_content.csv"
    missing = [p.name for p in (loc_p, con_p) if not p.exists()]
    if missing:
        raise SystemExit(f"[ABORT] not scored yet: {missing}")
    loc, con = pd.read_csv(loc_p), pd.read_csv(con_p)
    for m in sorted(loc.metric.unique()):
        g = loc[loc.metric == m]
        is_null = g.method.isin(e12)
        for variant, col in (("shipped", "raw"), ("corrected", None)):
            f = g.assign(score=g.raw if col else g.raw - g.permuted)
            res = vt.gate(f[~is_null], f[is_null], m, higher=True)
            rows.append({"category": "localisation", "metric": m, "variant": variant, **res})
        c = con[con.metric == m]
        fam = c.method.isin(e12) | c.method.map(vt.is_content_null)
        f = c.assign(score=c.raw - c.permuted)
        res = vt.gate(f[~fam], f[fam], m, higher=True)
        rows.append({"category": "localisation", "metric": m, "variant": "corrected_content", **res})
    return rows


def main() -> None:
    e12 = set(pd.read_csv(RES / "quantus_localisation.csv").query("is_null").method)
    pub = pd.read_csv(RES / "metric_verdicts.csv")
    keep = ((pub.category == "faithfulness") & pub.primary) | (
        (pub.category == "localisation") & pub.variant.isin(["shipped", "corrected", "corrected_content"]))
    pub = pub[keep].assign(seed="s42", tag="")
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        for seed in SEEDS:
            tag = run_tag(dataset, seed)
            rows += [{"dataset": dataset, "arch": arch, "seed": seed, "tag": tag, **r}
                     for r in seed_rows(dataset, arch, tag, e12)]
    df = pd.concat([pub, pd.DataFrame(rows)], ignore_index=True)
    df["outcome"] = outcome(df)
    df.to_csv(RES / "seed_verdicts.csv", index=False)

    key = ["dataset", "arch", "category", "metric", "variant"]
    wide = df.pivot_table(index=key, columns="seed", values="outcome", aggfunc="first")
    gaps = wide[wide.isna().any(axis=1)]
    if len(gaps):
        print(f"=== tests without a verdict on some seed (gate found no arm or < 4 images): {len(gaps)} ===")
        print(gaps.to_string())
        wide = wide.dropna()
    wide["stable"] = wide.nunique(axis=1) == 1
    print("=== passes per seed (open tests: 30 faithfulness + 48 localisation shipped) ===")
    for (cat, var), g in df.groupby(["category", "variant"]):
        counts = g.groupby("seed").passes.sum().astype(int).to_dict()
        nulls = g.groupby("seed").null_wins.sum().astype(int).to_dict()
        print(f"{cat:13s} {var:18s} pass {counts}  null ahead {nulls}  of {len(g) // 3}")
    open_ = df[(df.category == "faithfulness") | (df.variant == "shipped")]
    print(f"open total: {open_.groupby('seed').passes.sum().astype(int).to_dict()} of 78")
    print("\n=== outcome agreement across the three seeds ===")
    for (cat, var), g in wide.groupby(level=["category", "variant"]):
        print(f"{cat:13s} {var:18s} stable {int(g.stable.sum())} of {len(g)}")
    flips = wide[~wide.stable]
    pd.set_option("display.width", 200)
    print(f"\n=== unstable tests: {len(flips)} ===\n{flips.to_string()}")
    pass_flip = wide[(wide[["s42", "s43", "s44"]] == "pass").any(axis=1)
                     & (wide[["s42", "s43", "s44"]] == "null").any(axis=1)]
    print(f"\npass on one seed, null ahead on another: {len(pass_flip)}")
    print(f"Saved -> {RES / 'seed_verdicts.csv'}")


if __name__ == "__main__":
    main()
