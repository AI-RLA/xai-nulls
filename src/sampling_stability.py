"""Sampling noise of the open tests: the same model, disjoint image samples.

Sect. 5.3 reports that on two further training seeds only 12 of the 30 faithfulness tests (and 37
of the 48 localisation tests) keep their verdict on all three seeds. This script measures how often
a verdict changes between two disjoint image samples of the *same* model: without that baseline the
seed instability cannot be told apart from sampling noise.

Each disjoint sample is decided by the paper's gate unchanged (verdict_table.gate: best XAI
method and best null map by mean, 95 % paired bootstrap of the mean per-image difference, 5,000
resamples), and the outcome categories are those of seed_verdicts.outcome, so the counts are
comparable with results/seed_verdicts.csv.

  * Faithfulness (30 tests): the n = 400 per-image files of src/slurm/n400.sbatch (the
    published attributions; images 0-99 are the published sample), cut into disjoint blocks of
    100 by image index: 0-99, 100-199, 200-299, 300-399. BRACOL has 250 test images in those
    files, so three blocks: 0-99, 100-199 and 200-249 (50 images). "Stable" is taken over blocks
    0-2, three samples as there are three seeds; agreement over all pairs of blocks is given too.
  * Localisation (48 open tests, shipped variant, the primary rows of metric_verdicts.csv): the
    200 scored images per test (BRACOL 44, image ids 0-57) cut into two halves, image < 100 vs
    >= 100, and on BRACOL the first 22 vs the last 22 scored ids. A half has ~100 images where a
    seed has ~200, so the localisation comparison is not matched in n (it favours instability).

Verdict, four-way: "pass" (CI above zero), "real ahead not separable", "null ahead not
separable", "null ahead separably" (CI below zero); `outcome` is the coarse three-way
pass / real / null of seed_verdicts.py. Readers of the CSVs must pass keep_default_na=False:
pandas otherwise turns "null" into NaN.

Guards: on all images the gate must reproduce metric_verdicts_n400.csv (faithfulness) and the
shipped rows of metric_verdicts.csv (localisation); Sparseness on images 0-99 of the n400 files
must reproduce the published n = 100 scores (sample_size_verdicts.check_sparseness).

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/sampling_stability.py`.
Writes results/sampling_stability.csv (one row per test per sample) and
results/sampling_stability_summary.csv (the counts, next to their seed counterparts).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import sample_size_verdicts as ssv  # noqa: E402
import seed_verdicts as sv  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
FAITH = ["faithfulness_correlation", "pixel_flipping", "monotonicity"]
BLOCK = 100            # faithfulness block size, as the published n = 100
STABLE_BLOCKS = (0, 1, 2)  # three samples, as three seeds
SMALL_N = 10           # flag samples this small: the bootstrap interval means little there
KEY = ["dataset", "arch", "category", "metric"]


def verdict4(res: dict) -> str:
    if res["passes"]:
        return "pass"
    if res["null_wins"]:
        return "null ahead separably" if res["ci_hi"] < 0 else "null ahead not separable"
    return "real ahead not separable"


def decide(real: pd.DataFrame, nulls: pd.DataFrame, metric: str, higher: bool | None) -> dict | None:
    res = vt.gate(real, nulls, metric, higher=higher)
    if res is None or not np.isfinite(res["margin"]):
        return None  # no arm, or fewer than two paired images in this sample
    return res


def faithfulness_rows() -> list[dict]:
    rows, full = [], []
    for dataset, arch in al.ALL_COMBOS:
        real = pd.read_csv(CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_n400.csv")
        nulls = pd.read_csv(CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_nulls_n400.csv")
        old_null, old_real = vt.score_frames(dataset, arch)
        ssv.check_sparseness(dataset, arch, real, old_real)
        ssv.check_sparseness(dataset, arch, nulls, old_null)
        for m in FAITH:
            r, nl = real[real.metric == m], nulls[nulls.metric == m]
            full.append({"dataset": dataset, "arch": arch, "metric": m, **vt.gate(r, nl, m)})
            for b in sorted(r.image.floordiv(BLOCK).unique()):
                rb, nb = r[r.image // BLOCK == b], nl[nl.image // BLOCK == b]
                res = decide(rb, nb, m, None)
                if res:
                    rows.append({"dataset": dataset, "arch": arch, "category": "faithfulness",
                                 "metric": m, "sample": int(b), "img_lo": int(rb.image.min()),
                                 "img_hi": int(rb.image.max()), **res})
    # Guard: all 400 images must give metric_verdicts_n400.csv exactly.
    full = pd.DataFrame(full)
    ref = pd.read_csv(RES / "metric_verdicts_n400.csv")
    m = ref.merge(full, on=["dataset", "arch", "metric"], suffixes=("_ref", ""))
    assert len(m) == 30, len(m)
    for c in ("best_real", "best_null", "margin", "ci_lo", "passes", "null_wins", "n"):
        assert (m[f"{c}_ref"] == m[c]).all(), f"n400 {c} not reproduced:\n{m[m[f'{c}_ref'] != m[c]]}"
    return rows


def localisation_rows() -> list[dict]:
    e12 = set(pd.read_csv(RES / "quantus_localisation.csv").query("is_null").method)
    rows, full = [], []
    for dataset, arch in al.ALL_COMBOS:
        loc = vt.localisation_frames(dataset, arch)
        if loc is None:
            continue  # DeepWeeds carries no masks
        ids = np.sort(loc.image.unique())
        # 200-image pools split at image 100; BRACOL's 44 scored ids (0-57) split 22 / 22.
        cut = ids[len(ids) // 2] if dataset == "bracol" else BLOCK
        for metric in sorted(loc.metric.unique()):
            g = loc[loc.metric == metric].assign(score=lambda d: d.raw)  # shipped: raw scores
            is_null = g.method.isin(e12)
            full.append({"dataset": dataset, "arch": arch, "metric": metric,
                         **vt.gate(g[~is_null], g[is_null], metric, higher=True)})
            for half in (0, 1):
                h = g[(g.image >= cut) == bool(half)]
                hn = h.method.isin(e12)
                res = decide(h[~hn], h[hn], metric, True)
                if res:
                    rows.append({"dataset": dataset, "arch": arch, "category": "localisation",
                                 "metric": metric, "sample": half, "img_lo": int(h.image.min()),
                                 "img_hi": int(h.image.max()), **res})
    # Guard: all images must give the shipped rows of metric_verdicts.csv exactly.
    full = pd.DataFrame(full)
    ref = pd.read_csv(RES / "metric_verdicts.csv").query("category == 'localisation' and variant == 'shipped'")
    m = ref.merge(full, on=["dataset", "arch", "metric"], suffixes=("_ref", ""))
    assert len(m) == len(ref) == 48, (len(m), len(ref))
    for c in ("best_real", "best_null", "margin", "ci_lo", "passes", "null_wins", "n"):
        assert (m[f"{c}_ref"] == m[c]).all(), f"localisation {c} not reproduced:\n{m[m[f'{c}_ref'] != m[c]]}"
    return rows


def pair_agreement(wide: pd.DataFrame, cols) -> tuple[int, int]:
    """(agreeing, total) test x pair counts over all pairs of `cols`, skipping missing verdicts."""
    agree = total = 0
    for a, b in itertools.combinations(cols, 2):
        both = wide[[a, b]].dropna()
        agree += int((both[a] == both[b]).sum())
        total += len(both)
    return agree, total


def seed_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The seed verdicts Sect. 5.3 quotes, wide (one row per open test, columns s42/s43/s44)."""
    s = pd.read_csv(RES / "seed_verdicts.csv", keep_default_na=False)
    s = s[(s.category == "faithfulness") | (s.variant == "shipped")]
    tags = sorted(set(s.tag) - {""}) if "tag" in s else "none (pre-t4x file: s43/s44 runs throughout)"
    print(f"seed_verdicts.csv run tags: {tags}")
    wide = s.pivot_table(index=KEY, columns="seed", values="outcome", aggfunc="first")
    return s, wide


def main() -> None:
    df = pd.DataFrame(faithfulness_rows() + localisation_rows())
    df["verdict"] = df.apply(verdict4, axis=1)
    df["outcome"] = sv.outcome(df)
    df["small_n"] = df.n < SMALL_N
    df.to_csv(RES / "sampling_stability.csv", index=False)

    seeds, seed_wide = seed_reference()
    seed_cols = ["s42", "s43", "s44"]
    summary = []

    def add(category, statistic, value, n_tests, seed_value="", note=""):
        summary.append({"category": category, "statistic": statistic, "value": value,
                        "n_tests": n_tests, "seed_value": seed_value, "note": note})

    pd.set_option("display.width", 250)
    for cat, samples in (("faithfulness", list(STABLE_BLOCKS)), ("localisation", [0, 1])):
        d = df[df.category == cat]
        w3 = d.pivot_table(index=KEY, columns="sample", values="outcome", aggfunc="first")
        w4 = d.pivot_table(index=KEY, columns="sample", values="verdict", aggfunc="first")
        sw = seed_wide.xs(cat, level="category", drop_level=False).dropna()
        full = w3[samples].dropna()
        st3 = int((full.nunique(axis=1) == 1).sum())
        st4 = int((w4.loc[full.index, samples].nunique(axis=1) == 1).sum())
        seed_st = int((sw.nunique(axis=1) == 1).sum())
        label = "blocks 0-2" if cat == "faithfulness" else "both halves"
        add(cat, f"stable_outcome_{'blocks012' if cat == 'faithfulness' else 'halves'}", st3,
            len(full), f"{seed_st} of {len(sw)}", f"3-way outcome identical on {label}")
        add(cat, f"stable_verdict4_{'blocks012' if cat == 'faithfulness' else 'halves'}", st4, len(full),
            note="4-way verdict identical")
        # The tests that have a verdict on every seed, for a like-for-like set.
        common = full.index.intersection(sw.index)
        add(cat, "stable_outcome_on_seed_test_set", int((full.loc[common].nunique(axis=1) == 1).sum()),
            len(common), f"{seed_st} of {len(sw)}", "restricted to tests with a verdict on every seed")
        a, t = pair_agreement(w3, samples)
        sa, stt = pair_agreement(sw, seed_cols)
        add(cat, f"pair_agreement_outcome_{'blocks012' if cat == 'faithfulness' else 'halves'}",
            round(a / t, 4), t, round(sa / stt, 4), f"{a} of {t} test x pair; seeds {sa} of {stt}")
        if cat == "faithfulness":
            all_b = sorted(d["sample"].unique())
            a, t = pair_agreement(w3, all_b)
            add(cat, "pair_agreement_outcome_all_blocks", round(a / t, 4), t,
                note=f"{a} of {t} test x pair over every pair of blocks (BRACOL 3 blocks, others 4)")
            a, t = pair_agreement(w4, all_b)
            add(cat, "pair_agreement_verdict4_all_blocks", round(a / t, 4), t, note=f"{a} of {t}")
        pf = full[(full == "pass").any(axis=1) & (full == "null").any(axis=1)]
        spf = sw[(sw == "pass").any(axis=1) & (sw == "null").any(axis=1)]
        add(cat, "pass_on_one_null_ahead_on_another", len(pf), len(full), len(spf))
        seed_pass = seeds[seeds.category == cat].groupby("seed").passes.sum().astype(int)
        seed_null = seeds[seeds.category == cat].groupby("seed").null_wins.sum().astype(int)
        for b in sorted(d["sample"].unique()):
            db = d[d["sample"] == b]
            add(cat, f"passes_sample{b}", int(db.passes.sum()), len(db),
                "/".join(str(seed_pass[c]) for c in seed_cols),
                f"images {db.img_lo.min()}-{db.img_hi.max()}; seed value = s42/s43/s44")
            add(cat, f"null_ahead_sample{b}", int(db.null_wins.sum()), len(db),
                "/".join(str(seed_null[c]) for c in seed_cols),
                f"separably {int((db.verdict == 'null ahead separably').sum())}")
        print(f"\n=== {cat}: outcome per sample ===\n{w3.to_string()}")
        flips = w4.loc[full.index][w4.loc[full.index, samples].nunique(axis=1) > 1]
        print(f"\n=== {cat}: 4-way verdict changes across {label}: {len(flips)} ===\n{flips.to_string()}")

    # Block 0 is the published sample: how close is the re-scored n400 block to the published n = 100?
    pub = pd.read_csv(RES / "metric_verdicts.csv").query("category == 'faithfulness' and primary")
    b0 = df[(df.category == "faithfulness") & (df["sample"] == 0)]
    m = pub.merge(b0, on=["dataset", "arch", "metric"], suffixes=("_pub", ""))
    pub_outcome = sv.outcome(pd.DataFrame({"passes": m.passes_pub, "null_wins": m.null_wins_pub}))
    same = int((pub_outcome == m.outcome).sum())
    add("faithfulness", "block0_matches_published_n100", same, len(m),
        note="block 0 = the published 100 images, re-scored in the n400 run")

    small = df[df.small_n]
    if len(small):
        print(f"\n=== samples with n < {SMALL_N} ===\n"
              + small[KEY + ["sample", "n", "outcome"]].to_string(index=False))
    s = pd.DataFrame(summary)
    s.to_csv(RES / "sampling_stability_summary.csv", index=False)
    print(f"\n=== summary ===\n{s.to_string(index=False)}")
    print(f"Saved -> {RES / 'sampling_stability.csv'}\nSaved -> {RES / 'sampling_stability_summary.csv'}")


if __name__ == "__main__":
    main()
