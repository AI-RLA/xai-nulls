"""Pin the sampling-noise counterpart of the seed check (src/sampling_stability.py).

How often does a verdict change between disjoint image samples of the same model? Only the
sampling side is pinned here. The summary's `seed_value` column is recomputed live from
results/seed_verdicts.csv (t43/t44 runs where --seed would have moved the split), so it is
deliberately not asserted.
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ["dataset", "arch", "category", "metric"]


def _per_test() -> pd.DataFrame:
    # keep_default_na: pandas reads the outcome "null" as NaN otherwise
    return pd.read_csv(RESULTS / "sampling_stability.csv", keep_default_na=False)


def _summary() -> pd.Series:
    s = pd.read_csv(RESULTS / "sampling_stability_summary.csv", keep_default_na=False)
    return s.set_index(["category", "statistic"])


def test_faithfulness_blocks_of_100():
    df = _per_test()
    f = df[df.category == "faithfulness"]
    w = f.pivot_table(index=KEY, columns="sample", values="outcome", aggfunc="first")
    assert len(w) == 30
    # BRACOL has 250 images in the n400 files, so no fourth block there
    assert set(f[f.dataset == "bracol"]["sample"]) == {0, 1, 2}
    assert int(f[(f.dataset == "bracol") & (f["sample"] == 2)].n.max()) <= 50
    assert int((w[[0, 1, 2]].nunique(axis=1) == 1).sum()) == 18
    assert f.groupby("sample").passes.sum().astype(int).tolist() == [17, 15, 13, 13]
    assert f.groupby("sample").size().tolist() == [30, 30, 30, 24]
    s = _summary()
    assert s.loc[("faithfulness", "stable_verdict4_blocks012"), "value"] == 16
    assert s.loc[("faithfulness", "pair_agreement_outcome_blocks012"), "note"].startswith("66 of 90")
    assert s.loc[("faithfulness", "pair_agreement_outcome_all_blocks"), "note"].startswith("124 of 162")
    assert s.loc[("faithfulness", "pass_on_one_null_ahead_on_another"), "value"] == 0
    assert s.loc[("faithfulness", "block0_matches_published_n100"), "value"] == 25


def test_localisation_halves():
    df = _per_test()
    loc = df[df.category == "localisation"]
    w = loc.pivot_table(index=KEY, columns="sample", values="outcome", aggfunc="first")
    assert len(w) == 48 and w.notna().all().all()
    assert int((w.nunique(axis=1) == 1).sum()) == 42
    assert loc.groupby("sample").passes.sum().astype(int).tolist() == [13, 13]
    assert loc.groupby("sample").null_wins.sum().astype(int).tolist() == [26, 26]
    s = _summary()
    assert s.loc[("localisation", "stable_outcome_on_seed_test_set"), "value"] == 42
    assert s.loc[("localisation", "stable_outcome_on_seed_test_set"), "n_tests"] == 48
    assert s.loc[("localisation", "stable_verdict4_halves"), "value"] == 38
    # the only samples too small to mean much: BRACOL ViT AL / RMA, 4-5 images per half
    small = loc[loc.n < 10]
    assert set(zip(small.dataset, small.arch, small.metric)) == {
        ("bracol", "vit_b16", "attribution_localisation"), ("bracol", "vit_b16", "relevance_mass_accuracy")}
