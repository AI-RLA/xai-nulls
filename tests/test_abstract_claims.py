"""Pins the counts the paper quotes to results/*.csv.

Checks of the paper's wording read paper sources that are not in this repository and skip after
their CSV asserts.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT / "src"))
import analysis_lib as al  # noqa: E402
from verdict_table import METRICS  # noqa: E402

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8,
         "eighteen": 18}


def _params() -> str:
    """PARAMETERS.md, whitespace-normalised. It holds details the paper does not state, so their
    pins read it."""
    path = ROOT / "PARAMETERS.md"
    if not path.exists():
        pytest.skip("PARAMETERS.md is not part of this checkout")
    return " ".join(path.read_text().split())


def _paper(name: str) -> str:
    """Text of a paper source. The public release leaves paper/ out, so these pins skip there;
    the CSV assertions before the read still run."""
    path = ROOT / "paper" / name
    if not path.exists():
        pytest.skip(f"paper/{name} is not part of this release")
    return path.read_text()


@pytest.fixture(scope="module")
def verdicts() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "metric_verdicts.csv")


@pytest.fixture(scope="module")
def primary(verdicts) -> pd.DataFrame:
    return verdicts[verdicts.primary]


# --------------------------------------------------------------------------------------------
# The paper's headline claims
# --------------------------------------------------------------------------------------------

def test_the_metric_inventory_is_as_stated(primary):
    """Eighteen metrics in six categories: three faithfulness, one robustness, six localisation,
    three complexity, two randomisation and three axiomatic. Each has a verdict on every model it
    applies to."""
    per_category = {}
    for category, _metric, _variants in METRICS:
        per_category[category] = per_category.get(category, 0) + 1
    assert sum(per_category.values()) == 18 and len(per_category) == 6
    # and every one of the eighteen actually has a verdict
    assert primary.metric.nunique() == 18
    assert primary.groupby("metric").size().isin([8, 10]).all(), "8 mask-bearing or all 10 models"


def test_the_null_family_is_the_eight_the_abstract_names():
    """Eight null maps (Fig. 1): a constant map, uniform random noise, a centred Gaussian blob at
    five widths, and the model's mean Grad-CAM map."""
    loc = pd.read_csv(RESULTS / "quantus_localisation.csv")
    nulls = set(loc[loc.is_null.astype(bool)].method)
    assert nulls == {"constant", "random_uniform", "dataset_mean"} | {
        f"centred_gaussian@s{s}" for s in (20, 40, 56, 70, 100)}, nulls


def test_the_constant_map_is_scored_only_where_quantus_lets_it(primary):
    """Quantus refuses a constant map on most metrics, so most rows carry seven null maps, not
    eight; the table says which, and this pins it."""
    eight = set(primary[primary.n_nulls == 8].metric)
    assert eight == {"pointing_game", "attribution_localisation", "top_k_intersection",
                     "relevance_rank_accuracy", "relevance_mass_accuracy", "auc",
                     "completeness", "input_invariance"}, eight
    assert set(primary[primary.metric == "random_logit"].n_nulls) == {7}, (
        "random_logit's primary row keeps the family whole: per-image-seeded noise stands "
        "in for the batch-seeded random_uniform, it is not dropped")


def test_the_design_grid_is_as_stated():
    """Six XAI methods, two architectures and five datasets (Sect. 3, Tab. 1)."""
    methods = {m for ms in al.COMBO_METHODS.values() for m in ms}
    assert methods == {"gradcam", "integrated_gradients", "kernelshap", "lime",
                       "attention_rollout", "vit_gradcam"}
    assert {d for d, _ in al.ALL_COMBOS} == {"plantvillage", "deepweeds", "plantseg", "bracol",
                                            "carrotweeds"}
    assert {a for _, a in al.ALL_COMBOS} == {"resnet50", "vit_b16"}
    text = _paper("manuscript.md")
    assert "We use five public image datasets" in text


def test_robustness_prefers_null_maps(primary):
    """The robustness metric prefers a null map on all ten models."""
    g = primary[primary.metric == "max_sensitivity"]
    assert len(g) == 10 and g.null_wins.all() and not g.passes.any()


def test_a_small_blob_beats_every_real_map_on_complexity(primary):
    """On complexity, the small Gaussian blob scores better than every real saliency map in 27 of
    30 tests."""
    g = primary[primary.category == "complexity"]
    assert int(g.null_wins.sum()) == 27 and len(g) == 30
    assert set(g[g.null_wins].best_null) == {"centred_gaussian@s20"}, "the *small* blob"
    # The three other cells are not passes to be proud of - see verdict_table.NOTES: all three
    # rest on the transformer Grad-CAM, whose empty maps are what scores as "simple".
    odd = g[~g.null_wins]
    assert set(zip(odd.dataset, odd.arch, odd.metric, odd.best_real)) == {
        ("bracol", "vit_b16", "effective_complexity", "vit_gradcam"),
        ("carrotweeds", "vit_b16", "effective_complexity", "vit_gradcam"),
        ("carrotweeds", "vit_b16", "complexity", "vit_gradcam")}
    # Sect. 5.1: two of the three departures are passes, the third is a real map ahead but not
    # separably.
    assert int(g.passes.sum()) == 2
    text = " ".join(_paper("manuscript.md").split())
    assert "the complexity metrics pass only 2 of 30" in text


def test_localisation_is_fooled_by_a_centred_blob(primary):
    """A centred Gaussian blob beats the real saliency maps on localisation: a null map is ahead
    in 27 of 48 shipped tests, a blob in 21 of them."""
    g = primary[primary.category == "localisation"]
    assert (int(g.null_wins.sum()), len(g)) == (27, 48)
    blob = g[g.null_wins & g.best_null.str.startswith("centred_gaussian")]
    assert len(blob) == 21, "a centred blob wins 21 cells; the constant map the other 6"


def test_each_metric_is_fooled_by_a_different_null(primary):
    """Different metrics are fooled by different null maps, so a single null map is not
    enough."""
    winners = set(primary[primary.null_wins].best_null)
    assert winners >= {"centred_gaussian@s20", "centred_gaussian@s100", "constant",
                       "dataset_mean", "random_uniform"}, winners
    fam = pd.read_csv(RESULTS / "admissibility_family_size.csv")
    assert not fam.empty  # the family-size curve behind this claim


def test_randomisation_is_the_exception_and_the_caveat_is_real(verdicts, primary):
    """Randomisation metrics are the exception: every null map scores worst, on all 20 tests.

    Random Logit re-explains one image at a time, so the primary row uses per-image-seeded noise;
    the batch-seeded row is kept for comparison.
    """
    g = primary[primary.category == "randomisation"]
    assert (int(g.passes.sum()), len(g)) == (20, 20) and not g.null_wins.any()
    noise = pd.concat(pd.read_csv(p) for p in
                      (RESULTS / "controls").glob("random_logit_noise_per_image_*.csv"))
    assert len(noise) == 500 and (noise.score - 1.0).abs().max() < 1e-6 and set(noise.method) == {
        "random_uniform@img"}
    whole = verdicts[(verdicts.metric == "random_logit") & (verdicts.variant == "shipped")]
    assert (int(whole.passes.sum()), int(whole.null_wins.sum())) == (4, 4)
    assert set(whole[whole.null_wins].best_null) == {"random_uniform"}


def test_the_correction_sends_every_null_to_zero(verdicts):
    """Under the localisation correction every null map's score drops to zero, and real methods
    stay above it in 45 of 48 tests."""
    g = verdicts[verdicts.variant == "corrected"]
    assert len(g) == 48 and not g.null_wins.any()
    assert int(g.passes.sum()) == 45
    miss = g[~g.passes]
    assert set(zip(miss.dataset, miss.arch, miss.metric, miss.n)) == {
        ("bracol", "vit_b16", "relevance_mass_accuracy", 9),            # n=9: power, not a failure
        ("carrotweeds", "resnet50", "relevance_mass_accuracy", 200),    # KernelSHAP ratio defect, Sect. 6.1
        ("plantseg", "resnet50", "relevance_mass_accuracy", 198)}       # the resampled PlantSeg
    loc = pd.read_csv(RESULTS / "quantus_localisation.csv")
    nul = loc[loc.is_null.astype(bool)]
    outside = nul[nul.delta.abs() > 0.01]
    assert set(outside.metric) <= {"pointing_game"} and set(outside.method) <= {"random_uniform"}
    assert ((outside.ci_lo <= 0) & (outside.ci_hi >= 0)).all(), "binary metric: CI covers zero"


def test_the_correction_table_per_metric(verdicts):
    """Tab. 2: each localisation metric as shipped and corrected, eight tests each.

    Every metric reaches at least 5 of 8 once corrected, whichever null had beaten it. The
    caption: the constant map is ahead in 6 of 8 shipped Pointing Game tests; without it the
    Pointing Game passes 4 of 8 as shipped, and the wide blob still wins on both PlantVillage
    models and the CarrotWeeds ViT-B/16, so the constant map is not the whole story."""
    loc = verdicts[verdicts.category == "localisation"]
    got = {(m, v): (int(g.passes.sum()), int(g.null_wins.sum()), len(g))
           for (m, v), g in loc[loc.variant.isin(["shipped", "corrected"])].groupby(["metric", "variant"])}
    assert got == {
        ("pointing_game", "shipped"): (0, 8, 8), ("pointing_game", "corrected"): (8, 0, 8),
        ("attribution_localisation", "shipped"): (1, 6, 8),
        ("attribution_localisation", "corrected"): (8, 0, 8),
        ("relevance_mass_accuracy", "shipped"): (2, 2, 8),
        ("relevance_mass_accuracy", "corrected"): (5, 0, 8),
        ("auc", "shipped"): (3, 4, 8), ("auc", "corrected"): (8, 0, 8),
        ("top_k_intersection", "shipped"): (3, 5, 8), ("top_k_intersection", "corrected"): (8, 0, 8),
        ("relevance_rank_accuracy", "shipped"): (4, 2, 8),
        ("relevance_rank_accuracy", "corrected"): (8, 0, 8)}, got
    pg = loc[(loc.metric == "pointing_game") & (loc.variant == "shipped_excl_constant")]
    assert (int(pg.passes.sum()), len(pg)) == (4, 8)
    wins = pg[pg.null_wins]
    assert set(zip(wins.dataset, wins.arch)) == {("plantvillage", "resnet50"), ("plantvillage", "vit_b16"),
                                                  ("carrotweeds", "vit_b16")}
    assert set(wins.best_null) == {"centred_gaussian@s100"}
    shipped = loc[(loc.metric == "pointing_game") & (loc.variant == "shipped")]
    assert int((shipped.null_wins & (shipped.best_null == "constant")).sum()) == 6
    text = _paper("manuscript.md")
    assert "**Tab. 2:**" in text and "| All | 13 / 48 | 27 | 45 / 48 | 16 / 48 | 23 |" in text
    # the caption no longer gives the numbers; PARAMETERS.md does, and Sect. 6.1 names the 6
    assert "constant map\nis ahead in 6 of the 8 shipped tests" not in text
    assert ("On the Pointing Game, the constant map is ahead in 6 of the 8 shipped tests; without the "
            "constant map, 4 of the 8 pass.") in _params()


def test_image_only_nulls_decide_localisation_by_annotation(verdicts):
    """Sect. 6.3 and the last columns of Tab. 2. The correction zeroes every image-independent
    null, so the corrected test alone only asks "above zero". With maps computed from the image
    but not the model in the family, the best XAI method passes 16 of 48. Which way a cell goes
    follows the annotation: where it is the whole leaf (PlantVillage) the vegetation index wins
    every cell with an interval that excludes zero; where it is the symptom, the edge map is the
    competitor and the two symptom datasets are the ones that mostly pass."""
    c = verdicts[(verdicts.category == "localisation") & (verdicts.variant == "corrected_content")]
    assert (len(c), int(c.passes.sum()), int(c.null_wins.sum())) == (48, 16, 23)
    by = c.groupby("dataset").passes.agg(["sum", "size"])
    assert by.loc[["plantvillage", "plantseg", "bracol", "carrotweeds"]].values.tolist() == [
        [0, 12], [7, 12], [9, 12], [0, 12]]
    pv = c[c.dataset == "plantvillage"]
    assert set(pv.best_null) == {"excess_green"} and (pv.ci_hi < 0).all()
    # CarrotWeeds: the whole-plant box on bare soil goes the way of the whole-leaf mask on a
    # backdrop - the vegetation index is the binding competitor in every cell, separably in all
    # but the two Relevance Mass Accuracy cells (KernelSHAP ratio defect, Sect. 6.1).
    cw = c[c.dataset == "carrotweeds"]
    assert set(cw.best_null) == {"excess_green", "excess_green@bl7"}
    assert set(cw[~cw.null_wins].metric) == {"relevance_mass_accuracy"}
    assert "random_model" not in set(c.best_null)
    per_metric = {m: (int(g.passes.sum()), int(g.null_wins.sum())) for m, g in c.groupby("metric")}
    assert per_metric == {"pointing_game": (3, 4), "attribution_localisation": (4, 4),
                          "relevance_mass_accuracy": (2, 2), "auc": (2, 5),
                          "top_k_intersection": (3, 4), "relevance_rank_accuracy": (2, 4)}, per_metric
    text = " ".join(_paper("manuscript.md").split())
    # the 48 split three ways: 16 passes, 23 image-only or null leads, 9 neither
    assert int(len(c) - c.passes.sum() - c.null_wins.sum()) == 9
    assert ("the metrics pass 16 of the 48 corrected tests, as the last two columns of Tab. 2 show."
            ) in text
    # on BRACOL an edge map is the strongest competitor in every corrected test
    assert set(c[c.dataset == "bracol"].best_null) <= {"sobel", "sobel@bl7"}
    assert "On BRACOL, an edge map is the strongest competitor in every test" in text
    assert ("the metrics pass 7 of 12 tests on PlantSeg and 9 of 12 on BRACOL. On BRACOL, an edge map"
            ) in text


# --------------------------------------------------------------------------------------------
# Counts the paper quotes
# --------------------------------------------------------------------------------------------

def test_verdict_counts_per_category(primary):
    got = {c: (int(g.passes.sum()), int(g.null_wins.sum()), len(g))
           for c, g in primary.groupby("category")}
    assert got == {"faithfulness": (18, 5, 30), "robustness": (0, 10, 10),
                   "localisation": (13, 27, 48), "complexity": (2, 27, 30),
                   "randomisation": (20, 0, 20), "axiomatic": (18, 10, 30)}, got


# Sect. 4.3: metrics whose null-map verdict follows from the definition. An
# image-independent map is perfectly robust/invariant and can take any shape (complexity reads
# nothing else); it cannot react to the model (randomisation) or sum to the output (completeness,
# which Integrated Gradients satisfies by construction). Everything else is open.
FIXED = {"max_sensitivity": "null_wins", "input_invariance": "null_wins", "sparseness": "null_wins",
         "complexity": "null_wins", "effective_complexity": "null_wins",
         "mprt": "null_loses", "random_logit": "null_loses", "completeness": "null_loses"}


def test_open_and_fixed_tests(primary):
    """The paper's '31 of 78' and '77 of 80': the open tests that pass, and the predetermined
    tests whose verdict comes out as the definition predicts."""
    fixed = primary[primary.metric.isin(FIXED)]
    expect = fixed.metric.map(FIXED)
    as_predicted = ((expect == "null_wins") & fixed.null_wins) | ((expect == "null_loses") & fixed.passes)
    assert (len(fixed), int((expect == "null_wins").sum()), int(as_predicted.sum())) == (80, 50, 77)
    odd = fixed[~as_predicted]
    assert {(r.metric, r.dataset, r.arch) for r in odd.itertuples()} == {
        ("effective_complexity", "bracol", "vit_b16"),
        ("effective_complexity", "carrotweeds", "vit_b16"),
        ("complexity", "carrotweeds", "vit_b16")}
    assert (completeness := fixed[fixed.metric == "completeness"]).best_real.eq(
        "integrated_gradients").all(), completeness.best_real
    open_ = primary[~primary.metric.isin(FIXED) & (primary.metric != "non_sensitivity")]
    assert set(open_.category) == {"faithfulness", "localisation"}
    assert (int(open_.passes.sum()), int(open_.null_wins.sum()), len(open_)) == (31, 32, 78)
    text = " ".join(_paper("manuscript.md").split())
    assert "only 31 of 78 tests" in text and "only 31 of 78 open tests" in text
    # 31 = 18 of 30 on faithfulness + 13 of 48 on localisation
    cat = open_.groupby("category").agg(n=("passes", "size"), p=("passes", "sum"))
    assert cat.to_dict("index") == {"faithfulness": {"n": 30, "p": 18}, "localisation": {"n": 48, "p": 13}}
    # "the best real saliency map", because the test compares the best XAI method with the best
    # null map
    assert ("For the other nine, the best real saliency map beats every null map in only 31 of 78 "
            "tests.") in text
    assert "of nine metrics, are *open* and carry the empirical result, 30 on faithfulness and 48 on localisation" in text
    # the 32 null leads and 15 undecided tests are shown in Fig. 3
    assert "Of these, 31 are passed: 18 on faithfulness and 13 on localisation." in text
    assert int(len(open_) - open_.passes.sum() - open_.null_wins.sum()) == 15
    assert ("only 31 of 78 tests. It does so in 13 of 48 tests on localisation, and in 18 of 30 on "
            "faithfulness") in text
    # the definition is in Sect. 4.3; Fig. 4 marks the expected verdicts
    assert "We call their tests *predetermined*" in text
    assert "Fig. 4 marks the expected verdict of these 80 tests." in text
    assert "Twelve metrics on ten models and six localisation metrics on eight give 168 tests" in text
    # nine open metrics; the two n = 9 BRACOL ViT-B/16 tests are one pass and one
    # real-ahead-not-separable, so without them 30 of 76.
    assert open_.metric.nunique() == 9 and "The remaining 78 tests, of nine metrics, are *open*" in text
    tiny = open_[open_.n < 10]
    assert (len(tiny), int(tiny.passes.sum()), int(tiny.null_wins.sum())) == (2, 1, 0)


def test_methods_passing_per_test(primary):
    """A fooled metric's score is no evidence that a map explains the model.
    The evidence that bears on ranking: each method through the gate alone
    (src/method_comparison.py). A ranking orders explanations only where two or more pass. The
    best-ranked method passes in exactly the paper's 31; any method passes in 33, because on two
    Relevance Mass Accuracy tests a method with a lower mean but a tighter interval passes."""
    m = pd.read_csv(RESULTS / "method_comparison_cells.csv")
    o = m[(m.variant == "primary") & ~m.metric.isin(FIXED) & (m.metric != "non_sensitivity")]
    key = ["dataset", "arch", "metric"]
    passing = o.assign(p=o.passes_null & ~o.artefact).groupby(key).p.sum()
    best = o.assign(b=o.is_best & o.passes_null).groupby(key).b.any()
    assert len(passing) == 78
    open_ = primary[~primary.metric.isin(FIXED) & (primary.metric != "non_sensitivity")]
    assert set(best[best].index) == set(open_[open_.passes].set_index(key).index)
    assert (int(best.sum()), int((passing >= 1).sum()), int((passing >= 2).sum())) == (31, 33, 12)
    cat = o.groupby(key).category.first()
    assert {c: int((passing[cat == c] >= 2).sum()) for c in ("faithfulness", "localisation")} == {
        "faithfulness": 2, "localisation": 10}
    # The two tests where only a lower-ranked method passes are both Relevance Mass Accuracy, a
    # by-product of picking the heavy-tailed signed scores by mean.
    any_not_best = (passing >= 1) & ~best
    assert set(any_not_best[any_not_best].index.get_level_values("metric")) == {
        "relevance_mass_accuracy"} and int(any_not_best.sum()) == 2
    # each XAI method through the gate alone
    per = (o.groupby(["category", "arch", "method"])
           .agg(n=("passes_null", "size"), p=("passes_null", "sum"), a=("null_ahead", "sum")))
    faith = per.loc["faithfulness"]
    assert int(faith.loc[("vit_b16", "integrated_gradients"), "p"]) == 10
    others = faith.drop(("vit_b16", "integrated_gradients"))
    assert int(others.p.max()) == 4 and (others.a > others.n / 2).all()
    assert (per.loc["localisation"].n == 24).all() and int(per.loc["localisation"].p.max()) == 8


def test_passing_the_null_test_is_necessary_not_sufficient(primary):
    """Non-Sensitivity passes 8 of 10 while reading one corner pixel (Sect. 5.1). Any sentence
    that counts passes has to exclude it, and the axiomatic 18 is 10 + these 8."""
    g = primary[primary.metric == "non_sensitivity"]
    assert int(g.passes.sum()) == 8
    summary = pd.read_csv(RESULTS / "metric_verdicts_summary.csv")
    note = summary[(summary.metric == "non_sensitivity") & summary.primary].note.iloc[0]
    assert "SPURIOUS" in note


def test_relevance_rank_accuracy_is_beaten_only_on_carrotweeds(primary):
    """No null map beats it on the six models of the three disease datasets. On CarrotWeeds,
    where the box is centred by construction, the widest blob beats it on both models. It clears
    4 of 8: the two ViT cells on PlantVillage and PlantSeg have a CI reaching zero."""
    g = primary[primary.metric == "relevance_rank_accuracy"]
    assert int(g.passes.sum()) == 4
    assert set(zip(g[g.null_wins].dataset, g[g.null_wins].arch)) == {
        ("carrotweeds", "resnet50"), ("carrotweeds", "vit_b16")}
    assert set(g[g.null_wins].best_null) == {"centred_gaussian@s100"}
    assert set(zip(g[~g.passes].dataset, g[~g.passes].arch)) == {
        ("plantvillage", "vit_b16"), ("plantseg", "vit_b16"),
        ("carrotweeds", "resnet50"), ("carrotweeds", "vit_b16")}


def test_admissibility_counts_behind_the_faithfulness_rows():
    adm = pd.read_csv(RESULTS / "metric_admissibility.csv")
    assert (int(adm.admissible.sum()), len(adm)) == (18, 50)
    assert set(adm.n_nulls) == {7} and set(adm.n) == {100}
    for metric in ("max_sensitivity", "sparseness"):
        assert not adm[adm.metric == metric].admissible.any()
    pv_vit = adm[(adm.dataset == "plantvillage") & (adm.arch == "vit_b16")]
    assert not pv_vit.admissible.any(), "no admissible metric here - quote no ranking from it"


def test_null_wins_track_annotation_size():
    """Null-map wins follow the annotation's size and position (Sect. 6.1), counted as best null >=
    best real on the mean, over every scored arm, the constant map included."""
    df = pd.read_csv(RESULTS / "quantus_localisation.csv")
    by_corpus = {}
    for (dataset, _arch, _metric), g in df.groupby(["dataset", "arch", "metric"]):
        real, null = g[~g.is_null.astype(bool)].raw, g[g.is_null.astype(bool)].raw
        by_corpus[dataset] = by_corpus.get(dataset, 0) + bool(null.max() >= real.max())
    assert by_corpus == {"bracol": 2, "plantseg": 6, "plantvillage": 9, "carrotweeds": 10}, by_corpus
    # Sect. 6.1 attributes the gradient to the blob only: the constant map's Pointing
    # Game wins (PlantSeg x2, BRACOL x2, CarrotWeeds x2) do not depend on annotation size.
    v = pd.read_csv(RESULTS / "metric_verdicts.csv")
    v = v[(v.category == "localisation") & (v.variant == "shipped") & v.null_wins]
    blob = v[v.best_null.str.startswith("centred_gaussian")].groupby("dataset").size().to_dict()
    assert blob == {"plantvillage": 9, "plantseg": 4, "carrotweeds": 8}, blob
    assert v[~v.best_null.str.startswith("centred_gaussian")].best_null.eq("constant").all()
    text = " ".join(_paper("manuscript.md").split())
    assert ("On PlantVillage, the annotated leaf covers 60% of the image, and a blob is ahead in 9 of 12 "
            "tests. On PlantSeg, at 27%, a blob is ahead in 4 of 12. On BRACOL, at 3%, it is ahead in "
            "none") in text
    # CarrotWeeds covers about as much as PlantSeg (0.31 vs 0.27) but is centred by
    # construction, and the blob wins 8 of 12 there - size and centring are separate factors
    # (Sect. 6.1).
    assert "blob is ahead in 8 of 12 tests there" in text
    frac = df.groupby("dataset").mask_fraction.mean()
    assert frac["bracol"] < frac["plantseg"] < frac["carrotweeds"] < frac["plantvillage"]
    assert blob["carrotweeds"] > blob["plantseg"], "centring, not only coverage"


def test_the_localisation_subgrid_is_not_overstated():
    """The correction covers the eight mask-bearing models only; DeepWeeds has no annotations."""
    loc = pd.read_csv(RESULTS / "prior_corrected_localisation.csv")
    assert loc.groupby(["dataset", "arch"]).ngroups == 8
    assert "deepweeds" not in set(loc.dataset)
    assert int(loc[loc.is_null.astype(bool)].shape[0]) == 64, "8 nulls x 8 models"


def test_every_model_has_three_seeds():
    """Seeds 43 and 44 exist for all ten models (Sect. 5.3). The null-map test on them is
    results/seed_verdicts.csv (src/seed_verdicts.py)."""
    seeded = {(d, a) for d, a in al.ALL_COMBOS
              if all((RESULTS / f"train_{d}_{a}_s{s}.json").exists() for s in (43, 44))}
    assert seeded == set(al.ALL_COMBOS), set(al.ALL_COMBOS) - seeded
    # Where --seed moved the split, the seed check uses runs trained on the main split.
    import json
    for d, a in al.ALL_COMBOS:
        if d in ("plantvillage", "deepweeds", "bracol"):
            for s in (43, 44):
                log = json.loads((RESULTS / f"train_{d}_{a}_t{s}.json").read_text())
                assert log["args"]["seed"] == s and log["args"]["split_seed"] == 42, (d, a, s)
                assert log["completed"], (d, a, s)
    sv = pd.read_csv(RESULTS / "seed_verdicts.csv")
    assert set(sv.seed) == {"s42", "s43", "s44"}
    assert set(zip(sv.dataset, sv.arch)) == set(al.ALL_COMBOS)


def test_the_blob_wins_on_carrotweeds_because_the_plant_is_centred():
    """Sect. 6.1: on the 30% of CarrotWeeds chips that build_carrotweeds.py shifted inwards at the
    photograph's edge, the plant is off-centre, and a blob leads in 2 of the 12 shipped
    localisation tests; on the centred chips it leads in 10 (src/threats_checks.py)."""
    cw = pd.read_csv(RESULTS / "threats_cw_shifted.csv")
    s = cw[cw.variant == "shipped"]
    blob = s.null_wins & s.best_null.str.startswith("centred_gaussian")
    by = blob.groupby(s.subset).sum().astype(int).to_dict()
    assert by == {"shifted": 2, "centred": 10, "all": 8}, by
    manifest = pd.read_csv(RESULTS / "carrotweeds_manifest.csv")
    t = manifest[manifest.split == "test"]
    assert round(((t.shift_x != 0) | (t.shift_y != 0)).mean(), 2) == 0.30
    assert s[s.subset == "shifted"].n.max() == 61
    text = _paper("manuscript.md")
    assert "a blob is ahead in 2 of 12 tests, against 10 of 12 on the centred ones" in text


def test_multiplicity_keeps_most_passes():
    """Sect. 4.3: the interval is the criterion and no correction is applied to it. Pins what a
    Holm and a Benjamini-Hochberg correction of the sign-flip p-values over the 78 open tests
    would keep (src/threats_checks.py), for the passes and the separable null leads alike."""
    m = pd.read_csv(RESULTS / "threats_multiplicity.csv")
    assert len(m) == 78 and int(m.passes.sum()) == 31
    assert (int(m.pass_holm.sum()), int(m.pass_bh.sum())) == (21, 28)
    assert (m.p_holm >= m.p_bh).all() and (m.p_bh >= m.signflip_p).all()
    # the adjustment on both sides: the separable null leads as well as the passes
    assert int(m.nullwin_separable.sum()) == 19
    assert (int(m.nullwin_sep_holm.sum()), int(m.nullwin_sep_bh.sum())) == (13, 18)
    text = _paper("manuscript.md")
    # rows of the robustness table (data comment in the paper source)
    assert "| Holm adjustment | 21 | 32 | 13 | 10 |" in text
    assert "| Benjamini–Hochberg adjustment | 28 | 32 | 18 | 3 |" in text


def test_the_null_map_ahead_on_faithfulness_is_never_a_blob(primary):
    """No blob is ahead on any faithfulness test: all five null leads are on ResNet50 models,
    three the mean Grad-CAM map and two noise, and on the PlantVillage ViT-B/16 the real map is
    ahead in all three tests but never separably."""
    f = primary[primary.category == "faithfulness"]
    ahead = f[f.null_wins]
    assert len(ahead) == 5 and set(ahead.arch) == {"resnet50"}
    assert ahead.best_null.value_counts().to_dict() == {"dataset_mean": 3, "random_uniform": 2}
    pv_vit = f[(f.dataset == "plantvillage") & (f.arch == "vit_b16")]
    assert len(pv_vit) == 3 and not pv_vit.passes.any() and not pv_vit.null_wins.any()
    text = " ".join(_paper("manuscript.md").split())
    assert ("the null map ahead is the mean Grad-CAM map in three tests and noise in two, never a blob"
            in text)
    # passes by architecture on the main seed; the further seeds are pinned in
    # test_seed_and_sample_size_checks.
    assert f.groupby("arch").passes.sum().astype(int).to_dict() == {"resnet50": 7, "vit_b16": 11}


def test_seed_and_sample_size_checks():
    """Sect. 5.3: the null-map test on seeds 43 and 44 of every model (src/seed_verdicts.py), on
    disjoint image samples of the same model (src/sampling_stability.py, pinned in
    tests/test_sampling_stability.py) and at n = 400 (src/sample_size_verdicts.py).

    For PlantVillage, DeepWeeds and BRACOL the further seeds are the t43/t44 runs trained on the
    seed-42 split (column `tag`)."""
    # keep_default_na: pandas reads the outcome "null" as NaN otherwise, and nunique() then calls
    # every test that a null map leads on all three seeds unstable.
    sv = pd.read_csv(RESULTS / "seed_verdicts.csv", keep_default_na=False)
    assert set(sv.seed) == {"s42", "s43", "s44"} and set(sv.outcome) == {"pass", "null", "real"}
    further = sv[sv.seed != "s42"]
    moved = further.dataset.isin(["plantvillage", "deepweeds", "bracol"])
    assert (further[moved].tag.str[0] == "t").all() and (further[~moved].tag.str[0] == "s").all()
    key = ["dataset", "arch", "category", "metric", "variant"]
    open_ = sv[(sv.category == "faithfulness") | (sv.variant == "shipped")]
    per_test = open_.groupby(key).outcome.agg(["nunique", "size"])
    assert len(per_test) == 78 and (per_test["size"] == 3).all()
    faith = per_test.xs("faithfulness", level="category")
    assert len(faith) == 30 and int((faith["nunique"] == 1).sum()) == 12
    loc = per_test.xs("localisation", level="category")
    assert len(loc) == 48 and int((loc["nunique"] == 1).sum()) == 37
    assert open_.groupby("seed").passes.sum().astype(int).to_dict() == {"s42": 31, "s43": 27, "s44": 32}
    # the architecture on every seed: passes do not follow it reliably, null leads do
    f = open_[open_.category == "faithfulness"]
    by = f.groupby(["seed", "arch"]).passes.sum().astype(int).to_dict()
    assert by == {("s42", "resnet50"): 7, ("s42", "vit_b16"): 11, ("s43", "resnet50"): 2,
                  ("s43", "vit_b16"): 10, ("s44", "resnet50"): 9, ("s44", "vit_b16"): 9}, by
    lead = f[f.outcome == "null"]
    assert (lead.seed == "s42").sum() == 5 and set(lead[lead.seed == "s42"].arch) == {"resnet50"}
    lf = lead[lead.seed != "s42"]
    assert len(lf) == 12 and int((lf.arch == "resnet50").sum()) == 11
    # the seed-42-only statements, scoped to the main seed
    blob = lead[lead.best_null.str.startswith("centred_gaussian")]
    assert set(zip(blob.dataset, blob.arch, blob.metric, blob.seed)) == {
        ("plantseg", "resnet50", "faithfulness_correlation", "s43"),
        ("plantseg", "resnet50", "faithfulness_correlation", "s44"),
        ("plantvillage", "resnet50", "faithfulness_correlation", "s44")}
    rra = open_[(open_.metric == "relevance_rank_accuracy") & (open_.outcome == "null")
                & open_.dataset.isin(["plantvillage", "bracol", "plantseg"])]
    assert set(zip(rra.dataset, rra.arch, rra.seed)) == {
        ("plantvillage", "vit_b16", "s43"), ("plantvillage", "vit_b16", "s44"),
        ("plantseg", "vit_b16", "s44")}
    assert (rra.ci_hi > 0).all()  # never separably
    # disjoint image samples of the same model
    ss = pd.read_csv(RESULTS / "sampling_stability.csv", keep_default_na=False)
    ss = ss[(ss.category == "localisation") | (ss["sample"] <= 2)]
    stable = ss.groupby(["dataset", "arch", "category", "metric"]).outcome.nunique() == 1
    st = stable.groupby(level="category").sum().astype(int).to_dict()
    assert st == {"faithfulness": 18, "localisation": 42}, st
    cl = stable[stable.index.get_level_values("dataset").isin(["plantseg", "carrotweeds"])]
    assert cl.groupby(level="category").sum().astype(int).to_dict() == {"faithfulness": 9,
                                                                        "localisation": 23}
    n4 = pd.read_csv(RESULTS / "metric_verdicts_n400.csv")
    assert len(n4) == 30 and (int(n4.passes_100.sum()), int(n4.passes.sum())) == (18, 19)
    assert int(((n4.passes != n4.passes_100) | (n4.null_wins != n4.null_wins_100)).sum()) == 5
    assert set(n4[n4.dataset == "bracol"].n) == {250}
    text = " ".join(_paper("manuscript.md").split())
    # "up to 100": the third BRACOL sample has 50 images
    # Sect. 5.3 gives the seed counts, PARAMETERS.md all four
    assert ("Only 12 of the 30 faithfulness tests keep their verdict on two further seeds per model, "
            "trained on the same split as the main one. Of the 48 localisation tests, 37 keep it.") in text
    assert ("18 of 30 faithfulness tests keep their verdict on three disjoint samples of up to 100 "
            "images, and 42 of 48 localisation tests on two halves of their images. Across the seeds 42, "
            "43 and 44, which Sect. 5.3 reports, 12 of 30 and 37 of 48 keep it.") in _params()
    # the per-seed passes 31 / 27 / 32 (asserted above) are summarised by the seed-and-image
    # bootstrap, test_seed_and_image_bootstrap
    assert ("On the main seed, the null map ahead is the mean Grad-CAM map in three tests and noise in two, "
            "never a blob") in text


def test_model_quality_is_reported_on_the_test_split_and_beats_the_trivial_floor():
    """The models being explained have to be worth explaining (src/evaluate_models.py).

    DeepWeeds is 52% one class, so top-1 accuracy alone flatters it; the paper quotes
    balanced accuracy on the held-out test split. The two weak spots are pinned because the
    paper has to name them: BRACOL/ResNet50's worst class (recall 0.40 on a 254-image test
    split) and PlantSeg/ViT-B/16 (balanced accuracy 0.80).
    """
    q = pd.read_csv(RESULTS / "model_quality.csv")
    test = q[(q.split == "test") & (q.seed == 42)].set_index(["dataset", "arch"])
    assert len(test) == 10
    # Two different floors: the majority-class rate is what plain accuracy gets for free, 1/k is
    # what balanced accuracy gets for free.
    assert round((test.accuracy - test.majority_class_rate).min(), 2) == 0.41
    assert round((test.balanced_accuracy - 1 / test.n_classes).min(), 2) == 0.62
    assert test.loc[("deepweeds", "resnet50"), "majority_class_rate"] > 0.5
    got = test.balanced_accuracy.round(2).to_dict()
    assert got == {("bracol", "resnet50"): 0.82, ("bracol", "vit_b16"): 0.85,
                   ("carrotweeds", "resnet50"): 0.89, ("carrotweeds", "vit_b16"): 0.86,
                   ("deepweeds", "resnet50"): 0.92, ("deepweeds", "vit_b16"): 0.91,
                   ("plantseg", "resnet50"): 0.87, ("plantseg", "vit_b16"): 0.80,
                   ("plantvillage", "resnet50"): 1.0, ("plantvillage", "vit_b16"): 1.0}, got
    assert test.loc[("bracol", "resnet50"), "min_class_recall"] == 0.4
    # The weak spot the paper names on CarrotWeeds is grasses (recall 0.73-0.77).
    pc = pd.read_csv(RESULTS / "model_quality_per_class.csv")
    grass = pc[(pc.dataset == "carrotweeds") & (pc.split == "test") & (pc["class"] == "grasses")]
    assert len(grass) == 2 and grass.recall.min() > 0.72 and grass.recall.max() < 0.78
    assert test.loc[("carrotweeds", "resnet50"), "majority_class_rate"].round(2) == 0.41
    # Tab. 1 gives accuracy / balanced accuracy at three decimals in every row. The CSV holds four
    # digits, and three of its values are ties there (0.9975, 0.9375, 0.9175), so the table is
    # rounded from the unrounded values and compared here with the CSV's own rounding error
    # allowed for.
    tab1 = {("plantvillage", "resnet50"): (0.998, 0.995), ("plantvillage", "vit_b16"): (0.998, 0.997),
            ("carrotweeds", "resnet50"): (0.951, 0.885), ("carrotweeds", "vit_b16"): (0.937, 0.861),
            ("plantseg", "resnet50"): (0.882, 0.870), ("plantseg", "vit_b16"): (0.812, 0.804),
            ("bracol", "resnet50"): (0.870, 0.820), ("bracol", "vit_b16"): (0.874, 0.850),
            ("deepweeds", "resnet50"): (0.941, 0.917), ("deepweeds", "vit_b16"): (0.930, 0.909)}
    for key, (acc, bal) in tab1.items():
        assert abs(test.loc[key, "accuracy"] - acc) <= 0.00055, (key, acc)
        assert abs(test.loc[key, "balanced_accuracy"] - bal) <= 0.00055, (key, bal)
    pc42 = pc[(pc.split == "test") & (pc.seed == 42)]
    dw = pc42[(pc42.dataset == "deepweeds") & (pc42.arch == "resnet50")]
    assert len(dw) == 9 and round(float(dw.recall.mean()), 3) == 0.917
    assert round(2309 / 2463, 4) == 0.9375 and round(2309 / 2463, 3) == 0.937
    text = _paper("manuscript.md")
    for d in ("plantvillage", "carrotweeds", "plantseg", "bracol", "deepweeds"):
        r, v = tab1[(d, "resnet50")], tab1[(d, "vit_b16")]
        assert f"| {r[0]:.3f} / {r[1]:.3f} | {v[0]:.3f} / {v[1]:.3f} |" in text, d


def test_four_metrics_are_unusable_as_shipped():
    """Four metrics are unusable as shipped: Completeness, Non-Sensitivity, Input Invariance and
    MPRT. A metric is unusable as shipped iff its primary row is a repair, or its note says its
    pass is spurious."""
    s = pd.read_csv(RESULTS / "metric_verdicts_summary.csv")
    prim = s[s.primary]
    unusable = set(prim[prim.variant.str.startswith("repaired")].metric) | set(
        prim[prim.note.fillna("").str.contains("SPURIOUS")].metric)
    assert unusable == {"completeness", "input_invariance", "mprt", "non_sensitivity"}, unusable


def test_our_two_vit_explainers_match_independent_implementations():
    """Attention Rollout and ViT-Grad-CAM are this project's code; src/validate_vit_explainers.py
    checks them against pytorch-grad-cam 1.5.4 and timm's own attention weights. The all-zero
    ViT-Grad-CAM maps are reproduced image for image by the reference, which is what lets the
    paper call them a property of the recipe."""
    r = pd.read_csv(RESULTS / "reference_validation.csv")
    assert len(r) == 25 and r.passes.all()
    raw = r[r.check.str.contains("max |diff|", regex=False)]
    assert raw[raw.method == "vit_gradcam"].worst.max() < 2e-5
    assert raw[raw.method == "attention_rollout"].worst.max() < 2e-6
    zeros = r[r.check.str.startswith("all-zero")].set_index("dataset").check
    assert "ours 36, reference 36, both 36" in zeros["bracol"]
    assert "ours 25, reference 25, both 25" in zeros["carrotweeds"], "25 of 48 maps empty"


def test_repeat_averaging_moves_two_verdicts_towards_passing_and_reverses_none():
    """Three of the five metrics checked here (the three faithfulness metrics, Max-Sensitivity and
    Sparseness) are stochastic; the gate on k = 3
    averaged draws changes three of fifty verdicts: two not-separable -> pass, and one marginal
    pass -> not-separable on the CarrotWeeds ResNet50, which the strict gate removes as well. No
    null win is reversed."""
    r = pd.read_csv(RESULTS / "metric_verdicts_repeats.csv")
    assert len(r) == 50 and set(r.k) == {3}
    assert (int(r.published_passes.sum()), int(r.avg_passes.sum())) == (18, 19)
    ch = r[r.verdict_changed]
    assert set(zip(ch.dataset, ch.arch, ch.metric)) == {
        ("plantvillage", "vit_b16", "monotonicity"),
        ("deepweeds", "vit_b16", "faithfulness_correlation"),
        ("carrotweeds", "resnet50", "faithfulness_correlation")}
    lost = r[r.published_passes & ~r.avg_passes]
    assert set(zip(lost.dataset, lost.arch, lost.metric)) == {
        ("carrotweeds", "resnet50", "faithfulness_correlation")}
    assert not lost.avg_null_wins.any(), "the lost pass became 'not separable', not a null win"
    assert not r[r.verdict_changed].avg_null_wins.any(), "no null-map win reversed or created"
    assert not r[r.metric.isin(["max_sensitivity", "sparseness"])].avg_passes.any()
    nz = pd.read_csv(RESULTS / "metric_noise.csv").groupby("metric").ratio.median()
    assert 0.9 < nz["faithfulness_correlation"] < 1.3
    assert nz["pixel_flipping"] == 0 and nz["sparseness"] == 0


def test_the_repaired_vit_gradcam_changes_two_verdicts_and_no_count(primary, verdicts):
    """BRACOL/ViT-B/16 re-decided with vit_gradcam_nodc (the transformer Grad-CAM without
    rectification) in vit_gradcam's place. Exactly two primary verdicts move, one each way, both
    because of the empty maps - so the count is the same whichever Grad-CAM the table is built
    from. On the CarrotWeeds ViT-B/16 (25 of 48 empty maps) one verdict moves, the Effective
    Complexity pass the empty maps had produced, so there the count moves by one."""
    s = pd.read_csv(RESULTS / "metric_verdicts_nodc.csv")
    assert {(d, a) for d, a in zip(s.dataset, s.arch)} == {("bracol", "vit_b16"), ("carrotweeds", "vit_b16")}
    key = ["dataset", "arch", "metric", "variant"]
    pub = verdicts[(verdicts.arch == "vit_b16") & verdicts.dataset.isin(["bracol", "carrotweeds"])]
    # The image-only-map variants are not re-decided by the swap (they have their own arm set).
    pub = pub[~pub.variant.str.endswith("_content")]
    m = pub.merge(s, on=key, suffixes=("_pub", "_nodc"))
    assert len(m) == len(s) == len(pub)
    prim = m[m.primary_pub]
    assert len(prim) == 36
    moved = prim[prim.passes_pub != prim.passes_nodc].set_index(["dataset", "metric"])
    assert set(moved.index) == {("bracol", "effective_complexity"), ("bracol", "relevance_mass_accuracy"),
                                ("carrotweeds", "effective_complexity")}
    for d in ("bracol", "carrotweeds"):
        ec = moved.loc[(d, "effective_complexity")]
        assert ec.passes_pub and ec.null_wins_nodc and ec.best_null_nodc == "centred_gaussian@s20"
    assert (moved.loc[("bracol", "relevance_mass_accuracy"), ["n_pub", "n_nodc"]] == [9, 44]).all()
    b, c = prim[prim.dataset == "bracol"], prim[prim.dataset == "carrotweeds"]
    assert int(b.passes_pub.sum()) == int(b.passes_nodc.sum())
    assert int(c.passes_pub.sum()) == int(c.passes_nodc.sum()) + 1
    # Without rectification the complexity family fails everywhere (the carrotweeds "neither"
    # Complexity cell becomes a blob win), and the MPRT pass stops resting on eight images.
    cx = c[c.metric == "complexity"].iloc[0]
    assert not cx.null_wins_pub and cx.null_wins_nodc and cx.best_real_nodc == "integrated_gradients"
    assert (c[c.metric == "mprt"].iloc[0][["n_pub", "n_nodc"]] == [8, 50]).all()
    assert c[c.metric == "mprt"].iloc[0].passes_nodc

    # Sect. 6.2: the corrected Relevance Mass Accuracy passes once the empty maps stop costing it images.
    rma = m[(m.dataset == "bracol") & (m.metric == "relevance_mass_accuracy") & (m.variant == "corrected")].iloc[0]
    assert not rma.passes_pub and rma.passes_nodc
    # The swap changes one arm: where vit_gradcam never won, nothing may move at all.
    same = prim[(prim.best_real_pub == prim.best_real_nodc) & (prim.n_pub == prim.n_nodc)]
    assert (same.margin_pub == same.margin_nodc).all()
    assert int(primary.passes.sum()) == 71, "the swap must not have rewritten the published table"


def test_the_transformer_gradcam_decides_no_open_pass(primary):
    """What the often empty transformer Grad-CAM map does to the open verdicts. On the two
    ViT-B/16 models where it is empty on many images (BRACOL 72%, CarrotWeeds 52%) it is never
    the best XAI method in an open test. Elsewhere it is the best method in 7 open tests, none of
    which passes. PARAMETERS.md states both facts and the count without rectification; the paper
    states none of them."""
    open_ = primary[~primary.metric.isin(FIXED) & (primary.metric != "non_sensitivity")]
    assert len(open_) == 78
    g = open_[open_.best_real == "vit_gradcam"]
    assert g.groupby("dataset").size().to_dict() == {"plantvillage": 6, "plantseg": 1}
    assert set(g.arch) == {"vit_b16"} and not g.passes.any()
    t = pd.read_csv(RESULTS / "robustness_table.csv").set_index("check")
    assert int(t.loc["transformer Grad-CAM without rectification", "passes"]) == 32
    params = _params()
    assert ("On the two ViT-B/16 models with an often empty transformer Grad-CAM map, BRACOL and "
            "CarrotWeeds, the transformer Grad-CAM is never the best XAI method in an open test. On "
            "the other three ViT-B/16 models it is the best XAI method in 7 open tests, 6 on "
            "PlantVillage and 1 on PlantSeg, and none of them passes.") in params
    assert "| XAI method | transformer Grad-CAM without rectification | 32 |" in params
    assert ("Rectification leaves the map empty on 72 % of the BRACOL and 52 % of the CarrotWeeds "
            "images") in params
    text = " ".join(_paper("manuscript.md").split())
    assert "it is never the best XAI method in an open test" not in text


def test_corrected_scores_are_compared_within_a_dataset_only():
    """Corrected scores are comparable only within a dataset: the permuted term caps the corrected
    score at 1 - permuted, which differs between datasets (0.23 on PlantVillage, 0.94 on BRACOL
    for the best ResNet50 map)."""
    df = pd.read_csv(RESULTS / "quantus_localisation.csv")
    rra = df[(df.metric == "relevance_rank_accuracy") & ~df.is_null.astype(bool)]
    got = {}
    for d in ("plantvillage", "bracol"):
        best = rra[(rra.dataset == d) & (rra.arch == "resnet50")].sort_values("delta").iloc[-1]
        got[d] = (round(1 - best.permuted, 2), round(best.delta / (1 - best.permuted), 2))
    assert got == {"plantvillage": (0.23, 0.40), "bracol": (0.94, 0.28)}, got
    # the best map above is Grad-CAM on PlantVillage and LIME on BRACOL; the ResNet50 Grad-CAM
    # caps round alike
    gc = rra[(rra.arch == "resnet50") & (rra.method == "gradcam")].set_index("dataset")
    assert {d: round(1 - gc.loc[d, "permuted"], 2) for d in ("plantvillage", "bracol")} == \
        {"plantvillage": 0.23, "bracol": 0.94}
    text = " ".join(_paper("manuscript.md").split())
    assert "Corrected scores are comparable only within a dataset." in text


def test_gate_robustness_counts():
    """Sect. 4.3 and Sect. 5.3. The gate is asymmetric - a pass needs the interval, a null lead
    only the sign - so both counts are pinned: 31 of 78 pass, 32 null leads of which 19
    separable. The selection-aware bootstrap gives 32 and changes three passes; a sign-flip
    permutation test gives 30; 19 null leads are separable under every rule; clipping Relevance
    Mass Accuracy to [0, 1] turns two unpassed cells into passes."""
    g = pd.read_csv(RESULTS / "gate_robustness.csv")
    s = g[g.variant == "shipped"]
    assert len(s) == 78
    assert (int(s.passes.sum()), int(s.null_wins.sum()), int(s.nullwin_separable.sum())) == (31, 32, 19)
    assert int((s.null_wins & (s.ci_hi < 0)).sum()) == 19
    assert (int(s.pass_selective.sum()), int(s.nullwin_selective.sum())) == (32, 19)
    assert int((s.passes != s.pass_selective).sum()) == 3
    assert int((~s.passes & s.pass_selective).sum()) == 2
    assert (int(s.pass_signflip.sum()), int(s.nullwin_signflip.sum())) == (30, 19)
    assert int((s.passes & ~s.pass_signflip).sum()) == 1
    assert int((s.passes & (s.ci_lo < 0.01)).sum()) == 3
    pg = s[(s.metric == "pointing_game") & s.null_wins]
    assert int((pg.ci_hi == 0).sum()) == 4
    rma = g[g.metric == "relevance_mass_accuracy"].pivot(index=["dataset", "arch"],
                                                          columns="variant", values="passes")
    changed = rma[rma.clipped != rma.shipped]
    assert set(changed.index) == {("bracol", "vit_b16"), ("plantseg", "resnet50")}
    assert changed.clipped.all()
    nw = g[g.metric == "relevance_mass_accuracy"].pivot(index=["dataset", "arch"],
                                                        columns="variant", values="null_wins")
    # The two CarrotWeeds cells are undecided as shipped and become blob wins once the
    # KernelSHAP ratio is clipped; everywhere else clipping leaves the null-win verdict alone.
    moved = nw[nw.clipped != nw.shipped]
    assert set(moved.index) == {("carrotweeds", "resnet50"), ("carrotweeds", "vit_b16")}
    assert moved.clipped.all() and not moved.shipped.any()


def test_image_only_maps_on_faithfulness():
    """Image-only maps on the faithfulness and Max-Sensitivity tests: the image-only maps (Sobel,
    excess green, each also blurred, @bl7) join the family. Faithfulness: 18 -> 15 of 30 pass,
    5 -> 8 null-or-image-map leads, four named cells change. Max-Sensitivity: the image-only maps
    alone are separably ahead of the best XAI method on nine of ten models, so the predetermined
    verdict survives being made open."""
    d = pd.read_csv(RESULTS / "metric_verdicts_content_faithfulness.csv")
    f = d[d.metric.isin(["faithfulness_correlation", "pixel_flipping", "monotonicity"])]
    assert len(f) == 30
    assert (int(f.pub_passes.sum()), int(f.pub_null_wins.sum())) == (18, 5)
    assert (int(f.ext_passes.sum()), int(f.ext_null_wins.sum())) == (15, 8)
    assert int((f.ext_null_wins & (f.ext_ci_hi < 0)).sum()) == 2
    changed = f[(f.pub_passes != f.ext_passes) | (f.pub_null_wins != f.ext_null_wins)]
    assert {(r.dataset, r.arch, r.metric, r.ext_best_null) for r in changed.itertuples()} == {
        ("plantvillage", "resnet50", "pixel_flipping", "excess_green"),
        ("bracol", "vit_b16", "monotonicity", "sobel"),
        ("plantvillage", "vit_b16", "faithfulness_correlation", "sobel"),
        ("carrotweeds", "resnet50", "faithfulness_correlation", "excess_green")}
    ms = d[d.metric == "max_sensitivity"]
    assert len(ms) == 10 and not ms.ext_passes.any() and not ms.pub_passes.any()
    # On nine of ten models the image-only maps are separably ahead; on the CarrotWeeds
    # ViT-B/16 Attention Rollout is ahead of the smoothed edge map.
    win = ms[ms.img_null_wins]
    assert len(win) == 9 and (win.img_ci_hi < 0).all()
    assert set(zip(ms[~ms.img_null_wins].dataset, ms[~ms.img_null_wins].arch)) == {("carrotweeds", "vit_b16")}


def test_package_readme_table_matches_the_verdicts():
    """xai_nulls/README.md quotes the verdict table; pin every row."""
    s = pd.read_csv(RESULTS / "metric_verdicts_summary.csv")
    prim = s[s.primary]
    rows = {"Robustness": prim[prim.category == "robustness"],
            "Complexity": prim[prim.category == "complexity"],
            "Faithfulness": prim[prim.category == "faithfulness"],
            "Localisation (six metrics, uncorrected)": prim[prim.category == "localisation"],
            "Localisation, corrected (": s[s.variant == "corrected"],
            "Localisation, corrected, with": s[s.variant == "corrected_content"],
            "Axiomatic": prim[prim.category == "axiomatic"],
            "Randomisation": prim[prim.category == "randomisation"]}
    table = [l for l in (ROOT / "xai_nulls" / "README.md").read_text().splitlines()
             if l.startswith("| ") and "/" in l]
    for label, g in rows.items():
        line = next(l for l in table if l.startswith(f"| {label}"))
        cells = [c.replace("*", "").strip() for c in line.strip("|").split("|")]
        passed = re.match(r"(\d+) / (\d+)", cells[1]).groups()
        null = re.match(r"\d+", cells[2]).group()
        assert (int(passed[0]), int(passed[1]), int(null)) == (
            int(g.n_pass.sum()), int(g.n_cells.sum()), int(g.n_null_wins.sum())), label
    text = " ".join((ROOT / "xai_nulls" / "README.md").read_text().split())
    assert "real maps beat every null map in 31 of 78 tests" in text


def test_localisation_repairs():
    """Two shipped choices of Quantus, changed (Sect. 4.2, Sect. 5.3). The Pointing Game counts
    any pixel tied at the maximum as a hit, which favours superpixel maps as well as the constant
    map; Relevance Mass Accuracy is scored on signed maps and leaves [0, 1]. Both are recomputed by
    src/localisation_repairs.py, whose shipped Pointing Game reproduces the published means. The
    shipped rows stay primary; the counts with the changed shipped choices are pinned here."""
    v = pd.read_csv(RESULTS / "localisation_repairs.csv")
    counts = v.groupby("variant")[["passes", "null_wins", "null_sep"]].sum().astype(int)
    assert counts.loc["pointing_game_shipped"].tolist() == [0, 8, 4]
    assert counts.loc["pointing_game_tiefair"].tolist() == [3, 4, 3]
    assert counts.loc["relevance_mass_accuracy_abs"].tolist() == [1, 6, 6]
    sep = v[(v.variant == "pointing_game_tiefair") & v.null_sep]
    assert set(sep.best_null) == {"centred_gaussian@s100"}
    # the open count with both changed choices in place of the two shipped rows
    mv = pd.read_csv(RESULTS / "metric_verdicts.csv")
    o = mv[mv.primary & mv.category.isin(["faithfulness", "localisation"])
           & ~mv.metric.isin(["pointing_game", "relevance_mass_accuracy"])]
    r = v[v.variant.isin(["pointing_game_tiefair", "relevance_mass_accuracy_abs"])]
    assert len(o) + len(r) == 78
    assert (int(o.passes.sum() + r.passes.sum()), int(o.null_wins.sum() + r.null_wins.sum()),
            int((o.ci_hi < 0).sum() + r.null_sep.sum())) == (33, 32, 22)
    # RMA range on signed maps, and the BRACOL passes with the n = 9 one
    raw = pd.concat([pd.read_csv(p) for p in
                     (RESULTS / "controls").glob("quantus_localisation_per_image_*_*.csv")
                     if re.fullmatch(r"quantus_localisation_per_image_[a-z]+_(resnet50|vit_b16)\.csv",
                                     p.name)])
    rma = raw[raw.metric == "relevance_mass_accuracy"].raw
    assert round(rma.min()) == -2233 and round(rma.max()) == 1435
    br = mv[(mv.dataset == "bracol") & (mv.category == "localisation") & mv.primary]
    assert int(br.passes.sum()) == 8 and set(br[br.passes & (br.n == 9)].metric) == {
        "attribution_localisation"}
    text = " ".join(_paper("manuscript.md").split())
    # the counts with both changes are also rows of the robustness table (test_robustness_table)
    # Sect. 4.2 names the tie rule and its variant; the signed Relevance Mass Accuracy is a shipped
    # choice in TERMS.md, and both variants are rows of PARAMETERS.md
    assert "A variant in Sect. 5.3 breaks such ties at random." in text
    params = _params()
    assert "| Metric implementation | Pointing Game ties at the maximum broken at random | 34 |" in params
    assert "| Metric implementation | Relevance Mass Accuracy on absolute values | 30 |" in params
    assert "| Metric implementation | both changes together | 33 |" in params
    assert "On BRACOL, at 3%, it is ahead in none. CarrotWeeds separates size from centring." in text


def test_random_logit_with_deterministic_methods():
    """LIME and KernelSHAP are unseeded, so a recomputed map differs and reads as class
    sensitivity; they lead Random Logit in nine of ten tests. Restricted to the deterministic XAI
    methods, both randomisation metrics still pass every test
    (src/randomisation_deterministic.py)."""
    d = pd.read_csv(RESULTS / "randomisation_deterministic.csv")
    for (metric, family), g in d.groupby(["metric", "family"]):
        assert g.passes.all() and len(g) == 10, (metric, family)
    rl = d[(d.metric == "random_logit") & (d.family == "all")]
    assert int(rl.best_real.isin(["lime", "kernelshap"]).sum()) == 9


def test_tab2_names_no_blob_width_where_widths_tie():
    """Fig. 4: a blob without a width where the widths tie. Centred Gaussians of any width order
    the pixels alike, so on the rank-based localisation metrics the five blobs score identically
    on every model, and the label says "blob (any σ)" rather than the width that sorts first
    ("@s100" before "@s20" in idxmax). On the mass-based metrics the widths differ."""
    q = pd.read_csv(RESULTS / "quantus_localisation.csv")
    blobs = q[q.method.str.startswith("centred_gaussian@s")]
    assert set(blobs.method.str.split("@s").str[1]) == {"20", "40", "56", "70", "100"}
    n_widths = blobs.groupby(["dataset", "arch", "metric"]).raw.nunique()
    tie = {m for m, g in n_widths.groupby(level="metric") if (g == 1).all()}
    assert tie == {"pointing_game", "auc", "top_k_intersection", "relevance_rank_accuracy"}, tie
    assert (n_widths.xs("attribution_localisation", level="metric") == 5).all()
    text = _paper("manuscript.md")
    rows = {l.split("|")[2].strip(): l for l in text.splitlines() if l.startswith("| ") and " open " in l}
    for metric in ("Pointing Game", "AUC", "Top-K Intersection", "Relevance Rank Accuracy"):
        assert "blob (any σ)" in rows[metric], rows[metric]
    for metric in ("Attribution Localisation", "Relevance Mass Accuracy"):
        assert "blob (σ = 20)" in rows[metric], rows[metric]
    assert "σ = 100" not in "".join(rows.values())
    flat = " ".join(text.split())
    # the same score per image on each of the four, not across them
    assert ("The five blobs rank the pixels in the same order. So they tie on every image on the four "
            "localisation metrics that use only this order: the Pointing Game, AUC, Top-K Intersection "
            "and Relevance Rank Accuracy.") in flat


def test_robustness_table():
    """Every variant of the 78 open tests (results/robustness_table.csv; PARAMETERS.md), built by
    src/robustness_table.py. Each printed row in the paper source must equal its CSV row, and the
    range sentence of Sect. 5.3 must be the range over the rows that have counts."""
    t = pd.read_csv(RESULTS / "robustness_table.csv")
    # CSV check label -> the label printed in the paper source
    label = {"as published": "Published",
             "selection-aware bootstrap": "Selection-aware bootstrap",
             "sign-flip test": "Sign-flip test", "Holm adjustment": "Holm adjustment",
             "Benjamini–Hochberg adjustment": "Benjamini–Hochberg adjustment",
             "Pointing Game without the constant map": "Pointing Game without the constant map",
             "Pointing Game, ties at the maximum broken at random":
                 "Pointing Game ties broken at random",
             "Relevance Mass Accuracy on |a|": "Relevance Mass Accuracy on absolute values",
             "both": "Both changes above together",
             "transformer Grad-CAM without rectification": "Transformer Grad-CAM without rectification",
             "all three": "All three",
             "mean Grad-CAM map from unscored images (localisation)":
                 "Mean Grad-CAM map from unscored images",
             "image-only maps added (as shipped)": "Image-only maps added",
             "without the two tests on nine images": "Without the two tests on nine images",
             "mean of three evaluations (faithfulness)": "Mean of three evaluations, faithfulness",
             "400 images instead of 100 (faithfulness)": "400 images instead of 100, faithfulness",
             "disjoint image samples": "Disjoint image samples",
             "seeds 42, 43, 44": "Training seeds 42, 43, 44"}
    assert set(t.check) == set(label), set(t.check) ^ set(label)
    # Two rows are in the CSV but not printed: "all three" equals "both"
    # (src/robustness_table.py combined_repair_rows), and the nine-image row gives 30 of 76.
    omitted = {"all three", "without the two tests on nine images"}
    ix = t.set_index("check")
    assert ix.loc["all three", ["passes", "null_ahead", "separable"]].tolist() == \
        ix.loc["both", ["passes", "null_ahead", "separable"]].tolist()
    assert (int(ix.loc["without the two tests on nine images", "tests"]),
            int(ix.loc["without the two tests on nine images", "passes"])) == (76, 30)
    text = _paper("manuscript.md")
    # every printed row covers the 78, so the printed rows have no Tests column
    for r in t.itertuples():
        if r.check in omitted:
            continue
        assert int(r.tests) == 78, r.check
        cells = ["—" if pd.isna(x) else str(int(x)) for x in (r.passes, r.null_ahead, r.separable)]
        changed = "—" if r.check == "as published" else str(int(r.changed))
        line = f"| {label[r.check]} | " + " | ".join(cells) + f" | {changed} |"
        assert line in text, line
    counted = t.dropna(subset=["passes"])
    assert (int(counted.passes.min()), int(counted.passes.max())) == (21, 35)
    assert (int(counted.null_ahead.min()), int(counted.null_ahead.max())) == (27, 38)
    flat = " ".join(text.split())
    # the range over every variant and its minimum; the selection-aware bootstrap and the
    # unscored mean Grad-CAM pool named with their numbers
    assert ("Under every variant, the open passes stay between 21 and 35 of 78, and a null map stays "
            "ahead in 27 to 38. A Holm adjustment gives the fewest passes, 21.") in flat
    assert counted.set_index("check").passes.idxmin() == "Holm adjustment"
    assert int(ix.loc["both", "passes"]) == 33
    sel = ix.loc["selection-aware bootstrap"]
    assert (int(sel.passes), int(sel.changed)) == (32, 3)
    # the selection-aware bootstrap and the unscored pool are rows of PARAMETERS.md
    params = _params()
    assert ("| Statistics | selection of both maps repeated inside every bootstrap resample "
            "(`src/gate_robustness.py`) | 32 |") in params
    assert "selection repeated in every resample 32" in params
    # the mean Grad-CAM map built from unscored images
    pool = t.set_index("check").loc["mean Grad-CAM map from unscored images (localisation)"]
    assert int(pool.changed) == 0
    assert "| Null family | mean Grad-CAM map from unscored images | 31 |" in params


def test_seed_and_image_bootstrap():
    """One verdict per open test from three seeds and their images together
    (src/seed_image_bootstrap.py). Hierarchical: seeds and images resampled, both selections
    repeated in every resample. Sect. 5.3 quotes 30 of 78 = 18 + 12."""
    b = pd.read_csv(RESULTS / "seed_image_bootstrap.csv")
    assert len(b) == 78 and b["T"].notna().all()
    got = {c: int(g.hier_pass.sum()) for c, g in b.groupby("category")}
    assert got == {"faithfulness": 18, "localisation": 12}, got
    assert (int(b.hier_null.sum()), int(b.hier_sep.sum())) == (31, 23)
    assert (b.hier_pass == (b.hier_lo > 0)).all() and (b.hier_sep == (b.hier_hi < 0)).all()
    assert int(b.strat_pass.sum()) == 36
    text = " ".join(_paper("manuscript.md").split())
    assert ("With it, the metrics pass 30 of the 78 tests, 18 on faithfulness and 12 on "
            "localisation.") in text
