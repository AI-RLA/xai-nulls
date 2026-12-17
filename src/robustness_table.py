"""The variants of the 78 open tests (Sect. 5.3; PARAMETERS.md).

Every row changes one thing against the published analysis and is recomputed here from the files
the checks wrote; nothing is re-scored. A row replaces the published verdict of the tests it
covers and keeps the others, so its counts are over the 78 open tests unless "tests" says less.

Verdict = the 3-way outcome of src/seed_verdicts.py: pass, null ahead, or real ahead but not
separably. "changed" counts the covered tests whose outcome differs from the published one; for
the sample and seed rows it counts the tests whose outcome is not the same on every sample or seed,
and their pass / null-ahead columns are left empty, since there is no single verdict to count.

CPU only, seconds. Run via `sbatch src/slurm/verdicts.sbatch run src/robustness_table.py`.
Writes results/robustness_table.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402

RES = al.ROOT / "results"
KEY = ["dataset", "arch", "metric"]
FAITH = {"faithfulness_correlation", "pixel_flipping", "monotonicity"}
# Every seed run keeps the seed-42 test split: PlantSeg and CarrotWeeds have fixed splits, and the
# s43/s44 runs of the other three, which were scored on images partly in their training split,
# are replaced in seed_verdicts.csv by the split-fixed t43/t44 runs
# (src/slurm/seeds_fixedsplit.sbatch). So all five datasets enter the seed row.
SEED_DATASETS = ["plantvillage", "deepweeds", "plantseg", "bracol", "carrotweeds"]


def outcome(passes, null_wins) -> np.ndarray:
    return np.where(passes, "pass", np.where(null_wins, "null", "real"))


def published() -> pd.DataFrame:
    v = pd.read_csv(RES / "metric_verdicts.csv")
    o = v[v.primary & v.category.isin(["faithfulness", "localisation"])].copy()
    assert len(o) == 78, len(o)
    o["sep"] = o.null_wins & (o.ci_hi < 0)
    return o[KEY + ["category", "n", "passes", "null_wins", "sep"]].reset_index(drop=True)


def replaced(base: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """`base` with the verdicts of the tests in `new` (KEY, passes, null_wins, sep) swapped in."""
    new = new[KEY + ["passes", "null_wins", "sep"]].astype({"passes": bool, "null_wins": bool,
                                                             "sep": bool})
    assert not new.duplicated(KEY).any()
    m = base.merge(new, on=KEY, how="left", suffixes=("", "_new"), indicator=True)
    assert int((m._merge == "both").sum()) == len(new), "a replacement row matches no open test"
    hit = m._merge == "both"
    for c in ("passes", "null_wins", "sep"):
        m[c] = m[c].astype(bool).where(~hit, m[f"{c}_new"].fillna(False).astype(bool))
    return m[base.columns]


def row(group, check, base, new_frame, note=""):
    o0 = outcome(base.passes, base.null_wins)
    o1 = outcome(new_frame.passes, new_frame.null_wins)
    return dict(group=group, check=check, tests=len(new_frame), passes=int(new_frame.passes.sum()),
                null_ahead=int(new_frame.null_wins.sum()), separable=int(new_frame.sep.sum()),
                changed=int((o0 != o1).sum()), note=note)


def gate_rows(base):
    g = pd.read_csv(RES / "gate_robustness.csv")
    g = g[(g.variant == "shipped") & g.category.isin(["faithfulness", "localisation"])]
    assert len(g) == 78
    sel = g.assign(passes=g.pass_selective, null_wins=g.sel_margin < 0, sep=g.nullwin_selective)
    flip = g.assign(passes=g.pass_signflip, null_wins=g.margin < 0, sep=g.nullwin_signflip)
    m = pd.read_csv(RES / "threats_multiplicity.csv")
    assert len(m) == 78
    holm = m.assign(passes=m.pass_holm, sep=m.nullwin_sep_holm)
    bh = m.assign(passes=m.pass_bh, sep=m.nullwin_sep_bh)
    return [row("Statistics", "selection-aware bootstrap", base, replaced(base, sel)),
            row("Statistics", "sign-flip test", base, replaced(base, flip)),
            row("Statistics", "Holm adjustment", base, replaced(base, holm)),
            row("Statistics", "Benjamini–Hochberg adjustment", base, replaced(base, bh))]


def repair_rows(base):
    v = pd.read_csv(RES / "metric_verdicts.csv")
    pg_nc = v[(v.variant == "shipped_excl_constant") & (v.metric == "pointing_game")]
    pg_nc = pg_nc.assign(sep=pg_nc.null_wins & (pg_nc.ci_hi < 0))
    r = pd.read_csv(RES / "localisation_repairs.csv")
    r = r.assign(sep=r.null_sep)
    pg = r[r.variant == "pointing_game_tiefair"].assign(metric="pointing_game")
    rma = r[r.variant == "relevance_mass_accuracy_abs"].assign(metric="relevance_mass_accuracy")
    rows = [row("Null family", "Pointing Game without the constant map", base,
                replaced(base, pg_nc)),
            row("Metric implementation", "Pointing Game, ties at the maximum broken at random",
                base, replaced(base, pg)),
            row("Metric implementation", "Relevance Mass Accuracy on |a|", base,
                replaced(base, rma)),
            row("Metric implementation", "both", base, replaced(base, pd.concat([pg, rma])))]
    return rows + combined_repair_rows(base)


def combined_repair_rows(base):
    """The transformer Grad-CAM without rectification (no-DC) alone, and all three changes together.

    No-DC per test from results/metric_verdicts_nodc.csv (BRACOL and CarrotWeeds ViT-B/16, real arm
    swapped, the mean Grad-CAM null map left as published). All three: src/localisation_repairs.py
    found the PG and RMA variants unchanged on the no-DC arms, and the one open verdict no-DC moves
    (BRACOL ViT-B/16 RMA) is already a pass under RMA on |a|, so the per-test verdicts are those of
    the two shipped choices changed; the counts are checked against
    results/localisation_repairs_combined.csv."""
    nd = pd.read_csv(RES / "metric_verdicts_nodc.csv")
    nd = nd[nd.primary & nd.category.isin(["faithfulness", "localisation"])]
    nd = nd.assign(sep=nd.null_wins & (nd.ci_hi < 0))
    nodc = replaced(base, nd)
    r = pd.read_csv(RES / "localisation_repairs.csv").assign(sep=lambda d: d.null_sep)
    two = pd.concat([r[r.variant == "pointing_game_tiefair"].assign(metric="pointing_game"),
                     r[r.variant == "relevance_mass_accuracy_abs"].assign(
                         metric="relevance_mass_accuracy")])
    all3 = replaced(base, two)
    c = pd.read_csv(RES / "localisation_repairs_combined.csv").set_index("repairs")
    for name, frame in (("nodc", nodc), ("pg_tiefair+rma_abs+nodc", all3)):
        got = [int(frame.passes.sum()), int(frame.null_wins.sum()), int(frame.sep.sum())]
        assert got == c.loc[name, ["passes", "null_ahead", "null_separable"]].tolist(), (name, got)
    return [row("XAI method", "transformer Grad-CAM without rectification", base, nodc),
            row("Metric implementation and XAI method", "all three", base, all3)]


def family_rows(base):
    rows = pool_rows(base)
    v = pd.read_csv(RES / "metric_verdicts.csv")
    loc = v[v.variant == "shipped_content"]
    loc = loc.assign(sep=loc.null_wins & (loc.ci_hi < 0))
    c = pd.read_csv(RES / "metric_verdicts_content_faithfulness.csv")
    c = c[c.metric.isin(FAITH)]
    assert len(c) == 30 and len(loc) == 48
    faith = c.assign(passes=c.ext_passes, null_wins=c.ext_null_wins,
                     sep=c.ext_null_wins & (c.ext_ci_hi < 0))
    rows.append(row("Null family", "image-only maps added (as shipped)", base,
                    replaced(base, pd.concat([faith, loc]))))
    return rows


def pool_rows(base):
    """Mean Grad-CAM map built only from images that are never scored for localisation (index >= 200
    instead of >= 100; src/localisation_checks.py -> results/dataset_mean_pool.csv). Corrected
    verdicts cannot move: the map is the same on every image, so its mean corrected score is zero
    whatever the pool."""
    p = pd.read_csv(RES / "dataset_mean_pool.csv")
    assert len(p) == 48
    new = p.assign(passes=p.passes_new, null_wins=p.null_wins_new, sep=p.null_sep_new)
    return [row("Null family", "mean Grad-CAM map from unscored images (localisation)", base,
                replaced(base, new))]


def sample_rows(base):
    rows = []
    tiny = base[base.n < 10]
    assert len(tiny) == 2
    rest = base[base.n >= 10]
    rows.append(row("Images", "without the two tests on nine images", rest, rest))
    rep = pd.read_csv(RES / "metric_verdicts_repeats.csv")
    rep = rep[rep.metric.isin(FAITH)]
    assert len(rep) == 30
    rep = rep.assign(passes=rep.avg_passes, null_wins=rep.avg_null_wins,
                     sep=rep.avg_null_wins & (rep.avg_ci_hi < 0))
    rows.append(row("Images", "mean of three evaluations (faithfulness)", base,
                    replaced(base, rep)))
    n4 = pd.read_csv(RES / "metric_verdicts_n400.csv")
    assert len(n4) == 30
    n4 = n4.assign(sep=n4.null_wins & (n4.ci_hi < 0))
    rows.append(row("Images", "400 images instead of 100 (faithfulness)", base,
                    replaced(base, n4)))
    ss = pd.read_csv(RES / "sampling_stability.csv", keep_default_na=False)
    ss = ss[(ss.category == "localisation") | (ss["sample"] <= 2)]
    moved = ss.groupby(KEY).outcome.nunique() > 1
    assert len(moved) == 78
    rows.append(dict(group="Images", check="disjoint image samples", tests=78, passes=None,
                     null_ahead=None, separable=None, changed=int(moved.sum()),
                     note="faithfulness: images 0-99, 100-199, 200-299; localisation: two halves"))
    return rows


def seed_rows():
    sv = pd.read_csv(RES / "seed_verdicts.csv", keep_default_na=False)
    sv = sv[sv.dataset.isin(SEED_DATASETS)
            & ((sv.category == "faithfulness") | (sv.variant == "shipped"))]
    per = sv.groupby(KEY).outcome.agg(["nunique", "size"])
    assert (per["size"] == 3).all()
    return [dict(group="Training seed", check="seeds 42, 43, 44", tests=len(per), passes=None,
                 null_ahead=None, separable=None, changed=int((per["nunique"] > 1).sum()),
                 note="datasets: " + ", ".join(SEED_DATASETS))]


def main():
    base = published()
    rows = [row("Published", "as published", base, base)]
    rows += gate_rows(base) + repair_rows(base) + family_rows(base) + sample_rows(base) + seed_rows()
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robustness_table.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
