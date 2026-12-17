"""Two checks on the localisation verdicts: the mean Grad-CAM pool, and the variants together.

**The mean Grad-CAM pool.** The dataset_mean null averages |Grad-CAM| over the stored maps from
index 100 on, so its pool overlaps the localisation images 100-199. The check rebuilds the null
from index 200 on (never scored for localisation), scores it through the shipped code path of
experiment_quantus_localisation.py and re-decides the 48 shipped localisation verdicts with
verdict_table.gate. Guard: the re-scored dataset_mean must reproduce the published scores, and the
replacement must have the same NaN pattern, so screen() keeps the same image set; else it aborts.
The corrected verdicts cannot move: an image-independent map corrects to exactly zero.

**Both shipped choices changed and the transformer Grad-CAM without rectification.** Over the 78
open tests (30 faithfulness, 48 localisation; the primary rows of results/metric_verdicts.csv),
counts of pass / null ahead / null separably ahead (ci_hi < 0) with
  * Pointing Game tie-fair and Relevance Mass Accuracy on |a| (localisation_repairs.py),
  * the transformer Grad-CAM without the rectification, vit_gradcam_nodc, on BRACOL and
    CarrotWeeds ViT-B/16 (results/metric_verdicts_nodc.csv, verdict_table.py --swap nodc, as
    threats_checks.nodc reads it). That check swaps the real arm only; the nulls, dataset_mean
    included, stay as published (built from vit_gradcam), and so they do here,
each alone and all together. With no-DC, the two localisation variants are recomputed by
localisation_repairs.per_image(..., tag="nodc").

CPU only. Per model (the pair matrices, ~10 min with 12 workers):
    sbatch --cpus-per-task=12 src/slurm/verdicts.sbatch run src/localisation_checks.py \
        --dataset plantvillage --arch resnet50
writes results/controls/quantus_localisation_per_image_<dataset>_<arch>_meanpool200.csv. Then
    sbatch src/slurm/verdicts.sbatch run src/localisation_checks.py
writes results/dataset_mean_pool.csv (one row per shipped localisation test, before and after)
and results/localisation_repairs_combined.csv (one row per repair set).
"""
import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import experiment_quantus_localisation as ql  # noqa: E402
import explain as ex  # noqa: E402
import localisation_repairs as lr  # noqa: E402
import masks as mk  # noqa: E402
import prior_correction as pc  # noqa: E402
import verdict_table as vt  # noqa: E402

RES = al.ROOT / "results"
CONTROLS = RES / "controls"
POOL_START = al.N_STATS          # first image never scored for localisation
POOL_TAG = "meanpool200"
REPLACEMENT = "dataset_mean_pool200"
OPEN_CATEGORIES = ["faithfulness", "localisation"]
REPAIRED = {"pointing_game": "pointing_game_tiefair",
            "relevance_mass_accuracy": "relevance_mass_accuracy_abs"}


def pool_size(dataset: str, arch: str, start: int) -> tuple[int, int, int]:
    """(maps in the npy, maps from `start` on, of those all-zero and dropped by the mean)."""
    base = "gradcam" if arch == "resnet50" else "vit_gradcam"
    a = np.load(al.EXPL_DIR / f"{dataset}_{arch}" / f"attr_{base}.npy", mmap_mode="r")
    tail = np.abs(np.asarray(a[start:], dtype=np.float64)).sum(axis=(1, 2))
    return len(a), len(tail), int((tail == 0).sum())


def mean_map(dataset: str, arch: str, start: int, n: int, size: int) -> np.ndarray:
    """dataset_mean exactly as explain.py builds it, with the pool starting at `start`."""
    import torch
    old = ex.DATASET_MEAN_HOLDOUT_START
    ex.DATASET_MEAN_HOLDOUT_START = start
    ex._DATASET_MEAN_CACHE.clear()
    try:
        out = ex.compute_attributions(None, arch, torch.zeros(n, 3, size, size),
                                      torch.zeros(n, dtype=torch.long), "dataset_mean",
                                      torch.device("cpu"), dataset=dataset)
    finally:
        ex.DATASET_MEAN_HOLDOUT_START = old
        ex._DATASET_MEAN_CACHE.clear()
    return np.asarray(out)


def score_pool(dataset: str, arch: str, workers: int) -> None:
    """Score the replacement null on one model's localisation images and write the published
    per-image scores with it in dataset_mean's place."""
    masks, keep = mk.load_eval_masks(dataset, arch, al.N_STATS)
    masks = np.asarray(masks, dtype=bool)
    size = masks.shape[-1]
    images = np.asarray(np.load(al.EXPL_DIR / f"{dataset}_{arch}" / "images.npy",
                                mmap_mode="r")[:al.N_STATS])[keep]
    stacks = {"dataset_mean": mean_map(dataset, arch, ex.DATASET_MEAN_HOLDOUT_START, al.N_STATS, size)[keep],
              REPLACEMENT: mean_map(dataset, arch, POOL_START, al.N_STATS, size)[keep]}
    metrics = list(ql.build_metrics())
    jobs = list(product(stacks, metrics))
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=ql._init_worker,
                                     initargs=(stacks, masks, images)) as pool:
        mats = {}
        for k, (method, metric, m) in enumerate(pool.imap_unordered(ql._unit, jobs), 1):
            mats[(method, metric)] = m
            print(f"  [{k}/{len(jobs)}] {metric}/{method} ({time.time() - t0:.0f}s elapsed)", flush=True)

    pub = pd.read_csv(CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}.csv")
    out = []
    for metric in metrics:
        m_old, m_new = mats[("dataset_mean", metric)], mats[(REPLACEMENT, metric)]
        if not np.array_equal(np.isnan(m_old), np.isnan(m_new)):
            raise SystemExit(f"[ABORT] {dataset}/{arch} {metric}: the replacement's NaN pattern "
                             f"differs from dataset_mean's, so screen() could keep other images")
        g = pub[(pub.metric == metric) & (pub.method == "dataset_mean")].sort_values("image")
        k_idx = g.image.to_numpy()
        raw, perm = pc.delta_from_matrix(m_old[np.ix_(k_idx, k_idx)])
        if not (np.allclose(raw, g.raw, atol=1e-9) and np.allclose(perm, g.permuted, atol=1e-9)):
            raise SystemExit(f"[ABORT] {dataset}/{arch} {metric}: re-scored dataset_mean does not "
                             f"reproduce the published per-image scores")
        raw, perm = pc.delta_from_matrix(m_new[np.ix_(k_idx, k_idx)])
        assert abs(float(np.mean(raw - perm))) < 1e-9, "an image-independent map corrects to zero"
        out.append(g.assign(raw=raw, permuted=perm))
        print(f"{metric:26s} n {len(k_idx):3d}  dataset_mean raw {g.raw.mean():.4f} -> "
              f"{raw.mean():.4f}")
    new = pd.concat([pub[pub.method != "dataset_mean"]] + out, ignore_index=True)
    assert len(new) == len(pub)
    p = CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{POOL_TAG}.csv"
    new.to_csv(p, index=False)
    print(f"Saved -> {p}")


def shipped_verdicts(loc: pd.DataFrame, e12: set) -> list[dict]:
    """The six shipped localisation verdicts of one model, as verdict_table.main decides them."""
    rows = []
    for metric, g in loc.groupby("metric"):
        f = g.assign(score=g.raw)
        is_null = f.method.isin(e12)
        res = vt.gate(f[~is_null], f[is_null], metric, higher=True)
        dm = f[f.method == "dataset_mean"].score.mean()
        null_means = f[is_null].groupby("method").score.mean().sort_values(ascending=False)
        rows.append({"metric": metric, **res, "null_sep": bool(res["ci_hi"] < 0),
                     "dataset_mean_raw": round(float(dm), 4),
                     "dataset_mean_rank": int(list(null_means.index).index("dataset_mean")) + 1})
    return rows


def pool_check() -> pd.DataFrame:
    summary_src = pd.read_csv(RES / "quantus_localisation.csv")
    e12 = set(summary_src[summary_src.is_null].method)
    rows = []
    for dataset, arch in lr.LOC_COMBOS:
        n_all, n_old, z_old = pool_size(dataset, arch, ex.DATASET_MEAN_HOLDOUT_START)
        _, n_new, z_new = pool_size(dataset, arch, POOL_START)
        before = vt.localisation_frames(dataset, arch)
        after = pd.read_csv(CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{POOL_TAG}.csv")
        for b, a in zip(shipped_verdicts(before, e12), shipped_verdicts(after, e12)):
            assert b["metric"] == a["metric"]
            row = {"dataset": dataset, "arch": arch, "metric": b["metric"], "n_maps": n_all,
                   "pool_published": n_old - z_old, "pool_published_zero": z_old,
                   "pool_new": n_new - z_new, "pool_new_zero": z_new}
            for k in ("best_real", "best_null", "n", "margin", "ci_lo", "ci_hi", "passes",
                      "null_wins", "null_sep", "dataset_mean_raw", "dataset_mean_rank"):
                row[f"{k}_pub"], row[f"{k}_new"] = b[k], a[k]
            rows.append(row)
    df = pd.DataFrame(rows)

    # The "before" side must be the published table.
    mv = pd.read_csv(RES / "metric_verdicts.csv")
    mv = mv[(mv.category == "localisation") & (mv.variant == "shipped")]
    chk = df.merge(mv, on=["dataset", "arch", "metric"])
    assert len(chk) == len(df) == 48, len(chk)
    for c in ("best_null", "best_real", "margin", "passes", "null_wins", "ci_hi"):
        assert (chk[f"{c}_pub"] == chk[c]).all(), f"before-side {c} does not reproduce metric_verdicts.csv"
    df["changed"] = ((df.passes_pub != df.passes_new) | (df.null_wins_pub != df.null_wins_new)
                     | (df.null_sep_pub != df.null_sep_new))
    return df


def open_tests(rep: dict[str, pd.DataFrame], nodc: bool) -> pd.DataFrame:
    """The 78 open primary rows with the chosen variants in place. `rep` maps a variant
    (localisation_repairs.SCORES) to its verdict rows."""
    mv = pd.read_csv(RES / "metric_verdicts.csv")
    key = ["dataset", "arch", "metric", "variant"]
    o = mv[mv.primary & mv.category.isin(OPEN_CATEGORIES)].set_index(key)
    assert len(o) == 78, len(o)
    if nodc:
        s = pd.read_csv(RES / "metric_verdicts_nodc.csv")
        s = s[s.primary & s.category.isin(OPEN_CATEGORIES)].set_index(key)
        assert s.index.isin(o.index).all()
        o.loc[s.index, ["passes", "null_wins", "ci_hi"]] = s[["passes", "null_wins", "ci_hi"]]
    o = o.reset_index()
    for metric, variant in REPAIRED.items():
        if variant not in rep:
            continue
        r = rep[variant].set_index(["dataset", "arch"])
        sel = o.metric == metric
        idx = list(zip(o.loc[sel, "dataset"], o.loc[sel, "arch"]))
        assert len(idx) == 8 and set(idx) == set(r.index)
        o.loc[sel, "passes"] = r.loc[idx, "passes"].to_numpy()
        o.loc[sel, "null_wins"] = r.loc[idx, "null_wins"].to_numpy()
        o.loc[sel, "ci_hi"] = r.loc[idx, "ci_hi"].to_numpy()
    return o


def combined() -> pd.DataFrame:
    shipped_rep = pd.read_csv(RES / "localisation_repairs.csv")
    # localisation_repairs.py on the vit_gradcam_nodc arms, for the models the no-DC check swapped.
    nodc_combos = [(d, a) for d, a in lr.LOC_COMBOS if (al.EXPL_DIR / f"{d}_{a}_nodc").is_dir()]
    nodc_rep = lr.verdicts(pd.concat([lr.per_image(d, a, tag="nodc") for d, a in nodc_combos],
                                     ignore_index=True))
    swapped = np.array([(d, a) in nodc_combos for d, a in zip(shipped_rep.dataset, shipped_rep.arch)])
    with_nodc = pd.concat([shipped_rep[~swapped], nodc_rep[shipped_rep.columns]], ignore_index=True)
    print("=== localisation_repairs on the no-DC arms ===")
    print(nodc_rep[["dataset", "arch", "variant", "best_real", "best_null", "n", "margin", "ci_lo",
                    "ci_hi", "passes", "null_wins"]].to_string(index=False))

    def pick(src: pd.DataFrame, variants: list[str]) -> dict:
        return {v: src[src.variant == v] for v in variants}

    both = ["pointing_game_tiefair", "relevance_mass_accuracy_abs"]
    sets = [("shipped", {}, False),
            ("pg_tiefair", pick(shipped_rep, both[:1]), False),
            ("rma_abs", pick(shipped_rep, both[1:]), False),
            ("nodc", {}, True),
            ("pg_tiefair+rma_abs", pick(shipped_rep, both), False),
            ("pg_tiefair+rma_abs+nodc", pick(with_nodc, both), True)]
    rows = []
    for name, rep, nodc in sets:
        o = open_tests(rep, nodc)
        rows.append({"repairs": name, "n_open": len(o), "passes": int(o.passes.sum()),
                     "null_ahead": int(o.null_wins.sum()), "null_separable": int((o.ci_hi < 0).sum()),
                     "loc_passes": int(o[o.category == "localisation"].passes.sum()),
                     "loc_null_ahead": int(o[o.category == "localisation"].null_wins.sum()),
                     "loc_null_separable": int((o[o.category == "localisation"].ci_hi < 0).sum())})
    df = pd.DataFrame(rows)
    got = df.set_index("repairs")[["passes", "null_ahead", "null_separable"]]
    assert tuple(got.loc["shipped"]) == (31, 32, 19), got.loc["shipped"]
    assert tuple(got.loc["pg_tiefair+rma_abs"]) == (33, 32, 22), got.loc["pg_tiefair+rma_abs"]
    assert got.loc["nodc", "passes"] == 32, got.loc["nodc"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="score the replacement null for one model")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()
    if args.dataset:
        score_pool(args.dataset, args.arch, args.workers)
        return

    pd.set_option("display.width", 250, "display.max_colwidth", 40)
    pool = pool_check()
    out = RES / "dataset_mean_pool.csv"
    pool.to_csv(out, index=False)
    sizes = pool.drop_duplicates(["dataset", "arch"])
    print("=== mean Grad-CAM pool per model: published (index >= 100) vs new (index >= 200) ===")
    print(sizes[["dataset", "arch", "n_maps", "pool_published", "pool_published_zero", "pool_new",
                 "pool_new_zero"]].to_string(index=False))
    print("\n=== shipped localisation tests whose verdict changes ===")
    print(pool[pool.changed][["dataset", "arch", "metric", "best_null_pub", "best_null_new",
                              "margin_pub", "margin_new", "ci_lo_pub", "ci_lo_new", "passes_pub",
                              "passes_new", "null_wins_pub", "null_wins_new"]].to_string(index=False))
    for side in ("pub", "new"):
        print(f"{side}: pass {int(pool[f'passes_{side}'].sum())}, null ahead "
              f"{int(pool[f'null_wins_{side}'].sum())}, separable {int(pool[f'null_sep_{side}'].sum())}; "
              f"dataset_mean best null in {int((pool[f'best_null_{side}'] == 'dataset_mean').sum())}, "
              f"rank among nulls {pool[f'dataset_mean_rank_{side}'].value_counts().sort_index().to_dict()}")
    print(f"verdicts changed: {int(pool.changed.sum())} of {len(pool)}; best null changed in "
          f"{int((pool.best_null_pub != pool.best_null_new).sum())}")
    print(f"Saved -> {out}\n")

    comb = combined()
    out = RES / "localisation_repairs_combined.csv"
    comb.to_csv(out, index=False)
    print("\n=== open tests (78) with the shipped choices replaced ===")
    print(comb.to_string(index=False))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
