"""The 78 open tests decided once over three training seeds and their images together.

seed_verdicts.py decides each seed on its own and calls a test stable if all three agree. This
script gives one verdict per test that accounts for seeds and images together, via a hierarchical
bootstrap, from the per-image scores already on disk:

  statistic   T = max_j mean_s mean_i real[s, i, j] - max_k mean_s mean_i null[s, i, k]
              the best XAI method against the best null map, both chosen on the seed-averaged
              means; positive favours the XAI method.
  hierarchical  every resample draws three seeds with replacement and, within each drawn seed,
              its images with replacement; both argmaxes are re-run inside every resample
              (selection-aware, as in selective_inference.selection_aware). Basic interval.
  stratified  the three seeds are kept, only images are resampled within each seed. The interval
              then covers image noise for this set of seeds, not seed noise.

Verdicts as in the paper: pass if the interval's lower end is above zero, null ahead if T < 0,
separably if the upper end is also below zero. With three seeds the seed level of the hierarchical
bootstrap is coarse: a resample can hold one seed three times.

Seed runs: seed 42 is the published run; seeds 43/44 are read exactly as seed_verdicts.py reads
them (t43/t44 for the datasets whose s4x split moved, see seed_verdicts.run_tag). Images are
complete cases per seed (si.prepare "complete").

CPU only, about a minute. Run via `sbatch src/slurm/verdicts.sbatch run src/seed_image_bootstrap.py`.
Writes results/seed_image_bootstrap.csv and prints the summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
import seed_verdicts as sv  # noqa: E402
import selective_inference as si  # noqa: E402
import verdict_table as vt  # noqa: E402

N_BOOT = 5000
BOOT_SEED = 20261211
SEEDS = ("s42", "s43", "s44")
OPEN = {"faithfulness": ["faithfulness_correlation", "pixel_flipping", "monotonicity"],
        "localisation": ["pointing_game", "attribution_localisation", "relevance_mass_accuracy",
                         "auc", "top_k_intersection", "relevance_rank_accuracy"]}
RES = al.ROOT / "results"


def wide(frame: pd.DataFrame, higher: bool) -> pd.DataFrame:
    w = frame.pivot_table(index="image", columns="method", values="score", aggfunc="mean")
    return w if higher else -w


def faith_frames(dataset: str, arch: str, seed: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(real, nulls) per-image faithfulness scores of one seed run."""
    if seed == "s42":
        nulls, real = vt.score_frames(dataset, arch)
        return real, nulls
    tag = sv.run_tag(dataset, seed)
    real = pd.read_csv(sv.CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}.csv")
    nulls = pd.read_csv(sv.CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}nulls.csv")
    return real, nulls


def loc_frame(dataset: str, arch: str, seed: str) -> pd.DataFrame | None:
    if seed == "s42":
        return vt.localisation_frames(dataset, arch)
    tag = sv.run_tag(dataset, seed)
    return pd.read_csv(sv.CONTROLS / f"quantus_localisation_per_image_{dataset}_{arch}_{tag}.csv")


def matrices(per_seed: dict[str, tuple[pd.DataFrame, pd.DataFrame]], higher: bool):
    """Per seed: complete-case (real, null) matrices on the arms every seed has."""
    w = {s: (wide(r, higher), wide(n, higher)) for s, (r, n) in per_seed.items()}
    real_cols = sorted(set.intersection(*(set(rw.columns) for rw, _ in w.values())))
    null_cols = sorted(set.intersection(*(set(nw.columns) for _, nw in w.values())))
    out = {}
    for s, (rw, nw) in w.items():
        common = rw.index.intersection(nw.index)
        r, n, _ = si.prepare(rw.loc[common, real_cols].to_numpy(),
                             nw.loc[common, null_cols].to_numpy(), "complete")
        out[s] = (r, n)
    return out, real_cols, null_cols


def decide(mats: dict[str, tuple[np.ndarray, np.ndarray]], seed: int = BOOT_SEED) -> dict:
    seeds = list(mats)
    S = len(seeds)
    if any(len(r) < 2 for r, _ in mats.values()):
        return {"T": np.nan}
    real_hat = np.mean([r.mean(axis=0) for r, _ in mats.values()], axis=0)
    null_hat = np.mean([n.mean(axis=0) for _, n in mats.values()], axis=0)
    t = float(real_hat.max() - null_hat.max())

    rng = np.random.default_rng(seed)
    # Slot t of a resample holds one drawn seed; each (slot, seed) pair gets its own image draw,
    # so a seed drawn twice in one resample is resampled independently both times.
    real_bm = np.empty((S, S, N_BOOT, len(real_hat)))   # (slot, seed, boot, arm)
    null_bm = np.empty((S, S, N_BOOT, len(null_hat)))
    for slot in range(S):
        for k, s in enumerate(seeds):
            r, n = mats[s]
            idx = rng.integers(0, len(r), size=(N_BOOT, len(r)))
            real_bm[slot, k] = r[idx].mean(axis=1)
            null_bm[slot, k] = n[idx].mean(axis=1)
    draw = rng.integers(0, S, size=(N_BOOT, S))
    b = np.arange(N_BOOT)
    real_h = np.mean([real_bm[slot, draw[:, slot], b] for slot in range(S)], axis=0)
    null_h = np.mean([null_bm[slot, draw[:, slot], b] for slot in range(S)], axis=0)
    t_h = real_h.max(axis=1) - null_h.max(axis=1)
    real_s = np.mean([real_bm[slot, slot] for slot in range(S)], axis=0)
    null_s = np.mean([null_bm[slot, slot] for slot in range(S)], axis=0)
    t_s = real_s.max(axis=1) - null_s.max(axis=1)

    out = {"T": round(t, 4), "n_images": "/".join(str(len(r)) for r, _ in mats.values()),
           "best_real_j": int(real_hat.argmax()), "best_null_k": int(null_hat.argmax())}
    for name, ts in (("hier", t_h), ("strat", t_s)):
        q025, q975 = np.percentile(ts, [2.5, 97.5])
        lo, hi = 2 * t - q975, 2 * t - q025
        out.update({f"{name}_lo": round(float(lo), 4), f"{name}_hi": round(float(hi), 4),
                    f"{name}_pass": bool(lo > 0), f"{name}_null": bool(t < 0),
                    f"{name}_sep": bool(hi < 0)})
    return out


def main() -> None:
    e12 = set(pd.read_csv(RES / "quantus_localisation.csv").query("is_null").method)
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        faith = {s: faith_frames(dataset, arch, s) for s in SEEDS}
        for m in OPEN["faithfulness"]:
            per_seed = {s: (r[r.metric == m], n[n.metric == m]) for s, (r, n) in faith.items()}
            mats, rc, nc = matrices(per_seed, m in adm.ALL_HIGHER_IS_BETTER)
            res = decide(mats)
            rows.append({"dataset": dataset, "arch": arch, "category": "faithfulness",
                         "metric": m, **res,
                         "best_real": rc[res["best_real_j"]] if "best_real_j" in res else None,
                         "best_null": nc[res["best_null_k"]] if "best_null_k" in res else None})
        if vt.localisation_frames(dataset, arch) is None:
            continue  # DeepWeeds carries no masks
        loc = {s: loc_frame(dataset, arch, s) for s in SEEDS}
        for m in OPEN["localisation"]:
            per_seed = {}
            for s, f in loc.items():
                g = f[f.metric == m].assign(score=lambda x: x.raw)
                is_null = g.method.isin(e12)
                per_seed[s] = (g[~is_null], g[is_null])
            mats, rc, nc = matrices(per_seed, True)
            res = decide(mats)
            rows.append({"dataset": dataset, "arch": arch, "category": "localisation",
                         "metric": m, **res,
                         "best_real": rc[res["best_real_j"]] if "best_real_j" in res else None,
                         "best_null": nc[res["best_null_k"]] if "best_null_k" in res else None})
    df = pd.DataFrame(rows).drop(columns=["best_real_j", "best_null_k"], errors="ignore")
    assert len(df) == 78, len(df)
    out = RES / "seed_image_bootstrap.csv"
    df.to_csv(out, index=False)

    pub = pd.read_csv(RES / "metric_verdicts.csv")
    pub = pub[(pub.variant == "shipped") & pub.category.isin(OPEN)]
    m = df.merge(pub[["dataset", "arch", "category", "metric", "passes", "null_wins"]],
                 on=["dataset", "arch", "category", "metric"])
    assert len(m) == 78, len(m)
    seeds = pd.read_csv(RES / "seed_verdicts.csv", keep_default_na=False)
    seeds = seeds[(seeds.category == "faithfulness") | (seeds.variant == "shipped")]
    wide_s = seeds.pivot_table(index=["dataset", "arch", "category", "metric"], columns="seed",
                               values="outcome", aggfunc="first").reset_index()
    m = m.merge(wide_s, on=["dataset", "arch", "category", "metric"], how="left")

    print(f"=== 78 open tests, three seeds pooled (n_boot {N_BOOT}) ===")
    print(f"published seed 42: pass {int(m.passes.sum())}, null ahead {int(m.null_wins.sum())}")
    for name in ("hier", "strat"):
        for cat, g in m.groupby("category"):
            print(f"{name:6s} {cat:13s} pass {int(g[f'{name}_pass'].sum()):2d} / {len(g)}  "
                  f"null ahead {int(g[f'{name}_null'].sum()):2d}  "
                  f"separably {int(g[f'{name}_sep'].sum()):2d}")
        print(f"{name:6s} {'all':13s} pass {int(m[f'{name}_pass'].sum()):2d} / {len(m)}  "
              f"null ahead {int(m[f'{name}_null'].sum()):2d}  "
              f"separably {int(m[f'{name}_sep'].sum()):2d}")
        moved = m[(m[f"{name}_pass"] != m.passes) | (m[f"{name}_null"] != m.null_wins)]
        print(f"{name:6s} verdicts differing from seed 42: {len(moved)}")
    pd.set_option("display.width", 250)
    cols = ["dataset", "arch", "metric", "T", "n_images", "hier_lo", "hier_hi", "strat_lo",
            "strat_hi", "hier_pass", "strat_pass", "passes", "s42", "s43", "s44"]
    print("\n=== every test ===")
    print(m[cols].to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
