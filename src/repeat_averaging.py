"""Do the verdicts survive the metrics' own noise? The gate on repeat-averaged scores.

Three metrics are unseeded; this checks the verdicts against per-image scores averaged over
repeated scoring.

`src/slurm/repeats.sbatch` re-scores every real method and every null map (tags `k1`, `k2` and
`nulls_k1`, `nulls_k2`). With the main per-image run as repeat 0 that is k = 3 draws per
(arm, metric, image). This script

  1. averages the k draws per image and puts the averages through the *same* gate as
     `verdict_table.py` - averaging shrinks metric noise by sqrt(k) and leaves between-image
     variance, which is what the bootstrap interval is about, alone;
  2. runs the gate on each draw separately, to show how many verdicts flip from draw to draw;
  3. reports the noise itself: per metric, the SD across draws of a single image's score,
     relative to the SD across images.

It reads per-image CSVs only and writes new files, so no published number can move:
    results/metric_verdicts_repeats.csv     one row per metric x model: single-draw verdicts,
                                            the averaged verdict, and whether they agree
    results/metric_noise.csv                the noise decomposition per metric x model

Usage (CPU, seconds - schedule it):
    sbatch src/slurm/verdicts.sbatch repeats
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admissibility as adm  # noqa: E402
import analysis_lib as al  # noqa: E402
from verdict_table import gate  # noqa: E402

CONTROLS = al.ROOT / "results" / "controls"
METRICS = ("faithfulness_correlation", "pixel_flipping", "monotonicity", "max_sensitivity",
           "sparseness")
NEW_REPEATS = ("k1", "k2", "k3", "k4")


def load(dataset: str, arch: str, tag: str) -> pd.DataFrame | None:
    p = CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def draws(dataset: str, arch: str) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """(real draws, null draws), repeat 0 first. Repeat 0 is loaded exactly as the published
    table loads it, so draw 0 reproduces metric_admissibility.csv row for row."""
    tags = adm.TAG_SETS["native"]
    real = [adm.first_tag(dataset, arch, tags["real"])]
    null = [adm.first_tag(dataset, arch, tags["null"])]
    for k in NEW_REPEATS:
        r, n = load(dataset, arch, k), load(dataset, arch, f"nulls_{k}")
        if r is not None and n is not None:
            real.append(r)
            null.append(n)
    return real, null


def average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean over draws per (method, metric, image). A draw that is non-finite for an image drops
    out of that image's mean rather than poisoning it - the same pairwise policy the gate uses."""
    df = pd.concat([f.assign(draw=i) for i, f in enumerate(frames)], ignore_index=True)
    df = df[np.isfinite(df.score)]
    return df.groupby(["method", "metric", "image"], as_index=False).score.mean()


def noise(frames: list[pd.DataFrame], metric: str) -> tuple[float, float]:
    """(median over arms of the within-image SD across draws, median over arms of the
    between-image SD of the draw-averaged score)."""
    df = pd.concat([f[f.metric == metric].assign(draw=i) for i, f in enumerate(frames)])
    df = df[np.isfinite(df.score)]
    within = df.groupby(["method", "image"]).score.std(ddof=1).groupby("method").mean()
    between = df.groupby(["method", "image"]).score.mean().groupby("method").std(ddof=1)
    return float(within.median()), float(between.median())


def main() -> None:
    ref = pd.read_csv(al.ROOT / "results" / "metric_admissibility.csv").set_index(
        ["dataset", "arch", "metric"])
    rows, noise_rows = [], []
    for dataset, arch in al.ALL_COMBOS:
        real, null = draws(dataset, arch)
        k = len(real)
        if k < 2:
            print(f"[SKIP] {dataset}/{arch}: no repeats yet")
            continue
        real_avg, null_avg = average(real), average(null)
        for metric in METRICS:
            sel = lambda f: f[f.metric == metric]                       # noqa: E731
            singles = [gate(sel(r), sel(n), metric) for r, n in zip(real, null)]
            avg = gate(sel(real_avg), sel(null_avg), metric)
            pub = ref.loc[(dataset, arch, metric)]
            assert singles[0]["passes"] == bool(pub.admissible) and \
                singles[0]["margin"] == pub.margin, f"draw 0 != published: {dataset}/{arch}/{metric}"
            n_pass = sum(s["passes"] for s in singles)
            rows.append({
                "dataset": dataset, "arch": arch, "metric": metric, "k": k,
                "published_passes": bool(pub.admissible), "published_margin": pub.margin,
                "single_draw_passes": n_pass, "single_draw_null_wins":
                    sum(s["null_wins"] for s in singles),
                "single_draws_agree": n_pass in (0, k),
                "single_draw_margin_min": min(s["margin"] for s in singles),
                "single_draw_margin_max": max(s["margin"] for s in singles),
                "avg_best_real": avg["best_real"], "avg_best_null": avg["best_null"],
                "avg_margin": avg["margin"], "avg_ci_lo": avg["ci_lo"], "avg_ci_hi": avg["ci_hi"],
                "avg_passes": avg["passes"], "avg_null_wins": avg["null_wins"],
                "verdict_changed": avg["passes"] != bool(pub.admissible),
            })
            w, b = noise(real + null, metric)
            noise_rows.append({"dataset": dataset, "arch": arch, "metric": metric, "k": k,
                               "sd_across_draws": round(w, 5), "sd_across_images": round(b, 5),
                               "ratio": round(w / b, 3) if b else float("nan")})

    if not rows:
        raise SystemExit("[ABORT] no repeat files found - run src/slurm/repeats.sbatch first")
    df, nz = pd.DataFrame(rows), pd.DataFrame(noise_rows)
    df.to_csv(al.ROOT / "results" / "metric_verdicts_repeats.csv", index=False)
    nz.to_csv(al.ROOT / "results" / "metric_noise.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"=== k = {sorted(df.k.unique())} draws; models with repeats: "
          f"{df.groupby(['dataset', 'arch']).ngroups} of {len(al.ALL_COMBOS)} ===\n")
    per_metric = df.groupby("metric", sort=False).agg(
        cells=("avg_passes", "size"), published=("published_passes", "sum"),
        averaged=("avg_passes", "sum"), changed=("verdict_changed", "sum"),
        draws_disagree=("single_draws_agree", lambda s: int((~s).sum())),
        null_wins_avg=("avg_null_wins", "sum"))
    print(per_metric.to_string())
    print(f"\npublished single draw: {int(df.published_passes.sum())} of {len(df)} pass; "
          f"repeat-averaged: {int(df.avg_passes.sum())} of {len(df)}; "
          f"verdicts changed: {int(df.verdict_changed.sum())}; "
          f"cells where single draws disagree with each other: "
          f"{int((~df.single_draws_agree).sum())}")
    ch = df[df.verdict_changed | ~df.single_draws_agree]
    if not ch.empty:
        print("\ncells that move:\n" + ch[["dataset", "arch", "metric", "published_passes",
              "single_draw_passes", "k", "avg_passes", "avg_margin", "avg_ci_lo",
              "avg_ci_hi"]].to_string(index=False))
    print("\n=== metric noise: SD across draws of one image's score vs SD across images ===\n")
    print(nz.groupby("metric", sort=False)[["sd_across_draws", "sd_across_images", "ratio"]]
          .median().round(4).to_string())


if __name__ == "__main__":
    main()
