"""Faithfulness, robustness and Sparseness against nulls that see the image.

Adds the image-only maps (Sobel, excess green, native and @bl7) to the null family of the five
faithfulness/robustness/Sparseness metrics. `src/slurm/content_faithfulness.sbatch` scores the four
maps into results/controls/faithfulness_per_image_<combo>_content.csv; this script re-decides every
cell of the five metrics with the published null family extended by them, and prints what moves.

CPU only. Run through `sbatch src/slurm/verdicts.sbatch content`.
Writes results/metric_verdicts_content_faithfulness.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import verdict_table as vt  # noqa: E402

METRICS = ["faithfulness_correlation", "pixel_flipping", "monotonicity", "max_sensitivity",
           "sparseness"]


def main() -> None:
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        p = vt.CONTROLS / f"faithfulness_per_image_{dataset}_{arch}_content.csv"
        if not p.exists():
            print(f"[SKIP] {p.name} not scored yet")
            continue
        content = pd.read_csv(p)
        nulls, real = vt.score_frames(dataset, arch)
        for m in METRICS:
            r, n, c = real[real.metric == m], nulls[nulls.metric == m], content[content.metric == m]
            base = vt.gate(r, n, m)
            ext = vt.gate(r, pd.concat([n, c], ignore_index=True), m)
            only = vt.gate(r, c, m)
            if not (base and ext and only):
                continue
            rows.append({"dataset": dataset, "arch": arch, "metric": m,
                         "best_real": base["best_real"],
                         "pub_best_null": base["best_null"], "pub_margin": base["margin"],
                         "pub_ci_lo": base["ci_lo"], "pub_passes": base["passes"],
                         "pub_null_wins": base["null_wins"],
                         "ext_best_null": ext["best_null"], "ext_margin": ext["margin"],
                         "ext_ci_lo": ext["ci_lo"], "ext_ci_hi": ext["ci_hi"],
                         "ext_passes": ext["passes"], "ext_null_wins": ext["null_wins"],
                         "img_best_null": only["best_null"], "img_margin": only["margin"],
                         "img_ci_lo": only["ci_lo"], "img_ci_hi": only["ci_hi"],
                         "img_passes": only["passes"], "img_null_wins": only["null_wins"],
                         "n": ext["n"]})
    df = pd.DataFrame(rows)
    out = al.ROOT / "results" / "metric_verdicts_content_faithfulness.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print("=== per metric: published family | + image-only maps | image-only maps alone ===")
    for m, g in df.groupby("metric", sort=False):
        print(f"{m:26s} pass {int(g.pub_passes.sum())} -> {int(g.ext_passes.sum())} / {len(g)}   "
              f"null wins {int(g.pub_null_wins.sum())} -> {int(g.ext_null_wins.sum())}   "
              f"image-only alone: pass {int(g.img_passes.sum())}, wins {int(g.img_null_wins.sum())}; "
              f"binding: {', '.join(f'{k} x{v}' for k, v in g.ext_best_null.value_counts().items())}")
    ch = df[(df.pub_passes != df.ext_passes) | (df.pub_null_wins != df.ext_null_wins)]
    print(f"\n=== cells whose verdict changes: {len(ch)} ===")
    print(ch.to_string(index=False))
    print("\n=== all cells ===")
    print(df.to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
