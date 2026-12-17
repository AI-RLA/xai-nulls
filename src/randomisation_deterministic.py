"""Randomisation metrics with only the deterministic XAI methods.

Random Logit and MPRT re-explain the image and compare the new map with the stored one. LIME and
KernelSHAP are not seeded (explain.py), so a second call returns a different map even when nothing
changed, and that Monte-Carlo noise reads as sensitivity to the class or the weights. They are the
best XAI method on Random Logit in nine of ten tests. This repeats both primary rows with the real
family restricted to Integrated Gradients, Grad-CAM, ViT Grad-CAM and Attention Rollout, against the
same null family (verdict_table.gate, Random Logit with the per-image-seeded noise).

CPU only. Run via `sbatch src/slurm/verdicts.sbatch run src/randomisation_deterministic.py`.
Writes results/randomisation_deterministic.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import verdict_table as vt  # noqa: E402

DETERMINISTIC = {"gradcam", "vit_gradcam", "integrated_gradients", "attention_rollout"}
SOURCES = {"mprt": "mprt_repaired_last", "random_logit": "random_logit"}


def main() -> None:
    rows = []
    for dataset, arch in al.ALL_COMBOS:
        nulls, real = vt.score_frames(dataset, arch)
        for metric, source in SOURCES.items():
            n_g, r_g = nulls[nulls.metric == source], real[real.metric == source]
            if metric == "random_logit":
                noise = pd.read_csv(vt.CONTROLS / f"random_logit_noise_per_image_{dataset}_{arch}.csv")
                n_g = pd.concat([n_g[n_g.method != "random_uniform"], noise.drop(columns="is_null")],
                                ignore_index=True)
            for family, r in (("all", r_g), ("deterministic", r_g[r_g.method.isin(DETERMINISTIC)])):
                res = vt.gate(r, n_g, source)
                rows.append({"dataset": dataset, "arch": arch, "metric": metric, "family": family, **res})
    df = pd.DataFrame(rows)
    out = al.ROOT / "results" / "randomisation_deterministic.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df[["dataset", "arch", "metric", "family", "best_real", "n", "margin", "ci_lo", "passes"]]
          .to_string(index=False))
    print("\n" + df.groupby(["metric", "family"]).agg(passes=("passes", "sum"), tests=("passes", "size"),
                                                      margin_min=("margin", "min"),
                                                      margin_max=("margin", "max")).to_string())
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
