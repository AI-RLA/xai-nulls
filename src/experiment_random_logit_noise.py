"""Random Logit against a noise null that is valid for it.

Scores Random Logit with `random_uniform@img` (explain.random_uniform_image_batch): uniform noise
seeded per image, so the map does not depend on the batch it arrives in, and being content-free it
is the same whichever class is explained. Expected SSIM = 1.0 on every image, for every model, on
the same images as the randomisation run of experiment_quantus_coverage.py.

Output: results/controls/random_logit_noise_per_image_<dataset>_<arch>.csv, in the coverage
schema. src/verdict_table.py uses it for `random_uniform` on the Random Logit row.

Usage (GPU, minutes - the arm never runs the model, but Quantus wants one on a device):
    sbatch src/slurm/random_logit_noise.sbatch
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
import experiment_quantus_coverage as cov  # noqa: E402
from explain import random_uniform_image_batch  # noqa: E402

ARM = "random_uniform@img"
N_EVAL = cov.DEFAULT_N["randomisation"]


def main() -> None:
    from quantus.metrics.randomisation import RandomLogit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = []
    for dataset, arch in al.ALL_COMBOS:
        images, labels, _arms, _nulls = cov.load_arms(dataset, arch, N_EVAL, only=[])
        model, n_classes = cov.load_model(dataset, arch, device)
        x, y = np.asarray(images, dtype=np.float32), np.asarray(labels)

        a_batch = random_uniform_image_batch(x)
        # The property the batch-seeded null lacks, checked before anything is scored.
        alone = np.concatenate([random_uniform_image_batch(x[i:i + 1]) for i in range(len(x))])
        assert np.array_equal(a_batch, alone), "per-image seeding is not batch-shape invariant"

        explain_func = cov.make_explain_func(arch, ARM, device, dataset, 2, 16)
        metric = RandomLogit(disable_warnings=True, return_aggregate=False, num_classes=n_classes)
        scores = np.asarray(metric(model=model, x_batch=x, y_batch=y,
                                   a_batch=cov.as_a_batch(a_batch).copy(), channel_first=True,
                                   device=str(device), explain_func=explain_func,
                                   batch_size=len(x)), dtype=float)

        out = al.ROOT / "results" / "controls" / f"random_logit_noise_per_image_{dataset}_{arch}.csv"
        pd.DataFrame({"dataset": dataset, "arch": arch, "method": ARM, "is_null": True,
                      "metric": "random_logit", "image": np.arange(len(scores)),
                      "score": scores}).to_csv(out, index=False)
        summary.append({"dataset": dataset, "arch": arch, "n": len(scores),
                        "mean": scores.mean(), "min": scores.min(), "max": scores.max()})
        print(f"{dataset}/{arch}: random_logit({ARM}) mean {scores.mean():.6f} "
              f"min {scores.min():.6f} max {scores.max():.6f} -> {out.name}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
