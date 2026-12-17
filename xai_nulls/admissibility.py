"""Is a metric usable for ranking explanations at all?

A metric is **admissible** on a dataset iff its best real method beats the *entire* null family with
a paired bootstrap CI over images excluding zero.

Beating the *average* null is not enough. The family is a set of maps none of which contain any
information, so the comparison that matters is against the best of them: a metric a practitioner
could beat by submitting a blob is not one they can use to choose between real methods. The bar
therefore gets harder as the family grows, which is the point — testing one arbitrary baseline is
luck, not a control.

Admissible means the metric passes the null-map test, in the paper's terms. How many tests pass is
reported in the paper.
"""
from __future__ import annotations

import numpy as np

DEFAULT_N_BOOT = 5000


def _oriented(scores: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Flip lower-is-better metrics so 'bigger is better' holds everywhere downstream."""
    s = np.asarray(scores, dtype=np.float64)
    return s if higher_is_better else -s


def paired_margin(real: np.ndarray, null: np.ndarray, n_boot: int = DEFAULT_N_BOOT,
                  seed: int = 0) -> dict:
    """CI for mean(real - null), paired over images."""
    d = np.asarray(real, dtype=np.float64) - np.asarray(null, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {"margin": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": len(d)}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"margin": float(d.mean()), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "n": int(len(d))}


def admissible(real_scores: dict, null_scores: dict, higher_is_better: bool,
               n_boot: int = DEFAULT_N_BOOT, seed: int = 0) -> dict:
    """Test one metric on one dataset.

    `real_scores` / `null_scores` are {method name: per-image score array}, all arrays aligned on
    the same images and in the same order.

    The best real method and the hardest null are each chosen on the dataset *mean*, not per image:
    picking per image would be taking the maximum of a noisy sample and would bias the comparison.
    """
    if not real_scores or not null_scores:
        raise ValueError("need at least one real method and one null")
    rm = {k: np.nanmean(_oriented(v, higher_is_better)) for k, v in real_scores.items()}
    nm = {k: np.nanmean(_oriented(v, higher_is_better)) for k, v in null_scores.items()}
    best_real = max(rm, key=rm.get)
    best_null = max(nm, key=nm.get)

    res = paired_margin(_oriented(real_scores[best_real], higher_is_better),
                        _oriented(null_scores[best_null], higher_is_better), n_boot, seed)
    return {**res, "best_real": best_real, "best_null": best_null,
            "n_nulls": len(null_scores),
            "admissible": bool(res["ci_lo"] > 0),
            # A negative margin means a map with no information outscored every real method.
            "null_wins": bool(res["margin"] < 0)}
