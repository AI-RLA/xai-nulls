"""Selection-aware inference for "does the best real method beat the best null?".

`src/admissibility.py` picks `best_real` and `best_null` by argmax over dataset means, then
bootstraps their paired difference. Both arms are selected by argmax on the same images the
interval uses, so the naive interval's coverage is unknown. The naive interval proved
conservative; this construction is kept because its coverage is known.

Two constructions put the selection inside the resampling:

1. Selection-aware bootstrap of T = max_j mean(real_j) - max_k mean(null_k), with both argmaxes
   re-run in every resample. The basic interval [2T - q975, 2T - q025] is quoted, because for a
   max-statistic the percentile interval is centred on the biased bootstrap distribution.
   `bias = mean(T*) - T` is the winner's curse the naive procedure absorbs.
2. Split-sample selection: argmaxes on a random half, margin on the held-out half, repeated over
   many splits. Unbiased by construction, at half the power.

Missing data (`nan_policy`): "pairwise" keeps every image and drops non-finite values per arm, as
admissibility.py does; "complete" keeps only images finite in every arm. The NaNs come from
degenerate maps (`vit_gradcam` is all-zero on 2-5% of images) and from Monotonicity's refusals.

Analysis-only: pure numpy over per-image score matrices, no model, no GPU.
"""
from __future__ import annotations

import numpy as np

N_BOOT = 5000
BOOT_SEED = 20260823
N_SPLITS = 2000


def prepare(real: np.ndarray, null: np.ndarray,
            nan_policy: str = "complete") -> tuple[np.ndarray, np.ndarray, int]:
    """Apply the missing-data policy. Returns (real, null, n_dropped).

    "complete" drops any image that is non-finite in any arm; "pairwise" keeps everything and
    leaves the NaNs to the nanmeans below, which is what admissibility.py effectively does.
    Non-finite values are canonicalised to NaN either way so +/-inf cannot poison a mean.
    """
    real = np.where(np.isfinite(real), real, np.nan).astype(np.float64)
    null = np.where(np.isfinite(null), null, np.nan).astype(np.float64)
    if nan_policy == "pairwise":
        return real, null, 0
    if nan_policy != "complete":
        raise ValueError(f"nan_policy must be 'complete' or 'pairwise', got {nan_policy!r}")
    keep = np.isfinite(real).all(axis=1) & np.isfinite(null).all(axis=1)
    return real[keep], null[keep], int((~keep).sum())


def _nanmean(a: np.ndarray, axis: int) -> np.ndarray:
    """nanmean without the all-NaN-slice warning; an empty slice yields NaN, as it should."""
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, axis=axis)


def margin(real: np.ndarray, null: np.ndarray) -> float:
    """T = max_j mean(real_j) - max_k mean(null_k), oriented so positive = the real method wins."""
    return float(np.nanmax(_nanmean(real, 0)) - np.nanmax(_nanmean(null, 0)))


def _boot_means(mat: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(n_boot, n_arms) column means under each resample. One gather, one reduction."""
    return _nanmean(mat[idx], 1)


def selection_aware(real: np.ndarray, null: np.ndarray, n_boot: int = N_BOOT,
                    seed: int = BOOT_SEED) -> dict:
    """Bootstrap the whole select-then-compare procedure. See construction 1 above."""
    n = len(real)
    if n < 2:
        return {k: float("nan") for k in
                ("margin", "sel_lo", "sel_hi", "pct_lo", "pct_hi", "bias", "naive_lo", "naive_hi")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    t_star = (np.nanmax(_boot_means(real, idx), axis=1)
              - np.nanmax(_boot_means(null, idx), axis=1))
    t = margin(real, null)
    q025, q975 = np.nanpercentile(t_star, [2.5, 97.5])

    # The naive interval admissibility.py computes, on the same resamples, for a like-for-like
    # comparison: argmaxes frozen on the full sample, then only that one paired difference varies.
    j = int(np.nanargmax(_nanmean(real, 0)))
    k = int(np.nanargmax(_nanmean(null, 0)))
    d = real[:, j] - null[:, k]
    naive = _nanmean(d[idx], 1)
    n025, n975 = np.nanpercentile(naive, [2.5, 97.5])

    return {"margin": t,
            "sel_lo": float(2 * t - q975), "sel_hi": float(2 * t - q025),
            "pct_lo": float(q025), "pct_hi": float(q975),
            "bias": float(np.nanmean(t_star) - t),
            "naive_lo": float(n025), "naive_hi": float(n975),
            "best_real": j, "best_null": k}


def split_sample(real: np.ndarray, null: np.ndarray, n_splits: int = N_SPLITS,
                 seed: int = BOOT_SEED) -> dict:
    """Select the two arms on one half, estimate the margin on the other. See construction 2."""
    n = len(real)
    if n < 4:
        return {"split_margin": float("nan"), "split_frac_positive": float("nan"),
                "split_lo": float("nan")}
    rng = np.random.default_rng(seed)
    half = n // 2
    out = np.empty(n_splits)
    for b in range(n_splits):
        perm = rng.permutation(n)
        sel, est = perm[:half], perm[half:]
        j = int(np.nanargmax(_nanmean(real[sel], 0)))
        k = int(np.nanargmax(_nanmean(null[sel], 0)))
        out[b] = np.nanmean(real[est, j]) - np.nanmean(null[est, k])
    return {"split_margin": float(np.nanmedian(out)),
            "split_frac_positive": float(np.nanmean(out > 0)),
            "split_lo": float(np.nanpercentile(out, 2.5))}


def family_size_curve(real: np.ndarray, null: np.ndarray, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED) -> list[dict]:
    """Admissibility as a function of how many nulls the family contains.

    The obvious objection to a family-based criterion is that the family was grown until the
    metrics failed. This answers it quantitatively: every subset of the family is evaluated, so
    the reader can see the verdict at family size 1 (the single-baseline test the field actually
    runs) alongside the verdict at the full size, and which individual null does the damage.

    All subsets share one set of bootstrap resamples, so the whole curve costs one gather.
    """
    from itertools import combinations
    n, n_null = len(real), null.shape[1]
    if n < 2:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    real_boot = np.nanmax(_boot_means(real, idx), axis=1)   # (n_boot,)
    null_boot = _boot_means(null, idx)                      # (n_boot, n_null)
    real_hat = np.nanmax(_nanmean(real, 0))
    null_hat = _nanmean(null, 0)

    rows = []
    for m in range(1, n_null + 1):
        for subset in combinations(range(n_null), m):
            s = list(subset)
            t = float(real_hat - np.nanmax(null_hat[s]))
            t_star = real_boot - np.nanmax(null_boot[:, s], axis=1)
            q975 = float(np.nanpercentile(t_star, 97.5))
            rows.append({"family_size": m, "subset": subset,
                         "margin": t, "sel_lo": 2 * t - q975,
                         "admissible": bool(2 * t - q975 > 0)})
    return rows
