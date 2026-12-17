"""Permutation-corrected localisation scoring — the sAUC analogue for attribution XAI.

The problem. Gaze-saliency prediction hit this exact wall: a centre prior scores AUC 0.78 on MIT300
against a single human observer's 0.80, yet chance, 0.51, on sAUC (Bylinskii et al. 2019, Tab. 3).
The verdict on a map that ignores the image is set by the metric, not by the map. That field treated
it as a defect in the *metric* and fixed it, with shuffled AUC (which scores an image's map against another image's
fixations, so a centre prior scores at chance by construction), permutation controls, Centre-Negative
and explicit benchmark policy on whether centre bias is included or subtracted.

The construction is borrowed, not invented here: shuffled ROC is Tatler et al. (2005), sAUC as
centre-bias correction is Zhang et al. (2008), information gain over a centre prior is Kümmerer et al.
(2015), and the centred-Gaussian null already serves as a no-learning baseline for weakly-supervised
localisation in Choe et al. (CVPR 2020).

The correction (the paper's Eq. 1), for any localisation metric s(attribution, mask):

    raw_i       = s(a_i, m_i)                    the usual score
    permuted_i  = mean_{j != i} s(a_i, m_j)      the same map against everyone else's mask
    corrected_i = raw_i - permuted_i             (permuted_i - raw_i if lower is better)

so positive = the map localises its own image better than someone else's. An explanation independent
of its input draws raw and permuted from the same distribution, so the mean corrected score is zero
*by construction, not by luck*; for a map identical across images it is zero exactly, by algebra.
It cannot be gamed by a spatial prior however well tuned.

Two entry points:

    corrected_scores(score_fn, attributions, masks)    any per-image metric, as a callable
    quantus_corrected_scores(metric, attributions, masks, images)
                                                        a Quantus localisation metric instance
    delta(attributions, masks)                          off-annotation mass in closed form: the
                                                        special case the n^2 pairing reduces to
                                                        one matrix product for

Results are in the paper.
"""
from __future__ import annotations

import inspect
from typing import Callable

import numpy as np

DEFAULT_N_BOOT = 2000

# score_fn(a_batch, s_batch, x_batch) -> (k,) per-pair scores, where row k pairs attribution
# a_batch[k] with mask s_batch[k] and input x_batch[k] (x_batch is None if no images were given).
# A Quantus-style "one score per image of the batch" function has exactly this shape.
ScoreFn = Callable[..., np.ndarray]


# --------------------------------------------------------------------------------------
# Off-annotation mass: the closed form
# --------------------------------------------------------------------------------------

def off_mask_matrix(attributions: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """M[i, j] = share of |attributions[i]| falling outside masks[j], for every pair.

    Normalising each map to unit mass first turns the whole n^2 pairing into a single
    (n, HW) @ (HW, n) product, which is what makes the exact permutation affordable rather than
    something to subsample.

    Rows whose attribution is all-zero become NaN: such a map has no mass to place, and averaging
    it in as a zero would silently reward a degenerate explanation.
    """
    a = np.abs(np.asarray(attributions, dtype=np.float64)).reshape(len(attributions), -1)
    totals = a.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(totals > 0, a / totals, np.nan)
    outside = (~np.asarray(masks, dtype=bool)).reshape(len(masks), -1).astype(np.float64)
    if a.shape[1] != outside.shape[1]:
        raise ValueError(f"attribution and mask geometry differ: {a.shape[1]} vs {outside.shape[1]}")
    return a @ outside.T


def off_mask_mass(a_batch: np.ndarray, s_batch: np.ndarray,
                  x_batch: np.ndarray | None = None) -> np.ndarray:
    """Per-pair off-annotation mass as a `ScoreFn` (lower is better).

    The same quantity as one entry of `off_mask_matrix`, in the form `corrected_scores` takes, so
    that the general path can be checked against the closed form: with `higher_is_better=False`
    and `screen_nan=False` it reproduces `delta` up to floating-point rounding.
    """
    a = np.abs(np.asarray(a_batch, dtype=np.float64)).reshape(len(a_batch), -1)
    outside = ~np.asarray(s_batch, dtype=bool).reshape(len(s_batch), -1)
    totals = a.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, (a * outside).sum(axis=1) / totals, np.nan)


def raw_and_permuted(pair_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-image (raw, permuted) from the pair matrix: the diagonal, and the row mean without it."""
    n = len(pair_matrix)
    if n < 2:
        raise ValueError("the permutation control needs at least 2 images")
    raw = np.diagonal(pair_matrix).copy()
    perm = (np.nansum(pair_matrix, axis=1) - np.nan_to_num(raw)) / (n - 1)
    return raw, perm


def _summary(corrected: np.ndarray, n_boot: int, seed: int) -> dict:
    """Mean corrected score with a paired percentile-bootstrap CI over images.

    `localises` is ci_lo > 0: the map beats the chance pairing, rather than merely scoring well
    against a mask whose geometry any prior would have matched.
    """
    d = np.asarray(corrected, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "n": int(len(d)), "localises": False}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"delta": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "n": int(len(d)),
            "localises": lo > 0}


def delta(attributions: np.ndarray, masks: np.ndarray,
          n_boot: int = DEFAULT_N_BOOT, seed: int = 0) -> dict:
    """The corrected off-annotation mass, with a paired bootstrap CI over images.

    Returns {'delta', 'ci_lo', 'ci_hi', 'raw', 'permuted', 'n', 'localises'}, with 'raw' and
    'permuted' as means over images. Off-mask mass is lower-is-better, so delta = mean(permuted -
    raw): positive = genuine localisation, as for every other metric.

    This is `corrected_scores(off_mask_mass, attributions, masks, higher_is_better=False,
    screen_nan=False)` computed through one matrix product instead of n^2 calls; use the general
    function for any other metric.
    """
    raw, perm = raw_and_permuted(off_mask_matrix(attributions, masks))
    out = _summary(perm - raw, n_boot, seed)
    return {**out, "raw": float(np.nanmean(raw)), "permuted": float(np.nanmean(perm))}


# --------------------------------------------------------------------------------------
# The general correction: any per-image metric
# --------------------------------------------------------------------------------------

def pair_matrix(score_fn: ScoreFn, attributions: np.ndarray, masks: np.ndarray,
                images: np.ndarray | None = None) -> np.ndarray:
    """M[i, j] = s(a_i, m_j), with x_i as the input, for every pair: n calls of n pairs each.

    One call per attribution, pairing it with every mask at once, keeps memory at one batch of n
    and lets a vectorised metric work across masks. The attribution and image are broadcast
    (read-only views, not copies) - a score_fn that writes into its inputs will raise rather than
    corrupt the next pair. The image travels with the attribution because it is the image that
    was explained; only the mask is permuted.
    """
    a = np.asarray(attributions)
    s = np.asarray(masks)
    x = None if images is None else np.asarray(images)
    n = len(a)
    if len(s) != n or (x is not None and len(x) != n):
        raise ValueError(f"need one mask (and image) per attribution: {n} attributions, "
                         f"{len(s)} masks" + ("" if x is None else f", {len(x)} images"))
    m = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        ai = np.broadcast_to(a[i], (n, *a.shape[1:]))
        xi = None if x is None else np.broadcast_to(x[i], (n, *x.shape[1:]))
        row = np.asarray(score_fn(ai, s, xi), dtype=np.float64).reshape(-1)
        if row.shape != (n,):
            raise ValueError(f"score_fn returned {row.shape[0]} scores for {n} pairs")
        m[i] = row
    return m


def screen(pair_matrices: np.ndarray) -> np.ndarray:
    """Indices of the images every pair matrix can score. Pass one (n, n) matrix, or a stack
    (k, n, n) - one per method - to put every method on the same image set, which is what makes
    raw comparisons across methods paired.

    Why this exists: NaNs break the identity that makes a content-free map score zero. A metric
    returns NaN for an empty mask (or, for AUC, one covering the whole frame), which blanks an
    entire *column*, and for an all-zero map, which blanks an entire *row*. Those images are
    removed. Testing for "any NaN" first would be wrong: one bad column puts a NaN in every row and
    would screen out the whole dataset.

    The two causes are not exhaustive: Quantus's AttributionLocalisation returns NaN when its
    inside/total ratio exceeds 1 by floating-point rounding, which depends on the (a_i, m_j) pair.
    Any image whose row or column still carries a NaN after the first pass is dropped too, so the
    result is always a fully finite submatrix.
    """
    stack = np.asarray(pair_matrices, dtype=np.float64)
    if stack.ndim == 2:
        stack = stack[None]
    nan = np.isnan(stack)
    bad_col = nan.all(axis=1).any(axis=0)
    bad_row = nan.all(axis=2).any(axis=0)
    keep = np.flatnonzero(~(bad_col | bad_row))
    sub = np.isnan(stack[:, keep][:, :, keep]).any(axis=0)
    if sub.any():
        keep = keep[~(sub.any(axis=0) | sub.any(axis=1))]
    return keep


def corrected_from_matrix(pair_matrix: np.ndarray, higher_is_better: bool = True,
                          keep: np.ndarray | None = None, n_boot: int = DEFAULT_N_BOOT,
                          seed: int = 0) -> dict:
    """Eq. 1 from a precomputed pair matrix, restricted to `keep` (all images if None).

    Restricting first matters: the permuted score is a mean over the *kept* masks, so an image
    dropped by `screen` leaves both the diagonal and every other row's baseline.

    Returns per-image arrays 'raw', 'permuted', 'corrected' and 'index' (which input images they
    are), plus the summary 'delta' (mean corrected score), 'ci_lo', 'ci_hi', 'n', 'localises' -
    the keys `gate` reads, so a dict of these goes straight into the acceptance test.
    """
    m = np.asarray(pair_matrix, dtype=np.float64)
    idx = np.arange(len(m)) if keep is None else np.asarray(keep, dtype=int)
    raw, perm = raw_and_permuted(m[np.ix_(idx, idx)])
    corrected = raw - perm if higher_is_better else perm - raw
    return {"raw": raw, "permuted": perm, "corrected": corrected, "index": idx,
            **_summary(corrected, n_boot, seed)}


def corrected_scores(score_fn: ScoreFn, attributions: np.ndarray, masks: np.ndarray,
                     images: np.ndarray | None = None, higher_is_better: bool = True,
                     screen_nan: bool = True, n_boot: int = DEFAULT_N_BOOT,
                     seed: int = 0) -> dict:
    """Permutation-corrected scores for an arbitrary per-image localisation metric (Eq. 1).

    `score_fn(a_batch, s_batch, x_batch)` returns one score per row - see `ScoreFn`. Evaluates
    the full n x n pairing (n^2 metric evaluations: the exact permutation, not a subsample), drops
    images no pairing can score (`screen`, unless `screen_nan=False`), and returns what
    `corrected_from_matrix` returns plus the full pair matrix under 'matrix'.

    For several methods on the same images, build each `pair_matrix`, `screen` their stack once,
    and call `corrected_from_matrix` with that `keep` - that is how the benchmark scores them.
    """
    m = pair_matrix(score_fn, attributions, masks, images)
    keep = screen(m) if screen_nan else None
    if keep is not None and len(keep) < 2:
        raise ValueError(f"only {len(keep)} image(s) left after screening out NaN pairs")
    return {**corrected_from_matrix(m, higher_is_better, keep, n_boot, seed), "matrix": m}


# --------------------------------------------------------------------------------------
# Quantus localisation metrics
# --------------------------------------------------------------------------------------
#
# Written against Quantus 0.5.3 (PointingGame, AttributionLocalisation, RelevanceMassAccuracy,
# RelevanceRankAccuracy, TopKIntersection, AUC), but duck-typed: nothing here imports quantus.

def _drop_channel(arr: np.ndarray) -> np.ndarray:
    """(n, 1, H, W) -> (n, H, W); anything else unchanged."""
    a = np.asarray(arr)
    return a[:, 0] if a.ndim == 4 and a.shape[1] == 1 else a


def quantus_preprocess(metric, attributions: np.ndarray) -> np.ndarray:
    """What `Metric.__call__` does to an attribution batch before scoring it, replicated.

    Normalise the whole batch with the metric's own `normalise_func` (functools.partial already
    holds its kwargs), then take absolute values if the metric asks for it - in that order, as in
    `general_preprocess`. Note Quantus's default `normalise_by_max` divides by the maximum over
    the *whole batch*, not per image; the localisation metrics are invariant to that scale except
    through floating-point rounding (which is what decides AttributionLocalisation's NaNs), so to
    reproduce a `__call__` score exactly, preprocess the same batch you would have passed to it.
    """
    a = np.asarray(attributions, dtype=np.float64)
    if metric.normalise:
        a = metric.normalise_func(a)
    if metric.abs:
        a = np.abs(a)
    return a


def quantus_score_fn(metric, via: str = "instance") -> ScoreFn:
    """A `ScoreFn` that scores pairs with a Quantus localisation metric instance.

    via="instance" (default) calls the metric's own `evaluate_instance` per pair on attributions
    already put through `quantus_preprocess`. It exists because `__call__` cannot be asked for
    off-diagonal pairs except by building a batch for each, and because `__call__` refuses some
    nulls outright: `assert_attributions` rejects a batch whose elements are all 1.0, which is
    what the constant map becomes after `normalise_by_max` - the one null whose corrected score is
    analytically zero.

    via="call" goes through the public `Metric.__call__`, one batch per attribution (a_i repeated
    against every mask), with x_batch / y_batch / a_batch / s_batch as Quantus expects them. It is
    slower, normalises each batch by its own maximum, and raises where Quantus refuses a map; use
    it to check the instance path on a Quantus version other than 0.5.3.
    """
    if via == "instance":
        takes_x = "x" in inspect.signature(metric.evaluate_instance).parameters

        def score_fn(a, s, x):
            out = np.empty(len(a), dtype=np.float64)
            for k in range(len(a)):
                if takes_x:
                    # AttributionLocalisation reads only x.shape[1:] (for its size ratio), so a
                    # placeholder of the right spatial shape stands in when no images are given.
                    xk = x[k] if x is not None else np.zeros((1, *a.shape[1:]))
                    out[k] = float(metric.evaluate_instance(x=xk, a=a[k], s=s[k]))
                else:
                    out[k] = float(metric.evaluate_instance(a=a[k], s=s[k]))
            return out
        return score_fn
    if via == "call":
        def score_fn(a, s, x):
            k = len(a)
            xb = (np.asarray(x, dtype=np.float64) if x is not None
                  else np.zeros((k, 1, *a.shape[1:])))
            return np.asarray(metric(model=None, x_batch=xb, y_batch=np.zeros(k, dtype=int),
                                     a_batch=np.array(a, dtype=np.float64),
                                     s_batch=np.asarray(s, dtype=bool)[:, None],
                                     channel_first=True, device="cpu"), dtype=np.float64)
        return score_fn
    raise ValueError(f"via must be 'instance' or 'call', not {via!r}")


def quantus_corrected_scores(metric, attributions: np.ndarray, masks: np.ndarray,
                             images: np.ndarray | None = None, via: str = "instance",
                             higher_is_better: bool = True, screen_nan: bool = True,
                             n_boot: int = DEFAULT_N_BOOT, seed: int = 0) -> dict:
    """Eq. 1 for a Quantus localisation metric: `corrected_scores` with `quantus_score_fn`.

    `metric` is an instance, e.g. quantus.PointingGame(disable_warnings=True); attributions
    (n, H, W) or (n, 1, H, W), masks the same, images (n, C, H, W) channel-first (needed only by
    AttributionLocalisation, and then only for its shape). With via="instance" the whole
    attribution batch is preprocessed once, as `__call__` would preprocess it, so the diagonal is
    the score Quantus returns for this batch. All six shipped localisation metrics are
    higher-is-better.

    Cost: n^2 metric evaluations per method, which for AUC at n=200 and 224x224 is minutes.
    """
    a = _drop_channel(attributions)
    s = _drop_channel(masks).astype(bool)
    if via == "instance":
        a = quantus_preprocess(metric, a)
    return corrected_scores(quantus_score_fn(metric, via), a, s, images, higher_is_better,
                            screen_nan, n_boot, seed)


def gate(null_deltas: dict, tol: float = 0.01) -> tuple[bool, list]:
    """Acceptance test: every null must score delta ~ 0.

    Not optional. If a content-free map survives the correction, the correction is wrong and no
    number derived from it should be reported. `tol` defaults to 0.01, which is the O(1/n)
    leave-one-out term at n=200 plus a small margin for nulls that are only statistically (rather
    than exactly) independent of the image.

    Takes {name: result} where each result is what `delta`, `corrected_scores` or
    `quantus_corrected_scores` returns. Returns (passed, failures), failures as (name, delta).
    """
    bad = [(name, res["delta"]) for name, res in null_deltas.items()
           if not np.isfinite(res["delta"]) or abs(res["delta"]) > tol]
    return (not bad), bad
