"""The null family: explanations that contain no information about the input.

Why a *family* and not a baseline. The XAI literature that reports a content-free control at all
reports one uniform-random map, and describes it as the "theoretical lower bound". That framing
assumes the null is a floor. It is not: on the paper's benchmark different members of this family
take *first place* on different metrics, for reasons that follow from what each map is:

    centred_gaussian(sigma=20)   a tight blob is maximally sparse          (Sparseness)
    centred_gaussian(sigma=100)  a flat blob is maximally stable           (Max-Sensitivity)
    random_uniform               unstructured noise                        (Pixel-Flipping)
    dataset_mean                 the model's own average spatial prior     (Monotonicity,
                                                                            Faithfulness Correlation)

Two of those are at *opposite ends of one parameter*, which is exactly why a single mid-sigma blob
masks both. So which null wins is a property of the metric, not of the null - and a single random
baseline is not a control, it is a coin flip over which one you happened to pick.

Every function here returns (batch, H, W) float32 and is a pure function of shape - except
`random_uniform`, which is seeded from each image's own bytes so it stays reproducible, and
`dataset_mean`, which is built once from held-out real attributions. Which null wins where, and by
how much, is reported in the paper.
"""
from __future__ import annotations

import hashlib

import numpy as np

# The sigmas worth sweeping. 20 and 100 are the load-bearing ones: they are where Sparseness and
# Max-Sensitivity respectively fail, and a sweep that omits either will report a clean bill of
# health it has not earned.
DEFAULT_SIGMAS = (20, 40, 56, 70, 100)


def constant(batch: int, size: int) -> np.ndarray:
    """A flat map. No content and no structure: the degenerate end of the family.

    A metric that does not rank this last is not measuring explanation quality.
    """
    return np.ones((batch, size, size), dtype=np.float32)


def centred_gaussian(batch: int, size: int, sigma: float = 56) -> np.ndarray:
    """One fixed blob, repeated for every image. Structure without content.

    Under a perturbation-stability metric this scores perfectly by construction: perturbing the
    input cannot change an explanation that never read it.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    blob = np.exp(-(((yy - c) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2)))
    return np.repeat(blob[None].astype(np.float32), batch, axis=0)


def _as_numpy(images) -> np.ndarray:
    """Accept a numpy array or a (CPU) torch tensor without importing torch."""
    if hasattr(images, "detach"):
        images = images.detach().cpu().numpy()
    return np.asarray(images)


def _seed(arr: np.ndarray) -> int:
    """blake2b of the array's bytes, 8-byte digest, little-endian: the benchmark's hash."""
    return int.from_bytes(hashlib.blake2b(arr.tobytes(), digest_size=8).digest(), "little")


def random_uniform(images: np.ndarray) -> np.ndarray:
    """Unstructured noise, each image's map seeded from that image's own bytes.

    Deterministic in the image but carrying no information about the model, and - because the
    seed is per image - independent of which other images share the batch: image i gets the same
    map alone, in any batch, at any position. That is what makes it a valid null for a metric
    that re-invokes the explainer at a different batch shape (Quantus's RandomLogit re-explains
    one image at a time; a batch-seeded map comes back as an unrelated map there). Images are
    hashed as C-contiguous float32 (C, H, W), which makes the maps identical to the benchmark's
    per-image noise (`explain.random_uniform_image_batch`, "random_uniform@img").

    Note it is the *opposite* extreme to `centred_gaussian` under stability metrics: a perturbed
    input hashes differently and decorrelates the map completely, so this null is maximally
    unstable. Both extremes are informative, which is the argument for the family.
    """
    raw = np.ascontiguousarray(_as_numpy(images), dtype=np.float32)
    out = np.empty((raw.shape[0], *raw.shape[-2:]), dtype=np.float32)
    for i, img in enumerate(raw):
        out[i] = np.random.default_rng(_seed(img)).random(raw.shape[-2:], dtype=np.float32)
    return out


def random_uniform_batch(images: np.ndarray) -> np.ndarray:
    """Unstructured noise seeded ONCE from the bytes of the whole batch. Not the default.

    Kept only to reproduce stored maps scored with the benchmark's `explain.random_uniform_batch`
    (its `random_uniform` arm on every metric except Random Logit), byte for byte. A map here is
    a function of the batch, not of the image: the same image gets a different map in a different
    batch. That is harmless for a metric that scores a stored map once, and invalid for one that
    re-explains images in other batch shapes (Random Logit). Use `random_uniform` unless you are
    reproducing those stored maps.
    """
    raw = np.ascontiguousarray(_as_numpy(images))
    rng = np.random.default_rng(_seed(raw))
    return rng.random((raw.shape[0], *raw.shape[-2:]), dtype=np.float32)


def dataset_mean(batch: int, heldout_attributions: np.ndarray) -> np.ndarray:
    """The average real attribution over held-out images, repeated for every input.

    The sharpest null in the family: it has the dataset's spatial prior baked in - it is literally
    where this model's attributions land on average - while remaining completely independent of the
    image being explained. A metric fooled by `centred_gaussian` might be excused as fooled by a
    coincidence of shape; one fooled by this is rewarding the dataset's acquisition geometry.

    `heldout_attributions` must come from images the metric will NOT score, or the null is fitted
    to its own test set and its win means nothing.
    """
    a = np.abs(np.asarray(heldout_attributions, dtype=np.float64))
    totals = a.sum(axis=(1, 2), keepdims=True)
    keep = totals.squeeze() > 0            # all-zero maps have no mass to normalise
    if not keep.any():
        raise ValueError("every held-out attribution is all-zero")
    mean = (a[keep] / totals[keep]).mean(axis=0)
    mean = (mean / mean.max()).astype(np.float32)
    return np.repeat(mean[None], batch, axis=0)


def family(size: int, heldout_attributions: np.ndarray | None = None,
           sigmas: tuple = DEFAULT_SIGMAS) -> dict:
    """{name: callable(images) -> (B, H, W)} for the whole family.

    `dataset_mean` is included only when held-out attributions are supplied, because without them
    it cannot be built honestly. `random_uniform` is the per-image-seeded one, so a member's map
    for an image does not depend on the batch it is scored in.
    """
    out: dict = {"constant": lambda im: constant(len(im), size)}
    for s in sigmas:
        out[f"centred_gaussian@s{s}"] = (
            lambda im, s=s: centred_gaussian(len(im), size, s))
    out["random_uniform"] = random_uniform
    if heldout_attributions is not None:
        out["dataset_mean"] = lambda im: dataset_mean(len(im), heldout_attributions)
    return out


# --------------------------------------------------------------------------------------
# Image-only nulls: they read the image, never the model
# --------------------------------------------------------------------------------------
#
# Every null above ignores its input, so the permutation correction (correction.py) sends it to
# zero by construction - and once it is zero it no longer competes: the corrected test reduces to
# "is the score above zero". These maps use the pixels and nothing else, so the correction cannot
# zero them. In the paper they take many corrected localisation tests from real methods, most of
# all where the annotation is the whole leaf, which a vegetation index already finds. If your
# annotation marks an object a colour or edge filter already finds, compare against these.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rgb01(images: np.ndarray, mean, std) -> np.ndarray:
    """(B, 3, H, W) normalised network input -> RGB in [0, 1]. Pass mean=(0,0,0), std=(1,1,1)
    if your images are already in [0, 1]."""
    x = np.asarray(images, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64).reshape(1, 3, 1, 1)
    sd = np.asarray(std, dtype=np.float64).reshape(1, 3, 1, 1)
    return np.clip(x * sd + m, 0.0, 1.0)


def sobel(images: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Gradient magnitude of the grey image: where the edges are."""
    rgb = _rgb01(images, mean, std)
    g = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    p = np.pad(g, ((0, 0), (1, 1), (1, 1)), mode="symmetric")
    d0 = p[:, 2:, :] - p[:, :-2, :]                       # derivative down the rows
    gy = d0[:, :, :-2] + 2 * d0[:, :, 1:-1] + d0[:, :, 2:]
    d1 = p[:, :, 2:] - p[:, :, :-2]                       # derivative across the columns
    gx = d1[:, :-2, :] + 2 * d1[:, 1:-1, :] + d1[:, 2:, :]
    return np.hypot(gy, gx).astype(np.float32)


def excess_green(images: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """max(2G - R - B, 0), the standard model-free vegetation index (Woebbecke et al. 1995)."""
    rgb = _rgb01(images, mean, std)
    return np.clip(2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2], 0.0, None).astype(np.float32)


def band_limit(maps: np.ndarray, grid: int = 7) -> np.ndarray:
    """Block-average to grid x grid, then bilinear upsampling back (half-pixel centres) - the
    resolution Grad-CAM works at on a ResNet50. Needs H and W divisible by `grid`."""
    a = np.asarray(maps, dtype=np.float64)
    b, h, w = a.shape
    if h % grid or w % grid:
        raise ValueError(f"{h}x{w} is not divisible into a {grid}x{grid} grid")
    small = a.reshape(b, grid, h // grid, grid, w // grid).mean(axis=(2, 4))

    def up(n: int) -> np.ndarray:
        src = np.maximum((np.arange(n) + 0.5) * grid / n - 0.5, 0.0)
        i0 = np.floor(src).astype(int)
        i1 = np.minimum(i0 + 1, grid - 1)
        u = np.zeros((n, grid))
        u[np.arange(n), i0] += 1 - (src - i0)
        u[np.arange(n), i1] += src - i0
        return u

    return np.einsum("hi,bij,wj->bhw", up(h), small, up(w)).astype(np.float32)


def image_family(mean=IMAGENET_MEAN, std=IMAGENET_STD, grid: int | None = 7) -> dict:
    """{name: callable(images) -> (B, H, W)}: the image-only nulls, native and band-limited.
    Add the model's own saliency map on random weights as a third member if you can compute it."""
    out = {"sobel": lambda im: sobel(im, mean, std),
           "excess_green": lambda im: excess_green(im, mean, std)}
    if grid:
        out.update({f"{k}@bl{grid}": (lambda im, f=f: band_limit(f(im), grid))
                    for k, f in list(out.items())})
    return out


def as_quantus_explain_func(null):
    """Wrap a null as a Quantus `explain_func`, which is called (model, inputs, targets, **kw).

    The model and targets are ignored on purpose - that is what makes it a null. Every member of
    `family` maps an image to the same map whatever batch Quantus passes it in, which matters for
    metrics that re-explain at another batch shape (RandomLogit, MaxSensitivity).
    """
    def explain_func(model=None, inputs=None, targets=None, **kwargs):
        return null(np.asarray(inputs))
    return explain_func
