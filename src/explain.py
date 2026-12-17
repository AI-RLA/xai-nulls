"""Generate attributions from the benchmarked XAI methods for a fixed evaluation subset.

CNN (resnet50): Grad-CAM, Integrated Gradients, KernelSHAP, LIME
ViT (vit_b16):   Attention Rollout, ViT-Grad-CAM, Integrated Gradients, KernelSHAP, LIME

All perturbation/gradient methods are implemented via captum so every method shares
the same superpixel-segmentation and batching code path.

One method is opt-in via --methods and deliberately absent from the default sets above, so
that a plain `explain.py` reproduces the paper's run: `vit_gradcam_nodc` (ViT Grad-CAM with the
LayerNorm DC offset that causes its all-zero maps removed - see the vit_gradcam docstring).

Usage: python src/explain.py --dataset plantvillage --arch resnet50
GPU: sbatch src/slurm/explain.sbatch
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from captum.attr import IntegratedGradients, KernelShap, LayerGradCam, Lime
from captum.attr._core.lime import get_exp_kernel_similarity_function
from skimage.segmentation import slic
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import DATASET_ROOTS, IMAGENET_MEAN, IMAGENET_STD, load_dataset
from job_runtime import JobInterrupted, managed_job
from train import build_model

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "data" / "checkpoints"

CNN_METHODS = ["gradcam", "integrated_gradients", "kernelshap", "lime"]
VIT_METHODS = ["attention_rollout", "vit_gradcam", "integrated_gradients", "kernelshap", "lime"]

EXTRA_METHODS = ["vit_gradcam_nodc"]

# ViT Grad-CAM with the LayerNorm DC offset removed. Opt-in so the default reproduces the
# paper's vit_gradcam; run with --methods vit_gradcam_nodc --tag nodc. ViT-only; on resnet50 it
# raises.
VIT_GRADCAM_NODC = "vit_gradcam_nodc"
# Repaired arm -> the default arm it stands in for. The scorers' `--tag` runs use this to put the
# repaired arm in its predecessor's place, so a cell is re-decided with exactly one arm swapped.
REPLACES = {VIT_GRADCAM_NODC: "vit_gradcam"}

# Content-free controls. These are not XAI methods; they are the floor
# every metric should be read against. If a fixed blob scores like Grad-CAM on a faithfulness
# metric, the metric cannot tell a real explanation from a spatial prior.
BASELINE_METHODS = ["random_uniform", "centred_gaussian"]

# A family of content-free null maps; which null is chosen can decide the verdict.
#
#   constant       no spatial structure at all - the degenerate null
#   centred_gaussian@sN  the sigma sweep; structure without content
#   random_uniform       unstructured content-free noise (the assumed floor)
#   dataset_mean         dataset-shaped prior: the average real attribution, still image-independent
NULL_METHODS = (["constant"]
                + [f"centred_gaussian{'@s'}{s}" for s in (20, 40, 56, 70, 100)]
                + ["random_uniform", "dataset_mean"])

# Image-only maps: they depend on the image, not on the model. Not in NULL_METHODS because they
# need not score zero after the permutation correction, which the correction asserts for NULL_METHODS.
#
#   sobel          gradient magnitude of the grey image - where the edges are
#   excess_green   ExG = 2G - R - B (Woebbecke et al. 1995), clipped at 0 - the standard model-free
#                  vegetation segmentation in agricultural imaging. Computed on RGB rather than
#                  chromatic coordinates, which are unstable on the dark PlantVillage backdrops.
#
# Both also run band-limited ("sobel@bl7"), at the resolution Grad-CAM works at. The third member,
# "random_model", is the method's own Grad-CAM on randomly initialised weights (explain.py
# --weights random --tag randominit): architecture and input, no training (Adebayo et al. 2018).
CONTENT_NULL_METHODS = ["sobel", "excess_green"]
RANDOM_MODEL_NULL = "random_model"

# Sigma suffix, e.g. "centred_gaussian@s40". Distinct from BAND_LIMIT_SEP because it selects a
# *different control*, not a post-process of one - so parse_method deliberately leaves it
# attached to the base name and the band-limit derivation path never sees it.
SIGMA_SEP = "@s"

# dataset_mean averages attributions from images the scorer never sees. evaluate_faithfulness.py
# scores range(n_eval)=range(100) of the same ordered subset explain.py wrote, so averaging from
# index 100 onward keeps the prior disjoint from the pool it is scored on. Without this the null
# would be fitted to its own test set and its win would be uninterpretable.
DATASET_MEAN_HOLDOUT_START = 100
_DATASET_MEAN_CACHE: dict[tuple[str, str, str | None], np.ndarray] = {}
# Which attributions dataset_mean averages: None is the default <combo> run. A seed variant sets
# its own tag (--dataset-mean-from s43), so the null is the mean map of the model being tested,
# not of the seed-42 model. Module-level because prior_correction.build_nulls reaches
# dataset_mean_batch through compute_attributions, which has no channel for it.
DATASET_MEAN_SRC_TAG: str | None = None

# Band-limit suffix: "gradcam@bl7" means Grad-CAM with every detail finer
# than a 7x7 grid removed. Lets methods with different intrinsic resolutions be compared
# like-for-like, since coherence and top-5% mass at 224x224 are resolution-confounded.
BAND_LIMIT_SEP = "@bl"

GAUSSIAN_SIGMA = 56  # default sigma; the null family sweeps 20-100


def parse_method(method: str):
    """'gradcam@bl7' -> ('gradcam', 7); 'gradcam' -> ('gradcam', None)."""
    if BAND_LIMIT_SEP not in method:
        return method, None
    base, _, grid = method.partition(BAND_LIMIT_SEP)
    return base, int(grid)


def band_limit(attr_bhw, grid: int):
    """Area-average to grid x grid, then bilinear-upsample back to the original size.

    Removes all structure finer than `grid` while keeping the array shape, so downstream
    metrics see the same tensor layout. This is the operation that makes Grad-CAM (a 7x7 map
    upsampled to 224x224) and Integrated Gradients (native pixels) comparable.
    """
    t = torch.as_tensor(np.asarray(attr_bhw, dtype=np.float32)).unsqueeze(1)
    small = torch.nn.functional.adaptive_avg_pool2d(t, grid)
    back = torch.nn.functional.interpolate(small, size=t.shape[-2:], mode="bilinear",
                                           align_corners=False)
    return back.squeeze(1).numpy()


def centred_gaussian_batch(batch: int, size: int, sigma: float = GAUSSIAN_SIGMA):
    """One fixed blob, repeated. Identical for every image and independent of the model.

    Under MaxSensitivity this scores exactly 0 - perturbing the input cannot change an
    explanation that never looked at it. That is the point of including it: the robustness
    metric maximally rewards content-independence.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    blob = np.exp(-(((yy - c) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2)))
    return np.repeat(blob[None].astype(np.float32), batch, axis=0)


def random_uniform_batch(images: torch.Tensor):
    """Uniform noise, seeded from the input bytes so it is a deterministic function of the
    batch and therefore reproducible.

    It carries no information about the model, so it is the noise floor for the faithfulness
    metrics. Note that under MaxSensitivity it is the opposite of centred_gaussian: a
    perturbed input hashes differently and decorrelates the map completely, so a content-blind
    random method is maximally *unstable*. Both extremes are informative.
    """
    raw = np.ascontiguousarray(images.detach().cpu().numpy())
    seed = int.from_bytes(hashlib.blake2b(raw.tobytes(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    return rng.random((images.shape[0], *images.shape[-2:]), dtype=np.float32)


def random_uniform_image_batch(images):
    """Uniform noise seeded from *each image's own bytes*, so image i gets the same map whether
    it arrives alone or inside any batch. Selected as "random_uniform@img".

    `random_uniform_batch` above seeds once from the whole batch. Use the per-image variant
    where a metric re-explains single images (Random Logit).
    """
    raw = np.ascontiguousarray(np.asarray(
        images.detach().cpu().numpy() if hasattr(images, "detach") else images, dtype=np.float32))
    out = np.empty((raw.shape[0], *raw.shape[-2:]), dtype=np.float32)
    for i, img in enumerate(raw):
        seed = int.from_bytes(hashlib.blake2b(img.tobytes(), digest_size=8).digest(), "little")
        out[i] = np.random.default_rng(seed).random(raw.shape[-2:], dtype=np.float32)
    return out


def constant_batch(batch: int, size: int):
    """A flat map. The degenerate end of the null family: no content and no structure either.

    Any metric that does not score this at the very bottom is not measuring explanation quality,
    because there is nothing here to measure.
    """
    return np.ones((batch, size, size), dtype=np.float32)


def dataset_mean_batch(batch: int, dataset: str, arch: str):
    """The average real attribution over held-out images, repeated for every input.

    The sharpest null in the family: it has the dataset's spatial prior baked in - it is literally
    where this model's Grad-CAM puts mass on average - while remaining completely independent of
    the image being explained. A metric fooled by `centred_gaussian` might be excused as fooled by
    a coincidence of shape; one fooled by this is rewarding the dataset's acquisition geometry.

    Each map is normalised to unit mass before averaging so that a few high-magnitude images
    cannot dominate the mean, and only images from DATASET_MEAN_HOLDOUT_START on are used.
    """
    key = (dataset, arch, DATASET_MEAN_SRC_TAG)
    if key not in _DATASET_MEAN_CACHE:
        base = "gradcam" if arch == "resnet50" else "vit_gradcam"
        combo = f"{dataset}_{arch}" + (f"_{DATASET_MEAN_SRC_TAG}" if DATASET_MEAN_SRC_TAG else "")
        src = RESULTS_DIR / "explanations" / combo / f"attr_{base}.npy"
        if not src.exists():
            raise FileNotFoundError(
                f"dataset_mean needs the published attributions at {src}. Run the base "
                f"explain.py for {dataset}/{arch} first.")
        attr = np.abs(np.load(src).astype(np.float64))[DATASET_MEAN_HOLDOUT_START:]
        if not len(attr):
            raise ValueError(f"{src} has no images past index {DATASET_MEAN_HOLDOUT_START}")
        totals = attr.sum(axis=(1, 2), keepdims=True)
        # An all-zero map (vit_gradcam emits some) has no mass to normalise and would
        # poison the mean with NaN; drop those rather than let them through.
        keep = totals.squeeze() > 0
        mean = (attr[keep] / totals[keep]).mean(axis=0)
        print(f"[INFO] dataset_mean built from {int(keep.sum())} held-out {base} maps of "
              f"{src.parent.name} (index >= {DATASET_MEAN_HOLDOUT_START}), {int((~keep).sum())} all-zero dropped",
              flush=True)
        _DATASET_MEAN_CACHE[key] = (mean / mean.max()).astype(np.float32)
    return np.repeat(_DATASET_MEAN_CACHE[key][None], batch, axis=0)


def _rgb01(images) -> np.ndarray:
    """(B, 3, H, W) network input -> the RGB image it was normalised from, in [0, 1]."""
    x = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
    mean = np.asarray(IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = np.asarray(IMAGENET_STD).reshape(1, 3, 1, 1)
    return np.clip(x.astype(np.float64) * std + mean, 0.0, 1.0)


def sobel_batch(images):
    """Edge magnitude of the grey image. Uses the pixels and nothing else - no model, no label."""
    from scipy import ndimage
    rgb = _rgb01(images)
    grey = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    return np.stack([np.hypot(ndimage.sobel(g, axis=0), ndimage.sobel(g, axis=1))
                     for g in grey]).astype(np.float32)


def excess_green_batch(images):
    """max(2G - R - B, 0): how green each pixel is. An image with no green pixel gets an all-zero
    map, which the localisation scorer screens like any other degenerate map and reports."""
    rgb = _rgb01(images)
    return np.clip(2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2], 0.0, None).astype(np.float32)


def superpixel_mask(image_chw: torch.Tensor, n_segments: int = 50) -> torch.Tensor:
    """SLIC superpixel segmentation, used as the feature mask for KernelSHAP/LIME."""
    img_hwc = image_chw.permute(1, 2, 0).detach().cpu().numpy()
    segments = slic(img_hwc, n_segments=n_segments, compactness=10, start_label=0)
    return torch.from_numpy(segments).long().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W) - broadcasts over RGB channels


def attention_rollout(model, images: torch.Tensor) -> torch.Tensor:
    """Attention rollout for a timm ViT: multiply averaged, identity-augmented
    per-layer attention matrices across all blocks, then read off the CLS row.
    """
    attn_maps = []

    # timm's Attention module computes softmax attention internally without exposing it
    # by default; the simplest robust way to get it is to monkey-patch forward once.
    handles = []
    for block in model.blocks:
        attn = block.attn

        def make_hook(store):
            def _hook(module, x, output):
                # recompute attention weights the same way timm does internally
                B, N, C = x[0].shape
                qkv = module.qkv(x[0]).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
                q, k, _ = qkv.unbind(0)
                attn_weights = (q @ k.transpose(-2, -1)) * module.scale
                attn_weights = attn_weights.softmax(dim=-1)
                store.append(attn_weights.detach())
            return _hook

        handles.append(attn.register_forward_hook(make_hook(attn_maps)))

    with torch.no_grad():
        model(images)
    for h in handles:
        h.remove()

    # attn_maps[i]: (B, heads, N, N) per block, in call order
    result = torch.eye(attn_maps[0].shape[-1], device=images.device).unsqueeze(0).repeat(images.shape[0], 1, 1)
    for a in attn_maps:
        a = a.mean(dim=1)  # average heads -> (B, N, N)
        a = a + torch.eye(a.shape[-1], device=a.device).unsqueeze(0)
        a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result

    cls_attention = result[:, 0, 1:]  # CLS token's attention to all patch tokens
    n_patches = cls_attention.shape[-1]
    grid = int(n_patches ** 0.5)
    return cls_attention.reshape(-1, grid, grid)


def vit_gradcam(model, images: torch.Tensor, labels: torch.Tensor,
                drop_dc: bool = False) -> torch.Tensor:
    """Grad-CAM adapted for ViTs: same weighted-activation formula as CNN Grad-CAM,
    but the "spatial map" is the patch-token sequence (CLS token dropped), reshaped
    back to its 14x14 grid - the tokens are already in row-major spatial order
    matching the position embeddings.

    `drop_dc=False` is the default used in the paper; `drop_dc=True` removes the DC offset
    described below.

    Target layer is the LAST block's norm1 (input to its self-attention), not the
    block's output: timm's ViT classifies from the CLS token slice only, so at the
    block's *output* the loss gradient w.r.t. patch-token positions is exactly zero
    (nothing downstream reads them there - confirmed empirically: attributions were
    all-zero when targeting blocks[-1] directly). At norm1's output, patch tokens
    still feed forward *through* that same block's attention (which mixes them into
    the CLS position), so gradient reaches them there - matching how Grad-CAM
    implementations for ViTs (e.g. pytorch-grad-cam) target this layer.

    **The DC offset of this layer choice.** norm1 is a LayerNorm, so its output is
    `gamma * x_hat_n + beta` and the CAM splits exactly into

        cam_n = <gamma * x_hat_n, w>  +  <beta, w>
                ^ varies over tokens     ^ identical for every token

    The second term is a spatially constant offset: it says nothing about *where* the evidence
    is, yet it decides how much of the map survives `torch.relu`. The map survives iff
    `max(var) > -<beta, w>`; where the offset is negative and the varying term has a weak positive
    tail, the whole map is clipped to zero. `drop_dc` mean-centres the CAM over tokens, which
    removes `<beta, w>` without access to LayerNorm's parameters. Subtracting a constant cannot
    change the *ranking* of patches, only which of them clear zero.
    """
    activations, gradients = {}, {}

    def fwd_hook(_module, _input, output):
        activations["value"] = output

    def bwd_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    target_layer = model.blocks[-1].norm1
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(images)
    target_scores = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    target_scores.sum().backward()

    h1.remove()
    h2.remove()

    act = activations["value"][:, 1:, :]   # drop CLS -> (B, N, C)
    grad = gradients["value"][:, 1:, :]    # (B, N, C)

    weights = grad.mean(dim=1)                          # (B, C) - global average pool over tokens
    cam = torch.einsum("bnc,bc->bn", act, weights)       # (B, N)
    if drop_dc:
        cam = cam - cam.mean(dim=1, keepdim=True)        # drop the spatially constant <beta, w>
    cam = torch.relu(cam)

    grid = int(cam.shape[1] ** 0.5)
    return cam.reshape(-1, grid, grid).detach()


def compute_attributions(model, arch: str, images: torch.Tensor, labels: torch.Tensor, method: str, device,
                         ig_chunk: int = 16, perturbations_per_eval: int = 16,
                         dataset: str | None = None):
    """ig_chunk / perturbations_per_eval are the two peak-GPU-memory knobs.

    Both default to the values tuned for a full 80GB card. On a MIG slice
    (gpu:1g.20gb / gpu:1g.5gb) the whole card's memory is 20GB/5GB, so
    evaluate_faithfulness.py lowers them - see its --ig-chunk/--perturbations-per-eval.

    `dataset` is only consulted by dataset_mean, which needs to know which stored attributions
    it averages; every other method is a pure function of (model, images, labels).
    """
    # Band-limited variant: compute the base method, then strip detail finer than the grid.
    base, grid = parse_method(method)
    if grid is not None:
        attr = compute_attributions(model, arch, images, labels, base, device,
                                    ig_chunk=ig_chunk, perturbations_per_eval=perturbations_per_eval,
                                    dataset=dataset)
        return band_limit(attr, grid)

    # Content-free controls: no model involved, so these run identically on any arch.
    if method.startswith("centred_gaussian"):
        # "centred_gaussian" uses GAUSSIAN_SIGMA; "centred_gaussian@s40" and friends are the
        # sigma sweep of the null family.
        sigma = (float(method.split(SIGMA_SEP, 1)[1]) if SIGMA_SEP in method
                 else GAUSSIAN_SIGMA)
        return centred_gaussian_batch(images.shape[0], images.shape[-1], sigma)
    if method == "random_uniform@img":
        return random_uniform_image_batch(images)
    if method == "random_uniform":
        return random_uniform_batch(images)
    if method == "constant":
        return constant_batch(images.shape[0], images.shape[-1])
    if method == "dataset_mean":
        if dataset is None:
            raise ValueError("dataset_mean needs --dataset to locate its source attributions")
        return dataset_mean_batch(images.shape[0], dataset, arch)
    # Image-dependent but model-free: still no model call, so model may be None here too.
    if method == "sobel":
        return sobel_batch(images)
    if method == "excess_green":
        return excess_green_batch(images)

    images = images.to(device).requires_grad_(True)
    labels = labels.to(device)

    if method == "gradcam":
        layer = model.layer4[-1]
        gradcam = LayerGradCam(model, layer)
        attr = gradcam.attribute(images, target=labels)
        attr = torch.nn.functional.interpolate(attr, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return attr.squeeze(1).detach().cpu().numpy()

    if method == "attention_rollout":
        attr = attention_rollout(model, images).unsqueeze(1)  # (B, 1, grid, grid)
        attr = torch.nn.functional.interpolate(attr, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return attr.squeeze(1).detach().cpu().numpy()

    if method in ("vit_gradcam", VIT_GRADCAM_NODC):
        if arch != "vit_b16":
            raise ValueError(f"{method} is ViT-only; got arch={arch}")
        attr = vit_gradcam(model, images, labels,
                           drop_dc=method == VIT_GRADCAM_NODC).unsqueeze(1)  # (B, 1, grid, grid)
        attr = torch.nn.functional.interpolate(attr, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return attr.squeeze(1).detach().cpu().numpy()

    if method == "integrated_gradients":
        # IG internally expands each image into n_steps interpolations, so memory scales
        # with batch_size * n_steps - chunk to bound peak memory regardless of caller batch size
        # (Quantus's MaxSensitivity re-explains the *whole* eval set in one explain_func call).
        ig = IntegratedGradients(model)
        chunk = ig_chunk
        attrs = []
        for i in range(0, images.shape[0], chunk):
            a = ig.attribute(images[i:i + chunk], target=labels[i:i + chunk], n_steps=32)
            attrs.append(a.sum(dim=1).detach().cpu())
            torch.cuda.empty_cache()
        return torch.cat(attrs, dim=0).numpy()

    if method in ("kernelshap", "lime"):
        masks = torch.cat([superpixel_mask(img) for img in images], dim=0).to(device)
        if method == "kernelshap":
            explainer = KernelShap(model)
            attr = explainer.attribute(images, target=labels, feature_mask=masks, n_samples=200,
                                       perturbations_per_eval=perturbations_per_eval)
        else:
            sim_fn = get_exp_kernel_similarity_function("euclidean", kernel_width=1000)
            explainer = Lime(model, similarity_func=sim_fn)
            attr = explainer.attribute(images, target=labels, feature_mask=masks, n_samples=200,
                                       perturbations_per_eval=perturbations_per_eval)
        return attr.sum(dim=1).detach().cpu().numpy()

    raise ValueError(f"unknown method {method}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_ROOTS), required=True)
    parser.add_argument("--arch", choices=["resnet50", "vit_b16"], required=True)
    parser.add_argument("--n-eval", type=int, default=500, help="number of test images to explain")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ig-chunk", type=int, default=16,
                        help="Integrated Gradients sub-batch, the peak-GPU-memory knob. IG expands "
                             "each image into n_steps=32 interpolations, so memory scales with "
                             "ig_chunk*32 and NOT with --batch-size. The default needs ~39GB and "
                             "therefore an 80GB card; use 8 on a 40 GB card, 2 on a 1g.20gb MIG slice. "
                             "IG is computed per image, so this changes cost, not results.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", default=None,
                        help="comma-separated override of the default method set. Accepts the "
                             "content-free baselines (random_uniform, centred_gaussian) and "
                             "band-limited variants (e.g. gradcam@bl7).")
    parser.add_argument("--weights", choices=["trained", "imagenet", "random"], default="trained",
                        help="'random' is the model-randomisation control: is Grad-CAM's centre "
                             "prior present before the network has learned anything? 'imagenet' "
                             "isolates whether it comes from our fine-tuning.")
    parser.add_argument("--ckpt-tag", default=None,
                        help="suffix of the *input* checkpoint, e.g. --ckpt-tag s43 loads "
                             "data/checkpoints/<dataset>_<arch>_s43.pt (seed variants). "
                             "--tag controls where output goes; this controls what is explained.")
    parser.add_argument("--tag", default=None,
                        help="suffix for the output directory, e.g. --tag randominit writes to "
                             "results/explanations/<dataset>_<arch>_randominit. Required for any "
                             "non-default --weights so the verified attributions are never "
                             "overwritten.")
    parser.add_argument("--dataset-mean-from", default=None, metavar="TAG",
                        help="build the dataset_mean null from results/explanations/<combo>_<TAG> "
                             "instead of the published <combo> run, e.g. --dataset-mean-from s43 "
                             "for a seed variant, whose null must be its own model's mean map.")
    args = parser.parse_args()

    global DATASET_MEAN_SRC_TAG
    DATASET_MEAN_SRC_TAG = args.dataset_mean_from
    wants_mean = args.methods and "dataset_mean" in [m.strip() for m in args.methods.split(",")]
    if args.ckpt_tag and wants_mean and args.dataset_mean_from != args.ckpt_tag:
        parser.error("dataset_mean on a --ckpt-tag model needs --dataset-mean-from <ckpt-tag>; "
                     "otherwise it is the seed-42 model's mean map")
    if args.ckpt_tag and not args.tag:
        parser.error("--ckpt-tag requires --tag, so a seed variant cannot overwrite the "
                     "published attributions")
    if args.weights != "trained" and not args.tag:
        parser.error("--weights other than 'trained' requires --tag, to avoid overwriting "
                     "the published attributions")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_suffix = f"_{args.ckpt_tag}" if args.ckpt_tag else ""
    ckpt_path = CHECKPOINT_DIR / f"{args.dataset}_{args.arch}{ckpt_suffix}.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    # n_classes comes from the checkpoint either way, so the head shape matches across variants.
    model = build_model(args.arch, len(ckpt["classes"]), pretrained=args.weights != "random")
    if args.weights == "trained":
        model.load_state_dict(ckpt["model_state"])
    else:
        torch.manual_seed(args.seed)  # reproducible re-initialisation of the classifier head
    print(f"[INFO] weights: {args.weights}", flush=True)
    model.to(device).eval()

    test_set, _ = load_dataset(args.dataset, "test", seed=args.seed)
    eval_indices = list(range(min(args.n_eval, len(test_set))))
    eval_subset = torch.utils.data.Subset(test_set, eval_indices)
    loader = DataLoader(eval_subset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    default_methods = CNN_METHODS if args.arch == "resnet50" else VIT_METHODS
    methods = [m.strip() for m in args.methods.split(",")] if args.methods else default_methods
    combo = f"{args.dataset}_{args.arch}" + (f"_{args.tag}" if args.tag else "")
    out_dir = RESULTS_DIR / "explanations" / combo
    out_dir.mkdir(parents=True, exist_ok=True)

    # A band-limited variant of an already-computed method is a pure post-process, so derive it
    # from the stored array rather than paying for the attribution again. Only applies when the
    # weights are the trained ones - otherwise the stored base would be the wrong model.
    base_dir = RESULTS_DIR / "explanations" / f"{args.dataset}_{args.arch}"
    derivable = {}
    if args.weights == "trained":
        for m in list(methods):
            base, grid = parse_method(m)
            src = base_dir / f"attr_{base}.npy"
            if grid is not None and src.exists():
                derivable[m] = (src, grid)
        if derivable:
            methods = [m for m in methods if m not in derivable]
            print(f"[INFO] deriving {len(derivable)} band-limited variant(s) from stored "
                  f"attributions, no recomputation: {', '.join(derivable)}", flush=True)
            for m, (src, grid) in derivable.items():
                np.save(out_dir / f"attr_{m}.npy", band_limit(np.load(src), grid))
            # Symlink rather than copy: images.npy is 301 MB per combo and identical to the
            # base run's by construction. Breaks if the base dir is deleted, which is the
            # correct coupling - a derived variant is meaningless without its source.
            for name in ("images.npy", "labels.npy"):
                link, target = out_dir / name, (base_dir / name).resolve()
                if not link.exists() and target.exists():
                    link.symlink_to(target)
            if not methods:
                print(f"Saved {len(derivable)} derived attribution set(s) -> {out_dir}")
                return

    all_images, all_labels = [], []
    attributions = {m: [] for m in methods}

    try:
        for images, labels in tqdm(loader, desc=f"{args.dataset}/{args.arch}"):
            all_images.append(images.numpy())
            all_labels.append(labels.numpy())
            for method in methods:
                attributions[method].append(compute_attributions(model, args.arch, images.clone(), labels, method, device,
                                                                 ig_chunk=args.ig_chunk,
                                                                 dataset=args.dataset))
    except JobInterrupted as e:
        # Nothing is written on interrupt: evaluate_faithfulness.py reads this directory
        # by fixed path and slices [:n_eval], so a truncated set would silently score a
        # smaller sample than the other combos rather than failing loudly. Re-run instead.
        n_done = len(all_images) * args.batch_size
        print(f"[INFO] {e} - stopping after ~{n_done}/{len(eval_indices)} images. "
              f"Nothing written; re-run this task from the start.", flush=True)
        return
    finally:
        # Drop the loader before teardown so its worker processes are joined while the
        # process is still killable - lingering workers keep the Slurm cgroup populated.
        del loader

    np.save(out_dir / "images.npy", np.concatenate(all_images, axis=0))
    np.save(out_dir / "labels.npy", np.concatenate(all_labels, axis=0))
    for method in methods:
        np.save(out_dir / f"attr_{method}.npy", np.concatenate(attributions[method], axis=0))

    print(f"Saved images/labels/attributions for {len(methods)} methods -> {out_dir}")


if __name__ == "__main__":
    with managed_job():
        main()
