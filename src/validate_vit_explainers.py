"""Are our two hand-written ViT explainers the methods they claim to be? Reference validation.

Four of the six XAI methods come from captum. Attention Rollout and ViT-Grad-CAM are this
project's own code (src/explain.py), so part of every ViT-B/16 result measures our implementation
rather than the method. This script checks each against an implementation we did not write, on
the five fine-tuned ViT-B/16 models and the first images of the stored evaluation set.

**ViT-Grad-CAM** vs `pytorch-grad-cam` 1.5.4 (Gildenblat et al.), the de-facto reference, using
its documented ViT recipe: target `blocks[-1].norm1`, reshape_transform dropping the CLS token and
folding the 196 tokens to 14x14. Two comparisons:
  * at 14x14, *before* any rescaling - the reference's own `get_cam_image` followed by its ReLU,
    against our map. This is the formula itself: max |difference| relative to the map's maximum.
  * end to end - the reference's public `cam(input_tensor, targets)` output (min-max scaled,
    cv2-resized to 224x224) against our map pushed through the same scaling. Pearson r per image.
  All-zero maps are counted separately; a collapse the reference reproduces
  is a property of the recipe, one it does not reproduce would be our bug.

**Attention Rollout** vs two references:
  * the attention matrices themselves. explain.py *recomputes* softmax(QK^T/sqrt(d)) inside a
    forward hook because timm's fused attention never materialises the weights. The reference
    turns fused attention off and captures the tensor timm actually feeds to `attn_drop` - the
    weights the model really used, including any q/k normalisation our recomputation would miss.
  * the rollout recursion, re-derived in float64 numpy from Abnar & Zuidema (2020), eq. 1-2:
    A~ = 0.5 A + 0.5 I, rollout = A~_L ... A~_1, CLS row. Head fusion by mean, no discarding -
    the defaults of the widely used `vit-explain` implementation, which additionally divides by
    the maximum; that rescaling cannot change a rank and is reported as Pearson r = 1.

Requires `pip install grad-cam==1.5.4`.

Usage (GPU, minutes):
    sbatch src/slurm/validate_explainers.sbatch
Writes results/reference_validation.csv (one row per model x method x check).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]

import analysis_lib as al  # noqa: E402
import experiment_quantus_coverage as cov  # noqa: E402
from explain import attention_rollout, vit_gradcam  # noqa: E402

N_IMAGES = 48
CHUNK = 8
DATASETS = ("plantvillage", "deepweeds", "plantseg", "bracol", "carrotweeds")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def reshape_transform(t: torch.Tensor) -> torch.Tensor:
    """pytorch-grad-cam's documented ViT recipe: drop CLS, fold tokens to a grid, channels first."""
    b, n, c = t.shape
    g = int((n - 1) ** 0.5)
    return t[:, 1:, :].reshape(b, g, g, c).permute(0, 3, 1, 2)


def check_gradcam(model, x: torch.Tensor, y: torch.Tensor) -> list[dict]:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import scale_cam_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    layer = model.blocks[-1].norm1
    raw_rel, e2e_r, zero_ours, zero_ref, zero_both = [], [], 0, 0, 0
    for i in range(0, len(x), CHUNK):
        xb, yb = x[i:i + CHUNK], y[i:i + CHUNK]
        ours = vit_gradcam(model, xb, yb).cpu().numpy()                      # (B, 14, 14)
        targets = [ClassifierOutputTarget(int(c)) for c in yb]
        with GradCAM(model=model, target_layers=[layer],
                     reshape_transform=reshape_transform) as cam:
            ref_full = cam(input_tensor=xb, targets=targets)                 # (B, 224, 224)
            acts = cam.activations_and_grads.activations[0].cpu().numpy()
            grads = cam.activations_and_grads.gradients[0].cpu().numpy()
            ref_raw = np.maximum(cam.get_cam_image(xb, layer, targets, acts, grads), 0)
        ours_full = scale_cam_image(ours, target_size=(x.shape[-1], x.shape[-2]))
        for o, r, of, rf in zip(ours, ref_raw, ours_full, ref_full):
            oz, rz = not o.any(), not r.any()
            zero_ours += oz
            zero_ref += rz
            zero_both += oz and rz
            if oz or rz:
                continue
            raw_rel.append(float(np.abs(o - r).max() / max(np.abs(r).max(), 1e-30)))
            e2e_r.append(pearson(of, rf))
    n = len(x)
    return [
        {"method": "vit_gradcam", "reference": "pytorch-grad-cam 1.5.4",
         "check": "14x14 map before rescaling, max |diff| / max", "n": len(raw_rel),
         "worst": max(raw_rel), "median": float(np.median(raw_rel)), "passes": max(raw_rel) < 1e-4},
        {"method": "vit_gradcam", "reference": "pytorch-grad-cam 1.5.4",
         "check": "end-to-end 224x224 output, Pearson r", "n": len(e2e_r),
         "worst": min(e2e_r), "median": float(np.median(e2e_r)), "passes": min(e2e_r) > 0.9999},
        {"method": "vit_gradcam", "reference": "pytorch-grad-cam 1.5.4",
         "check": f"all-zero maps: ours {zero_ours}, reference {zero_ref}, both {zero_both}",
         "n": n, "worst": float(zero_ours - zero_both + zero_ref - zero_both), "median": float("nan"),
         "passes": zero_ours == zero_ref == zero_both},
    ]


def true_attention(model, x: torch.Tensor) -> list[np.ndarray]:
    """The attention weights timm actually uses, captured at attn_drop with fusion off."""
    store, handles, fused = [], [], []
    for block in model.blocks:
        fused.append(block.attn.fused_attn)
        block.attn.fused_attn = False
        handles.append(block.attn.attn_drop.register_forward_hook(
            lambda _m, inp, _out: store.append(inp[0].detach().double().cpu().numpy())))
    with torch.no_grad():
        model(x)
    for block, f, h in zip(model.blocks, fused, handles):
        block.attn.fused_attn = f
        h.remove()
    return store                                                             # L x (B, H, N, N)


def rollout_reference(attn: list[np.ndarray]) -> np.ndarray:
    """Abnar & Zuidema 2020, eq. 1-2, in float64. Mean head fusion, no discarding."""
    n = attn[0].shape[-1]
    eye = np.eye(n)
    result = np.broadcast_to(eye, (attn[0].shape[0], n, n)).copy()
    for a in attn:
        a = 0.5 * a.mean(axis=1) + 0.5 * eye
        a = a / a.sum(axis=-1, keepdims=True)
        result = a @ result
    cls = result[:, 0, 1:]
    g = int(cls.shape[-1] ** 0.5)
    return cls.reshape(-1, g, g)


def check_rollout(model, x: torch.Tensor) -> list[dict]:
    rel, r_vitexplain = [], []
    for i in range(0, len(x), CHUNK):
        xb = x[i:i + CHUNK]
        ours = attention_rollout(model, xb).double().cpu().numpy()
        ref = rollout_reference(true_attention(model, xb))
        for o, r in zip(ours, ref):
            rel.append(float(np.abs(o - r).max() / np.abs(r).max()))
            r_vitexplain.append(pearson(o, r / r.max()))       # vit-explain's final rescaling
    return [
        {"method": "attention_rollout", "reference": "timm's own attention weights + float64 "
         "rollout (Abnar & Zuidema 2020)", "check": "14x14 map, max |diff| / max", "n": len(rel),
         "worst": max(rel), "median": float(np.median(rel)), "passes": max(rel) < 1e-3},
        {"method": "attention_rollout", "reference": "vit-explain convention (map / max)",
         "check": "Pearson r", "n": len(r_vitexplain), "worst": min(r_vitexplain),
         "median": float(np.median(r_vitexplain)), "passes": min(r_vitexplain) > 0.9999},
    ]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for dataset in DATASETS:
        images, labels, _a, _n = cov.load_arms(dataset, "vit_b16", N_IMAGES, only=[])
        model, _ = cov.load_model(dataset, "vit_b16", device)
        x = torch.tensor(images, dtype=torch.float32, device=device)
        y = torch.tensor(labels, dtype=torch.long, device=device)
        for row in check_gradcam(model, x, y) + check_rollout(model, x):
            rows.append({"dataset": dataset, "arch": "vit_b16", **row})
            print(f"{dataset}: {row['method']:18s} {row['check']:60s} n={row['n']:3d} "
                  f"worst={row['worst']:.3g} {'ok' if row['passes'] else 'MISMATCH'}", flush=True)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    out = al.ROOT / "results" / "reference_validation.csv"
    df.to_csv(out, index=False)
    print(f"\n{int(df.passes.sum())} of {len(df)} checks pass -> {out}")


if __name__ == "__main__":
    main()
