"""ViT Grad-CAM's all-zero maps: the cause, and the one-line repair.

**The cause is a spatially constant offset, not anything about the image.** explain.py hooks
`model.blocks[-1].norm1`, whose output is `gamma * x_hat_n + beta`, so the CAM splits exactly:

    cam_n = <act_n, w> = <gamma * x_hat_n, w>  +  <beta, w>
                          ^ varies over tokens    ^ identical for every token

The `<beta, w>` term says nothing about *where* the evidence is - it is one number per image,
added to every patch alike - but it decides how much of the map survives `torch.relu(cam)`.
Since `cam = var + const` and the offset is typically negative, the map survives iff

    max(var) > |<beta, w>|

so const/max(var) >= 1 (in absolute value) is the exact collapse condition; the script aborts if
that equivalence fails on any image. const/std(var) is shown for contrast only: the ReLU compares
the offset against the single best patch, not against the spread.

**The repair is subtraction of a constant.** Mean-centring the CAM over tokens removes `<beta, w>`
(together with the mean of the varying term) without touching the *ordering* of patches: this
script asserts Spearman(cam, centred cam) == 1 per image. It is the opt-in method
`vit_gradcam_nodc` (explain.py); the default stays as in the paper.

CNN Grad-CAM is immune: a conv target layer is post-ReLU (so `<act, w>` has a meaningful sign) and
has no LayerNorm bias to contribute an offset. pytorch-grad-cam's ViT recipe targets the same
`blocks[-1].norm1` and carries the same offset.

ARMS covers four datasets; CarrotWeeds is not part of this check.

Usage (CPU, ~4 min for the default 24 images x 4 arms):
    python src/experiment_vitgradcam_dc.py
Writes results/vitgradcam_dc.csv (per-image) and prints the per-arm summary.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
from train import build_model  # noqa: E402

CHECKPOINT_DIR = al.ROOT / "data" / "checkpoints"
# CarrotWeeds is not part of this check.
ARMS =["plantvillage", "deepweeds", "plantseg", "bracol"]


def per_image(dataset: str, n: int, batch: int, device: torch.device) -> pd.DataFrame:
    """Decompose the pre-ReLU CAM into its constant and token-varying parts, per image.

    Same hook sites and same einsum as explain.py:vit_gradcam, stopping short of the ReLU, then
    splitting `cam` three ways:

        cam    what explain.py relus - `<gamma*x_hat, w> + <beta, w>`
        var    cam minus `<beta, w>`, computed from LayerNorm's own bias parameter
        cen    cam mean-centred over tokens - the `drop_dc=True` repair, which needs no access
               to `beta` and additionally removes the mean of the varying term

    `var` and `cen` are reported separately because they answer different questions: `var`
    isolates the LayerNorm bias as *the* culprit, `cen` is what the shipped fix actually does.
    """
    ckpt = torch.load(CHECKPOINT_DIR / f"{dataset}_vit_b16.pt", map_location="cpu",
                      weights_only=False)
    model = build_model("vit_b16", len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)

    images, labels, _ = al.load_combo(dataset, "vit_b16", methods=[], n=n)
    X = torch.tensor(np.asarray(images), dtype=torch.float32)
    Y = torch.tensor(np.asarray(labels))

    target_layer = model.blocks[-1].norm1
    beta = target_layer.bias.detach()
    rows = []
    for i in range(0, len(X), batch):
        x, y = X[i:i + batch].to(device), Y[i:i + batch].to(device)
        acts, grads = {}, {}
        h1 = target_layer.register_forward_hook(lambda m, inp, o: acts.__setitem__("v", o))
        h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
        model.zero_grad()
        logits = model(x)
        logits.gather(1, y.unsqueeze(1)).squeeze(1).sum().backward()
        h1.remove(); h2.remove()

        act = acts["v"][:, 1:, :]
        w = grads["v"][:, 1:, :].mean(dim=1)
        cam = torch.einsum("bnc,bc->bn", act, w).detach()
        const = (beta[None, :] * w).sum(1).detach()       # <beta, w>, one number per image
        var = cam - const[:, None]
        cen = cam - cam.mean(dim=1, keepdim=True)

        for k in range(len(x)):
            c, v, z = cam[k].cpu().numpy(), var[k].cpu().numpy(), cen[k].cpu().numpy()
            rows.append({
                "dataset": dataset, "arch": "vit_b16", "image": i + k, "label": int(y[k]),
                "const": float(const[k]),
                "var_std": float(v.std()),
                "var_max": float(v.max()),
                # The collapse condition: the map survives the ReLU iff this is < 1.
                "const_over_max": float(abs(const[k]) / (v.max() + 1e-12)) if v.max() > 0 else np.inf,
                # For contrast only: offset against the spread, which is not what the ReLU compares.
                "const_over_std": float(abs(const[k]) / (v.std() + 1e-12)),
                # How far the best patch stands above zero, in spreads.
                "max_over_std": float(v.max() / (v.std() + 1e-12)),
                "collapsed_shipped": bool(c.max() <= 0),
                "collapsed_minus_beta": bool(v.max() <= 0),
                "collapsed_centred": bool(z.max() <= 0),
                "pos_frac_shipped": float((c > 0).mean()),
                "pos_frac_centred": float((z > 0).mean()),
                # Must be exactly 1: mean-centring is a shift, so it cannot reorder patches.
                "rho_cam_centred": float(spearmanr(c, z).statistic),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="images per arm")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    frames = []
    for dataset in args.arms.split(","):
        if not (CHECKPOINT_DIR / f"{dataset}_vit_b16.pt").exists():
            print(f"[SKIP] {dataset}: no ViT checkpoint")
            continue
        df = per_image(dataset, args.n, args.batch, device)
        frames.append(df)
        print(f"  {dataset}: {int(df.collapsed_shipped.sum())}/{len(df)} collapsed as shipped, "
              f"{int(df.collapsed_centred.sum())}/{len(df)} after mean-centring", flush=True)

    if not frames:
        raise SystemExit("[ABORT] no ViT arms found")
    out = pd.concat(frames, ignore_index=True)
    path = al.ROOT / "results" / "vitgradcam_dc.csv"
    out.to_csv(path, index=False)

    worst = out.rho_cam_centred.min()
    if worst < 1 - 1e-9:
        raise SystemExit(f"[ABORT] mean-centring reordered patches on some image (min rho "
                         f"{worst:.6f}); the repair is supposed to be a pure shift")

    bad = out[out.collapsed_shipped != (out.const_over_max >= 1)]
    if len(bad):
        raise SystemExit(f"[ABORT] {len(bad)} images where collapse != (|const|/max(var) >= 1); "
                         "the decomposition no longer reconstructs the shipped CAM")

    print(f"\n=== collapse before and after removing the DC offset (n={args.n} per arm) ===")
    print(f"{'arm':14s} {'as shipped':>12s} {'minus <b,w>':>13s} {'mean-centred':>14s} "
          f"{'pos frac: shipped -> centred':>30s}")
    for dataset, g in out.groupby("dataset", sort=False):
        n = len(g)
        print(f"{dataset:14s} {f'{int(g.collapsed_shipped.sum())}/{n}':>12s} "
              f"{f'{int(g.collapsed_minus_beta.sum())}/{n}':>13s} "
              f"{f'{int(g.collapsed_centred.sum())}/{n}':>14s} "
              f"{f'{g.pos_frac_shipped.mean():.3f} -> {g.pos_frac_centred.mean():.3f}':>30s}")

    print(f"\n=== the offset itself: <beta, w>, one number per image, no spatial content ===")
    print(f"{'arm':14s} {'mean':>12s} {'negative on':>13s} {'|<b,w>|/max(var)':>17s} "
          f"{'max(var)/std(var)':>18s} {'|<b,w>|/std(var)':>17s}")
    for dataset, g in out.groupby("dataset", sort=False):
        print(f"{dataset:14s} {g['const'].mean():+12.3e} "
              f"{f'{int((g.const < 0).sum())}/{len(g)}':>13s} "
              f"{g.const_over_max.median():17.2f} {g.max_over_std.median():18.2f} "
              f"{g.const_over_std.median():17.2f}")
    print("\nRead the third column: the map survives the ReLU iff max(var) > |<beta,w>|, so\n"
          "|<beta,w>|/max(var) >= 1 is the collapse condition. The last column is for contrast;\n"
          "the ReLU compares the offset against the best patch, not against the spread.\n\n"
          "Spearman(cam, centred cam) = 1 on every image, so the repair changes which patches "
          "clear\nzero and nothing else. Mean-centring cannot collapse a map at all unless the "
          "CAM is exactly\nconstant, since max(cam) > mean(cam) whenever any two patches differ.")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
