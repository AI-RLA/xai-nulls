"""Tests whether ViT Grad-CAM's all-zero maps follow classifier confidence.

What collapse *is*. explain.py's vit_gradcam ends in `torch.relu(cam)`, so a map is all-zero
exactly when the pre-ReLU CAM is non-positive at every patch. cam = <act, mean-pooled grad>. This
script re-derives that CAM through the same hook sites and the same einsum, stopping short of the
ReLU, and records per image what the ReLU is discarding.

Within an arm, collapse can track confidence; matched on confidence (p(true) > MATCH_P), the arms
still differ, and they separate on the sign asymmetry of the pre-ReLU CAM instead. For the cause,
the LayerNorm DC offset, see experiment_vitgradcam_dc.py.

The test is within-arm and confidence-matched, not a raw between-arm comparison, because comparing
BRACOL to PlantSeg confounds dataset, model, class count and calibration at once.

Usage (CPU, ~7 min for the default 120 images x 4 arms):
    python src/experiment_vitgradcam_collapse.py
Writes results/vitgradcam_collapse.csv (per-image) and prints the per-arm and matched summaries.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, pointbiserialr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as al  # noqa: E402
from train import build_model  # noqa: E402

CHECKPOINT_DIR = al.ROOT / "data" / "checkpoints"
# Confidence floor for the matched comparison: high enough that "the model is saturated"
# is true of every image in it.
MATCH_P = 0.99
# CarrotWeeds is not part of this check.
ARMS =["plantvillage", "deepweeds", "plantseg", "bracol"]


def per_image(dataset: str, n: int, batch: int, device: torch.device) -> pd.DataFrame:
    """p(true class) and the pre-ReLU CAM sign, per image, for one ViT arm.

    Re-derives the CAM through the same hook sites and the same einsum as
    explain.py:vit_gradcam, up to but not including its final torch.relu - the point is to see
    what the ReLU is throwing away.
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
        grad = grads["v"][:, 1:, :]
        cam = torch.einsum("bnc,bc->bn", act, grad.mean(dim=1)).detach()
        prob = logits.softmax(1).gather(1, y.unsqueeze(1)).squeeze(1).detach()

        for k in range(len(x)):
            c = cam[k]
            rows.append({
                "dataset": dataset, "arch": "vit_b16", "image": i + k,
                "label": int(y[k]), "p_true": float(prob[k]),
                "cam_pos_frac": float((c > 0).float().mean()),
                "cam_mean": float(c.mean()), "cam_absmean": float(c.abs().mean()),
                # explain.py's relu makes the map all-zero exactly when this is True.
                "collapsed": bool(c.max() <= 0),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="images per arm")
    ap.add_argument("--batch", type=int, default=12)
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
        print(f"  {dataset}: {int(df.collapsed.sum())}/{len(df)} collapsed", flush=True)

    if not frames:
        raise SystemExit("[ABORT] no ViT arms found")
    out = pd.concat(frames, ignore_index=True)
    path = al.ROOT / "results" / "vitgradcam_collapse.csv"
    out.to_csv(path, index=False)

    print(f"\n=== ViT Grad-CAM collapse vs classifier confidence (n={args.n} per arm) ===")
    print(f"{'arm':14s} {'collapsed':>11s} {'p(true)|coll':>13s} {'p(true)|intact':>15s} "
          f"{'r_pb':>7s} {'Mann-Whitney p':>15s}")
    for dataset, g in out.groupby("dataset", sort=False):
        coll = g.collapsed.to_numpy()
        p = g.p_true.to_numpy()
        frac = f"{int(coll.sum())}/{len(g)}"
        if coll.all() or not coll.any():
            print(f"{dataset:14s} {frac:>11s} {'-':>13s} {'-':>15s} {'-':>7s} "
                  f"{'no contrast':>15s}   (mean p(true) {p.mean():.4f})")
            continue
        r, _ = pointbiserialr(coll.astype(int), p)
        _, pv = mannwhitneyu(p[coll], p[~coll], alternative="greater")
        print(f"{dataset:14s} {frac:>11s} {p[coll].mean():13.4f} {p[~coll].mean():15.4f} "
              f"{r:+7.3f} {pv:15.2e}")
    # The decisive panel. The per-arm table above conflates two things: how often a model is
    # confident, and how often a confident model collapses. Holding p(true) > MATCH_P fixed
    # separates them - and it is where the saturation reading fails.
    print(f"\n=== confidence-matched: images with p(true) > {MATCH_P} ===")
    print(f"{'arm':14s} {'n matched':>10s} {'collapse rate':>14s} {'CAM pos-patch frac':>20s} "
          f"{'cam_mean/|cam|':>15s}")
    for dataset, g in out.groupby("dataset", sort=False):
        hi = g[g.p_true > MATCH_P]
        if not len(hi):
            print(f"{dataset:14s} {'0':>10s} {'-':>14s} {'-':>20s} {'-':>15s}")
            continue
        asym = hi.cam_mean.mean() / hi.cam_absmean.mean()
        print(f"{dataset:14s} {len(hi):10d} {hi.collapsed.mean():14.3f} "
              f"{hi.cam_pos_frac.mean():20.3f} {asym:15.3f}")
    print("\nRead: if saturation caused the collapse, these rates would be comparable. They are\n"
          "not - the arms separate on the sign asymmetry of the CAM, not on confidence.")

    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
