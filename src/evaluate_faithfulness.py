"""Run Quantus faithfulness/robustness metrics over precomputed attributions.

Reads the images/labels/attr_<method>.npy files written by explain.py for one
(dataset, arch) pair, scores every method against every metric, and writes
results/faithfulness_scores_<dataset>_<arch>.csv (one row per method x metric) plus a
per-image CSV beside it.

Usage (GPU): sbatch src/slurm/evaluate.sbatch
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import quantus
import torch

from datasets import DATASET_ROOTS, load_dataset
from explain import CNN_METHODS, VIT_METHODS, compute_attributions
from job_runtime import JobInterrupted, managed_job
from metric_meta import POINT_METRIC_NAMES, ROBUSTNESS_METRIC_NAMES
from train import build_model

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "data" / "checkpoints"

# 224*224 = 50176 features; ~32 steps keeps these tractable (both default to
# features_in_step=1, i.e. one pixel per step / ~50k model calls, if left unset).
STEP_SIZE = 1568

# return_aggregate=False everywhere: some per-image scores are legitimately NaN (e.g. a
# degenerate/zero-variance correlation for that one image), and Quantus's own internal
# aggregate is a plain mean - a single NaN sample silently poisons the whole metric score.
# We aggregate ourselves with nanmean below and report how many samples were dropped.
POINT_METRICS = {
    "faithfulness_correlation": lambda: quantus.FaithfulnessCorrelation(nr_runs=50, subset_size=32, return_aggregate=False),
    "pixel_flipping": lambda: quantus.PixelFlipping(features_in_step=STEP_SIZE, return_aggregate=False),
    "monotonicity": lambda: quantus.MonotonicityCorrelation(nr_samples=10, features_in_step=STEP_SIZE, return_aggregate=False),
    "sparseness": lambda: quantus.Sparseness(return_aggregate=False),
}
# Metrics that must regenerate explanations on perturbed inputs -> need explain_func.
ROBUSTNESS_METRICS = {
    "max_sensitivity": lambda: quantus.MaxSensitivity(nr_samples=5, return_aggregate=False),
}

# Score directions live in metric_meta.py so CSV consumers need no GPU stack; keep the two
# in step. If you add a metric above, add its name (and direction, if higher is better) there.
assert set(POINT_METRICS) == set(POINT_METRIC_NAMES), "POINT_METRICS drifted from metric_meta"
assert set(ROBUSTNESS_METRICS) == set(ROBUSTNESS_METRIC_NAMES), "ROBUSTNESS_METRICS drifted from metric_meta"


def nanmean_with_report(scores, dataset, arch, method, metric_name):
    scores = np.asarray(scores, dtype=float)
    # Some robustness-metric samples come back +-inf (e.g. MaxSensitivity dividing by a
    # near-zero explanation norm when the explanation is all/mostly zero for that image -
    # ReLU-based CAMs can do this). Treat exactly like NaN: report and exclude, since a
    # plain nanmean would otherwise silently propagate a single inf into the whole score.
    n_invalid = (~np.isfinite(scores)).sum()
    if n_invalid:
        print(f"[INFO] {dataset}/{arch}/{method}/{metric_name}: {n_invalid}/{len(scores)} "
              f"samples were non-finite (NaN/inf, degenerate cases), averaging over the rest")
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        return float("nan")
    return float(np.mean(scores))


def per_image_scores(scores):
    """Collapse whatever a Quantus metric returned into one value per image.

    With return_aggregate=False most metrics give a 1-D array of length N. Some (e.g.
    PixelFlipping) give one curve per image, so the result is (N, steps); the existing
    aggregate averages over everything at once, and averaging within each image first gives
    the same grand mean while leaving a per-image series to bootstrap over. Returns NaN for
    images whose values are all non-finite, so the caller can drop them.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        return arr
    flat = arr.reshape(arr.shape[0], -1)
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(flat)
        counts = finite.sum(axis=1)
        sums = np.where(finite, flat, 0.0).sum(axis=1)
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def make_explain_func(model, arch, method, device, ig_chunk, perturbations_per_eval, dataset):
    def explain_func(model, inputs, targets, **kwargs):
        images = torch.tensor(inputs, dtype=torch.float32)
        labels = torch.tensor(targets, dtype=torch.long)
        return compute_attributions(model, arch, images, labels, method, device,
                                    ig_chunk=ig_chunk, perturbations_per_eval=perturbations_per_eval,
                                    dataset=dataset)
    return explain_func


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_ROOTS), required=True)
    parser.add_argument("--arch", choices=["resnet50", "vit_b16"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-eval", type=int, default=100,
                         help="subset of the explained images to score (Quantus metrics involve "
                              "many model calls per image; keep this well below explain.py's --n-eval)")
    # Peak-GPU-memory knobs. Defaults suit a whole card; the MIG-slice values live in
    # src/slurm/evaluate.sbatch. Measured peaks on a 1g.5gb slice (4.75 GiB usable):
    # every point metric stays under 350 MiB regardless of these, because only
    # MaxSensitivity re-runs the explainer - it alone is what can OOM a small slice.
    parser.add_argument("--batch-size", type=int, default=64,
                         help="Quantus batch_size: images scored per metric call")
    parser.add_argument("--ig-chunk", type=int, default=16,
                         help="IntegratedGradients images per chunk; memory scales with "
                              "ig_chunk * n_steps(32), so this is the dominant knob")
    parser.add_argument("--perturbations-per-eval", type=int, default=16,
                         help="KernelSHAP/LIME perturbations evaluated per forward pass")
    parser.add_argument("--methods", default=None,
                         help="comma-separated override of the default method set; accepts the "
                              "content-free baselines and band-limited variants that explain.py "
                              "can produce (see its --methods)")
    parser.add_argument("--ckpt-tag", default=None,
                        help="suffix of the input checkpoint, e.g. --ckpt-tag s43 (seed "
                             "variants). Must match the --ckpt-tag explain.py was run with.")
    parser.add_argument("--tag", default=None,
                         help="read attributions from results/explanations/<combo>_<tag>. Keeps "
                              "control runs from overwriting the published scores.")
    parser.add_argument("--out-tag", default=None,
                         help="suffix for the output filenames; defaults to --tag. Set this alone "
                              "to re-score the published attributions into a different file, e.g. "
                              "--out-tag ci to add per-image scores without touching the "
                              "verified CSVs.")
    parser.add_argument("--metrics", default=None,
                        help="comma-separated subset of the five metrics, e.g. "
                             "faithfulness_correlation,pixel_flipping,monotonicity,sparseness for "
                             "the seed and n = 400 checks, which need only the open tests: "
                             "Max-Sensitivity is a fixed test and the slowest metric by far.")
    args = parser.parse_args()
    if args.metrics:
        want = {m.strip() for m in args.metrics.split(",")}
        unknown = want - set(POINT_METRICS) - set(ROBUSTNESS_METRICS)
        if unknown:
            parser.error(f"unknown metric(s): {', '.join(sorted(unknown))}")
    point_metrics = {k: v for k, v in POINT_METRICS.items() if not args.metrics or k in want}
    robustness_metrics = {k: v for k, v in ROBUSTNESS_METRICS.items()
                          if not args.metrics or k in want}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gib = torch.cuda.mem_get_info()[1] / 2**30
        print(f"[INFO] {torch.cuda.get_device_name(0)} ({total_gib:.2f} GiB) | "
              f"batch_size={args.batch_size} ig_chunk={args.ig_chunk} "
              f"perturbations_per_eval={args.perturbations_per_eval}", flush=True)
    combo = f"{args.dataset}_{args.arch}" + (f"_{args.tag}" if args.tag else "")
    out_tag = args.out_tag if args.out_tag is not None else args.tag
    out_combo = f"{args.dataset}_{args.arch}" + (f"_{out_tag}" if out_tag else "")
    exp_dir = RESULTS_DIR / "explanations" / combo

    images = np.load(exp_dir / "images.npy")[: args.n_eval]
    labels = np.load(exp_dir / "labels.npy")[: args.n_eval]

    ckpt_suffix = f"_{args.ckpt_tag}" if args.ckpt_tag else ""
    ckpt = torch.load(CHECKPOINT_DIR / f"{args.dataset}_{args.arch}{ckpt_suffix}.pt",
                      map_location=device)
    model = build_model(args.arch, len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    default_methods = CNN_METHODS if args.arch == "resnet50" else VIT_METHODS
    methods = [m.strip() for m in args.methods.split(",")] if args.methods else default_methods
    rows = []
    per_image = []   # long-form per-image scores, for bootstrap CIs
    interrupted = False

    try:
        for method in methods:
            attr = np.load(exp_dir / f"attr_{method}.npy")[: args.n_eval]
            if attr.ndim == 3:
                attr = attr[:, None, :, :]  # quantus expects (N, C, H, W)-shaped a_batch

            for metric_name, metric_ctor in point_metrics.items():
                metric = metric_ctor()
                try:
                    scores = metric(model=model, x_batch=images, y_batch=labels, a_batch=attr,
                                    device=device, batch_size=args.batch_size)
                    score = nanmean_with_report(scores, args.dataset, args.arch, method, metric_name)
                    per_image += [{"dataset": args.dataset, "arch": args.arch, "method": method,
                                   "metric": metric_name, "image": i, "score": s}
                                  for i, s in enumerate(per_image_scores(scores))]
                except JobInterrupted:
                    raise  # a stop request is not a metric failure - unwind and save what we have
                except Exception as e:  # noqa: BLE001 - log and continue so one failure doesn't kill the sweep
                    print(f"[WARN] {args.dataset}/{args.arch}/{method}/{metric_name} failed: {e}")
                    score = float("nan")
                rows.append({"dataset": args.dataset, "arch": args.arch, "method": method,
                             "metric": metric_name, "score": score})

            for metric_name, metric_ctor in robustness_metrics.items():
                metric = metric_ctor()
                explain_func = make_explain_func(model, args.arch, method, device,
                                                 args.ig_chunk, args.perturbations_per_eval,
                                                 args.dataset)
                try:
                    scores = metric(model=model, x_batch=images, y_batch=labels, a_batch=attr,
                                     device=device, explain_func=explain_func,
                                     batch_size=args.batch_size)
                    score = nanmean_with_report(scores, args.dataset, args.arch, method, metric_name)
                    per_image += [{"dataset": args.dataset, "arch": args.arch, "method": method,
                                   "metric": metric_name, "image": i, "score": s}
                                  for i, s in enumerate(per_image_scores(scores))]
                except JobInterrupted:
                    raise
                except Exception as e:  # noqa: BLE001
                    print(f"[WARN] {args.dataset}/{args.arch}/{method}/{metric_name} failed: {e}")
                    score = float("nan")
                rows.append({"dataset": args.dataset, "arch": args.arch, "method": method,
                             "metric": metric_name, "score": score})

            print(f"done: {args.dataset}/{args.arch}/{method}", flush=True)
    except JobInterrupted as e:
        interrupted = True
        done = sorted({r["method"] for r in rows})
        print(f"[INFO] {e} - stopping after {len(rows)} scores ({len(done)}/{len(methods)} "
              f"methods complete: {', '.join(done) or 'none'})", flush=True)

    df = pd.DataFrame(rows)
    # One file per (dataset, arch) combo - the array tasks run concurrently on the
    # cluster, and a single shared CSV read-modify-write races across processes and
    # silently drops rows.
    if interrupted:
        # Partial sweeps go to results/partial/ because downstream readers glob
        # results/faithfulness_scores_*.csv non-recursively; an incomplete combo there
        # would quietly under-report a method's mean.
        out_dir = RESULTS_DIR / "partial"
    elif out_tag:
        # Same reasoning for control runs: a tagged file (baselines, band-limited variants)
        # matches the same glob, and scoring a content-free baseline into results/ would
        # silently fold it into the main scores, so tagged output lands in results/controls/.
        out_dir = RESULTS_DIR / "controls"
    else:
        out_dir = RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"faithfulness_scores_{out_combo}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {'PARTIAL ' if interrupted else ''}-> {out_csv}", flush=True)

    # Per-image scores enable bootstrap CIs without re-running the sweep. Separate file so the
    # score CSVs keep exactly the schema downstream readers expect.
    if per_image:
        pi_csv = out_dir / f"faithfulness_per_image_{out_combo}.csv"
        pd.DataFrame(per_image).to_csv(pi_csv, index=False)
        print(f"Saved {len(per_image)} per-image scores -> {pi_csv}", flush=True)


if __name__ == "__main__":
    with managed_job():
        main()
