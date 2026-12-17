"""How good are the ten classifiers? Balanced accuracy, macro-F1, per-class recall, test set.

`train.py` logs validation accuracy only, and the checkpoint is selected on that split. This
reports test-split accuracy, balanced accuracy, macro-F1 and per-class recall, which also expose
class imbalance (DeepWeeds is dominated by its "Negative" class).

For every checkpoint in data/checkpoints/ this script evaluates the held-out **test** split
(never used for training or checkpoint selection) and, for reference, the validation split:

    top-1 accuracy, balanced accuracy (= macro recall), macro-F1, per-class recall/precision,
    the confusion matrix, and the majority-class rate as the trivial floor.

Seeded checkpoints (`*_s43.pt`, `*_s44.pt`) were trained on a split drawn with their own
seed, so each is evaluated on *its own* test split; the seed is read from the checkpoint's stored
args, never inferred from the file name alone.

Usage (GPU; one array task per dataset x backbone, then the aggregate step):
    sbatch src/slurm/model_quality.sbatch
Writes results/model_quality/<checkpoint>.json per checkpoint; `--aggregate` collects them into
results/model_quality.csv and results/model_quality_per_class.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "model_quality"
CHECKPOINT_DIR = ROOT / "data" / "checkpoints"


def evaluate(ckpt_path: Path, dataset: str, arch: str, batch_size: int, num_workers: int) -> dict:
    import torch
    from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    from torch.utils.data import DataLoader

    from datasets import load_dataset
    from train import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = list(ckpt["classes"])
    # The checkpoint stores no args; the training log written beside it does.
    log = ROOT / "results" / f"train_{ckpt_path.stem}.json"
    if not log.exists():
        raise SystemExit(f"[ABORT] {log.name} missing - cannot tell which split {ckpt_path.name} "
                         f"was trained on, and evaluating on the wrong one leaks training images")
    seed = int(json.loads(log.read_text())["args"]["seed"])
    tag = ckpt_path.stem[len(f"{dataset}_{arch}"):].lstrip("_")
    if tag.startswith("s") and tag[1:].isdigit():
        assert seed == int(tag[1:]), f"{ckpt_path.name}: logged seed {seed} contradicts its tag"
    else:
        assert seed == 42, f"{ckpt_path.name}: untagged checkpoint trained with seed {seed}"

    model = build_model(arch, len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    out = {"checkpoint": ckpt_path.name, "dataset": dataset, "arch": arch, "seed": seed,
           "n_classes": len(classes), "classes": classes, "splits": {}}
    for split in ("val", "test"):
        subset, split_classes = load_dataset(dataset, split, seed=seed)
        assert list(split_classes) == classes, "class order differs from the checkpoint's"
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
        y_true, y_pred = [], []
        t0 = time.time()
        with torch.no_grad():
            for x, y in loader:
                y_pred.append(model(x.to(device, non_blocking=True)).argmax(1).cpu().numpy())
                y_true.append(y.numpy())
        y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
        labels = list(range(len(classes)))
        prec, rec, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0)
        out["splits"][split] = {
            "n": int(len(y_true)),
            "accuracy": float((y_true == y_pred).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                       zero_division=0)),
            "majority_class_rate": float(np.bincount(y_true, minlength=len(classes)).max()
                                         / len(y_true)),
            "min_class_recall": float(rec[support > 0].min()),
            "per_class": [{"class": c, "support": int(s), "recall": float(r),
                           "precision": float(p), "f1": float(f)}
                          for c, s, r, p, f in zip(classes, support, rec, prec, f1)],
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }
        m = out["splits"][split]
        print(f"{ckpt_path.name} {split}: n={m['n']} acc={m['accuracy']:.4f} "
              f"bal_acc={m['balanced_accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"majority={m['majority_class_rate']:.4f} min_recall={m['min_class_recall']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return out


def aggregate() -> None:
    rows, per_class = [], []
    for p in sorted(OUT_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        for split, m in d["splits"].items():
            rows.append({"checkpoint": d["checkpoint"], "dataset": d["dataset"],
                         "arch": d["arch"], "seed": d["seed"], "split": split,
                         "n_classes": d["n_classes"],
                         **{k: round(v, 4) if isinstance(v, float) else v
                            for k, v in m.items() if k not in ("per_class", "confusion")}})
            per_class += [{"checkpoint": d["checkpoint"], "dataset": d["dataset"],
                           "arch": d["arch"], "seed": d["seed"], "split": split, **c}
                          for c in m["per_class"]]
    if not rows:
        raise SystemExit(f"[ABORT] nothing in {OUT_DIR} - run the evaluation tasks first")
    df = pd.DataFrame(rows).sort_values(["dataset", "arch", "seed", "split"])
    df.to_csv(ROOT / "results" / "model_quality.csv", index=False)
    pd.DataFrame(per_class).to_csv(ROOT / "results" / "model_quality_per_class.csv", index=False)
    pd.set_option("display.width", 200)
    print("=== test split, published checkpoints (seed 42) ===\n")
    print(df[(df.split == "test") & (df.seed == 42)]
          .drop(columns=["checkpoint", "seed", "split"]).to_string(index=False))
    seeded = df[(df.split == "test")].groupby(["dataset", "arch"]).filter(lambda g: len(g) > 1)
    if not seeded.empty:
        print("\n=== test balanced accuracy across seeds (each on its own split) ===\n")
        print(seeded.groupby(["dataset", "arch"]).balanced_accuracy
              .agg(["mean", "std", "min", "max", "count"]).round(4).to_string())
    print(f"\n{len(df) // 2} checkpoints -> results/model_quality.csv, "
          f"results/model_quality_per_class.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--arch", choices=["resnet50", "vit_b16"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return
    if not (args.dataset and args.arch):
        ap.error("--dataset and --arch are required unless --aggregate")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.arch}"
    ckpts = sorted(p for p in CHECKPOINT_DIR.glob(f"{stem}*.pt")
                   if p.stem == stem or p.stem[len(stem):].startswith("_s"))
    if not ckpts:
        raise SystemExit(f"[ABORT] no checkpoint matching {stem}*.pt in {CHECKPOINT_DIR}")
    for p in ckpts:
        res = evaluate(p, args.dataset, args.arch, args.batch_size, args.num_workers)
        (OUT_DIR / f"{p.stem}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
