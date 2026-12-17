"""Fine-tune ResNet50 or ViT-B/16 on any of the five datasets.

Usage: python src/train.py --dataset plantvillage --arch resnet50 --epochs 10
GPU: sbatch src/slurm/train.sbatch
"""
import argparse
import json
import time
from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import DATASET_ROOTS, load_dataset, num_classes
from job_runtime import JobInterrupted, managed_job

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "data" / "checkpoints"


def build_model(arch: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    """pretrained=False gives randomly initialised weights - used by explain.py's
    --weights random for the model-randomisation control (does Grad-CAM's centre prior
    exist before the network has learned anything?). Training always uses the default."""
    if arch == "resnet50":
        model = timm.create_model("resnet50", pretrained=pretrained, num_classes=n_classes)
    elif arch == "vit_b16":
        model = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=n_classes)
    else:
        raise ValueError(f"unknown arch {arch}")
    return model


def run_epoch(model, loader, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_ROOTS), required=True)
    parser.add_argument("--arch", choices=["resnet50", "vit_b16"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None,
                        help="suffix for the checkpoint and log, e.g. --tag s43 writes "
                             "data/checkpoints/<dataset>_<arch>_s43.pt. Required for any seed "
                             "other than 42, so a seed sweep cannot overwrite the seed-42 "
                             "checkpoints.")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="seed of the train/val/test split, if it is to differ from --seed. "
                             "For the seeded-split datasets (PlantVillage, DeepWeeds, BRACOL) "
                             "--seed alone also moves the split, so a seed-43 model trained that "
                             "way has ~70%% of the seed-42 test pool in its training set; "
                             "explain.py always explains the seed-42 pool. --split-seed 42 varies "
                             "only initialisation and batch order "
                             "(src/slurm/seeds_fixedsplit.sbatch). Default: --seed.")
    args = parser.parse_args()
    split_seed = args.seed if args.split_seed is None else args.split_seed

    # Same guard as explain.py's --weights/--tag pairing: a run that is not the paper's
    # configuration must say where it is allowed to write.
    if args.seed != 42 and not args.tag:
        parser.error("--seed other than 42 requires --tag, to avoid overwriting the published "
                     "checkpoint and training log")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_classes = num_classes(args.dataset)
    train_set, classes = load_dataset(args.dataset, "train", seed=split_seed)
    val_set, _ = load_dataset(args.dataset, "val", seed=split_seed)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.arch, n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val_acc = 0.0
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    ckpt_path = CHECKPOINT_DIR / f"{args.dataset}_{args.arch}{suffix}.pt"

    interrupted = False
    try:
        for epoch in range(args.epochs):
            t0 = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, device, optimizer=None)
            scheduler.step()

            elapsed = time.time() - t0
            print(f"[{args.dataset}/{args.arch}] epoch {epoch+1}/{args.epochs} "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.1f}s)", flush=True)

            history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                             "val_loss": val_loss, "val_acc": val_acc, "elapsed_s": elapsed})

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({"model_state": model.state_dict(), "classes": classes,
                            "arch": args.arch, "dataset": args.dataset}, ckpt_path)
    except JobInterrupted as e:
        # The best-so-far checkpoint is already on disk from the epoch loop above, so
        # the run stays usable; only the unfinished epoch is lost.
        interrupted = True
        print(f"[INFO] {e} - stopping after {len(history)}/{args.epochs} epochs "
              f"(best val_acc={best_val_acc:.4f} already checkpointed)", flush=True)
    finally:
        # Join the DataLoader workers before GPU teardown - with num_workers=8 and
        # pin_memory=True there are worker processes plus a pinning thread that would
        # otherwise keep the Slurm cgroup populated past UnkillableStepTimeout.
        del train_loader, val_loader

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"train_{args.dataset}_{args.arch}{suffix}.json"
    with open(log_path, "w") as f:
        json.dump({"args": vars(args), "history": history, "best_val_acc": best_val_acc,
                   "completed": not interrupted, "epochs_run": len(history)}, f, indent=2)
    print(f"Saved {'PARTIAL ' if interrupted else ''}checkpoint -> {ckpt_path}")
    print(f"Saved training log -> {log_path}")


if __name__ == "__main__":
    with managed_job():
        main()
