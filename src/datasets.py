"""Dataset loading + train/val/test splitting shared by train.py, explain.py, evaluate_faithfulness.py."""
from pathlib import Path

import torch
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DATASET_ROOTS = {
    "plantvillage": DATA_DIR / "plantvillage_raw" / "raw" / "color",
    "deepweeds": DATA_DIR / "deepweeds_raw" / "by_class",
    "plantseg": DATA_DIR / "plantseg",
    "bracol": DATA_DIR / "bracol",
    "carrotweeds": DATA_DIR / "carrotweeds",
}

# Datasets that ship their own partition, as <root>/<split>/<class>/. Re-pooling and re-splitting
# these would scatter near-duplicates across the boundary. CarrotWeeds has no official split;
# build_carrotweeds.py writes one grouped by *photograph* (several chips per photo), which a
# chip-level random_split here would undo.
OFFICIAL_SPLIT_DATASETS = frozenset({"plantseg", "carrotweeds"})

# explain.py takes the *first* n_eval entries of the test split as its eval pool. For a seeded
# random_split that is a random sample; for an official split it is ImageFolder order, i.e. sorted
# by class directory, so both official-split datasets are permuted with the same seed instead.
# Otherwise the evaluation pool would hold only one or a few classes (masks._verify_paths follows
# the same order).
EVAL_PERMUTED_DATASETS = frozenset({"carrotweeds", "plantseg"})
# PlantSeg's checkpoints were trained on the identity-order train split; keep that split as it was
# so a retrain reproduces them. CarrotWeeds was trained permuted from the start.
TRAIN_IDENTITY_DATASETS = frozenset({"plantseg"})


def build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(IMAGE_SIZE * 1.14)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_dataset(name: str, split: str, seed: int = 42):
    """Returns a torch Dataset for the given split ('train', 'val', 'test').

    Datasets without an official split (PlantVillage, DeepWeeds, BRACOL) ship as
    ImageFolder-compatible class subdirectories (DeepWeeds via the Kaggle mirror used in
    download_data.py). For them we derive a fixed
    70/15/15 split with a seeded generator so results are reproducible across runs.
    """
    root = DATASET_ROOTS[name]
    if not root.exists():
        raise FileNotFoundError(
            f"{root} not found - run `python src/download_data.py --dataset {name}` first"
        )

    if name in OFFICIAL_SPLIT_DATASETS:
        full = datasets.ImageFolder(str(root / split))
        full.transform = build_transforms(split == "train")
        # Wrapped in a Subset over the identity so the return type matches the seeded-split
        # branch: callers reach through .dataset/.indices (explain.py, experiment_masks.py's
        # path recovery), and a bare ImageFolder would break them.
        if name in EVAL_PERMUTED_DATASETS and not (split == "train" and name in TRAIN_IDENTITY_DATASETS):
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(full), generator=generator).tolist()
        else:
            indices = list(range(len(full)))
        return torch.utils.data.Subset(full, indices), full.classes

    full = datasets.ImageFolder(str(root))
    n = len(full)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = torch.utils.data.random_split(
        full, [n_train, n_val, n_test], generator=generator
    )

    split_map = {"train": (train_set, True), "val": (val_set, False), "test": (test_set, False)}
    subset, is_train = split_map[split]
    subset.dataset.transform = build_transforms(is_train)
    return subset, full.classes


def num_classes(name: str) -> int:
    root = DATASET_ROOTS[name]
    if name in OFFICIAL_SPLIT_DATASETS:
        root = root / "train"
    return len([d for d in root.iterdir() if d.is_dir()])
