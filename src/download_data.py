"""Download and lay out the public datasets used in the XAI benchmark.

PlantVillage: cloned directly from the original GitHub repo (no auth needed).
DeepWeeds: pulled via kagglehub (requires a Kaggle API token at ~/.kaggle/kaggle.json;
see https://www.kaggle.com/docs/api for how to create one).
CarrotWeeds: one 35 GB zip from Zenodo, fetched with a resumable curl, MD5-checked, unzipped
to data/carrotweeds_raw/ and then deleted; src/build_carrotweeds.py cuts the chips.
src/slurm/carrotweeds_build.sbatch runs the same steps as a job.
PlantSeg and BRACOL are fetched by hand - see src/build_plantseg.py and src/build_bracol.py.
"""
import argparse
import csv
import hashlib
import shutil
import subprocess
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PLANTVILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
DEEPWEEDS_KAGGLE_SLUG = "imsparsh/deepweeds"
CARROTWEEDS_URL = "https://zenodo.org/records/22875347/files/CarrotWeeds.zip?download=1"
CARROTWEEDS_MD5 = "5b2915ff375d4bbc1e61aefcb4d98627"
CARROTWEEDS_BYTES = 35_154_959_720


def download_carrotweeds(keep_zip: bool = False) -> Path:
    """Zenodo 10.5281/zenodo.22875347 (CC BY 4.0). Resumable; verifies size and MD5 before
    unzipping and deletes the archive afterwards unless keep_zip, because zip plus extracted
    PNGs is ~70 GB and the extracted tree is the durable raw copy."""
    dest = DATA_DIR / "carrotweeds_raw"
    zip_path = DATA_DIR / "CarrotWeeds.zip"
    if (dest / "CarrotWeeds" / "data" / "images").exists():
        print(f"[carrotweeds] already present at {dest}, skipping")
        return dest
    print(f"[carrotweeds] downloading {CARROTWEEDS_URL} -> {zip_path} (35 GB, resumable)")
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "20", "--retry-delay", "30",
                    "-o", str(zip_path), CARROTWEEDS_URL], check=True)
    size = zip_path.stat().st_size
    if size != CARROTWEEDS_BYTES:
        raise RuntimeError(f"{zip_path} is {size} bytes, expected {CARROTWEEDS_BYTES}; re-run to resume")
    h = hashlib.md5()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != CARROTWEEDS_MD5:
        raise RuntimeError(f"MD5 {h.hexdigest()} != {CARROTWEEDS_MD5}; delete {zip_path} and re-download")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["unzip", "-q", "-n", str(zip_path), "-d", str(dest)], check=True)
    n_png = sum(1 for _ in (dest / "CarrotWeeds" / "data" / "images").rglob("*.png"))
    if n_png != 4121:
        raise RuntimeError(f"expected 4121 images after unzip, found {n_png}; zip kept")
    if not keep_zip:
        zip_path.unlink()
    print(f"[carrotweeds] {n_png} images at {dest}; now run src/build_carrotweeds.py")
    return dest


def download_plantvillage() -> Path:
    dest = DATA_DIR / "plantvillage_raw"
    if dest.exists():
        print(f"[plantvillage] already present at {dest}, skipping clone")
        return dest
    print(f"[plantvillage] cloning {PLANTVILLAGE_REPO} -> {dest}")
    subprocess.run(
        ["git", "clone", "--depth", "1", PLANTVILLAGE_REPO, str(dest)],
        check=True,
    )
    # We use the color-image variant; grayscale/segmented also live in this repo.
    color_dir = dest / "raw" / "color"
    if not color_dir.exists():
        raise FileNotFoundError(
            f"Expected {color_dir} after clone - repo layout may have changed."
        )
    print(f"[plantvillage] color images at {color_dir}")
    return color_dir


def download_deepweeds() -> Path:
    dest = DATA_DIR / "deepweeds_raw"
    if dest.exists():
        print(f"[deepweeds] already present at {dest}, skipping download")
        return dest
    try:
        import kagglehub
    except ImportError as e:
        raise RuntimeError(
            "kagglehub not installed - run `pip install -r requirements.txt` first"
        ) from e

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        raise RuntimeError(
            "No Kaggle API token found at ~/.kaggle/kaggle.json.\n"
            "Create one at https://www.kaggle.com/settings -> API -> 'Create New Token',\n"
            "then place the downloaded kaggle.json at ~/.kaggle/kaggle.json (chmod 600) and re-run this script."
        )

    print(f"[deepweeds] downloading Kaggle dataset {DEEPWEEDS_KAGGLE_SLUG}")
    path = kagglehub.dataset_download(DEEPWEEDS_KAGGLE_SLUG)
    shutil.copytree(path, dest)
    organize_deepweeds_by_class(dest)
    print(f"[deepweeds] images at {dest / 'by_class'}")
    return dest


def organize_deepweeds_by_class(dest: Path) -> Path:
    """DeepWeeds ships as a flat images/ dir + labels/labels.csv (Filename,Label,Species).
    Symlink every image into by_class/<species>/<filename> so it's ImageFolder-compatible,
    matching how datasets.py expects both datasets to be laid out.
    """
    by_class_dir = dest / "by_class"
    if by_class_dir.exists():
        print(f"[deepweeds] by_class/ already present, skipping reorganization")
        return by_class_dir

    images_dir = dest / "images"
    labels_csv = dest / "labels" / "labels.csv"
    by_class_dir.mkdir(parents=True)

    with open(labels_csv, newline="") as f:
        reader = csv.DictReader(f)
        n = 0
        for row in reader:
            species = row["Species"].strip().replace(" ", "_")
            class_dir = by_class_dir / species
            class_dir.mkdir(exist_ok=True)
            src_img = images_dir / row["Filename"]
            (class_dir / row["Filename"]).symlink_to(src_img.resolve())
            n += 1
    print(f"[deepweeds] symlinked {n} images into {by_class_dir} ({len(list(by_class_dir.iterdir()))} classes)")
    return by_class_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["plantvillage", "deepweeds", "carrotweeds", "both", "all"],
                        default="both", help="'both' = PlantVillage and DeepWeeds; 'all' adds carrotweeds")
    parser.add_argument("--keep-zip", action="store_true", help="carrotweeds: keep the 35 GB archive")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("plantvillage", "both", "all"):
        download_plantvillage()
    if args.dataset in ("deepweeds", "both", "all"):
        try:
            download_deepweeds()
        except RuntimeError as e:
            print(f"[deepweeds] SKIPPED: {e}")
    if args.dataset in ("carrotweeds", "all"):
        download_carrotweeds(keep_zip=args.keep_zip)
