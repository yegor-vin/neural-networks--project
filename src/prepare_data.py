"""Prepare ASL and Pugeault RGB; load synthetic data only when requested."""

import shutil
import subprocess
import tarfile
import argparse
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(url, name):
    destination = DATA_DIR / name
    if not destination.exists():
        partial = destination.with_suffix(destination.suffix + ".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", url,
                        "-o", str(partial)], check=True)
        partial.rename(destination)
    return destination


def pugeault_ready():
    """True if every person A-E has colour images for all 24 letters."""
    root = DATA_DIR / "pugeault/dataset5"
    for person in "ABCDE":
        letters = [d for d in (root / person).glob("*") if d.is_dir() and any(d.glob("color_*.png"))]
        if len(letters) < 24:
            return False
    return True


def prepare_data(extra_data=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sources = [("grassknoted/asl-alphabet", ("asl_alphabet_train", "asl_alphabet_test"))]
    if extra_data:
        sources.append(("lexset/synthetic-asl-alphabet", ("Train_Alphabet",)))
    for dataset, folders in sources:
        if all((DATA_DIR / name).is_dir() for name in folders):
            continue
        import kagglehub
        source = Path(kagglehub.dataset_download(dataset))
        for name in folders:
            origin, destination = source / name, DATA_DIR / name
            if not origin.is_dir():
                raise FileNotFoundError(f"Unexpected KaggleHub layout: {origin}")
            if not destination.exists():
                destination.symlink_to(origin, target_is_directory=True)
            if not destination.is_dir():
                raise FileNotFoundError(f"Invalid data path: {destination}")
    marker = DATA_DIR / "pugeault/.rgb_extracted"
    if not marker.exists() and pugeault_ready():
        marker.touch()  # data was copied in by hand (e.g. from data.zip); don't download it again
    if not marker.exists():
        archive = download("https://www.cvssp.org/FingerSpellingKinect2011/fingerspelling5.tar.bz2",
                           "fingerspelling5.tar.bz2")
        with tarfile.open(archive, "r|bz2") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.name.startswith("color_") and p.suffix == ".png":
                    if p.is_absolute() or ".." in p.parts:
                        raise ValueError(f"Unsafe archive path: {p}")
                    destination = DATA_DIR / "pugeault" / p
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target)
        for person in "ABCDE":
            if not list((DATA_DIR / "pugeault/dataset5" / person).glob("*/color_*.png")):
                raise FileNotFoundError(f"Missing Pugeault RGB data for {person}")
        marker.touch()
    print(f"Datasets ready in {DATA_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-data", action="store_true", help="Also prepare synthetic training data")
    prepare_data(extra_data=parser.parse_args().extra_data)
