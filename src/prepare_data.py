"""Download the three project datasets; retain only Pugeault RGB images."""

import shutil
import subprocess
import tarfile
import zipfile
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


def prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        ("grassknoted/asl-alphabet", "asl-alphabet.zip",
         DATA_DIR / "asl_alphabet_train/asl_alphabet_train"),
        ("lexset/synthetic-asl-alphabet", "synthetic-asl-alphabet.zip",
         DATA_DIR / "Train_Alphabet"),
    ]
    for dataset, filename, expected in sources:
        marker = DATA_DIR / (filename + ".extracted")
        if not marker.exists():
            archive = download("https://www.kaggle.com/api/v1/datasets/download/" + dataset, filename)
            with zipfile.ZipFile(archive) as z:
                z.extractall(DATA_DIR)
            if not expected.is_dir():
                raise FileNotFoundError(f"Unexpected archive layout: {expected}")
            marker.touch()
    marker = DATA_DIR / "pugeault/.rgb_extracted"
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
    prepare_data()
