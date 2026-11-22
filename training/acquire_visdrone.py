"""Download the pinned VisDrone2019 MOT validation archive and extract its data."""

import argparse
import shutil
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from training.common import sha256

REVISION = "26d7b1ee19d901ece6b9d8db2f31ff53eb51b55a"
URL = f"https://huggingface.co/datasets/myn0908/visdrone-dataset/resolve/{REVISION}/VisDrone2019-MOT-val.zip"
ARCHIVE_HASH = "e53571990dfc79229e0a8ae10264bc4fa604a027c44b06e3a097417e4fa55705"


def extract(archive: Path, root: Path) -> None:
    with ZipFile(archive) as store:
        for entry in store.infolist():
            parts = PurePosixPath(entry.filename).parts
            if len(parts) < 3 or parts[0] != "VisDrone2019-MOT-val" or ".." in parts:
                continue
            if parts[1] not in {"sequences", "annotations"} or entry.is_dir():
                continue
            target = root.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with store.open(entry) as src, target.open("wb") as dest:
                shutil.copyfileobj(src, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("datasets/downloads/visdrone-mot-val.zip"))
    parser.add_argument("--out", type=Path, default=Path("datasets/visdrone-mot"))
    args = parser.parse_args()
    if not args.archive.is_file():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.archive.with_suffix(".download")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(args.archive)
    digest = sha256(args.archive)
    if digest != ARCHIVE_HASH:
        raise ValueError(f"VisDrone mirror archive hash differs from pinned revision: {digest}")
    print(f"Archive SHA-256 {digest}", flush=True)
    extract(args.archive, args.out)
    print(f"Extracted to {args.out}", flush=True)


if __name__ == "__main__":
    main()
