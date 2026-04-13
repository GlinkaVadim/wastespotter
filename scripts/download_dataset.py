"""
Download UAVVaste dataset from Zenodo (record 8214061).
File: UAVVasteDataset.zip (~3 GB)
License: CC-BY-4.0
"""

import os
import sys
import hashlib
import zipfile
import argparse
import urllib.request
from pathlib import Path

ZENODO_URL = "https://zenodo.org/api/records/8214061/files/UAVVasteDataset.zip/content"
ZIP_FILENAME = "UAVVasteDataset.zip"
EXPECTED_SIZE_GB = 3.01


def show_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(downloaded / total_size * 100, 100)
        downloaded_mb = downloaded / 1024 / 1024
        total_mb = total_size / 1024 / 1024
        bar = "#" * int(percent / 2) + "-" * (50 - int(percent / 2))
        print(f"\r[{bar}] {percent:.1f}%  {downloaded_mb:.0f}/{total_mb:.0f} MB", end="", flush=True)
    else:
        print(f"\r  Downloaded: {downloaded / 1024 / 1024:.0f} MB", end="", flush=True)


def download(raw_dir: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ZIP_FILENAME

    if zip_path.exists():
        size_gb = zip_path.stat().st_size / 1024 ** 3
        print(f"Archive already exists ({size_gb:.2f} GB): {zip_path}")
        return zip_path

    print(f"Downloading UAVVaste dataset (~{EXPECTED_SIZE_GB} GB) ...")
    print(f"Source : {ZENODO_URL}")
    print(f"Target : {zip_path}\n")

    try:
        urllib.request.urlretrieve(ZENODO_URL, zip_path, reporthook=show_progress)
    except Exception as exc:
        print(f"\nDownload failed: {exc}")
        if zip_path.exists():
            zip_path.unlink()
        sys.exit(1)

    print(f"\nDone. {zip_path.stat().st_size / 1024 ** 3:.2f} GB saved.")
    return zip_path


def extract(zip_path: Path, dataset_dir: Path):
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    existing = list(dataset_dir.iterdir())
    if existing:
        print(f"Dataset directory is not empty ({len(existing)} items). Skipping extraction.")
        print(f"  Path: {dataset_dir}")
        return

    print(f"\nExtracting to {dataset_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for i, member in enumerate(members, 1):
            zf.extract(member, dataset_dir)
            if i % 50 == 0 or i == len(members):
                print(f"\r  {i}/{len(members)} files extracted", end="", flush=True)

    print(f"\nExtraction complete.")


def main():
    parser = argparse.ArgumentParser(description="Download and extract the UAVVaste dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Root data directory (default: ../data)",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Download only, do not extract",
    )
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    dataset_dir = args.data_dir / "dataset"

    zip_path = download(raw_dir)

    if not args.skip_extract:
        extract(zip_path, dataset_dir)
        print(f"\nDataset ready at: {dataset_dir}")


if __name__ == "__main__":
    main()
