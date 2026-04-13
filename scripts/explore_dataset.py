"""
Explore and validate the UAVVaste dataset.

Prints:
  - Directory structure
  - Image count and resolution statistics
  - Annotation statistics (COCO format): categories, instances per image

Usage:
  python scripts/explore_dataset.py
  python scripts/explore_dataset.py --dataset-dir data/dataset/UAVVasteDataset
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict


# -- helpers ------------------------------------------------------------------

def find_json_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.json"))


def find_image_files(root: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]


def load_coco(json_path: Path) -> dict:
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


# -- report sections ----------------------------------------------------------

def print_dir_tree(root: Path, max_depth: int = 3, indent: str = ""):
    if not root.exists():
        print(f"  [not found] {root}")
        return
    items = sorted(root.iterdir())
    for item in items:
        connector = "+-- " if item != items[-1] else "\\-- "
        if item.is_dir():
            print(f"{indent}{connector}{item.name}/")
            if max_depth > 1:
                next_indent = indent + ("|   " if item != items[-1] else "    ")
                print_dir_tree(item, max_depth - 1, next_indent)
        else:
            size = item.stat().st_size
            if size < 1024 ** 2:
                size_str = f"{size / 1024:.0f} KB"
            else:
                size_str = f"{size / 1024 ** 2:.1f} MB"
            print(f"{indent}{connector}{item.name}  [{size_str}]")


def report_images(image_files: list[Path]):
    sep = "-" * 55
    print(f"\n{sep}")
    print("  IMAGES")
    print(sep)
    print(f"  Total image files : {len(image_files)}")

    if not image_files:
        return

    try:
        from PIL import Image

        resolutions = Counter()
        for p in image_files:
            try:
                with Image.open(p) as img:
                    resolutions[img.size] += 1
            except Exception:
                pass

        print("  Resolutions found:")
        for res, count in resolutions.most_common(5):
            print(f"    {res[0]}x{res[1]}  -- {count} images")
    except ImportError:
        print("  (install Pillow to see resolution stats)")

    ext_count = Counter(p.suffix.lower() for p in image_files)
    print(f"  Extensions : {dict(ext_count)}")


def report_annotations(json_files: list[Path]):
    sep = "-" * 55
    print(f"\n{sep}")
    print("  ANNOTATIONS")
    print(sep)

    if not json_files:
        print("  No JSON files found.")
        return

    for json_path in json_files:
        print(f"\n  File: {json_path.name}")
        try:
            data = load_coco(json_path)
        except json.JSONDecodeError as e:
            print(f"  [error] Cannot parse JSON: {e}")
            continue

        if not isinstance(data, dict):
            print("  [skip] Not a COCO-format dict")
            continue

        # Categories
        categories = {c["id"]: c["name"] for c in data.get("categories", [])}
        if categories:
            print(f"  Categories ({len(categories)}):")
            for cid, cname in sorted(categories.items()):
                print(f"    [{cid}] {cname}")
        else:
            print("  Categories: not found")

        # Images
        images = data.get("images", [])
        print(f"  Images listed  : {len(images)}")

        # Annotations
        annotations = data.get("annotations", [])
        print(f"  Annotations    : {len(annotations)}")

        if annotations and categories:
            cat_counts = Counter(a["category_id"] for a in annotations)
            print("  Instances per category:")
            for cid, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
                print(f"    {categories.get(cid, cid):<30} {cnt:>5}")

        if images and annotations:
            ann_per_image = defaultdict(int)
            for a in annotations:
                ann_per_image[a["image_id"]] += 1
            counts = list(ann_per_image.values())
            avg = sum(counts) / len(counts)
            print(f"  Avg annotations/image : {avg:.1f}")
            print(f"  Min / Max             : {min(counts)} / {max(counts)}")


def report_summary(dataset_dir: Path):
    image_files = find_image_files(dataset_dir)
    json_files = find_json_files(dataset_dir)

    sep = "=" * 55
    print(f"\n{sep}")
    print(f"  DIRECTORY STRUCTURE  --  {dataset_dir.name}")
    print(sep)
    print_dir_tree(dataset_dir)

    report_images(image_files)
    report_annotations(json_files)

    print(f"\n{sep}\n")


# -- main ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Explore the UAVVaste dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "dataset",
        help="Path to extracted dataset directory",
    )
    args = parser.parse_args()

    if not args.dataset_dir.exists():
        print(f"Dataset directory not found: {args.dataset_dir}")
        print("Run  python scripts/download_dataset.py  first.")
        return

    report_summary(args.dataset_dir)


if __name__ == "__main__":
    main()
