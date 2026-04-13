"""
Convert UAVVaste COCO annotations to YOLO format for YOLO12 training.

Output structure:
  data/yolo/
    images/
      train/  val/  test/
    labels/
      train/  val/  test/
    dataset.yaml

COCO bbox: [x_min, y_min, width, height]  (pixels)
YOLO label: class_id x_center y_center width height  (normalized 0-1)
"""

import json
import shutil
import argparse
from pathlib import Path


def coco_bbox_to_yolo(bbox: list, img_w: int, img_h: int) -> tuple:
    x_min, y_min, w, h = bbox
    x_center = (x_min + w / 2) / img_w
    y_center = (y_min + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    return x_center, y_center, w_norm, h_norm


def prepare(dataset_dir: Path, yolo_dir: Path):
    ann_dir = dataset_dir / "annotations"
    images_dir = dataset_dir / "images"

    # Load files
    print("Loading annotations...")
    with open(ann_dir / "annotations.json", encoding="utf-8") as f:
        coco = json.load(f)

    with open(ann_dir / "train_val_test_distribution_file.json", encoding="utf-8") as f:
        splits = json.load(f)

    # Build lookup tables
    img_by_name = {img["file_name"]: img for img in coco["images"]}
    img_by_id = {img["id"]: img for img in coco["images"]}

    # Group annotations by image_id
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Create output dirs
    for split in ("train", "val", "test"):
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "test": 0, "missing": 0}

    for split, filenames in splits.items():
        print(f"Processing {split}: {len(filenames)} images ...")
        for fname in filenames:
            img_meta = img_by_name.get(fname)
            if img_meta is None:
                stats["missing"] += 1
                continue

            src = images_dir / fname
            if not src.exists():
                stats["missing"] += 1
                continue

            # Copy image
            dst_img = yolo_dir / "images" / split / fname
            shutil.copy2(src, dst_img)

            # Write label file
            img_w = img_meta["width"]
            img_h = img_meta["height"]
            img_anns = anns_by_img.get(img_meta["id"], [])

            label_name = Path(fname).stem + ".txt"
            dst_lbl = yolo_dir / "labels" / split / label_name

            with open(dst_lbl, "w") as f:
                for ann in img_anns:
                    xc, yc, w, h = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
                    # Clamp to [0, 1] to handle any edge annotations
                    xc = max(0.0, min(1.0, xc))
                    yc = max(0.0, min(1.0, yc))
                    w = max(0.0, min(1.0, w))
                    h = max(0.0, min(1.0, h))
                    f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

            stats[split] += 1

    # Write dataset.yaml
    yaml_path = yolo_dir / "dataset.yaml"
    yaml_content = f"""# UAVVaste dataset — single class waste detection
path: {yolo_dir.resolve().as_posix()}
train: images/train
val:   images/val
test:  images/test

nc: 1
names: ['rubbish']
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\nDone.")
    print(f"  train : {stats['train']} images")
    print(f"  val   : {stats['val']} images")
    print(f"  test  : {stats['test']} images")
    if stats["missing"]:
        print(f"  missing/skipped: {stats['missing']}")
    print(f"\n  dataset.yaml -> {yaml_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert UAVVaste COCO annotations to YOLO format."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "dataset",
        help="Path to extracted UAVVaste directory",
    )
    parser.add_argument(
        "--yolo-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "yolo",
        help="Output directory for YOLO-format data",
    )
    args = parser.parse_args()

    if not args.dataset_dir.exists():
        print(f"Dataset not found: {args.dataset_dir}")
        print("Run  python scripts/download_dataset.py  first.")
        return

    prepare(args.dataset_dir, args.yolo_dir)


if __name__ == "__main__":
    main()
