"""
Run YOLO12s inference on test images and save visualizations.

Usage:
  python scripts/predict.py
  python scripts/predict.py --n 20 --conf 0.25
  python scripts/predict.py --source data/yolo/images/test --conf 0.3
"""

import argparse
import random
from pathlib import Path

BEST_WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / "runs" / "detect" / "wastespotter" / "weights" / "best.pt"
)
TEST_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "yolo" / "images" / "test"
)
OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent / "runs" / "predict"
)


def predict(source: Path, weights: Path, output_dir: Path, conf: float, n: int):
    from ultralytics import YOLO

    if not weights.exists():
        print(f"Weights not found: {weights}")
        print("Run  python scripts/train.py  first.")
        return

    # Single file or directory
    if source.is_file():
        images = [source]
    else:
        images = list(source.glob("*.jpg")) + list(source.glob("*.JPG"))
        if not images:
            print(f"No images found in {source}")
            return
        if n and n < len(images):
            images = random.sample(images, n)

    print(f"Model   : {weights}")
    print(f"Images  : {len(images)} from {source}")
    print(f"Conf    : {conf}")
    print(f"Output  : {output_dir}")
    print()

    model = YOLO(str(weights))

    results = model.predict(
        source=[str(p) for p in images],
        conf=conf,
        device="0",
        save=True,
        save_conf=True,
        project=str(output_dir.resolve().parent),
        name=output_dir.name,
        line_width=2,
        exist_ok=True,
        save_frames=False,
    )

    # Print per-image summary
    total_det = 0
    for r in results:
        n_det = len(r.boxes)
        total_det += n_det
        name = Path(r.path).name
        print(f"  {name:<45} {n_det:>3} detection(s)")

    print(f"\nTotal detections : {total_det}")
    print(f"Avg per image    : {total_det / len(results):.1f}")
    print(f"\nVisualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference on UAVVaste test images."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=TEST_DIR,
        help="Directory with test images",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=BEST_WEIGHTS,
        help="Path to model weights",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for visualizations",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=20,
        help="Number of random test images to run (0 = all, default: 20)",
    )
    args = parser.parse_args()

    predict(
        source=args.source,
        weights=args.weights,
        output_dir=args.output,
        conf=args.conf,
        n=args.n,
    )


if __name__ == "__main__":
    main()
