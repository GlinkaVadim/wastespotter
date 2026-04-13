"""
Train YOLO12 on the UAVVaste dataset.

Usage:
  # Nano model (fastest, for testing)
  python scripts/train.py --model yolo12n --epochs 50

  # Small model (recommended baseline)
  python scripts/train.py --model yolo12s --epochs 100

  # Resume interrupted training
  python scripts/train.py --resume runs/detect/wastespotter/weights/last.pt
"""

import argparse
from pathlib import Path


DATASET_YAML = (
    Path(__file__).resolve().parent.parent / "data" / "yolo" / "dataset.yaml"
)
RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"

MODEL_SIZES = ["yolo12n", "yolo12s", "yolo12m", "yolo12l", "yolo12x"]


def train(
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    resume: str | None,
    name: str,
):
    from ultralytics import YOLO

    if resume:
        print(f"Resuming from: {resume}")
        model = YOLO(resume)
        model.train(resume=True)
        return

    if not DATASET_YAML.exists():
        print(f"dataset.yaml not found: {DATASET_YAML}")
        print("Run  python scripts/prepare_dataset.py  first.")
        return

    print(f"Model  : {model_name}.pt")
    print(f"Data   : {DATASET_YAML}")
    print(f"Epochs : {epochs} | imgsz: {imgsz} | batch: {batch} | device: {device}")
    print()

    model = YOLO(f"{model_name}.pt")

    model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(RUNS_DIR / "detect"),
        name=name,
        # Augmentations useful for aerial imagery
        hsv_h=0.015,      # hue shift
        hsv_s=0.7,        # saturation shift
        hsv_v=0.4,        # brightness shift
        degrees=45.0,     # rotation (aerial — any angle)
        flipud=0.5,       # vertical flip (no gravity reference from above)
        fliplr=0.5,       # horizontal flip
        scale=0.5,        # scale jitter
        mosaic=1.0,       # mosaic augmentation
        # Training settings
        patience=30,      # early stopping
        save=True,
        save_period=10,   # save checkpoint every N epochs
        plots=True,
        verbose=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train YOLO12 on UAVVaste.")
    parser.add_argument(
        "--model",
        choices=MODEL_SIZES,
        default="yolo12n",
        help="Model size (yolo12n=fastest, yolo12s=recommended baseline)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size (-1 = auto, default: -1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device: '0' = GPU 0, 'cpu' = CPU (default: 0)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="wastespotter",
        help="Run name for saving results (default: wastespotter)",
    )
    args = parser.parse_args()

    train(
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        resume=args.resume,
        name=args.name,
    )


if __name__ == "__main__":
    main()
