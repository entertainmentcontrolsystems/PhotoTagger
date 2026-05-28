"""
train_cat_eyes.py — Train YOLOv8 cat eye detector
───────────────────────────────────────────────────
Run this after downloading your annotated dataset from Roboflow.

Usage:
  python train_cat_eyes.py --data path/to/data.yaml

The trained model will be saved to:
  runs/detect/cat_eyes/weights/best.pt

Copy that file to:
  PhotoTagger/models/cat_eyes.pt

Then set in config.py:
  CAT_EYE_MODEL = "models/cat_eyes.pt"
"""

import argparse
from pathlib import Path


def train(data_yaml: str, epochs: int, imgsz: int, batch: int):
    from ultralytics import YOLO

    print(f"\nTraining cat eye detector")
    print(f"  Data:    {data_yaml}")
    print(f"  Epochs:  {epochs}")
    print(f"  Image:   {imgsz}px")
    print(f"  Batch:   {batch}")
    print()

    # Start from YOLOv8 nano — fast to train, small, accurate enough
    # for a single-class detector with good training data
    model = YOLO("yolov8n.pt")

    results = model.train(
        data       = data_yaml,
        epochs     = epochs,
        imgsz      = imgsz,
        batch      = batch,
        name       = "cat_eyes",
        project    = "runs/detect",
        device     = 0,           # GPU 0 (RTX 3090)
        patience   = 20,          # stop early if no improvement for 20 epochs
        save       = True,
        plots      = True,
        cache      = True,        # cache images in RAM for speed
        workers    = 4,
        # Augmentation — important for generalising to varied lighting/angles
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        flipud     = 0.0,
        fliplr     = 0.5,
        mosaic     = 0.5,
        degrees    = 10.0,        # slight rotation
        translate  = 0.1,
        scale      = 0.3,
    )

    best = Path("runs/detect/cat_eyes/weights/best.pt")
    if best.exists():
        dest = Path("models/cat_eyes.pt")
        dest.parent.mkdir(exist_ok=True)
        import shutil
        shutil.copy(best, dest)
        print(f"\n✓ Model saved to: {dest}")
        print()
        print("Next steps:")
        print("  1. Open config.py")
        print('  2. Add:  CAT_EYE_MODEL = "models/cat_eyes.pt"')
        print("  3. Restart PhotoTagger — cat eyes will now get 3-star ratings")
    else:
        print(f"\nTraining complete. Find weights at: {best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   required=True,
                        help="Path to data.yaml from Roboflow export")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--batch",  type=int, default=16)
    args = parser.parse_args()

    train(args.data, args.epochs, args.imgsz, args.batch)
