"""
convert_labels.py
─────────────────
Converts Label Studio's exported JSON into the YOLO .txt format
that train_cat_eyes.py expects.

Label Studio exports one big JSON file.
This script produces:
  yolo_dataset/
    images/train/    ← copies of your cropped JPEGs
    images/val/      ← 15% held out automatically for validation
    labels/train/    ← YOLO .txt files  (one per image)
    labels/val/
    data.yaml        ← pass this to train_cat_eyes.py

Usage:
  1. In Label Studio: Export → JSON → save as  label_export.json
  2. Run:
       python convert_labels.py --json label_export.json --images label_output/images

  Then train:
       python train_cat_eyes.py --data yolo_dataset/data.yaml
"""

import argparse
import json
import random
import shutil
from pathlib import Path


OUTPUT_DIR  = Path("yolo_dataset")
CLASS_NAMES = ["cat_eyes"]    # must match what you labelled in Label Studio


def convert(json_path: str, images_dir: str, val_split: float = 0.15):

    with open(json_path, "r") as f:
        tasks = json.load(f)

    print(f"\nConvert Label Studio → YOLO")
    print(f"  Tasks loaded:  {len(tasks)}")
    print(f"  Val split:     {int(val_split * 100)}%")
    print()

    # ── Collect valid annotations ─────────────────────────────────────────────
    records = []
    skipped = 0

    for task in tasks:
        # Label Studio uses different keys depending on version
        fname = None
        for key in ("file_upload", "data"):
            data = task.get(key, {})
            if isinstance(data, dict):
                fname = data.get("image") or data.get("file_upload")
            elif isinstance(data, str):
                fname = data
            if fname:
                break

        if not fname:
            skipped += 1
            continue

        # Label Studio stores filenames in several formats depending on version:
        #   /data/local-files/?d=images%5CDSC07214_cat0.jpg  (URL-encoded)
        #   /data/upload/1/DSC07214_cat0.jpg                 (uploaded)
        #   DSC07214_cat0.jpg                                (plain)
        # Decode URL encoding then extract just the filename.
        from urllib.parse import unquote
        fname_str = unquote(str(fname))   # decode %5C → \ etc.

        # Strip everything up to the last slash or backslash
        for sep in ("?d=", "/", "\\"):
            if sep in fname_str:
                fname_str = fname_str.split(sep)[-1]

        fname = Path(fname_str)

        annotations = task.get("annotations", [])
        if not annotations:
            skipped += 1
            continue

        results = annotations[0].get("result", [])
        yolo_lines = []

        for r in results:
            if r.get("type") != "rectanglelabels":
                continue
            val   = r["value"]
            label = val["rectanglelabels"][0] if val.get("rectanglelabels") else ""

            if label not in CLASS_NAMES:
                continue

            # Label Studio stores as percentage of image size
            x_pct  = val["x"] / 100
            y_pct  = val["y"] / 100
            w_pct  = val["width"] / 100
            h_pct  = val["height"] / 100

            # YOLO wants centre x, centre y, width, height (all normalised)
            cx = x_pct + w_pct / 2
            cy = y_pct + h_pct / 2

            cls_id = CLASS_NAMES.index(label)
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w_pct:.6f} {h_pct:.6f}")

        if not yolo_lines:
            skipped += 1
            continue

        records.append({"fname": fname, "lines": yolo_lines})

    print(f"  Annotated:     {len(records)}")
    print(f"  Skipped:       {skipped} (no annotation or missing file)")

    if not records:
        print("\nNo records to convert. Check your JSON export and image paths.")
        return

    # ── Split train / val ─────────────────────────────────────────────────────
    random.shuffle(records)
    n_val   = max(1, int(len(records) * val_split))
    val_set = set(i for i in range(n_val))

    # ── Create output dirs ────────────────────────────────────────────────────
    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    src_dir = Path(images_dir)
    ok = 0
    missing = 0

    for idx, rec in enumerate(records):
        split    = "val" if idx < n_val else "train"
        fname    = rec["fname"]
        src_img  = src_dir / fname

        # Try .jpg if exact name not found
        if not src_img.exists():
            src_img = src_dir / (fname.stem + ".jpg")
        if not src_img.exists():
            print(f"  ! Image not found: {fname}")
            missing += 1
            continue

        dst_img  = OUTPUT_DIR / "images" / split / src_img.name
        dst_lbl  = OUTPUT_DIR / "labels" / split / (src_img.stem + ".txt")

        shutil.copy2(src_img, dst_img)
        with open(dst_lbl, "w") as f:
            f.write("\n".join(rec["lines"]) + "\n")
        ok += 1

    # ── Write data.yaml ───────────────────────────────────────────────────────
    yaml_path = OUTPUT_DIR / "data.yaml"
    abs_out   = OUTPUT_DIR.resolve().as_posix()
    with open(yaml_path, "w") as f:
        f.write(f"path:  {abs_out}\n")
        f.write(f"train: images/train\n")
        f.write(f"val:   images/val\n")
        f.write(f"nc:    {len(CLASS_NAMES)}\n")
        f.write(f"names: {CLASS_NAMES}\n")

    print(f"\n  Converted OK:  {ok}")
    print(f"  Missing imgs:  {missing}")
    print(f"  Train images:  {ok - n_val}")
    print(f"  Val images:    {min(n_val, ok)}")
    print()
    print(f"Dataset ready: {OUTPUT_DIR.resolve()}")
    print()
    print(f"Train with:")
    print(f"  python train_cat_eyes.py --data \"{yaml_path.resolve()}\"")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json",   required=True,
                        help="JSON file exported from Label Studio")
    parser.add_argument("--images", required=True,
                        help="Folder containing the cropped cat JPEGs "
                             "(label_output/images/)")
    parser.add_argument("--val-split", type=float, default=0.15,
                        help="Fraction held out for validation (default 0.15)")
    args = parser.parse_args()

    convert(args.json, args.images, args.val_split)
