"""
label_helper.py — Cat Eye Labelling Helper
───────────────────────────────────────────
Scans a folder for photos that:
  1. Have already been rated (XMP sidecar or embedded metadata)
  2. Have a cat detected by YOLO
  3. Are rated 2 or 3 stars (your "good" photos)

For each qualifying photo it:
  - Decodes the RAW file
  - Runs YOLO to find the cat bounding box
  - Crops and saves a JPEG of the cat region (with a small margin)
  - Saves a matching .txt annotation file with a rough eye-region guess
    (upper-centre of the cat crop) as a starting point to correct in Roboflow

Output folder structure (ready to zip and upload to Roboflow):
  label_output/
    images/
      _DSC1234_cat0.jpg
      _DSC1234_cat1.jpg   (if multiple cats)
      ...
    labels/
      _DSC1234_cat0.txt   (YOLO format bounding box — rough eye guess)
      ...
    review/
      _DSC1234_cat0_full.jpg   (full-frame JPEG with cat box drawn on it)
                                 so you can visually verify in Bridge/Explorer

Usage:
  python label_helper.py --folder "D:/Photos/Kitty" --min-stars 2
  python label_helper.py --folder "D:/Photos/Kitty" --min-stars 2 --stars 3
  python label_helper.py --folder "D:/Photos" --recursive

Run from the PhotoTagger folder with the venv active.
"""

import argparse
import os
import sys
import subprocess
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── Constants ─────────────────────────────────────────────────────────────────

OUTPUT_DIR    = Path("label_output")
IMAGES_DIR    = OUTPUT_DIR / "images"
LABELS_DIR    = OUTPUT_DIR / "labels"
REVIEW_DIR    = OUTPUT_DIR / "review"

CAT_CLASSES   = {"cat"}   # YOLO class names to include

# Margin added around the cat bounding box when cropping (fraction of box size)
BOX_MARGIN    = 0.15

# Rough eye-region guess: eyes are in the upper-centre of the cat crop.
# These are YOLO normalised coords (cx, cy, w, h) relative to the crop.
# You will correct these in Roboflow — this is just a starting point
# so every annotation isn't starting from scratch.
EYE_GUESS_CX = 0.50   # horizontally centred
EYE_GUESS_CY = 0.28   # upper third of the crop (where eyes typically are)
EYE_GUESS_W  = 0.55   # eye region width relative to face
EYE_GUESS_H  = 0.18   # eye region height

SUPPORTED_EXTS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
    ".arw", ".cr2", ".cr3", ".nef", ".orf",
    ".rw2", ".dng", ".raf"
}

RAW_EXTS = {
    ".arw", ".cr2", ".cr3", ".nef", ".orf",
    ".rw2", ".dng", ".raf"
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def find_exiftool():
    et = shutil.which("exiftool") or shutil.which("exiftool.exe")
    if et:
        return et
    for p in [
        r"C:\Windows\exiftool.exe",
        r"C:\Program Files\ExifTool\exiftool.exe",
        str(Path(__file__).parent / "tools" / "exiftool.exe"),
    ]:
        if Path(p).exists():
            return p
    return None


def get_star_rating(image_path: Path, exiftool: str) -> int:
    """Read XMP:Rating from image or its sidecar. Returns 0 if unrated."""
    check = str(image_path)
    if image_path.suffix.lower() in RAW_EXTS:
        xmp = image_path.with_suffix(".xmp")
        if xmp.exists():
            check = str(xmp)

    try:
        r = subprocess.run(
            [exiftool, "-XMP:Rating", "-s3", check],
            capture_output=True, text=True, timeout=10
        )
        val = r.stdout.strip()
        return int(val) if val.lstrip("-").isdigit() else 0
    except Exception:
        return 0


def decode_image(image_path: Path) -> np.ndarray | None:
    """Return RGB numpy array. Handles RAW files via rawpy."""
    if image_path.suffix.lower() in RAW_EXTS:
        try:
            import rawpy
            with rawpy.imread(str(image_path)) as raw:
                return raw.postprocess(use_camera_wb=True, half_size=True,
                                       output_bps=8)
        except Exception as e:
            print(f"  RAW decode failed for {image_path.name}: {e}")
            return None
    else:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def collect_images(folder: str, recursive: bool) -> list[Path]:
    root = Path(folder)
    if recursive:
        return sorted(
            p for p in root.rglob("*")
            if p.suffix.lower() in SUPPORTED_EXTS
        )
    else:
        return sorted(
            p for p in root.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTS
        )


# ── Main processing ───────────────────────────────────────────────────────────

def run(folder: str, min_stars: int, max_stars: int, recursive: bool,
        confidence: float):

    print(f"\nCat Eye Labelling Helper")
    print(f"{'─' * 50}")
    print(f"Folder:     {folder}")
    print(f"Stars:      {min_stars}–{max_stars}")
    print(f"Recursive:  {recursive}")
    print()

    # ── Setup output dirs ─────────────────────────────────────────────────────
    for d in (IMAGES_DIR, LABELS_DIR, REVIEW_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── Find ExifTool ─────────────────────────────────────────────────────────
    exiftool = find_exiftool()
    if not exiftool:
        print("ERROR: ExifTool not found. Add it to PATH or tools/ folder.")
        sys.exit(1)
    print(f"ExifTool:   {exiftool}")

    # ── Load YOLO ─────────────────────────────────────────────────────────────
    print("Loading YOLO model…")
    from ultralytics import YOLO
    model = YOLO("yolov8x.pt")
    print("YOLO ready.\n")

    # ── Collect images ────────────────────────────────────────────────────────
    images = collect_images(folder, recursive)
    print(f"Found {len(images)} images to scan.\n")

    stats = dict(scanned=0, skipped_rating=0, no_cat=0, saved=0, errors=0)

    for img_path in images:
        stats["scanned"] += 1
        name = img_path.stem

        # ── Check star rating ─────────────────────────────────────────────────
        stars = get_star_rating(img_path, exiftool)
        if not (min_stars <= stars <= max_stars):
            stats["skipped_rating"] += 1
            continue

        print(f"[{stats['scanned']}/{len(images)}] {img_path.name}  ({stars}★)")

        # ── Decode image ──────────────────────────────────────────────────────
        rgb = decode_image(img_path)
        if rgb is None:
            print(f"  ✗ Could not decode")
            stats["errors"] += 1
            continue

        img_h, img_w = rgb.shape[:2]

        # ── Run YOLO — detect cats ────────────────────────────────────────────
        src = Path(img_path).as_posix()
        try:
            results = model.predict(
                source   = rgb,
                conf     = confidence,
                verbose  = False,
            )
        except Exception as e:
            print(f"  ✗ YOLO failed: {e}")
            stats["errors"] += 1
            continue

        cat_boxes = []
        for box in results[0].boxes:
            cls_name = results[0].names[int(box.cls[0])].lower()
            if cls_name in CAT_CLASSES:
                xc, yc, bw, bh = box.xywh[0].tolist()
                cat_boxes.append({
                    "xc": xc, "yc": yc, "bw": bw, "bh": bh,
                    "conf": float(box.conf[0]),
                })

        if not cat_boxes:
            print(f"  — No cat detected, skipping")
            stats["no_cat"] += 1
            continue

        print(f"  ✓ {len(cat_boxes)} cat(s) detected")

        # ── Build review image (full frame with boxes drawn) ──────────────────
        review_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        for ci, cat in enumerate(cat_boxes):
            xc, yc, bw, bh = cat["xc"], cat["yc"], cat["bw"], cat["bh"]

            # ── Add margin to the crop ────────────────────────────────────────
            margin_x = bw * BOX_MARGIN
            margin_y = bh * BOX_MARGIN

            x1 = max(0, int(xc - bw / 2 - margin_x))
            y1 = max(0, int(yc - bh / 2 - margin_y))
            x2 = min(img_w, int(xc + bw / 2 + margin_x))
            y2 = min(img_h, int(yc + bh / 2 + margin_y))

            crop_rgb  = rgb[y1:y2, x1:x2]
            crop_h, crop_w = crop_rgb.shape[:2]

            if crop_w < 30 or crop_h < 30:
                print(f"  — Cat crop too small ({crop_w}×{crop_h}), skipping")
                continue

            # ── Save cropped JPEG ─────────────────────────────────────────────
            out_name  = f"{name}_cat{ci}"
            img_out   = IMAGES_DIR / f"{out_name}.jpg"
            pil_crop  = Image.fromarray(crop_rgb)
            pil_crop.save(str(img_out), "JPEG", quality=92)

            # ── Save YOLO label (.txt) with rough eye-region guess ────────────
            # Format: class_id cx cy w h  (all normalised 0–1 relative to crop)
            # class 0 = cat_eyes  (the only class in your custom dataset)
            label_out = LABELS_DIR / f"{out_name}.txt"
            with open(label_out, "w") as lf:
                lf.write(
                    f"0 {EYE_GUESS_CX:.4f} {EYE_GUESS_CY:.4f} "
                    f"{EYE_GUESS_W:.4f} {EYE_GUESS_H:.4f}\n"
                )

            # ── Draw box on review image ──────────────────────────────────────
            cv2.rectangle(review_img, (x1, y1), (x2, y2), (0, 255, 100), 3)
            cv2.putText(review_img,
                        f"cat{ci} {cat['conf']:.2f}",
                        (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

            # Also draw the eye guess on the crop for reference
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            ey1_px = int((EYE_GUESS_CY - EYE_GUESS_H / 2) * crop_h)
            ey2_px = int((EYE_GUESS_CY + EYE_GUESS_H / 2) * crop_h)
            ex1_px = int((EYE_GUESS_CX - EYE_GUESS_W / 2) * crop_w)
            ex2_px = int((EYE_GUESS_CX + EYE_GUESS_W / 2) * crop_w)
            cv2.rectangle(crop_bgr, (ex1_px, ey1_px), (ex2_px, ey2_px),
                          (0, 180, 255), 2)
            cv2.putText(crop_bgr, "eye guess",
                        (ex1_px, max(0, ey1_px - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
            crop_out = REVIEW_DIR / f"{out_name}_crop.jpg"
            cv2.imwrite(str(crop_out), crop_bgr)

            stats["saved"] += 1

        # Save full-frame review image (scaled to max 1600px wide)
        rh, rw = review_img.shape[:2]
        if rw > 1600:
            scale = 1600 / rw
            review_img = cv2.resize(review_img,
                                    (1600, int(rh * scale)),
                                    interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(REVIEW_DIR / f"{name}_full.jpg"), review_img)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 50}")
    print(f"Complete.")
    print(f"  Scanned:          {stats['scanned']}")
    print(f"  Skipped (rating): {stats['skipped_rating']}")
    print(f"  No cat detected:  {stats['no_cat']}")
    print(f"  Cat crops saved:  {stats['saved']}")
    print(f"  Errors:           {stats['errors']}")
    print()
    print(f"Output: {OUTPUT_DIR.resolve()}")
    print()

    if stats["saved"] == 0:
        print("No crops were saved. Check that:")
        print("  - Photos have been rated by PhotoTagger (run it first)")
        print("  - The star range matches your ratings (--min-stars / --max-stars)")
        print("  - YOLO can detect cats in your photos (try --confidence 0.2)")
        return

    print("Next steps:")
    print("  1. Review crops in:  label_output/review/")
    print("  2. Zip label_output/ and upload to https://roboflow.com")
    print("  3. Correct the eye bounding boxes in Roboflow's annotation tool")
    print("  4. Export as 'YOLOv8' format and download")
    print("  5. Train:  python train_cat_eyes.py --data path/to/data.yaml")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract good cat photos for eye detection model training."
    )
    parser.add_argument(
        "--folder", required=True,
        help="Folder containing your photos (with XMP sidecars from PhotoTagger)"
    )
    parser.add_argument(
        "--min-stars", type=int, default=2,
        help="Minimum star rating to include (default: 2)"
    )
    parser.add_argument(
        "--max-stars", type=int, default=3,
        help="Maximum star rating to include (default: 3)"
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="Scan subfolders recursively"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.25,
        help="YOLO detection confidence threshold (default: 0.25, lower = more detections)"
    )
    args = parser.parse_args()

    run(
        folder     = args.folder,
        min_stars  = args.min_stars,
        max_stars  = args.max_stars,
        recursive  = args.recursive,
        confidence = args.confidence,
    )
