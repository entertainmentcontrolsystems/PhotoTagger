"""
modules/quality.py
──────────────────
Perceptual image quality assessment using two complementary models:

  MUSIQ (Multi-Scale Image Quality Transformer — Google, 2021)
  ─────────────────────────────────────────────────────────────
  A transformer trained on millions of human quality ratings (MOS scores).
  It understands blur, noise, compression, exposure, and composition
  as a human would — NOT as an edge-density algorithm.
  Output: 0–100  (higher = better perceptual quality)

  Typical real-world ranges on photographs:
    75–100  Excellent — stock-worthy, technically clean
    55–74   Good — keeper quality
    35–54   Acceptable — usable with caveats
    15–34   Poor — visible blur, noise, or exposure problems
    0–14    Bad — severely degraded

  MediaPipe Face Mesh — eye landmark detection
  ─────────────────────────────────────────────
  478 precise facial landmarks including exact eye contours.
  Used to extract the eye region with pixel-perfect accuracy,
  replacing the unreliable Haar cascade which false-triggers on
  fur texture, patterned fabric, and other repeating structures.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── Eye landmark indices from MediaPipe Face Mesh ──────────────────────────
# Left eye contour (from face-forward perspective)
LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155,
                 133, 173, 157, 158, 159, 160, 161, 246]
# Right eye contour
RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249,
                 263, 466, 388, 387, 386, 385, 384, 398]

_musiq_metric  = None
_face_mesh     = None


# ─────────────────────────────────────────────────────────────────────────────
#  MUSIQ quality scorer
# ─────────────────────────────────────────────────────────────────────────────

def load_musiq(device: str = "cuda") -> bool:
    """Load MUSIQ metric. Returns True on success."""
    global _musiq_metric
    if _musiq_metric is not None:
        return True
    try:
        import pyiqa
        _musiq_metric = pyiqa.create_metric(
            "musiq",
            device=device,
            as_loss=False,
        )
        logger.info("MUSIQ quality model loaded.")
        return True
    except Exception as e:
        logger.error(f"MUSIQ load failed: {e}")
        return False


def musiq_score(pil_image: Image.Image) -> float | None:
    """
    Score a PIL image with MUSIQ. Returns 0–100 or None on failure.
    Higher = better perceptual quality.
    """
    global _musiq_metric
    if _musiq_metric is None:
        return None
    try:
        import torch
        import torchvision.transforms.functional as TF

        tensor = TF.to_tensor(pil_image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            score = _musiq_metric(tensor)
        val = float(score.squeeze().cpu())
        # pyiqa MUSIQ outputs roughly in 0–100 range (MOS scale)
        return round(max(0.0, min(100.0, val)), 1)
    except Exception as e:
        logger.error(f"MUSIQ scoring failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  MediaPipe Face Mesh — eye region extraction
# ─────────────────────────────────────────────────────────────────────────────

def load_face_mesh() -> bool:
    """Load MediaPipe Face Mesh. Returns True on success."""
    global _face_mesh
    if _face_mesh is not None:
        return True
    try:
        import mediapipe as mp
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode       = True,
            max_num_faces           = 4,
            refine_landmarks        = True,   # enables iris landmarks
            min_detection_confidence = 0.4,
        )
        logger.info("MediaPipe Face Mesh loaded.")
        return True
    except Exception as e:
        logger.error(f"MediaPipe load failed: {e}")
        return False


def _laplacian_variance(gray: np.ndarray) -> float:
    """Laplacian variance on a normalised region (max 200px side)."""
    if gray is None or gray.size == 0:
        return 0.0
    h, w = gray.shape
    if max(h, w) > 200:
        s    = 200 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def eye_sharpness_from_landmarks(rgb_array: np.ndarray,
                                  face_box_xywh: list | None = None
                                  ) -> dict | None:
    """
    Use MediaPipe Face Mesh to find eyes and measure their sharpness.

    Parameters
    ----------
    rgb_array     : uint8 RGB numpy array (full image or subject crop)
    face_box_xywh : optional YOLO bounding box [x, y, w, h] to limit search

    Returns
    -------
    {
        "eye_lap_var":   float,   # Laplacian variance of eye region
        "face_facing":   bool,    # True if face is front-facing
        "face_size_pct": float,   # face bbox as % of image area
    }
    or None if no face detected.
    """
    global _face_mesh
    if _face_mesh is None:
        return None

    h_img, w_img = rgb_array.shape[:2]

    # Optionally crop to the subject bounding box before running mesh
    if face_box_xywh:
        fx, fy, fw, fh = [int(v) for v in face_box_xywh]
        x1 = max(0, fx);  y1 = max(0, fy)
        x2 = min(w_img, fx + fw);  y2 = min(h_img, fy + fh)
        roi    = rgb_array[y1:y2, x1:x2]
        offset = (x1, y1)
    else:
        roi    = rgb_array
        offset = (0, 0)

    if roi.size == 0:
        return None

    try:
        results = _face_mesh.process(roi)
    except Exception as e:
        logger.debug(f"Face Mesh processing error: {e}")
        return None

    if not results.multi_face_landmarks:
        return None

    # Use the first (most prominent) face
    lm        = results.multi_face_landmarks[0].landmark
    h_roi, w_roi = roi.shape[:2]

    # ── Check if face is front-facing ────────────────────────────────────────
    # Compare x-positions of left vs right outer eye corners
    # If they're too close together, the subject is in profile
    left_outer  = lm[33]   # left eye outer corner
    right_outer = lm[263]  # right eye outer corner
    eye_width_ratio = abs(right_outer.x - left_outer.x)
    face_facing = eye_width_ratio > 0.20   # < 0.20 = profile/turned away

    if not face_facing:
        logger.debug(f"Face detected but not front-facing (eye_width_ratio={eye_width_ratio:.2f})")
        return None   # facing away — don't reward with high focus score

    # ── Extract eye region from landmarks ────────────────────────────────────
    def landmark_to_px(idx):
        l = lm[idx]
        return int(l.x * w_roi), int(l.y * h_roi)

    # Build bounding box around both eyes combined
    all_eye_pts = [landmark_to_px(i) for i in LEFT_EYE_IDX + RIGHT_EYE_IDX]
    xs = [p[0] for p in all_eye_pts]
    ys = [p[1] for p in all_eye_pts]
    ex1 = max(0, min(xs) - 8);  ey1 = max(0, min(ys) - 8)
    ex2 = min(w_roi, max(xs) + 8); ey2 = min(h_roi, max(ys) + 8)

    eye_crop = roi[ey1:ey2, ex1:ex2]
    if eye_crop.size < 100:
        return None

    eye_gray    = cv2.cvtColor(eye_crop, cv2.COLOR_RGB2GRAY)
    eye_lap_var = _laplacian_variance(eye_gray)

    # Face size as % of image area (tiny face = less reliable measurement)
    face_pts = [landmark_to_px(i) for i in [10, 152, 234, 454]]
    face_xs  = [p[0] for p in face_pts];  face_ys = [p[1] for p in face_pts]
    face_area = (max(face_xs) - min(face_xs)) * (max(face_ys) - min(face_ys))
    img_area  = h_roi * w_roi
    face_size_pct = face_area / img_area if img_area > 0 else 0.0

    return {
        "eye_lap_var":   round(eye_lap_var, 2),
        "face_facing":   face_facing,
        "face_size_pct": round(face_size_pct, 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Combined quality scoring
# ─────────────────────────────────────────────────────────────────────────────

def score_image(pil_image: Image.Image,
                rgb_array: np.ndarray,
                subject_boxes: list | None = None,
                ) -> dict:
    """
    Run full quality analysis on an image. Returns a dict:
    {
        "whole_musiq":    float | None,   # MUSIQ 0-100 for full image
        "subject_musiq":  float | None,   # MUSIQ 0-100 for subject crop
        "eye_data":       dict  | None,   # from eye_sharpness_from_landmarks
        "eye_sharpness":  str,            # "confirmed" | "no_face" | "facing_away" | "soft"
    }
    """
    h, w = rgb_array.shape[:2]

    # ── Whole image MUSIQ ─────────────────────────────────────────────────────
    whole_musiq = musiq_score(pil_image)

    # ── Subject crop MUSIQ ────────────────────────────────────────────────────
    subject_musiq = None
    if subject_boxes:
        largest = max(subject_boxes, key=lambda b: b[2] * b[3])
        bx, by, bw, bh = [int(v) for v in largest]
        x1 = max(0, bx);    y1 = max(0, by)
        x2 = min(w, bx+bw); y2 = min(h, by+bh)
        if x2 > x1 and y2 > y1:
            crop_rgb  = rgb_array[y1:y2, x1:x2]
            crop_pil  = Image.fromarray(crop_rgb)
            subject_musiq = musiq_score(crop_pil)

    # ── Eye sharpness via MediaPipe ───────────────────────────────────────────
    eye_data       = None
    eye_sharpness  = "no_face"

    if subject_boxes:
        for box in sorted(subject_boxes, key=lambda b: -b[2]*b[3]):
            eye_data = eye_sharpness_from_landmarks(rgb_array, box)
            if eye_data is not None:
                break
    else:
        eye_data = eye_sharpness_from_landmarks(rgb_array)

    if eye_data is not None:
        # Eye Laplacian must be convincingly above a minimum to confirm sharpness
        # (≥60 var = detectable texture in eye region)
        if eye_data["eye_lap_var"] >= 60:
            eye_sharpness = "confirmed"
        else:
            eye_sharpness = "soft"
    elif eye_data is None and subject_boxes:
        # face_mesh returned None = either no face or facing away
        eye_sharpness = "facing_away"

    return {
        "whole_musiq":   whole_musiq,
        "subject_musiq": subject_musiq,
        "eye_data":      eye_data,
        "eye_sharpness": eye_sharpness,
    }
