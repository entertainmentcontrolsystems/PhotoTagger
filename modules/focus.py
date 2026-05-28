"""
modules/focus.py
────────────────
Simplified focus scoring with three clear rating outcomes:

  3 stars — Eyes detected (MediaPipe Face Mesh) AND eye region is sharp
  2 stars — Overall focus score >= 30 AND no eyes detected/confirmed
  1 star  — Overall focus score < 10 (badly out of focus)
  0       — Everything else — left unrated for user review

Focus score: Laplacian variance mapped to 0–100.
Eye sharpness: MediaPipe Face Mesh landmarks (not Haar cascade).
"""

from __future__ import annotations
import logging
from pathlib import Path

import cv2
import numpy as np

from modules.raw_loader import load_any_as_gray_numpy, load_any_as_pil

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────────────────────
# These are defaults — actual values come from config.py when available.
_DEFAULT_EYE_SHARPNESS_MIN  = 40
_DEFAULT_FOCUS_SCORE_GOOD   = 30
_DEFAULT_FOCUS_SCORE_BAD    = 10


def _get_thresholds():
    """Load thresholds from config.py, falling back to defaults."""
    try:
        import config as _cfg
        return (
            getattr(_cfg, "EYE_SHARPNESS_MIN", _DEFAULT_EYE_SHARPNESS_MIN),
            getattr(_cfg, "FOCUS_SCORE_GOOD", _DEFAULT_FOCUS_SCORE_GOOD),
            getattr(_cfg, "FOCUS_SCORE_BAD", _DEFAULT_FOCUS_SCORE_BAD),
        )
    except Exception:
        return (_DEFAULT_EYE_SHARPNESS_MIN,
                _DEFAULT_FOCUS_SCORE_GOOD,
                _DEFAULT_FOCUS_SCORE_BAD)

# MediaPipe eye landmark indices
LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155,
                 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249,
                 263, 466, 388, 387, 386, 385, 384, 398]

_face_landmarker      = None
_face_landmarker_tried = False   # True once load has been attempted

# Path for the Tasks API model file (auto-downloaded on first use)
_MODEL_DIR  = Path(__file__).parent.parent / "models"
_MODEL_PATH = _MODEL_DIR / "face_landmarker.task"
_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "face_landmarker/face_landmarker/float16/1/face_landmarker.task")


def _download_model_if_needed() -> bool:
    """Download the MediaPipe face landmarker model if not already present."""
    if _MODEL_PATH.exists():
        return True
    try:
        import urllib.request
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading MediaPipe face landmarker model (~29 MB)…")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        logger.info("MediaPipe model downloaded.")
        return True
    except Exception as e:
        logger.warning(f"Could not download MediaPipe model: {e}")
        return False


def _load_face_mesh():
    """
    Load MediaPipe FaceLandmarker (Tasks API — mediapipe >= 0.10.13).
    Result is cached after first call; warns only once if unavailable.
    """
    global _face_landmarker, _face_landmarker_tried
    if _face_landmarker_tried:
        return _face_landmarker

    _face_landmarker_tried = True

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not _download_model_if_needed():
            logger.warning("MediaPipe model unavailable. Eye detection disabled.")
            return None

        base_opts = mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options                = base_opts,
            num_faces                   = 4,
            min_face_detection_confidence = 0.4,
            min_face_presence_confidence  = 0.4,
            min_tracking_confidence       = 0.4,
        )
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        logger.info("MediaPipe FaceLandmarker loaded (Tasks API).")

    except Exception as e:
        logger.warning(f"MediaPipe not available: {e}. Eye detection disabled.")
        _face_landmarker = None

    return _face_landmarker


def _laplacian_variance(gray: np.ndarray) -> float:
    """Laplacian variance normalised to ≤300px longest side."""
    if gray is None or gray.size == 0:
        return 0.0
    h, w = gray.shape
    if max(h, w) > 300:
        s    = 300 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _variance_to_score(v: float) -> int:
    """
    Map Laplacian variance to 0–100 using a sigmoid curve.
    
    The sigmoid provides better separation in the middle range where
    most real-world photos fall, while saturating gracefully at both ends.
    
    Centre point (score=50) is at variance=80 (moderately sharp).
    Score reaches ~90 at variance~400 (very sharp).
    Score reaches ~10 at variance~5 (very blurry).
    """
    import math
    if v <= 0:
        return 0
    # Sigmoid: score = 100 / (1 + exp(-k * (log10(v) - log10(mid))))
    # mid = variance that maps to score 50
    # k   = steepness (higher = sharper transition)
    mid = 80.0
    k   = 6.0
    log_v = math.log10(max(v, 0.01))
    log_mid = math.log10(mid)
    sigmoid = 1.0 / (1.0 + math.exp(-k * (log_v - log_mid)))
    return min(100, max(0, round(sigmoid * 100)))


def score_to_bucket_label(score: int) -> str:
    if score >= 90: return "90-100 (Very Sharp)"
    if score >= 75: return "75-89 (Sharp)"
    if score >= 50: return "50-74 (Soft)"
    if score >= 25: return "25-49 (Blurry)"
    return "00-24 (Very Blurry)"


def compute_quality_score(focus_result: dict | None,
                           detection_result: dict | None,
                           color_data: dict | None) -> dict:
    """
    Composite quality score combining focus, subject presence, and exposure.
    
    Returns a dict with:
      - quality_score: 0-100 overall quality estimate
      - factors: breakdown of contributing factors
      - label: human-readable quality tier
    
    Weighting:
      - Focus/sharpness:     55%  (primary quality signal)
      - Subject presence:    25%  (a subject > no subject)
      - Exposure quality:    20%  (properly exposed > under/over exposed)
    """
    score = 0.0
    factors = {}
    
    # ── Focus component (55%) ──────────────────────────────────────────────
    if focus_result:
        focus_score = focus_result.get("score", 0)
        # Eyes confirmed = bonus
        eyes_sharp = focus_result.get("eyes_sharp", False)
        cat_eyes = focus_result.get("cat_eye_result")
        eyes_confirmed = eyes_sharp or (cat_eyes and cat_eyes.get("detected"))
        
        focus_component = focus_score * 0.55
        if eyes_confirmed:
            focus_component = min(55, focus_component + 10)  # eyes bonus
        factors["focus"] = round(focus_component, 1)
        score += focus_component
    
    # ── Subject presence (25%) ──────────────────────────────────────────────
    if detection_result:
        people = detection_result.get("people_count", 0)
        animals = len(detection_result.get("animals", []))
        has_subject = people > 0 or animals > 0
        
        if has_subject:
            # More subjects = better composition signal (up to cap)
            subject_bonus = min(25, 10 + (people + animals) * 3)
        else:
            # No subject = landscape/abstract (lower but valid)
            subject_bonus = 8
        
        factors["subject"] = subject_bonus
        score += subject_bonus
    else:
        factors["subject"] = 5
        score += 5
    
    # ── Exposure quality (20%) ─────────────────────────────────────────────
    if color_data:
        exp = color_data.get("exposure", "")
        sat = color_data.get("saturation", "")
        
        if exp == "Normal Exposure":
            exp_score = 20
        elif exp in ("Bright", "Dark"):
            exp_score = 14
        elif exp in ("Overexposed", "Underexposed"):
            exp_score = 6
        else:
            exp_score = 10
        
        # Minor penalty for extreme saturation (can be intentional though)
        if sat in ("Oversaturated", "Desaturated"):
            exp_score = max(0, exp_score - 3)
        
        factors["exposure"] = exp_score
        score += exp_score
    else:
        factors["exposure"] = 10
        score += 10
    
    score = round(min(100, max(0, score)))
    
    if score >= 80:
        label = "Excellent"
    elif score >= 60:
        label = "Good"
    elif score >= 35:
        label = "Acceptable"
    else:
        label = "Poor"
    
    return {
        "quality_score": score,
        "factors": factors,
        "label": label,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Cat eye detector — your custom YOLOv8 model
# ─────────────────────────────────────────────────────────────────────────────

_cat_eye_model       = None
_cat_eye_model_tried = False


def _load_cat_eye_model(model_path: str):
    """Load the custom cat eye YOLOv8 model once and cache it."""
    global _cat_eye_model, _cat_eye_model_tried
    if _cat_eye_model_tried:
        return _cat_eye_model
    _cat_eye_model_tried = True

    from pathlib import Path as _Path
    if not _Path(model_path).exists():
        logger.info(f"Cat eye model not found at {model_path} — skipping.")
        return None

    try:
        from ultralytics import YOLO
        _cat_eye_model = YOLO(model_path)
        logger.info(f"Cat eye model loaded: {model_path}")
    except Exception as e:
        logger.warning(f"Could not load cat eye model: {e}")
        _cat_eye_model = None

    return _cat_eye_model


def _check_cat_eyes_yolo(rgb_array: np.ndarray,
                          animal_boxes: list,
                          model_path: str,
                          confidence: float = 0.25) -> dict | None:
    """
    Run the custom cat eye YOLOv8 model on each animal bounding box crop.

    Returns a dict with detection details used for 5-star rating:
        {
            "detected":   True,
            "confidence": float,   # raw YOLO confidence 0-1
            "sharpness":  float,   # Laplacian variance of eye crop
        }
    Returns None if no eyes detected above the minimum confidence threshold.

    The confidence threshold is intentionally low (0.25) so borderline detections
    are returned to compute_star_rating which decides the tier, rather than being
    silently discarded here.
    """
    model = _load_cat_eye_model(model_path)
    if model is None or not animal_boxes:
        return None

    h_img, w_img = rgb_array.shape[:2]
    best_result = None   # track best detection across all animal boxes

    for box in sorted(animal_boxes, key=lambda b: -(b[2] * b[3])):
        bx, by, bw, bh = [int(v) for v in box]
        x1 = max(0, bx);        y1 = max(0, by)
        x2 = min(w_img, bx+bw); y2 = min(h_img, by+bh)
        roi = rgb_array[y1:y2, x1:x2]

        if roi.size == 0:
            continue

        try:
            results = model.predict(
                source  = roi,
                conf    = confidence,
                verbose = False,
            )
        except Exception as e:
            logger.debug(f"Cat eye model predict failed: {e}")
            continue

        if not results or not results[0].boxes or len(results[0].boxes) == 0:
            continue

        # Take the highest-confidence detection in this crop
        boxes = results[0].boxes
        best  = max(range(len(boxes)), key=lambda i: float(boxes[i].conf[0]))
        det_conf = float(boxes[best].conf[0])

        eye_box = boxes[best].xywh[0].tolist()
        h_roi, w_roi = roi.shape[:2]
        ex, ey, ew, eh = eye_box
        ex1 = max(0, int(ex - ew/2 - 4));  ey1 = max(0, int(ey - eh/2 - 4))
        ex2 = min(w_roi, int(ex + ew/2 + 4)); ey2 = min(h_roi, int(ey + eh/2 + 4))

        eye_crop = roi[ey1:ey2, ex1:ex2]
        if eye_crop.size < 30:
            continue

        eye_gray = cv2.cvtColor(eye_crop, cv2.COLOR_RGB2GRAY)
        eye_var  = _laplacian_variance(eye_gray)

        logger.debug(f"Cat eye: conf={det_conf:.2f} sharpness={eye_var:.1f}")

        # Keep the best result across all animal boxes
        if best_result is None or det_conf > best_result["confidence"]:
            best_result = {
                "detected":   True,
                "confidence": round(det_conf, 4),
                "sharpness":  round(eye_var, 2),
            }

    return best_result


def _check_eyes_mediapipe(rgb_array: np.ndarray,
                           subject_boxes: list) -> bool:
    """
    Use MediaPipe FaceLandmarker (Tasks API) to detect eyes and verify sharpness.

    Returns True only when:
      1. A front-facing face is found within a subject bounding box
      2. The extracted eye region has Laplacian variance >= eye_sharpness_min
    """
    eye_min, _, _ = _get_thresholds()
    landmarker = _load_face_mesh()
    if landmarker is None:
        return False

    try:
        import mediapipe as mp
    except ImportError:
        return False

    h_img, w_img = rgb_array.shape[:2]

    # Try each subject box, largest first
    for box in sorted(subject_boxes, key=lambda b: -(b[2] * b[3])):
        bx, by, bw, bh = [int(v) for v in box]
        x1 = max(0, bx);        y1 = max(0, by)
        x2 = min(w_img, bx+bw); y2 = min(h_img, by+bh)
        roi = rgb_array[y1:y2, x1:x2]

        if roi.size == 0:
            continue

        h_roi, w_roi = roi.shape[:2]

        try:
            mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi)
            result  = landmarker.detect(mp_img)
        except Exception as e:
            logger.debug(f"MediaPipe detect failed: {e}")
            continue

        if not result.face_landmarks:
            continue

        # Use the first (most prominent) face
        lm = result.face_landmarks[0]   # list of NormalizedLandmark

        # ── Check face is front-facing ─────────────────────────────────────────
        left_outer  = lm[33]    # left eye outer corner
        right_outer = lm[263]   # right eye outer corner
        eye_span = abs(right_outer.x - left_outer.x)
        if eye_span < 0.18:
            logger.debug(f"Face turning away (eye_span={eye_span:.2f}), skipping")
            continue

        # ── Extract eye region from landmarks ──────────────────────────────────
        all_pts = [
            (int(lm[i].x * w_roi), int(lm[i].y * h_roi))
            for i in LEFT_EYE_IDX + RIGHT_EYE_IDX
        ]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]

        ex1 = max(0, min(xs) - 6);   ey1 = max(0, min(ys) - 6)
        ex2 = min(w_roi, max(xs)+6); ey2 = min(h_roi, max(ys)+6)

        eye_crop = roi[ey1:ey2, ex1:ex2]
        if eye_crop.size < 60:
            continue

        eye_gray = cv2.cvtColor(eye_crop, cv2.COLOR_RGB2GRAY)
        eye_var  = _laplacian_variance(eye_gray)

        logger.debug(f"Eye variance: {eye_var:.1f} (min={eye_min})")

        if eye_var >= eye_min:
            return True

    return False


def compute_star_rating(focus: dict, detection: dict | None) -> int:
    """
    5-star rating using eye detection confidence + sharpness + overall focus.

    5 ★  Eyes detected, high confidence (>=0.75), high sharpness (>=60)
         Both eyes tack sharp, well composed — stock worthy
    4 ★  Eyes detected, medium confidence (>=0.50), good sharpness (>=40)
         Eyes sharp but partial/angled — strong keeper
    3 ★  Eyes detected at any confidence, minimum sharpness met (>=25)
         Eyes present but soft or partially obscured — probable keeper
    2 ★  No eyes confirmed, whole-image score >= 30
         In focus but eyes not visible/confirmed — user review
    1 ★  Whole-image score < 10 — badly blurry, likely delete
    0    Score 10-29, no eyes — ambiguous, leave unrated for user

    MediaPipe human eye detection returns a simple boolean (sharp/not).
    The cat eye YOLO model returns confidence + sharpness which enable
    the full 5-tier differentiation.
    """
    if not focus:
        return 0

    score      = focus.get("score", 0)
    eyes_sharp = focus.get("eyes_sharp", False)    # MediaPipe boolean
    cat_eyes   = focus.get("cat_eye_result")        # YOLO dict or None

    focus_good, focus_bad = _get_thresholds()[1], _get_thresholds()[2]

    # ── Cat eye YOLO tiers (most detailed signal) ─────────────────────────────
    if cat_eyes and cat_eyes.get("detected"):
        conf      = cat_eyes.get("confidence", 0)
        sharpness = cat_eyes.get("sharpness", 0)

        # Load thresholds from config so they can be tuned without code changes
        try:
            import config as _cfg
            conf_high  = getattr(_cfg, "CAT_EYE_CONF_HIGH",  0.75)
            conf_med   = getattr(_cfg, "CAT_EYE_CONF_MED",   0.50)
            sharp_high = getattr(_cfg, "CAT_EYE_SHARP_HIGH", 60)
            sharp_med  = getattr(_cfg, "CAT_EYE_SHARP_MED",  40)
            sharp_min  = getattr(_cfg, "CAT_EYE_SHARP_MIN",  25)
        except Exception:
            conf_high, conf_med = 0.75, 0.50
            sharp_high, sharp_med, sharp_min = 60, 40, 25

        if conf >= conf_high and sharpness >= sharp_high:
            return 5    # Both eyes tack sharp, highly confident
        if conf >= conf_med and sharpness >= sharp_med:
            return 4    # Eyes sharp, medium confidence
        if sharpness >= sharp_min:
            return 3    # Eyes present but softer or partially obscured
        # Eyes detected but very soft — fall through to focus-based rating

    # ── MediaPipe human eye detection (boolean — maps to 3 stars) ────────────
    if eyes_sharp:
        return 3

    # ── No eyes confirmed — fall back to whole-image focus score ─────────────
    if score < focus_bad:
        return 1

    if score >= focus_good:
        return 2

    # Between 10-29 with no eyes — leave unrated for user
    return 0


def detect_focus(image_path: str,
                 detection_result: dict | None = None,
                 threshold: float = 30.0) -> dict | None:
    """
    Compute focus score and check eye sharpness for a single image.

    Returns dict:
        score        — 0-100 Laplacian-based focus score
        eyes_sharp   — True if MediaPipe confirmed sharp eyes
        bucket       — human-readable score range label
        label        — "Sharp" or "Blurry"
        focus_region — what was measured
    """
    gray    = load_any_as_gray_numpy(image_path)
    pil_img = load_any_as_pil(image_path)

    if gray is None:
        logger.warning(f"Focus skipped — could not read: {image_path}")
        return None

    # Ensure grayscale is truly 2D — some TIFFs, PNGs with alpha channels,
    # or images with embedded colour profiles can load as 3D even when
    # requested as grayscale. Squeeze extra dimensions defensively.
    if gray.ndim == 3:
        c = gray.shape[2]
        if c == 1:
            gray = gray[:, :, 0]            # already grayscale, drop the wrapper dim
        elif c == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        elif c == 4:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGRA2GRAY)
        else:
            logger.warning(f"Unsupported channel count {c} in {image_path} — skipping")
            return None
    elif gray.ndim != 2:
        logger.warning(f"Unexpected image shape {gray.shape} — skipping: {image_path}")
        return None

    # ── Whole-image focus score ───────────────────────────────────────────────
    # Use the centre 80% to avoid soft edges from wide lenses
    h, w = gray.shape
    mx, my = int(w * 0.10), int(h * 0.10)
    centre = gray[my:h - my, mx:w - mx]
    score  = _variance_to_score(_laplacian_variance(centre))

    # ── Eye sharpness detection ───────────────────────────────────────────────
    eyes_sharp   = False
    focus_region = "centre crop"

    person_boxes = (detection_result or {}).get("person_boxes", [])
    animal_boxes = (detection_result or {}).get("animal_boxes", [])
    subject_boxes = person_boxes + animal_boxes

    rgb = None
    if pil_img is not None and subject_boxes:
        rgb = np.array(pil_img.convert("RGB"))

    cat_eye_result = None   # full YOLO result dict — drives 5-star rating

    if rgb is not None:
        # ── Human eyes: MediaPipe Face Mesh ───────────────────────────────────
        if person_boxes:
            eyes_sharp = _check_eyes_mediapipe(rgb, person_boxes)
            if eyes_sharp:
                focus_region = "eyes (MediaPipe)"

        # ── Cat/animal eyes: custom YOLOv8 model ──────────────────────────────
        if not eyes_sharp and animal_boxes:
            try:
                import config as _cfg
                cat_model_path = getattr(_cfg, "CAT_EYE_MODEL", None)
                cat_confidence = getattr(_cfg, "CAT_EYE_CONFIDENCE", 0.25)
            except Exception:
                cat_model_path = None

            if cat_model_path:
                cat_eye_result = _check_cat_eyes_yolo(
                    rgb, animal_boxes,
                    model_path = cat_model_path,
                    confidence = cat_confidence,
                )
                if cat_eye_result:
                    conf      = cat_eye_result.get("confidence", 0)
                    sharpness = cat_eye_result.get("sharpness", 0)
                    # Update focus_region label based on quality tier
                    if conf >= 0.75 and sharpness >= 60:
                        focus_region = "eyes (cat model — high confidence)"
                    elif conf >= 0.50 and sharpness >= 40:
                        focus_region = "eyes (cat model — medium confidence)"
                    else:
                        focus_region = "eyes (cat model — low confidence)"

        if not eyes_sharp and not cat_eye_result and subject_boxes:
            focus_region = "subject crop"

    bucket = score_to_bucket_label(score)
    label  = "Sharp" if score >= threshold else "Blurry"

    logger.debug(
        f"{Path(image_path).name}: score={score} eyes_human={eyes_sharp} "
        f"cat_eyes={cat_eye_result} region={focus_region}"
    )

    return {
        "score":          score,
        "eyes_sharp":     eyes_sharp,       # MediaPipe boolean
        "cat_eye_result": cat_eye_result,   # YOLO dict {detected, confidence, sharpness}
        "bucket":         bucket,
        "label":          label,
        "focus_region":   focus_region,
    }
