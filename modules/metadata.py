"""
modules/metadata.py
───────────────────
Write AI-generated tags to image files via ExifTool.

Sidecar logic for RAW files:
  - If .xmp does NOT exist: create it with  exiftool -o file.xmp file.arw
  - If .xmp DOES exist:     update it with  exiftool -overwrite_original_in_place file.xmp
  (ExifTool's -o and -overwrite_original_in_place cannot be used together,
   and -o refuses to overwrite an existing file.)
"""

from __future__ import annotations
import subprocess
import shutil
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

AI_PROCESSED_MARKER = "AI Tags|AI Processed"

RAW_EXTENSIONS = {
    '.arw', '.cr2', '.cr3', '.nef', '.nrw', '.orf',
    '.rw2', '.dng', '.raf', '.pef', '.srw', '.x3f', '.mrw'
}


def find_exiftool(explicit_path: str | None = None) -> str | None:
    if explicit_path and Path(explicit_path).exists():
        return explicit_path
    found = shutil.which("exiftool") or shutil.which("exiftool.exe")
    if found:
        return found
    for c in [
        r"C:\Windows\exiftool.exe",
        r"C:\Program Files\ExifTool\exiftool.exe",
        r"C:\tools\exiftool.exe",
        str(Path(__file__).parent.parent / "tools" / "exiftool.exe"),
    ]:
        if Path(c).exists():
            return c
    return None


def is_already_tagged(image_path: str, exiftool: str) -> bool:
    """
    Return True when the "AI Processed" keyword is present.
    
    We check only the marker — not rating. This means a partial previous
    run (keywords written but rating absent) will still be skipped rather
    than re-processed. Since all writes are idempotent (keywords use +=
    which ExifTool deduplicates, caption only writes when empty, rating
    only writes when 0/absent), this is safe.
    
    If you need to force re-processing, delete the "AI Processed" keyword
    or set SKIP_ALREADY_TAGGED=False in config.py.
    """
    path       = Path(image_path)
    is_raw     = path.suffix.lower() in RAW_EXTENSIONS
    xmp_path   = path.with_suffix(".xmp")
    check_path = str(xmp_path) if is_raw and xmp_path.exists() else str(path)

    try:
        result = subprocess.run(
            [exiftool, "-XMP:Subject", "-XMP:Rating", "-s3", check_path],
            capture_output=True, text=True, timeout=10
        )
        out = result.stdout

        # Only require the AI Processed marker — rating may legitimately
        # be absent (score 0–29 range left unrated intentionally).
        return "AI Processed" in out

    except Exception:
        return False


def build_keyword_sets(analysis: dict, keyword_root: str) -> tuple[list, list]:
    flat = []
    hier = []

    def add(category: str, value: str):
        """Add a flat keyword and its hierarchical equivalent."""
        flat.append(value)
        hier.append(f"{keyword_root}|{category}|{value}")

    def add_nested(cat1: str, cat2: str, value: str):
        """Add a two-level nested keyword e.g. Animals|Cat|Tabby Cat."""
        flat.append(value)
        hier.append(f"{keyword_root}|{cat1}|{cat2}|{value}")

    # ── Focus ─────────────────────────────────────────────────────────────────
    focus = analysis.get("focus")
    if focus:
        add("Focus", focus["label"])
        # Focus score bucket — e.g. "AI Tags|Focus Score|75-89 (Sharp)"
        bucket = focus.get("bucket", "")
        if bucket:
            hier.append(f"{keyword_root}|Focus Score|{bucket}")

    # ── People / objects / vehicles ───────────────────────────────────────────
    detection = analysis.get("detection")
    identity  = analysis.get("identity", {})
    has_identified_people = bool(identity.get("people"))

    if detection:
        # Only write generic people count if identity didn't identify specific people
        if not has_identified_people:
            add("People", detection["people_label"])
        for vehicle in detection["vehicles"]: add("Vehicles", vehicle)
        for obj     in detection["objects"]:  add("Objects",  obj)

        # Base animal keywords (YOLO type — always written)
        for animal in detection["animals"]:
            add("Animals", animal)

    # ── Animal type / breed (CLIP) ────────────────────────────────────────────
    # e.g. AI Tags|Animals|Cat|Tabby Cat
    classification = analysis.get("classification", {})
    animal_types   = classification.get("animal_types", {})
    for base_animal, type_keywords in animal_types.items():
        for kw in type_keywords:
            add_nested("Animals", base_animal, kw)

    # ── Colors and exposure ───────────────────────────────────────────────────
    ce = classification.get("color_exposure", {})
    if ce:
        # Dominant colors  — AI Tags|Colors|Blue
        for color in ce.get("dominant_colors", []):
            add("Colors", color)

        # Color mood       — AI Tags|Colors|Warm Tones
        mood = ce.get("color_mood")
        if mood:
            add("Colors", mood)

        # Saturation       — AI Tags|Saturation|Vibrant Colors
        sat = ce.get("saturation")
        if sat:
            add("Saturation", sat)

        # Exposure         — AI Tags|Exposure|Bright
        exp = ce.get("exposure")
        if exp:
            add("Exposure", exp)

    # ── Identity keywords ─────────────────────────────────────────────────────
    # Written as e.g. "AI Tags|People|Sarah" or "AI Tags|Cats|Whiskers?"
    # Deduplicated — if the same person appears in multiple YOLO boxes
    # (e.g. 6 people all matching "Bre"), the keyword is only written once.

    seen_people_kws = set()
    for person in identity.get("people", []):
        kw = person.get("keyword", "")
        if kw and kw not in seen_people_kws:
            seen_people_kws.add(kw)
            add("People", kw)

    seen_cat_kws = set()
    for cat in identity.get("cats", []):
        kw = cat.get("keyword", "")
        if kw and kw not in seen_cat_kws:
            seen_cat_kws.add(kw)
            add("Cats", kw)

    # If identity ran but found no people, and YOLO detected people,
    # fall back to a generic label so the user knows people were seen
    if not has_identified_people and not seen_people_kws and detection:
        pc = (detection or {}).get("people_count", 0)
        if pc > 0:
            add("People", detection.get("people_label", "Unknown"))

    # ── Processed marker ──────────────────────────────────────────────────────
    flat.append("AI Processed")
    hier.append(AI_PROCESSED_MARKER)
    return flat, hier


def _build_tag_args(flat_kws: list, hier_kws: list,
                    analysis: dict, write_caption: bool,
                    target_path: str, exiftool: str) -> list:
    """Build the list of -Tag=Value arguments (no path, no mode flags)."""
    cmd = []
    cmd += ["-XMP:Subject-=AI Processed"]

    for kw in flat_kws:
        cmd += [f"-XMP:Subject+={kw}", f"-IPTC:Keywords+={kw}"]

    for hkw in hier_kws:
        cmd += [f"-XMP:HierarchicalSubject+={hkw}"]

    if write_caption:
        caption = analysis.get("caption")
        if caption:
            try:
                check = subprocess.run(
                    [exiftool, "-XMP:Description", "-IPTC:Caption-Abstract",
                     "-s3", target_path],
                    capture_output=True, text=True, timeout=10
                )
                existing = check.stdout.strip()
            except Exception:
                existing = ""
            if not existing:
                cmd += [
                    f"-XMP:Description={caption}",
                    f"-IPTC:Caption-Abstract={caption}",
                ]

    focus     = analysis.get("focus")
    detection = analysis.get("detection")
    if focus:
        # ── Star rating (XMP:Rating 1–5) ──────────────────────────────────
        # Native Bridge / Lightroom star field — shows in Filter panel immediately.
        # We only write it if the image has no existing rating (0 or absent)
        # so we never overwrite ratings the user has already set manually.
        from modules.focus import compute_star_rating
        stars = compute_star_rating(focus, detection)

        # stars == 0 means "leave unrated — user decides"
        # Only write if we have a definitive rating (1, 2, or 3)
        if stars > 0:
            try:
                check = subprocess.run(
                    [exiftool, "-XMP:Rating", "-s3", target_path],
                    capture_output=True, text=True, timeout=10
                )
                existing_rating = check.stdout.strip()
            except Exception:
                existing_rating = ""

            # Never overwrite a rating the user has already set
            if not existing_rating or existing_rating in ("0", "-1"):
                cmd += [f"-XMP:Rating={stars}"]

        # Numeric score + region stored in XMP:Instructions for reference
        score      = focus.get("score", "")
        eyes       = focus.get("eyes_sharp", "")
        cat_eyes   = focus.get("cat_eye_result") or {}
        cat_conf   = cat_eyes.get("confidence", "")
        cat_sharp  = cat_eyes.get("sharpness", "")
        region     = focus.get("focus_region", "")
        cmd += [f"-XMP:Instructions=FocusScore:{score} HumanEyes:{eyes} "
                f"CatEyeConf:{cat_conf} CatEyeSharp:{cat_sharp} Region:{region}"]

    return cmd


def write_metadata(image_path: str, analysis: dict,
                   exiftool: str, keyword_root: str = "AI Tags",
                   write_caption: bool = True,
                   sidecar_for_raw: bool = True) -> bool:

    path   = Path(image_path)
    is_raw = path.suffix.lower() in RAW_EXTENSIONS

    flat_kws, hier_kws = build_keyword_sets(analysis, keyword_root)

    if is_raw and sidecar_for_raw:
        xmp_path = path.with_suffix(".xmp")

        if xmp_path.exists():
            # ── Update existing sidecar in-place ─────────────────────────
            tag_args = _build_tag_args(
                flat_kws, hier_kws, analysis, write_caption,
                str(xmp_path), exiftool
            )
            cmd = [exiftool, "-overwrite_original_in_place", "-P"] + tag_args + [str(xmp_path)]

        else:
            # ── Create new sidecar from the RAW file ─────────────────────
            # Check caption against the RAW file itself (no xmp yet)
            tag_args = _build_tag_args(
                flat_kws, hier_kws, analysis, write_caption,
                str(path), exiftool
            )
            cmd = [exiftool, "-P"] + tag_args + ["-o", str(xmp_path), str(path)]

    else:
        # ── Standard image: edit in place ─────────────────────────────────
        tag_args = _build_tag_args(
            flat_kws, hier_kws, analysis, write_caption,
            str(path), exiftool
        )
        cmd = [exiftool, "-overwrite_original_in_place", "-P"] + tag_args + [str(path)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            logger.error(f"ExifTool error for {path.name}: {result.stderr.strip()}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"ExifTool timed out on {path.name}")
        return False
    except Exception as e:
        logger.error(f"ExifTool exception for {path.name}: {e}")
        return False
