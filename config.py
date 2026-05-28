"""
PhotoTagger Configuration
Tune these settings to balance speed, accuracy, and system load.
"""

import torch

# ─────────────────────────────────────────────
#  HARDWARE  (auto-detected, override if needed)
# ─────────────────────────────────────────────
GPU_ENABLED   = torch.cuda.is_available()
GPU_DEVICE    = "cuda:0"          # Primary GPU
BATCH_SIZE    = 8                 # Images per GPU batch — raise for speed, lower if VRAM errors
# GB of VRAM to leave free for OS, display driver, and other programs.
# Total VRAM minus this value is what PhotoTagger is allowed to use.
# Increase if you get OOM crashes; decrease if you want faster processing.
VRAM_RESERVE_GB = 4.0
MAX_WORKERS   = 6                 # CPU threads for I/O  (out of 32 physical cores)
# CHUNK_SIZE: how many images to hold in memory at once across all pipeline phases.
# Set to None to auto-detect from VRAM (recommended):
#   > 20GB VRAM → 100 images (~400MB RAM peak per chunk)
#   8-16GB VRAM → 50  images (~200MB RAM peak per chunk)
#   < 8GB  VRAM → 25  images (~100MB RAM peak per chunk)
# Override here if needed: e.g. CHUNK_SIZE = 25 for minimal RAM usage
CHUNK_SIZE    = None              # None = auto-detect from VRAM
# Setting process priority to "below normal" keeps the desktop responsive
PROCESS_PRIORITY = "below_normal"

# ─────────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────────
# YOLOv8 variant: n=nano, s=small, m=medium, l=large, x=extra-large
# 'x' is most accurate; your 3090 handles it easily
YOLO_MODEL      = "yolov8x.pt"
YOLO_CONFIDENCE = 0.35            # Min detection confidence (0–1)

# BLIP image captioner (Salesforce HuggingFace model)
BLIP_MODEL = "Salesforce/blip-image-captioning-large"

# CLIP zero-shot classifier — animal breed/type, used only when animals detected
# ViT-B/32 uses ~350MB VRAM vs ~900MB for ViT-L/14 — use base for tight VRAM budgets
# Switch back to "openai/clip-vit-large-patch14" for maximum accuracy if VRAM allows
CLIP_MODEL = "openai/clip-vit-base-patch32"

# ─────────────────────────────────────────────────────────────────────────────
#  IDENTITY RE-IDENTIFICATION
# ─────────────────────────────────────────────────────────────────────────────
# Similarity thresholds for subject matching (0-1, cosine similarity)
IDENTITY_CONF_CERTAIN = 0.75   # >= this → auto-tag, certain match
IDENTITY_CONF_UNSURE  = 0.50   # >= this → flag with "?" suffix for review
# < IDENTITY_CONF_UNSURE → new unknown subject created

# Embedding update rate — how fast the stored embedding adapts to new sightings
# 0.05 = slow/stable (recommended), 0.20 = fast adaptation
IDENTITY_EMA_ALPHA = 0.05

# ─────────────────────────────────────────────────────────────────────────────
#  CAT EYE DETECTOR  (your custom-trained model)
# ─────────────────────────────────────────────────────────────────────────────
# Set to None to disable. Once trained, train_cat_eyes.py copies the model to
# models/cat_eyes.pt automatically.
CAT_EYE_MODEL = "models/cat_eyes.pt"

# Minimum confidence to even consider a cat eye detection (0-1).
# Kept low (0.25) so borderline detections reach compute_star_rating
# which decides the quality tier, rather than being silently discarded.
# The 5-star tiers apply their own higher thresholds internally.
CAT_EYE_CONFIDENCE = 0.25

# Star tier thresholds — tune these after evaluating your trained model:
#   5 stars: confidence >= CAT_EYE_CONF_HIGH  AND sharpness >= CAT_EYE_SHARP_HIGH
#   4 stars: confidence >= CAT_EYE_CONF_MED   AND sharpness >= CAT_EYE_SHARP_MED
#   3 stars: any detection with sharpness      >= CAT_EYE_SHARP_MIN
CAT_EYE_CONF_HIGH  = 0.75   # high confidence threshold
CAT_EYE_CONF_MED   = 0.50   # medium confidence threshold
CAT_EYE_SHARP_HIGH = 60     # high sharpness (Laplacian variance)
CAT_EYE_SHARP_MED  = 40     # medium sharpness
CAT_EYE_SHARP_MIN  = 25     # minimum sharpness to count as 3 stars

# ─────────────────────────────────────────────
#  FOCUS DETECTION
# ─────────────────────────────────────────────
# Laplacian variance score: lower = blurrier
# Typical values: very sharp ~300+, acceptable ~100–299, blurry <100
FOCUS_THRESHOLD        = 100.0   # binary Sharp/Blurry label cutoff
FOCUS_SHARP_LABEL      = "Sharp"
FOCUS_BLURRY_LABEL     = "Blurry"

# Star rating thresholds (mapped 0-100 focus score)
#   score >= FOCUS_SCORE_GOOD, no eyes → 2 stars (probably good)
#   score <  FOCUS_SCORE_BAD,  no eyes → 1 star  (likely delete)
#   between → 0 (unrated — leave for user review)
FOCUS_SCORE_GOOD = 30    # whole-image score for 2-star floor
FOCUS_SCORE_BAD  = 10    # whole-image score below which = 1 star

# Minimum Laplacian variance on eye crop to confirm sharpness
# (MediaPipe human eye detection threshold)
EYE_SHARPNESS_MIN = 40

# ─────────────────────────────────────────────
#  METADATA / KEYWORDS
# ─────────────────────────────────────────────
# Root keyword that groups all AI tags in Lightroom/Bridge
KEYWORD_ROOT    = "AI Tags"

# Write a caption from BLIP into the Description / Caption field
WRITE_CAPTION   = True

# Write XMP sidecar (.xmp) files alongside RAW images instead of
# embedding into the RAW — strongly recommended for CR2/CR3/NEF/ARW
SIDECAR_FOR_RAW = True

# If the image already has AI tags, skip it (set False to re-tag)
SKIP_ALREADY_TAGGED = True

# ─────────────────────────────────────────────
#  FILE TYPES
# ─────────────────────────────────────────────
IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.tif', '.tiff',
    '.bmp', '.webp',
    '.cr2', '.cr3', '.nef', '.arw', '.orf',
    '.rw2', '.dng', '.raf', '.pef'
}

RAW_EXTENSIONS = {
    '.cr2', '.cr3', '.nef', '.arw', '.orf',
    '.rw2', '.dng', '.raf', '.pef'
}

# ─────────────────────────────────────────────
#  EXIFTOOL  (download from exiftool.org)
# ─────────────────────────────────────────────
# Leave as None to search PATH, or set explicit path:
# EXIFTOOL_PATH = r"C:\tools\exiftool.exe"
EXIFTOOL_PATH = None
