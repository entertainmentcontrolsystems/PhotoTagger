# PhotoTagger - Full Project Context for Offline LLM
## Purpose of this document
This document contains the complete project history, all design decisions, every bug
encountered and its resolution, and the full current source code for PhotoTagger.
It is intended to give an offline LLM enough context to continue development without
access to the original conversation.

---

## Project Overview
PhotoTagger is a local, offline AI-powered photo metadata tagging application built
for Windows. It is designed for a Sony ARW RAW photography workflow feeding into
Adobe Bridge and Adobe Lightroom Classic for stock photography preparation.

**The operator's setup:**
- Desktop: AMD Threadripper 3970x, 128GB RAM, NVIDIA RTX 3090 24GB
- Laptop: NVIDIA RTX 4060 8GB
- Camera: Sony (produces .ARW RAW files)
- Software: Adobe Bridge, Adobe Lightroom Classic, Adobe Stock
- Python: 3.13 (important - affects which packages are available)
- OS: Windows 11

---

## What PhotoTagger Does
For each photo in a scanned folder it:
1. Detects objects, animals, and people using YOLOv8x (GPU)
2. Identifies specific animal breeds/types using CLIP zero-shot classification (GPU)
3. Analyses focus/sharpness with subject-aware scoring (CPU)
4. Detects human eye sharpness using MediaPipe FaceLandmarker Tasks API (CPU)
5. Detects cat eye sharpness using a custom-trained YOLOv8n model (GPU)
6. Generates a natural-language caption using BLIP-large (GPU)
7. Analyses dominant colours, exposure, and colour mood (CPU, numpy only)
8. Re-identifies people and cats across sessions using ArcFace (people) and CLIP (cats)
9. Writes all results as universally compatible XMP/IPTC metadata via ExifTool
10. Sets XMP:Rating (1-5 stars) based on focus/eye sharpness analysis

Everything runs 100% locally. No photos or data leave the machine at any point.
Model weights are downloaded once on first run and cached locally.

---

## Star Rating System
As of 2026-05-23, this was overhauled to fix inconsistency:

**5-star system (cat eyes only):**
  5 ★ - High confidence (≥0.75) AND high sharpness (≥60) - stock worthy
  4 ★ - Medium confidence (≥0.50) AND good sharpness (≥40) - strong keeper
  3 ★ - Any detection with minimum sharpness (≥25) - probable keeper

**3-star system (human eyes via MediaPipe):**
  3 ★ - Both eyes detected AND eye region sharpness ≥ EYE_SHARPNESS_MIN (configurable)

**Focus-only (no eyes confirmed):**
  2 ★ - Score ≥ FOCUS_SCORE_GOOD (configurable, default 30)
  1 ★ - Score < FOCUS_SCORE_BAD (configurable, default 10)
  0    - Between thresholds - left for user review

Thresholds are now read from config.py (FOCUS_SCORE_GOOD, FOCUS_SCORE_BAD, EYE_SHARPNESS_MIN)
and no longer hardcoded in focus.py. The focus score mapping uses a sigmoid curve instead
of log-scale for better score distribution across the 0-100 range.

**Composite quality score** (new): A 0-100 quality estimate combining focus (55%),
subject presence (25%), and exposure quality (20%). Displayed in the log as Q:XX.

---

## Metadata Written
All metadata is written via ExifTool and is compatible with Bridge and Lightroom.
For RAW files (.arw etc.) a .xmp sidecar is written; originals are never modified.

Fields written:
  XMP:Subject              - flat keyword list
  XMP:HierarchicalSubject  - hierarchical keyword tree under "AI Tags/"
  IPTC:Keywords            - legacy compatibility
  XMP:Description          - AI-generated caption (only if currently empty)
  IPTC:Caption-Abstract    - same caption, legacy field
  XMP:Rating               - 1-5 star rating (only if currently 0/unrated)
                             (cat eyes get 3-5 stars, human eyes get 3, focus-only gets 1-2)
  XMP:Instructions         - focus score and region for reference

Keyword hierarchy example:
  AI Tags/
  ├── Animals/
  │   ├── Cat
  │   │   ├── Tabby Cat       (from CLIP)
  │   │   └── Striped Cat     (from CLIP)
  ├── Colors/
  │   ├── Orange
  │   └── Warm Tones
  ├── Saturation/
  │   └── Vibrant Colors
  ├── Exposure/
  │   └── Bright
  ├── Focus/
  │   └── Sharp (or Blurry)
  ├── Focus Score/
  │   └── 75-89 (Sharp)  (new — score bucket, written cleanly in build_keyword_sets)
  ├── People/
  │   └── No People
  └── AI Processed           (skip marker)

Skip logic: An image is skipped if it has the "AI Processed" keyword.
Re-runs are safe because all writes are idempotent:
  - Keywords use += (ExifTool ignores duplicates)
  - Caption only writes if field is empty
  - Rating only writes if currently 0 or absent

---

## Architecture
```
main.py              GUI (Tkinter dark theme) + worker thread
config.py            All tunable settings
server.py            Flask REST API for the Bridge CEP extension
modules/
  pipeline.py        5-phase orchestrator with per-phase error handling
  detector.py        YOLOv8 - objects, animals, people + bounding boxes
  focus.py           Focus scoring + MediaPipe eye detection + cat eye YOLO
  captioner.py       BLIP image captioning with conditional prompt
  classifier.py      CLIP zero-shot animal breed/type classification
  identity.py        Subject re-ID: ArcFace (people) + CLIP (cats) with SQLite DB
  identity_ui.py     Identity management UI: review, rename, merge, cluster
  metadata.py        ExifTool wrapper - writes XMP/IPTC
  raw_loader.py      Central RAW file decoder (rawpy) - all modules use this
  quality.py         MUSIQ quality model (currently unused/dead code)
extension/
  CSXS/manifest.xml  CEP extension manifest for Adobe Bridge
  index.html          Panel UI
  css/style.css       Panel styling (dark, matches Bridge)
  js/main.js          Panel JS - polls Flask server, calls ExtendScript
  jsx/bridge.jsx      ExtendScript - talks to Bridge object model
label_helper.py      Extracts good cat photos for eye model training
convert_labels.py    Converts Label Studio JSON export → YOLO format
train_cat_eyes.py    Trains YOLOv8n cat eye detector
annotate_setup.bat   Launches Label Studio with local file serving
```

---

## Processing Pipeline (5 phases)

Phase 1 - YOLO detection (GPU, batched)
  - RAW files are pre-decoded to numpy via rawpy before YOLO sees them
    (YOLO uses PIL internally and cannot open ARW files)
  - Returns bounding boxes for persons and animals separately
  - These boxes are passed to focus.py for subject-aware scoring

Phase 2 - Focus detection (CPU, per-image)
  - Loads grayscale image (handles 2D, 3D-1ch, 3D-3ch, 3D-4ch arrays)
  - Computes Laplacian variance on centre 80% of frame
  - If person boxes: runs MediaPipe FaceLandmarker (Tasks API) for eye detection
  - If animal boxes: runs custom YOLOv8n cat eye model
  - Eye detection requires BOTH detection AND sharpness confirmation

Phase 3 - CLIP + colour analysis (GPU + CPU)
  - CLIP only runs if YOLO detected animals (expensive, skip otherwise)
  - Colour analysis is pure numpy/HSV - very fast, always runs

Phase 4 - BLIP captioning (GPU, batched)
  - Uses conditional text prompt "A detailed photograph showing" for richer output
  - max_new_tokens=120, num_beams=5

Phase 5 - Identity re-identification (GPU, per-image)
  - People: DeepFace ArcFace embeddings (512-d, cosine similarity)
  - Cats: CLIP ViT body embeddings (768-d, cosine similarity)
  - Matches against SQLite identity database across all past runs
  - Per-photo exclusivity: no two boxes in one image can claim the same subject
  - Confidence tiers: >= CONF_CERTAIN → auto-tag, >= CONF_UNSURE → "?" suffix
  - Thresholds read from config.py (IDENTITY_CONF_CERTAIN, IDENTITY_CONF_UNSURE)
  - Default thresholds 0.68/0.58 tuned for ArcFace cosine similarity distribution

---

## Key Design Decisions and Rationale

**Why rawpy for RAW files, not OpenCV?**
ARW files are TIFF-based. OpenCV tries to parse them as TIFF and spams errors
about unknown Sony private tags (0x201, 0x202, 0xc4a5). raw_loader.py checks
the file extension first and routes RAW files directly to rawpy, never letting
OpenCV attempt them.

**Why replace Laplacian variance with MUSIQ?**
MUSIQ was added then removed. It didn't perform better than Laplacian on the
user's photos and added complexity. Laplacian variance is still used as the
focus score but with subject-region awareness (eye crop > face crop > head
region > centre crop) rather than whole-image scoring.

**Why replace Haar cascade with MediaPipe?**
The Haar cascade (haarcascade_eye.xml) produced too many false positives on
cat fur texture and fabric patterns. A textured cat pelt has many edges that
score as "sharp" and look like eye regions to the cascade. MediaPipe uses
neural landmark detection and is far more precise. Additionally, we check:
  - Face must be front-facing (eye_span ratio > 0.18)
  - Eye region must be sharper than a minimum Laplacian threshold

**Why a custom YOLO model for cat eyes?**
MediaPipe only detects human faces. For cat photography (the primary use case),
a custom YOLOv8n model trained on the user's own photos gives better results
than any generic model because it's tuned to their cats, lighting, and focal
lengths. The training pipeline is included in the project.

**Why IPTC:Urgency was abandoned:**
IPTC:Urgency (1-8 scale) is a legacy field that modern Bridge does not surface
in its Filter panel. XMP:Rating (1-5 stars) was used instead - it appears at
the very top of Bridge's Filter panel and in Lightroom's Library filter bar.

**Why 5 stars maximum:**
The star rating system now uses the full 1-5 range:
- 3-5 stars: cat eyes detected (confidence + sharpness tiered)
- 3 stars: both human eyes detected and sharp
- 1-2 stars: focus-only (no eyes) — 2 = probably good, 1 = probably blurry
- 0: between thresholds — left for user review
4 and 5 stars are still reserved for cat-eye images with high confidence/sharpness,
so the user's manual curation space remains above the AI's maximum for
human-eye and focus-only photos.

**Why XMP sidecar files for RAW?**
Modifying RAW files directly risks corrupting them. ExifTool's -o flag creates
a .xmp sidecar alongside the .arw file. Both Bridge and Lightroom read these
automatically without any user action.

**The sidecar overwrite bug:**
ExifTool's -overwrite_original_in_place and -o flags are mutually exclusive.
Early versions used both together, causing all writes to fail. The fix: if the
.xmp doesn't exist, use -o to create it. If it does exist, use
-overwrite_original_in_place directly on the .xmp file.

**The path normalisation bug:**
os.path.join on Windows sometimes produces mixed separators like
D:/folder\_file.ARW. YOLO's internal file loader choked on these. All paths
are now normalised to forward slashes using Path(...).as_posix() at collection
time.

**The VRAM display bug:**
PyTorch reports total_memory in bytes. Dividing by 1e9 gives decimal GB
(SI units) which reads as 26 for a 24 GiB card. The fix is 1024**3 (binary
GiB) which gives the correct 24.

**MediaPipe version issue:**
mediapipe 0.10.14+ removed the solutions submodule entirely. Python 3.13 has
no mediapipe build older than 0.10.13. The code now uses the Tasks API
(mediapipe.tasks.python.vision.FaceLandmarker) which works on all current
versions. The model file (face_landmarker.task, ~29MB) is auto-downloaded
on first use to models/face_landmarker.task.

**The gray.shape unpack bug:**
Some images (monochrome JPEGs from Sony cameras, TIFFs with colour profiles,
PNGs with alpha) load as (H, W, 1) or (H, W, 3) even when requested as
grayscale. h, w = gray.shape then raises "too many values to unpack".
Fix: check ndim and handle all cases:
  ndim==2: correct, no change
  ndim==3, shape[2]==1: gray = gray[:,:,0]
  ndim==3, shape[2]==3: gray = cv2.cvtColor(gray, COLOR_BGR2GRAY)
  ndim==3, shape[2]==4: gray = cv2.cvtColor(gray, COLOR_BGRA2GRAY)

---

## Identity Re-Identification Design

**Architecture overview:**
People are identified using DeepFace ArcFace embeddings (512-d float32).
Cats are identified using CLIP ViT body embeddings (768-d float32).
Both are stored in SQLite (identity_db.sqlite) with sightings history.

**The "everyone is Bre" bug (fixed 2026-05-28):**
Three independent bugs stacked up to collapse different people into one identity:
1. Config thresholds were dead code — identity.py hardcoded its own
   CONF_CERTAIN/CONF_UNSURE and never read config.py's IDENTITY_CONF_*
2. 0.50 UNSURE floor was far too low for ArcFace cosine similarity, where
   different people frequently sit at 0.30-0.55
3. enforce_detection=False meant DeepFace embedded the whole crop when it
   couldn't find a face, producing garbage embeddings that all clustered together

**Fixes applied:**
1. Thresholds now read from config.py (IDENTITY_CONF_CERTAIN, IDENTITY_CONF_UNSURE)
   with ArcFace-optimized defaults of 0.68/0.58
2. enforce_detection=True — rejects embeddings when DeepFace finds no face
3. Low-confidence face detections (< 0.30) are rejected even when DeepFace
   reports a face (OpenCV hallucinates faces on textures)
4. Per-photo exclusivity — once a subject is claimed by one person box,
   it's removed from the candidate pool for remaining boxes in the same image
5. Sightings are deduplicated — one sighting row per subject per photo per run,
   regardless of how many YOLO boxes matched

**Unknown numbering fix:**
_next_unknown_name used COUNT(confirmed=0) which caused number reuse as
names got confirmed. Now uses MAX(id) — monotonic and immune to count drift.

**Cat re-ID limitations:**
CLIP whole-body embeddings encode pose, background, and lighting as much as
coat pattern. Fine for 1-2 distinct cats; a litter of similar kittens will
never separate reliably. This is a fundamental ceiling, not a bug.

**Database tables:**
- subjects: id, subject_type, name, confirmed, embedding (BLOB), sample_crop,
  first_seen, last_seen, sighting_count
- sightings: id, subject_id, image_path, confidence, seen_at
grayscale. h, w = gray.shape then raises "too many values to unpack".
Fix: check ndim and handle all cases:
  ndim==2: correct, no change
  ndim==3, shape[2]==1: gray = gray[:,:,0]
  ndim==3, shape[2]==3: gray = cv2.cvtColor(gray, COLOR_BGR2GRAY)
  ndim==3, shape[2]==4: gray = cv2.cvtColor(gray, COLOR_BGRA2GRAY)

---

## Adobe Bridge CEP Extension
A panel extension is included that embeds PhotoTagger directly into Bridge.
Architecture: HTML/JS panel → localhost:7842 (Flask) → existing pipeline modules.

Setup: run install_extension.bat once. This:
  - Installs flask + flask-cors
  - Downloads CSInterface.js from Adobe GitHub
  - Copies extension to %APPDATA%\Adobe\CEP\extensions\
  - Sets PlayerDebugMode=1 registry key (allows unsigned extensions)

Daily use: run run_server.bat (keep open), then in Bridge:
  Window → Extensions → PhotoTagger AI

The panel reads the current Bridge folder via ExtendScript, shows progress,
and calls refreshFolderMetadata() when done so Bridge picks up new tags.

---

## Cat Eye Model Training Workflow
1. Run PhotoTagger to rate photos (needs at least some 2-star results)
2. Run label_helper.py to extract cat crops from good-rated photos
3. Run annotate_setup.bat to launch Label Studio locally (no uploads)
4. In Label Studio: Settings → Cloud Storage → Local Files
   - Document root: D:\PhotoTagger\label_output
   - Storage path: D:\PhotoTagger\label_output\images
   - Import method: Tasks
5. Annotate eye bounding boxes (draw box around both eyes)
6. Export as JSON → label_export.json
7. Run convert_labels.py to convert to YOLO format
8. Run train_cat_eyes.py - places best.pt at models/cat_eyes.pt
9. PhotoTagger picks it up automatically on next run

Known Label Studio issues:
  - Direct file upload fails with "cannot access body after reading from
    request's data stream" - use Local Storage source instead (see above)
  - Storage path cannot equal document root - must be a subdirectory
  - Filenames in exported JSON are URL-encoded (%5C = \) - convert_labels.py
    handles this with urllib.parse.unquote

---

## Dependencies
PyTorch: install with --index-url https://download.pytorch.org/whl/cu124
  (cu121 does not have Python 3.13 wheels; cu124 is required)

pip packages (requirements.txt):
  ultralytics>=8.2.0       YOLOv8
  transformers>=4.40.0     BLIP, CLIP
  accelerate>=0.29.0       HuggingFace accelerator
  Pillow>=10.0.0
  opencv-python>=4.9.0
  rawpy>=0.18.0            RAW file decoding
  imageio>=2.34.0
  psutil>=5.9.0            Process priority
  flask>=3.0.0             Bridge extension server
  flask-cors>=4.0.0
  mediapipe>=0.10.13       Face/eye landmark detection (Tasks API)
  label-studio             Annotation tool (optional, for training)

External tool:
  ExifTool (exiftool.org) - place exiftool.exe in PATH or tools/ folder

Model downloads (automatic, cached locally):
  YOLOv8x          ~131 MB   %LOCALAPPDATA%\Ultralytics\
  BLIP-large        ~1.9 GB  %USERPROFILE%\.cache\huggingface\
  CLIP ViT-L/14    ~900 MB   %USERPROFILE%\.cache\huggingface\
  face_landmarker   ~29 MB   PhotoTagger\models\face_landmarker.task
  cat_eyes.pt      user-trained  PhotoTagger\models\cat_eyes.pt

---

## Config Settings (config.py)
GPU_ENABLED           auto-detected via torch.cuda.is_available()
GPU_DEVICE            "cuda:0"
BATCH_SIZE            8  (reduce if VRAM errors)
MAX_WORKERS           6
YOLO_MODEL            "yolov8x.pt"
YOLO_CONFIDENCE       0.35
BLIP_MODEL            "Salesforce/blip-image-captioning-large"
CLIP_MODEL            "openai/clip-vit-large-patch14"
CAT_EYE_MODEL         "models/cat_eyes.pt"
CAT_EYE_CONFIDENCE    0.40
CAT_EYE_SHARPNESS_MIN 35
FOCUS_THRESHOLD       30  (score below which = "Blurry" label)
KEYWORD_ROOT          "AI Tags"
WRITE_CAPTION         True
SIDECAR_FOR_RAW       True
SKIP_ALREADY_TAGGED   True
EXIFTOOL_PATH         None  (searches PATH and tools/ folder)

---

---

## SOURCE: config.py

```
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
BATCH_SIZE    = 8                 # Images per GPU batch - raise for speed, lower if VRAM errors
MAX_WORKERS   = 6                 # CPU threads for I/O  (out of 32 physical cores)
# Setting process priority to "below normal" keeps the desktop responsive
PROCESS_PRIORITY = "below_normal"

# ─────────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────────
# YOLOv8 variant: n=nano, s=small, m=medium, l=large, x=extra-large
# 'x' is most accurate; your 3090 handles it easily
YOLO_MODEL      = "yolov8x.pt"
YOLO_CONFIDENCE = 0.35            # Min detection confidence (0-1)

# BLIP image captioner (Salesforce HuggingFace model)
BLIP_MODEL = "Salesforce/blip-image-captioning-large"

# CLIP zero-shot classifier - animal breed/type, used only when animals detected
# openai/clip-vit-large-patch14 is most accurate; base-patch32 is faster/smaller
CLIP_MODEL = "openai/clip-vit-large-patch14"

# ─────────────────────────────────────────────────────────────────────────────
#  CAT EYE DETECTOR  (your custom-trained model)
# ─────────────────────────────────────────────────────────────────────────────
# Set to None to disable. Once trained, train_cat_eyes.py copies the model to
# models/cat_eyes.pt automatically.
CAT_EYE_MODEL = "models/cat_eyes.pt"

# Minimum confidence for a cat eye detection to be trusted (0-1)
CAT_EYE_CONFIDENCE = 0.40

# Minimum Laplacian variance of the detected eye crop to confirm sharpness.
# If the eyes are detected but this score is too low, they are blurry.
CAT_EYE_SHARPNESS_MIN = 35

# ─────────────────────────────────────────────
#  FOCUS DETECTION
# ─────────────────────────────────────────────
# Laplacian variance score: lower = blurrier
# Typical values: very sharp ~300+, acceptable ~100-299, blurry <100
FOCUS_THRESHOLD        = 100.0
FOCUS_SHARP_LABEL      = "Sharp"
FOCUS_BLURRY_LABEL     = "Blurry"

# ─────────────────────────────────────────────
#  METADATA / KEYWORDS
# ─────────────────────────────────────────────
# Root keyword that groups all AI tags in Lightroom/Bridge
KEYWORD_ROOT    = "AI Tags"

# Write a caption from BLIP into the Description / Caption field
WRITE_CAPTION   = True

# Write XMP sidecar (.xmp) files alongside RAW images instead of
# embedding into the RAW - strongly recommended for CR2/CR3/NEF/ARW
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

```

---

## SOURCE: main.py

```
"""
main.py - PhotoTagger
─────────────────────
AI-powered photo metadata tagger for Adobe Lightroom Classic and Bridge.

Analyzes focus quality, people, animals, objects, and scene content - then
writes universally compatible XMP/IPTC metadata via ExifTool.

Requirements: see requirements.txt
ExifTool:     https://exiftool.org  (place exiftool.exe in PATH or tools/)
"""

import sys
import os
import threading
import queue
import time
import logging
from pathlib import Path

# ── Set process priority BEFORE importing heavy libs ─────────────────────────
try:
    import psutil
    proc = psutil.Process(os.getpid())
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
except Exception:
    pass

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ── Internal imports ─────────────────────────────────────────────────────────
import config
from modules.pipeline  import AnalysisPipeline
from modules.metadata  import write_metadata, is_already_tagged, find_exiftool

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  UI CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
BG        = "#1e1e2e"
BG2       = "#2a2a3e"
ACCENT    = "#7c6af7"
ACCENT2   = "#a89cf7"
SUCCESS   = "#50fa7b"
WARNING   = "#f1fa8c"
ERROR     = "#ff5555"
FG        = "#cdd6f4"
FG_DIM    = "#6c7086"
FONT_MAIN = ("Segoe UI", 10)
FONT_MONO = ("Consolas", 9)
FONT_HEAD = ("Segoe UI Semibold", 11)
FONT_BIG  = ("Segoe UI Light", 22)


def find_images(folder: str, extensions: set) -> list[str]:
    """Recursively collect all image files under folder.
    Paths are normalized to forward slashes to avoid mixed-separator
    issues with YOLO and other tools on Windows."""
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in extensions:
                # Use Path to normalize separators - avoids D:/folder\_file.ARW
                paths.append(Path(root, f).as_posix())
    return sorted(paths)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

class PhotoTaggerApp:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PhotoTagger - AI Metadata")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)
        self.root.minsize(860, 620)

        # State
        self.worker_thread  = None
        self.stop_event     = threading.Event()
        self.msg_queue      = queue.Queue()
        self.pipeline       = None
        self.exiftool_path  = None
        self.models_loaded  = False

        self._build_ui()
        self._check_exiftool()
        self.root.after(100, self._poll_queue)

    # ─── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=BG2, pady=12)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.columnconfigure(1, weight=1)

        tk.Label(hdr, text="📷", font=("Segoe UI Emoji", 26), bg=BG2, fg=ACCENT).grid(
            row=0, column=0, padx=(20, 8), rowspan=2)
        tk.Label(hdr, text="PhotoTagger", font=FONT_BIG, bg=BG2, fg=FG).grid(
            row=0, column=1, sticky="w")
        tk.Label(hdr, text="AI-powered focus · people · animals · scene metadata for Lightroom & Bridge",
                 font=FONT_MAIN, bg=BG2, fg=FG_DIM).grid(row=1, column=1, sticky="w")

        self.gpu_badge = tk.Label(hdr, text="", font=("Segoe UI", 9),
                                  bg=BG2, fg=SUCCESS)
        self.gpu_badge.grid(row=0, column=2, padx=20, sticky="ne")
        self._refresh_gpu_badge()

        # ── Folder picker ─────────────────────────────────────────────────────
        picker = tk.Frame(self.root, bg=BG, padx=18, pady=12)
        picker.grid(row=1, column=0, sticky="ew")
        picker.columnconfigure(1, weight=1)

        tk.Label(picker, text="Scan folder:", font=FONT_MAIN, bg=BG, fg=FG).grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self.folder_var = tk.StringVar()
        self.folder_entry = tk.Entry(picker, textvariable=self.folder_var,
                                     font=FONT_MONO, bg=BG2, fg=FG,
                                     insertbackground=FG, relief="flat",
                                     highlightbackground=ACCENT, highlightthickness=1)
        self.folder_entry.grid(row=0, column=1, sticky="ew", ipady=5)
        tk.Button(picker, text="Browse...", command=self._browse,
                  bg=ACCENT, fg="white", activebackground=ACCENT2,
                  relief="flat", padx=12, font=FONT_MAIN,
                  cursor="hand2").grid(row=0, column=2, padx=(8, 0))

        # ── Options row ───────────────────────────────────────────────────────
        opts = tk.Frame(self.root, bg=BG, padx=18, pady=4)
        opts.grid(row=2, column=0, sticky="ew")

        self.skip_tagged_var = tk.BooleanVar(value=config.SKIP_ALREADY_TAGGED)
        tk.Checkbutton(opts, text="Skip already-tagged images",
                       variable=self.skip_tagged_var,
                       bg=BG, fg=FG, selectcolor=BG2,
                       activebackground=BG, activeforeground=FG,
                       font=FONT_MAIN).pack(side="left")

        self.write_caption_var = tk.BooleanVar(value=config.WRITE_CAPTION)
        tk.Checkbutton(opts, text="Write AI caption to Description field",
                       variable=self.write_caption_var,
                       bg=BG, fg=FG, selectcolor=BG2,
                       activebackground=BG, activeforeground=FG,
                       font=FONT_MAIN).pack(side="left", padx=(18, 0))

        self.recursive_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Include subfolders",
                       variable=self.recursive_var,
                       bg=BG, fg=FG, selectcolor=BG2,
                       activebackground=BG, activeforeground=FG,
                       font=FONT_MAIN).pack(side="left", padx=(18, 0))

        # ── Stats bar ─────────────────────────────────────────────────────────
        stats = tk.Frame(self.root, bg=BG2, padx=18, pady=8)
        stats.grid(row=3, column=0, sticky="ew")
        for i in range(6):
            stats.columnconfigure(i, weight=1)

        self._stat_labels = {}
        for col, (key, label) in enumerate([
            ("found",    "Found"),
            ("processed","Processed"),
            ("skipped",  "Skipped"),
            ("tagged",   "Tagged"),
            ("errors",   "Errors"),
            ("elapsed",  "Elapsed"),
        ]):
            grp = tk.Frame(stats, bg=BG2)
            grp.grid(row=0, column=col, sticky="ew")
            val = tk.Label(grp, text="-", font=("Segoe UI Semibold", 18),
                           bg=BG2, fg=ACCENT)
            val.pack()
            tk.Label(grp, text=label, font=("Segoe UI", 8),
                     bg=BG2, fg=FG_DIM).pack()
            self._stat_labels[key] = val

        # ── Progress ──────────────────────────────────────────────────────────
        prog_frame = tk.Frame(self.root, bg=BG, padx=18, pady=6)
        prog_frame.grid(row=4, column=0, sticky="ew")
        prog_frame.columnconfigure(0, weight=1)

        self.progress_var  = tk.DoubleVar(value=0)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("AI.Horizontal.TProgressbar",
                        troughcolor=BG2, background=ACCENT,
                        borderwidth=0, thickness=14)
        self.progress_bar = ttk.Progressbar(prog_frame, variable=self.progress_var,
                                             maximum=100,
                                             style="AI.Horizontal.TProgressbar")
        self.progress_bar.grid(row=0, column=0, sticky="ew")

        self.current_file_lbl = tk.Label(prog_frame, text="",
                                          font=FONT_MONO, bg=BG, fg=FG_DIM,
                                          anchor="w")
        self.current_file_lbl.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        # ── Log ───────────────────────────────────────────────────────────────
        log_frame = tk.Frame(self.root, bg=BG)
        log_frame.grid(row=5, column=0, sticky="nsew", padx=18, pady=(0, 6))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        self.root.rowconfigure(5, weight=1)

        tk.Label(log_frame, text="Activity Log", font=FONT_HEAD,
                 bg=BG, fg=FG_DIM).grid(row=0, column=0, sticky="w")

        self.log_text = tk.Text(log_frame, height=12, font=FONT_MONO,
                                 bg=BG2, fg=FG, insertbackground=FG,
                                 relief="flat", wrap="none",
                                 state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        # Tag colours
        self.log_text.tag_configure("info",    foreground=FG)
        self.log_text.tag_configure("success", foreground=SUCCESS)
        self.log_text.tag_configure("warning", foreground=WARNING)
        self.log_text.tag_configure("error",   foreground=ERROR)
        self.log_text.tag_configure("dim",     foreground=FG_DIM)

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(self.root, bg=BG, padx=18, pady=10)
        btn_frame.grid(row=6, column=0, sticky="ew")

        self.btn_load = tk.Button(btn_frame, text="⚡ Load Models",
                                   command=self._load_models_threaded,
                                   bg=BG2, fg=ACCENT, activebackground=BG,
                                   relief="flat", padx=16, pady=6,
                                   font=FONT_MAIN, cursor="hand2",
                                   highlightbackground=ACCENT, highlightthickness=1)
        self.btn_load.pack(side="left", padx=(0, 8))

        self.btn_start = tk.Button(btn_frame, text="▶  Start Tagging",
                                    command=self._start_worker,
                                    bg=ACCENT, fg="white",
                                    activebackground=ACCENT2,
                                    relief="flat", padx=16, pady=6,
                                    font=("Segoe UI Semibold", 10),
                                    cursor="hand2", state="disabled")
        self.btn_start.pack(side="left", padx=(0, 8))

        self.btn_stop = tk.Button(btn_frame, text="■  Stop",
                                   command=self._stop_worker,
                                   bg=ERROR, fg="white",
                                   activebackground="#cc3333",
                                   relief="flat", padx=16, pady=6,
                                   font=FONT_MAIN, cursor="hand2",
                                   state="disabled")
        self.btn_stop.pack(side="left")

        self.status_lbl = tk.Label(btn_frame, text="",
                                    font=("Segoe UI", 9),
                                    bg=BG, fg=FG_DIM)
        self.status_lbl.pack(side="right", padx=8)

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def _refresh_gpu_badge(self):
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                self.gpu_badge.configure(
                    text=f"GPU ✓  {name}\n{vram:.0f} GB VRAM", fg=SUCCESS)
            else:
                self.gpu_badge.configure(text="CPU mode  (no CUDA)", fg=WARNING)
        except Exception:
            pass

    def _check_exiftool(self):
        et = find_exiftool(config.EXIFTOOL_PATH)
        if et:
            self.exiftool_path = et
            self._log(f"ExifTool found: {et}", "success")
        else:
            self._log(
                "⚠  ExifTool NOT found.  Download from exiftool.org and place in PATH or tools/",
                "warning"
            )

    def _browse(self):
        folder = filedialog.askdirectory(title="Select photo folder")
        if folder:
            self.folder_var.set(folder)

    def _log(self, msg: str, level: str = "info"):
        """Append a line to the log widget (thread-safe via queue)."""
        self.msg_queue.put(("log", msg, level))

    def _update_stat(self, key: str, value):
        self.msg_queue.put(("stat", key, str(value)))

    def _set_status(self, text: str):
        self.msg_queue.put(("status", text))

    def _set_progress(self, pct: float, current_file: str = ""):
        self.msg_queue.put(("progress", pct, current_file))

    # ─── Queue polling (runs on main/GUI thread) ──────────────────────────────

    def _poll_queue(self):
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]

                if kind == "log":
                    _, msg, level = item
                    self.log_text.configure(state="normal")
                    timestamp = time.strftime("%H:%M:%S")
                    self.log_text.insert("end", f"[{timestamp}]  {msg}\n", level)
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")

                elif kind == "stat":
                    _, key, val = item
                    lbl = self._stat_labels.get(key)
                    if lbl:
                        lbl.configure(text=val)

                elif kind == "status":
                    self.status_lbl.configure(text=item[1])

                elif kind == "progress":
                    _, pct, fname = item
                    self.progress_var.set(pct)
                    short = Path(fname).name if fname else ""
                    self.current_file_lbl.configure(text=short)

                elif kind == "done":
                    self._on_worker_done()

        except queue.Empty:
            pass
        finally:
            self.root.after(120, self._poll_queue)

    # ─── Model loading ────────────────────────────────────────────────────────

    def _load_models_threaded(self):
        self.btn_load.configure(state="disabled", text="Loading...")
        self._log("Loading AI models - this takes ~30 s on first run (downloads weights)...",
                  "info")
        t = threading.Thread(target=self._load_models_worker, daemon=True)
        t.start()

    def _load_models_worker(self):
        try:
            self.pipeline = AnalysisPipeline(config)
            self.pipeline.load_models(progress_cb=lambda m: self._log(m, "dim"))
            self.models_loaded = True
            self._log("✓ All models loaded and ready.", "success")
            self.msg_queue.put(("models_ready",))
        except Exception as e:
            self._log(f"Model load failed: {e}", "error")
            self.msg_queue.put(("models_failed",))

    # ─── Worker thread ────────────────────────────────────────────────────────

    def _start_worker(self):
        folder = self.folder_var.get().strip()
        if not folder or not Path(folder).is_dir():
            messagebox.showerror("Invalid folder", "Please select a valid folder.")
            return
        if not self.models_loaded:
            messagebox.showwarning("Models not loaded", "Click 'Load Models' first.")
            return
        if not self.exiftool_path:
            messagebox.showerror(
                "ExifTool missing",
                "ExifTool is required to write metadata.\n"
                "Download from https://exiftool.org and add to PATH."
            )
            return

        self.stop_event.clear()
        self.pipeline.set_stop_event(self.stop_event)

        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_load.configure(state="disabled")

        # Reset stats
        for k in ("found", "processed", "skipped", "tagged", "errors"):
            self._update_stat(k, 0)
        self._update_stat("elapsed", "0s")

        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(folder,),
            daemon=True
        )
        self.worker_thread.start()

    def _worker(self, folder: str):
        start_time = time.time()
        stats = dict(found=0, processed=0, skipped=0, tagged=0, errors=0)

        try:
            # ── Collect images ───────────────────────────────────────────────
            self._log(f"Scanning: {folder}", "info")
            images = find_images(folder, config.IMAGE_EXTENSIONS)
            stats["found"] = len(images)
            self._update_stat("found", len(images))
            self._log(f"Found {len(images)} images.", "info")

            if not images:
                self._log("No supported images found. Check the folder.", "warning")
                self.msg_queue.put(("done",))
                return

            skip = self.skip_tagged_var.get()
            write_cap = self.write_caption_var.get()

            # ── Process ──────────────────────────────────────────────────────
            def on_image_done(path, analysis, idx, total):
                pct = (idx / total) * 100
                self._set_progress(pct, path)

                # Update elapsed every image
                elapsed = int(time.time() - start_time)
                mins, secs = divmod(elapsed, 60)
                self._update_stat("elapsed",
                                  f"{mins}m{secs:02d}s" if mins else f"{secs}s")

            for img_path, analysis in self.pipeline.run(images, callback=on_image_done):
                if self.stop_event.is_set():
                    self._log("Stopped by user.", "warning")
                    break

                # Skip if already tagged
                if skip and is_already_tagged(img_path, self.exiftool_path):
                    stats["skipped"] += 1
                    self._update_stat("skipped", stats["skipped"])
                    continue

                # Write metadata
                ok = write_metadata(
                    image_path   = img_path,
                    analysis     = analysis,
                    exiftool     = self.exiftool_path,
                    keyword_root = config.KEYWORD_ROOT,
                    write_caption = write_cap,
                    sidecar_for_raw = config.SIDECAR_FOR_RAW,
                )

                stats["processed"] += 1
                self._update_stat("processed", stats["processed"])

                if ok:
                    stats["tagged"] += 1
                    self._update_stat("tagged", stats["tagged"])

                    # Build a short summary for the log
                    parts = []
                    focus = analysis.get("focus")
                    if focus:
                        parts.append(f"{focus['label']} ({focus['score']})")
                    det = analysis.get("detection")
                    clf = analysis.get("classification", {})
                    if det:
                        if det["people_count"] > 0:
                            parts.append(det["people_label"])
                        # Show specific animal types if identified, else generic
                        animal_types = clf.get("animal_types", {})
                        for animal in det.get("animals", []):
                            types = animal_types.get(animal)
                            if types:
                                parts.append(types[0])
                            else:
                                parts.append(animal)
                    ce = clf.get("color_exposure", {})
                    if ce:
                        mood = ce.get("color_mood", "")
                        exp  = ce.get("exposure", "")
                        if mood and mood != "Neutral Tones": parts.append(mood)
                        if exp  and exp  != "Normal Exposure": parts.append(exp)
                    cap = analysis.get("caption")
                    summary = " · ".join(parts)
                    name = Path(img_path).name
                    self._log(f"✓  {name}  [{summary}]", "success")
                    if cap:
                        self._log(f'   Caption: {cap}', "dim")
                else:
                    stats["errors"] += 1
                    self._update_stat("errors", stats["errors"])
                    self._log(f"✗  {Path(img_path).name}  (metadata write failed)", "error")

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            logger.exception("Worker exception")
            # Show full traceback in the UI so the exact line is visible
            self._log("Fatal error - full traceback:", "error")
            for line in tb.splitlines():
                self._log(f"  {line}", "error")

        finally:
            elapsed = int(time.time() - start_time)
            mins, secs = divmod(elapsed, 60)
            elapsed_str = f"{mins}m {secs}s" if mins else f"{secs}s"
            self._update_stat("elapsed", elapsed_str)
            self._set_progress(100 if not self.stop_event.is_set() else
                               self.progress_var.get(), "")
            self._log(
                f"Done - {stats['tagged']} tagged, {stats['skipped']} skipped, "
                f"{stats['errors']} errors  ({elapsed_str})",
                "success" if stats["errors"] == 0 else "warning"
            )
            self.msg_queue.put(("done",))

    def _stop_worker(self):
        self.stop_event.set()
        self._log("Stop requested...", "warning")
        self.btn_stop.configure(state="disabled")

    def _on_worker_done(self):
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.btn_load.configure(state="normal", text="⚡ Load Models")
        self._set_status("Idle")

    # ─── Queue: handle special messages ──────────────────────────────────────

    def _poll_queue(self):
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]

                if kind == "log":
                    _, msg, level = item
                    self.log_text.configure(state="normal")
                    ts = time.strftime("%H:%M:%S")
                    self.log_text.insert("end", f"[{ts}]  {msg}\n", level)
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")

                elif kind == "stat":
                    _, key, val = item
                    lbl = self._stat_labels.get(key)
                    if lbl:
                        lbl.configure(text=val)

                elif kind == "status":
                    self.status_lbl.configure(text=item[1])

                elif kind == "progress":
                    _, pct, fname = item
                    self.progress_var.set(pct)
                    short = Path(fname).name if fname else ""
                    self.current_file_lbl.configure(text=short)

                elif kind == "done":
                    self._on_worker_done()

                elif kind == "models_ready":
                    self.btn_load.configure(state="normal", text="⚡ Reload Models")
                    self.btn_start.configure(state="normal")
                    self._set_status("Ready")

                elif kind == "models_failed":
                    self.btn_load.configure(state="normal", text="⚡ Load Models")

        except queue.Empty:
            pass
        finally:
            self.root.after(120, self._poll_queue)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app  = PhotoTaggerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

```

---

## SOURCE: server.py

```
"""
server.py - PhotoTagger Local API Server
─────────────────────────────────────────
Flask REST API that wraps the analysis pipeline.
The Adobe Bridge CEP extension talks to this server on localhost:7842.

Endpoints:
  GET  /health           - check server is alive, returns model load status
  POST /load_models      - load AI models (call once on startup)
  POST /start            - start tagging a folder
  GET  /status           - current job progress (poll every ~1s)
  POST /stop             - request job stop
  GET  /log              - retrieve recent log entries (last N lines)

Run with:  python server.py
           (or automatically from the Bridge CEP extension)
"""

import sys
import os
import threading
import time
import logging
from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config
from modules.pipeline import AnalysisPipeline
from modules.metadata import (write_metadata, is_already_tagged,
                               find_exiftool)

PORT = 7842

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

app   = Flask(__name__)
CORS(app)   # allow requests from CEP's local HTML context

# ── Shared job state (protected by job_lock) ──────────────────────────────────
job_lock = threading.Lock()
_job = {
    "running":       False,
    "stop_flag":     False,
    "found":         0,
    "processed":     0,
    "tagged":        0,
    "errors":        0,
    "skipped":       0,
    "progress":      0.0,
    "current_file":  "",
    "start_time":    None,
    "elapsed":       "0s",
    "log":           [],          # list of {time, msg, level}
    "done":          False,
    "models_loaded": False,
    "models_loading": False,
}

_pipeline    = None
_stop_event  = threading.Event()
_exiftool    = None


def _log(msg: str, level: str = "info"):
    entry = {"time": time.strftime("%H:%M:%S"), "msg": msg, "level": level}
    with job_lock:
        _job["log"].append(entry)
        if len(_job["log"]) > 500:
            _job["log"].pop(0)
    logger.info(msg)


def _set(key, value):
    with job_lock:
        _job[key] = value


# ── Model loader ─────────────────────────────────────────────────────────────

def _load_models_thread():
    global _pipeline, _exiftool
    _set("models_loading", True)
    try:
        _log("Loading AI models...")
        _pipeline = AnalysisPipeline(config)
        _pipeline.load_models(progress_cb=lambda m: _log(m))
        _exiftool = find_exiftool(config.EXIFTOOL_PATH)
        if _exiftool:
            _log(f"ExifTool found: {_exiftool}", "success")
        else:
            _log("ExifTool NOT found - metadata writing will fail.", "warning")
        _set("models_loaded", True)
        _log("All models ready.", "success")
    except Exception as e:
        _log(f"Model load failed: {e}", "error")
    finally:
        _set("models_loading", False)


# ── Job worker ────────────────────────────────────────────────────────────────

def _find_images(folder: str) -> list:
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in config.IMAGE_EXTENSIONS:
                paths.append(Path(root, f).as_posix())
    return sorted(paths)


def _worker(folder: str, skip_tagged: bool, write_caption: bool):
    global _pipeline, _stop_event

    _stop_event.clear()
    _pipeline.set_stop_event(_stop_event)
    start_time = time.time()

    _set("running",      True)
    _set("stop_flag",    False)
    _set("done",         False)
    _set("found",        0)
    _set("processed",    0)
    _set("tagged",       0)
    _set("errors",       0)
    _set("skipped",      0)
    _set("progress",     0.0)
    _set("current_file", "")

    try:
        images = _find_images(folder)
        _set("found", len(images))
        _log(f"Found {len(images)} images in {Path(folder).name}")

        if not images:
            _log("No supported images found.", "warning")
            return

        def on_image(path, analysis, idx, total):
            elapsed = int(time.time() - start_time)
            m, s = divmod(elapsed, 60)
            with job_lock:
                _job["progress"]     = round(idx / total * 100, 1)
                _job["current_file"] = Path(path).name
                _job["elapsed"]      = f"{m}m{s:02d}s" if m else f"{s}s"

        for img_path, analysis in _pipeline.run(images, callback=on_image):
            if _stop_event.is_set():
                _log("Stopped by user.", "warning")
                break

            if skip_tagged and _exiftool and is_already_tagged(img_path, _exiftool):
                with job_lock: _job["skipped"] += 1
                continue

            ok = write_metadata(
                image_path    = img_path,
                analysis      = analysis,
                exiftool      = _exiftool,
                keyword_root  = config.KEYWORD_ROOT,
                write_caption = write_caption,
                sidecar_for_raw = config.SIDECAR_FOR_RAW,
            )

            with job_lock:
                _job["processed"] += 1
                if ok:
                    _job["tagged"] += 1
                    focus = analysis.get("focus") or {}
                    det   = analysis.get("detection") or {}
                    clf   = analysis.get("classification") or {}
                    parts = []
                    if focus: parts.append(f"{focus.get('label','')} ({focus.get('score',0)})")
                    if det.get("people_count", 0) > 0: parts.append(det["people_label"])
                    at = clf.get("animal_types", {})
                    for a in det.get("animals", []):
                        parts.append((at.get(a) or [a])[0])
                    _log(f"✓ {Path(img_path).name}  [{' · '.join(parts)}]", "success")
                    cap = analysis.get("caption")
                    if cap:
                        _log(f"  Caption: {cap}", "dim")
                else:
                    _job["errors"] += 1
                    _log(f"✗ {Path(img_path).name} (write failed)", "error")

    except Exception as e:
        _log(f"Fatal error: {e}", "error")
        logger.exception("Worker exception")
    finally:
        elapsed = int(time.time() - start_time)
        m, s = divmod(elapsed, 60)
        with job_lock:
            elapsed_str = f"{m}m {s}s" if m else f"{s}s"
            _job["running"]  = False
            _job["done"]     = True
            _job["elapsed"]  = elapsed_str
            _job["progress"] = 100.0
        _log(f"Done - {_job['tagged']} tagged, {_job['skipped']} skipped, "
             f"{_job['errors']} errors  ({elapsed_str})", "success")


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    with job_lock:
        return jsonify({
            "ok":             True,
            "models_loaded":  _job["models_loaded"],
            "models_loading": _job["models_loading"],
            "exiftool":       bool(_exiftool),
        })


@app.route("/load_models", methods=["POST"])
def load_models():
    with job_lock:
        if _job["models_loaded"] or _job["models_loading"]:
            return jsonify({"ok": True, "msg": "Already loaded or loading"})
    t = threading.Thread(target=_load_models_thread, daemon=True)
    t.start()
    return jsonify({"ok": True, "msg": "Model loading started"})


@app.route("/start", methods=["POST"])
def start():
    with job_lock:
        if _job["running"]:
            return jsonify({"ok": False, "msg": "Job already running"}), 409
        if not _job["models_loaded"]:
            return jsonify({"ok": False, "msg": "Models not loaded yet"}), 400

    data         = request.get_json() or {}
    folder       = data.get("folder", "").strip()
    skip_tagged  = data.get("skip_tagged", True)
    write_caption = data.get("write_caption", True)

    if not folder or not Path(folder).is_dir():
        return jsonify({"ok": False, "msg": f"Invalid folder: {folder}"}), 400

    _log(f"Starting job: {folder}")
    t = threading.Thread(target=_worker,
                         args=(folder, skip_tagged, write_caption),
                         daemon=True)
    t.start()
    return jsonify({"ok": True})


@app.route("/status")
def status():
    with job_lock:
        return jsonify(dict(_job, log=_job["log"][-50:]))


@app.route("/log")
def get_log():
    n = int(request.args.get("n", 100))
    with job_lock:
        return jsonify({"log": _job["log"][-n:]})


@app.route("/stop", methods=["POST"])
def stop():
    _stop_event.set()
    _set("stop_flag", True)
    return jsonify({"ok": True})


if __name__ == "__main__":
    _log("PhotoTagger server starting on port 7842...")
    # Auto-load models on server start
    t = threading.Thread(target=_load_models_thread, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)

```

---

## SOURCE: modules/raw_loader.py

```
"""
modules/raw_loader.py
─────────────────────
Central image loader used by focus.py, captioner.py, and anywhere
else that needs pixel data.

Key rule: RAW files (ARW, CR2, NEF, etc.) go DIRECTLY to rawpy.
          We never let OpenCV or PIL attempt to open them - ARW files
          are TIFF-based and OpenCV will spam TIFF parse errors if
          you let it try.
"""

from __future__ import annotations
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

RAW_EXTENSIONS = {
    '.arw',   # Sony
    '.cr2',   # Canon
    '.cr3',   # Canon (newer)
    '.nef',   # Nikon
    '.nrw',   # Nikon compact
    '.orf',   # Olympus
    '.rw2',   # Panasonic
    '.dng',   # Adobe / Leica / various
    '.raf',   # Fujifilm
    '.pef',   # Pentax
    '.srw',   # Samsung
    '.x3f',   # Sigma
    '.mrw',   # Minolta
}


def is_raw(path: str) -> bool:
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def _load_raw_via_rawpy(path: str, half_size: bool = True) -> np.ndarray | None:
    """
    Decode a RAW file to an RGB numpy array (uint8, H×W×3) using rawpy.
    Returns None on failure (error is logged).
    """
    try:
        import rawpy
    except ImportError:
        logger.error("rawpy is not installed - cannot read RAW files.  Fix: pip install rawpy")
        return None

    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb  = True,
                half_size      = half_size,
                no_auto_bright = False,
                output_bps     = 8,
            )
        return rgb

    except rawpy.LibRawFileUnsupportedError:
        logger.warning(f"RAW format not supported by libraw: {Path(path).name}")
    except rawpy.LibRawIOError:
        logger.warning(f"Cannot read RAW file (corrupt or truncated?): {Path(path).name}")
    except Exception as e:
        logger.error(f"Unexpected RAW decode error for {Path(path).name}: {e}")

    return None


def load_any_as_gray_numpy(path: str) -> np.ndarray | None:
    """
    Load any supported image as a grayscale numpy array for focus detection.
    RAW files go directly to rawpy - never through OpenCV - to avoid
    the TIFF parse error spam that ARW files trigger in cv2.
    """
    import cv2

    if is_raw(path):
        # RAW: decode via rawpy, then convert to gray
        rgb = _load_raw_via_rawpy(path, half_size=True)
        if rgb is None:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        # Standard image: OpenCV handles JPEG, PNG, TIFF, BMP, WebP
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
        logger.warning(f"OpenCV could not read: {Path(path).name}")
        return None


def load_any_as_pil(path: str):
    """
    Load any supported image as a PIL Image (RGB).
    RAW files go directly to rawpy - never through PIL.
    """
    from PIL import Image

    if is_raw(path):
        rgb = _load_raw_via_rawpy(path, half_size=True)
        if rgb is None:
            return None
        return Image.fromarray(rgb)
    else:
        try:
            return Image.open(path).convert("RGB")
        except Exception as e:
            logger.warning(f"PIL could not read {Path(path).name}: {e}")
            return None


def load_as_rgb_numpy(path: str, half_size: bool = True) -> "np.ndarray | None":
    """Public alias - decode a RAW file to an RGB numpy array (uint8, H×W×3)."""
    return _load_raw_via_rawpy(path, half_size=half_size)


def load_as_pil(path: str, half_size: bool = True):
    """Decode a RAW file and return a PIL Image. Returns None on failure."""
    from PIL import Image
    rgb = _load_raw_via_rawpy(path, half_size=half_size)
    if rgb is None:
        return None
    return Image.fromarray(rgb)

```

---

## SOURCE: modules/focus.py

```
"""
modules/focus.py
────────────────
Simplified focus scoring with three clear rating outcomes:

  3 stars - Eyes detected (MediaPipe Face Mesh) AND eye region is sharp
  2 stars - Overall focus score >= 30 AND no eyes detected/confirmed
  1 star  - Overall focus score < 10 (badly out of focus)
  0       - Everything else - left unrated for user review

Focus score: Laplacian variance mapped to 0-100.
Eye sharpness: MediaPipe Face Mesh landmarks (not Haar cascade).
"""

from __future__ import annotations
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from modules.raw_loader import load_any_as_gray_numpy, load_any_as_pil

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────────────────────
EYE_SHARPNESS_MIN  = 40    # Laplacian variance of eye crop to confirm focus
FOCUS_SCORE_GOOD   = 30    # whole-image score for 2-star floor
FOCUS_SCORE_BAD    = 10    # whole-image score below which = 1 star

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
        logger.info(f"Downloading MediaPipe face landmarker model (~29 MB)...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        logger.info("MediaPipe model downloaded.")
        return True
    except Exception as e:
        logger.warning(f"Could not download MediaPipe model: {e}")
        return False


def _load_face_mesh():
    """
    Load MediaPipe FaceLandmarker (Tasks API - mediapipe >= 0.10.13).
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
    """Map Laplacian variance to 0-100."""
    if v <= 0:
        return 0
    return min(100, max(0, round(math.log10(v + 1) / math.log10(2001) * 100)))


def score_to_bucket_label(score: int) -> str:
    if score >= 90: return "90-100 (Very Sharp)"
    if score >= 75: return "75-89 (Sharp)"
    if score >= 50: return "50-74 (Soft)"
    if score >= 25: return "25-49 (Blurry)"
    return "00-24 (Very Blurry)"


# ─────────────────────────────────────────────────────────────────────────────
#  Cat eye detector - your custom YOLOv8 model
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
        logger.info(f"Cat eye model not found at {model_path} - skipping.")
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
                          confidence: float = 0.40,
                          sharpness_min: float = 35) -> bool:
    """
    Run the custom cat eye YOLOv8 model on each animal bounding box crop.

    Returns True only when:
      1. The model detects eyes with confidence >= threshold
      2. The eye crop Laplacian variance >= sharpness_min (eyes are actually sharp)

    This gives cats the same 3-star treatment as humans with confirmed sharp eyes.
    """
    model = _load_cat_eye_model(model_path)
    if model is None or not animal_boxes:
        return False

    h_img, w_img = rgb_array.shape[:2]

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

        # Take the highest-confidence detection
        boxes = results[0].boxes
        best  = max(range(len(boxes)), key=lambda i: float(boxes[i].conf[0]))
        eye_box = boxes[best].xywh[0].tolist()   # [cx, cy, w, h] in ROI pixels

        h_roi, w_roi = roi.shape[:2]
        ex, ey, ew, eh = eye_box
        ex1 = max(0, int(ex - ew/2 - 4));  ey1 = max(0, int(ey - eh/2 - 4))
        ex2 = min(w_roi, int(ex + ew/2 + 4)); ey2 = min(h_roi, int(ey + eh/2 + 4))

        eye_crop = roi[ey1:ey2, ex1:ex2]
        if eye_crop.size < 30:
            continue

        eye_gray = cv2.cvtColor(eye_crop, cv2.COLOR_RGB2GRAY)
        eye_var  = _laplacian_variance(eye_gray)

        logger.debug(f"Cat eye detected: conf={float(boxes[best].conf[0]):.2f} "
                     f"sharpness={eye_var:.1f} (min={sharpness_min})")

        if eye_var >= sharpness_min:
            return True   # eyes found and confirmed sharp

    return False


def _check_eyes_mediapipe(rgb_array: np.ndarray,
                           subject_boxes: list) -> bool:
    """
    Use MediaPipe FaceLandmarker (Tasks API) to detect eyes and verify sharpness.

    Returns True only when:
      1. A front-facing face is found within a subject bounding box
      2. The extracted eye region has Laplacian variance >= EYE_SHARPNESS_MIN
    """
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

        logger.debug(f"Eye variance: {eye_var:.1f} (min={EYE_SHARPNESS_MIN})")

        if eye_var >= EYE_SHARPNESS_MIN:
            return True

    return False


def compute_star_rating(focus: dict, detection: dict | None) -> int:
    """
    Three-outcome rating:
      3  - eyes detected and sharp
      2  - focus score >= 30, no confirmed eyes
      1  - focus score < 10 (badly blurry)
      0  - everything else (left unrated, user decides)
    """
    if not focus:
        return 0

    score    = focus.get("score", 0)
    eyes_ok  = focus.get("eyes_sharp", False)

    if eyes_ok:
        return 3

    if score < FOCUS_SCORE_BAD:
        return 1

    if score >= FOCUS_SCORE_GOOD:
        return 2

    # Between 10-29: unrated - leave for user
    return 0


def detect_focus(image_path: str,
                 detection_result: dict | None = None,
                 threshold: float = 30.0) -> dict | None:
    """
    Compute focus score and check eye sharpness for a single image.

    Returns dict:
        score        - 0-100 Laplacian-based focus score
        eyes_sharp   - True if MediaPipe confirmed sharp eyes
        bucket       - human-readable score range label
        label        - "Sharp" or "Blurry"
        focus_region - what was measured
    """
    gray    = load_any_as_gray_numpy(image_path)
    pil_img = load_any_as_pil(image_path)

    if gray is None:
        logger.warning(f"Focus skipped - could not read: {image_path}")
        return None

    # Ensure grayscale is truly 2D - some TIFFs, PNGs with alpha channels,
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
            logger.warning(f"Unsupported channel count {c} in {image_path} - skipping")
            return None
    elif gray.ndim != 2:
        logger.warning(f"Unexpected image shape {gray.shape} - skipping: {image_path}")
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
                cat_model_path  = getattr(_cfg, "CAT_EYE_MODEL", None)
                cat_confidence  = getattr(_cfg, "CAT_EYE_CONFIDENCE", 0.40)
                cat_sharpness   = getattr(_cfg, "CAT_EYE_SHARPNESS_MIN", 35)
            except Exception:
                cat_model_path = None

            if cat_model_path:
                eyes_sharp = _check_cat_eyes_yolo(
                    rgb, animal_boxes,
                    model_path    = cat_model_path,
                    confidence    = cat_confidence,
                    sharpness_min = cat_sharpness,
                )
                if eyes_sharp:
                    focus_region = "eyes (cat model)"

        if not eyes_sharp and subject_boxes:
            focus_region = "subject crop"

    bucket = score_to_bucket_label(score)
    label  = "Sharp" if score >= threshold else "Blurry"

    logger.debug(f"{Path(image_path).name}: score={score} eyes={eyes_sharp} region={focus_region}")

    return {
        "score":        score,
        "eyes_sharp":   eyes_sharp,
        "bucket":       bucket,
        "label":        label,
        "focus_region": focus_region,
    }

```

---

## SOURCE: modules/detector.py

```
"""
modules/detector.py
───────────────────
YOLOv8 detection. Now also returns raw bounding boxes so the focus
detector can measure sharpness on the actual subject region.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

ANIMAL_CLASSES = {
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
}
VEHICLE_CLASSES = {
    'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat'
}
NOTABLE_OBJECT_CLASSES = {
    'backpack', 'umbrella', 'handbag', 'suitcase',
    'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'bowl',
    'banana', 'apple', 'orange', 'pizza', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'tv', 'laptop', 'cell phone', 'keyboard',
    'microwave', 'oven', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'fire hydrant', 'stop sign', 'bench', 'traffic light'
}
PERSON_CLASS = 'person'

RAW_EXTENSIONS = {
    '.arw', '.cr2', '.cr3', '.nef', '.nrw', '.orf',
    '.rw2', '.dng', '.raf', '.pef', '.srw', '.x3f', '.mrw'
}


def _human_count_label(count: int) -> str:
    if count == 0:  return "No People"
    if count == 1:  return "1 Person"
    if count <= 4:  return f"{count} People"
    return "Group"


def _prepare_source(path: str):
    """
    Return the appropriate source for YOLO.
    RAW files → decoded numpy array (YOLO uses PIL internally, can't open ARW).
    Standard images → normalized path string.
    """
    if Path(path).suffix.lower() in RAW_EXTENSIONS:
        from modules.raw_loader import load_as_rgb_numpy
        rgb = load_as_rgb_numpy(path, half_size=True)
        if rgb is None:
            logger.warning(f"Could not decode RAW for YOLO: {Path(path).name}")
            return None
        return rgb
    else:
        return Path(path).as_posix()


class ObjectDetector:

    def __init__(self, model_name: str = "yolov8x.pt",
                 device: str = "cuda:0",
                 confidence: float = 0.35):
        from ultralytics import YOLO
        logger.info(f"Loading YOLO model '{model_name}' on {device} ...")
        self.model      = YOLO(model_name)
        self.device     = device
        self.confidence = confidence
        logger.info("YOLO model ready.")

    def analyse_batch(self, image_paths: List[str]) -> List[dict | None]:
        """
        Run detection on a batch of images.

        Result dict now includes bounding boxes for use by focus detector:
            person_boxes: list of [x, y, w, h] for each detected person
            animal_boxes: list of [x, y, w, h] for each detected animal
        """
        if not image_paths:
            return []

        sources      = []
        source_index = []

        for i, path in enumerate(image_paths):
            src = _prepare_source(path)
            if src is not None:
                sources.append(src)
                source_index.append(i)
            else:
                logger.error(f"Skipping {Path(path).name} - could not prepare for YOLO")

        if not sources:
            return [None] * len(image_paths)

        try:
            results = self.model.predict(
                source  = sources,
                conf    = self.confidence,
                device  = self.device,
                verbose = False,
                stream  = False,
            )
        except Exception as e:
            logger.error(f"YOLO batch failed: {e}")
            return [None] * len(image_paths)

        output = [None] * len(image_paths)

        for result_idx, original_idx in enumerate(source_index):
            try:
                res          = results[result_idx]
                names        = res.names
                boxes        = res.boxes
                people_count = 0
                animals      = set()
                vehicles     = set()
                objects      = set()
                all_labels   = set()
                person_boxes = []
                animal_boxes = []

                for box in boxes:
                    cls_id     = int(box.cls[0])
                    class_name = names[cls_id].lower()
                    all_labels.add(class_name)

                    # xywh format: [x_centre, y_centre, width, height]
                    # Convert to [x_topleft, y_topleft, w, h] for crop operations
                    xc, yc, bw, bh = box.xywh[0].tolist()
                    x = xc - bw / 2
                    y = yc - bh / 2
                    bbox = [x, y, bw, bh]

                    if class_name == PERSON_CLASS:
                        people_count += 1
                        person_boxes.append(bbox)
                    elif class_name in ANIMAL_CLASSES:
                        animals.add(class_name.title())
                        animal_boxes.append(bbox)
                    elif class_name in VEHICLE_CLASSES:
                        vehicles.add(class_name.title())
                    elif class_name in NOTABLE_OBJECT_CLASSES:
                        objects.add(class_name.title())

                output[original_idx] = {
                    "people_count": people_count,
                    "people_label": _human_count_label(people_count),
                    "animals":      sorted(animals),
                    "vehicles":     sorted(vehicles),
                    "objects":      sorted(objects),
                    "all_labels":   sorted(all_labels),
                    # Bounding boxes for subject-aware focus detection
                    "person_boxes": person_boxes,
                    "animal_boxes": animal_boxes,
                }

            except Exception as e:
                logger.error(f"YOLO result parse error for index {original_idx}: {e}")

        return output

```

---

## SOURCE: modules/captioner.py

```
"""
modules/captioner.py
────────────────────
BLIP image captioner with conditional text prompt for more verbose output.
"""

from __future__ import annotations
import logging
from typing import List

import torch
from modules.raw_loader import load_any_as_pil

logger = logging.getLogger(__name__)

# Conditional text prefix - BLIP continues from this, producing richer detail
CAPTION_PREFIX = "A detailed photograph showing"


class ImageCaptioner:

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-large",
                 device: str = "cuda:0"):
        from transformers import BlipProcessor, BlipForConditionalGeneration

        logger.info(f"Loading BLIP captioner '{model_name}' on {device} ...")
        self.device    = device
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model     = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32
        ).to(device)
        self.model.eval()
        logger.info("BLIP captioner ready.")

    @torch.inference_mode()
    def caption_batch(self, image_paths: List[str],
                      max_new_tokens: int = 120) -> List[str | None]:
        """
        Generate detailed captions for a batch of images.
        Uses a conditional text prompt to steer BLIP toward richer descriptions.
        """
        captions = []

        for path in image_paths:
            try:
                pil_img = load_any_as_pil(path)
                if pil_img is None:
                    logger.warning(f"Caption skipped - could not read: {path}")
                    captions.append(None)
                    continue

                pil_img.thumbnail((512, 512))

                inputs = self.processor(
                    images = pil_img,
                    text   = CAPTION_PREFIX,   # conditional prompt for richer output
                    return_tensors = "pt",
                ).to(self.device,
                     torch.float16 if "cuda" in self.device else torch.float32)

                out = self.model.generate(
                    **inputs,
                    max_new_tokens = max_new_tokens,   # was 60, now 120
                    num_beams      = 5,                # was 3
                    repetition_penalty = 1.3,          # avoid repeating phrases
                    length_penalty     = 1.2,          # encourage longer output
                )

                # Decode and strip the prefix we injected so the stored
                # caption reads naturally
                full    = self.processor.decode(out[0], skip_special_tokens=True).strip()
                caption = full
                if full.lower().startswith(CAPTION_PREFIX.lower()):
                    caption = full[len(CAPTION_PREFIX):].strip().lstrip(",").strip()

                if caption:
                    caption = caption[0].upper() + caption[1:]

                captions.append(caption)

            except Exception as e:
                logger.error(f"Caption failed for {path}: {e}")
                captions.append(None)

        return captions

```

---

## SOURCE: modules/classifier.py

```
"""
modules/classifier.py
─────────────────────
Two-part image classification:

Part A - CLIP zero-shot (GPU):
  Identifies specific animal types when YOLO detects animals.
  Cat:  Tabby, Tuxedo, Calico, Black, White, Orange/Ginger, Grey, Tortoiseshell,
        Siamese, Persian, Bengal, Maine Coon, Ragdoll, British Shorthair...
  Dog:  Golden Retriever, German Shepherd, Husky, Labrador, Border Collie, Corgi...
  Bird: Eagle, Owl, Parrot, Flamingo, Peacock, Hummingbird, Robin...
  Horse: Black, White, Brown/Chestnut, Grey, Palomino, Pinto...

Part B - Numpy/HSV analysis (CPU, no model):
  Dominant colors  - top 3 chromatic colors + black/white if dominant
  Color mood       - Warm Tones / Cool Tones / Neutral Tones
  Saturation       - Vibrant Colors / Moderate Saturation / Muted Tones / Monochrome
  Exposure         - High Key / Bright / Normal / Dark / Low Key
"""

from __future__ import annotations
import logging
from typing import List

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── CLIP label sets ───────────────────────────────────────────────────────────
# Phrased as "a photo of X" - CLIP performs best with this prefix.

CAT_LABELS = {
    "Tabby Cat":            "a photo of a tabby cat with striped markings",
    "Tuxedo Cat":           "a photo of a tuxedo cat with black and white fur",
    "Calico Cat":           "a photo of a calico cat with orange black and white patches",
    "Tortoiseshell Cat":    "a photo of a tortoiseshell cat with mottled brown and black fur",
    "Black Cat":            "a photo of a solid black cat",
    "White Cat":            "a photo of a solid white cat",
    "Grey Cat":             "a photo of a grey or silver cat",
    "Orange Cat":           "a photo of an orange or ginger cat",
    "Siamese Cat":          "a photo of a Siamese cat with light body and dark face and paws",
    "Persian Cat":          "a photo of a Persian cat with long fluffy fur and flat face",
    "Bengal Cat":           "a photo of a Bengal cat with spotted or marbled pattern",
    "Maine Coon Cat":       "a photo of a Maine Coon cat with large size and tufted ears",
    "Ragdoll Cat":          "a photo of a Ragdoll cat with blue eyes and colorpoint markings",
    "British Shorthair Cat":"a photo of a British Shorthair cat with round face",
    "Scottish Fold Cat":    "a photo of a Scottish Fold cat with folded ears",
    "Spotted Cat":          "a photo of a spotted cat",
    "Striped Cat":          "a photo of a striped or banded cat",
}

DOG_LABELS = {
    "Golden Retriever":     "a photo of a Golden Retriever dog with golden fur",
    "Labrador Retriever":   "a photo of a Labrador Retriever dog",
    "German Shepherd":      "a photo of a German Shepherd dog",
    "Siberian Husky":       "a photo of a Siberian Husky dog with blue eyes",
    "Bulldog":              "a photo of a Bulldog with wrinkled face",
    "Poodle":               "a photo of a Poodle dog with curly fur",
    "Beagle":               "a photo of a Beagle dog",
    "Yorkshire Terrier":    "a photo of a Yorkshire Terrier small dog",
    "Chihuahua":            "a photo of a Chihuahua small dog",
    "Border Collie":        "a photo of a Border Collie dog",
    "Dachshund":            "a photo of a Dachshund sausage dog",
    "Dalmatian":            "a photo of a Dalmatian dog with black spots",
    "Rottweiler":           "a photo of a Rottweiler dog",
    "Boxer":                "a photo of a Boxer dog",
    "Corgi":                "a photo of a Corgi dog with short legs",
    "Doberman":             "a photo of a Doberman dog",
    "Great Dane":           "a photo of a Great Dane large dog",
    "Cocker Spaniel":       "a photo of a Cocker Spaniel dog",
    "Shih Tzu":             "a photo of a Shih Tzu dog",
    "Australian Shepherd":  "a photo of an Australian Shepherd dog",
    "Black Dog":            "a photo of a solid black dog",
    "White Dog":            "a photo of a solid white dog",
    "Brown Dog":            "a photo of a brown dog",
    "Spotted Dog":          "a photo of a spotted or patched dog",
}

BIRD_LABELS = {
    "Eagle":                "a photo of an eagle bird of prey",
    "Owl":                  "a photo of an owl bird",
    "Parrot":               "a photo of a colorful parrot",
    "Flamingo":             "a photo of a pink flamingo",
    "Peacock":              "a photo of a peacock with tail feathers",
    "Hummingbird":          "a photo of a tiny hummingbird",
    "Hawk":                 "a photo of a hawk bird of prey",
    "Robin":                "a photo of a robin with red breast",
    "Bluebird":             "a photo of a bluebird",
    "Cardinal":             "a photo of a red cardinal bird",
    "Pelican":              "a photo of a pelican",
    "Penguin":              "a photo of a penguin",
    "Swan":                 "a photo of a white swan",
    "Duck":                 "a photo of a duck",
    "Seagull":              "a photo of a seagull",
    "Crow":                 "a photo of a black crow or raven",
}

HORSE_LABELS = {
    "Black Horse":          "a photo of a solid black horse",
    "White Horse":          "a photo of a white or grey horse",
    "Chestnut Horse":       "a photo of a chestnut or bay brown horse",
    "Palomino Horse":       "a photo of a palomino horse with golden coat",
    "Pinto Horse":          "a photo of a pinto or paint horse with patches",
    "Appaloosa Horse":      "a photo of an Appaloosa horse with spotted coat",
    "Grey Horse":           "a photo of a dapple grey horse",
}

ANIMAL_LABEL_MAP = {
    "cat":   CAT_LABELS,
    "dog":   DOG_LABELS,
    "bird":  BIRD_LABELS,
    "horse": HORSE_LABELS,
}

# Confidence threshold for CLIP - below this we won't add the keyword
CLIP_THRESHOLD = 0.18


# ── Color / exposure analysis constants ──────────────────────────────────────

# Hue bins in OpenCV HSV space (hue 0-179, i.e. degrees/2)
HUE_RANGES = [
    ("Red",    [(0, 10), (170, 180)]),
    ("Orange", [(10, 20)]),
    ("Yellow", [(20, 35)]),
    ("Green",  [(35, 75)]),
    ("Teal",   [(75, 95)]),
    ("Blue",   [(95, 130)]),
    ("Purple", [(130, 155)]),
    ("Pink",   [(155, 170)]),
]

EXPOSURE_LABELS = [
    (215, "High Key"),
    (175, "Bright"),
    (120, "Normal Exposure"),
    (75,  "Dark"),
    (0,   "Low Key"),
]

SATURATION_LABELS = [
    (160, "Vibrant Colors"),
    (80,  "Moderate Saturation"),
    (30,  "Muted Tones"),
    (0,   "Monochrome"),
]


# ─────────────────────────────────────────────────────────────────────────────
#  Part A - CLIP animal type classifier
# ─────────────────────────────────────────────────────────────────────────────

class ImageClassifier:

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14",
                 device: str = "cuda:0"):
        from transformers import CLIPProcessor, CLIPModel
        import torch

        logger.info(f"Loading CLIP model '{model_name}' on {device} ...")
        self.device    = device
        self.torch     = torch
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model     = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32
        ).to(device)
        self.model.eval()
        logger.info("CLIP classifier ready.")

    @property
    def _th(self):
        return self.torch.float16 if "cuda" in self.device else self.torch.float32

    def _classify(self, pil_image: Image.Image,
                  label_dict: dict,
                  top_n: int = 2,
                  threshold: float = CLIP_THRESHOLD) -> List[str]:
        """
        Run zero-shot CLIP classification against a label dict.
        Returns list of matched keyword names (not the full CLIP prompts).
        """
        names   = list(label_dict.keys())
        prompts = list(label_dict.values())

        try:
            inputs = self.processor(
                text   = prompts,
                images = pil_image,
                return_tensors = "pt",
                padding        = True,
            ).to(self.device)

            with self.torch.inference_mode():
                outputs = self.model(**inputs)
                probs   = outputs.logits_per_image.softmax(dim=-1)[0].cpu().float()

            scored = sorted(zip(names, probs.tolist()), key=lambda x: -x[1])

            results = []
            for name, prob in scored[:top_n]:
                if prob >= threshold:
                    results.append(name)

            return results

        except Exception as e:
            logger.error(f"CLIP classification failed: {e}")
            return []

    def classify_animals(self, pil_image: Image.Image,
                         detected_animals: List[str]) -> dict[str, List[str]]:
        """
        For each detected animal type, run CLIP to identify specific type/breed.
        Returns dict: { "Cat": ["Tabby Cat", ...], "Dog": ["Golden Retriever"], ... }
        """
        results = {}
        for animal in detected_animals:
            key = animal.lower()
            if key in ANIMAL_LABEL_MAP:
                matches = self._classify(pil_image, ANIMAL_LABEL_MAP[key],
                                         top_n=2, threshold=CLIP_THRESHOLD)
                if matches:
                    results[animal] = matches

        return results


# ─────────────────────────────────────────────────────────────────────────────
#  Part B - Numpy/HSV color and exposure analysis (no model, very fast)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_colors_and_exposure(pil_image: Image.Image) -> dict:
    """
    Fast numpy analysis of:
      - Dominant chromatic colors (top 3)
      - Achromatic content (Black, White, Grey)
      - Color mood (Warm Tones / Cool Tones / Neutral Tones)
      - Saturation character
      - Exposure / brightness

    Returns a dict ready for keyword writing.
    """
    # Work on a small version for speed
    img  = pil_image.resize((200, 200)).convert("RGB")
    arr  = np.array(img)

    # ── Exposure ─────────────────────────────────────────────────────────────
    gray     = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mean_lum = float(np.mean(gray))
    exposure = "Normal Exposure"
    for threshold, label in EXPOSURE_LABELS:
        if mean_lum >= threshold:
            exposure = label
            break

    # ── HSV colour analysis ───────────────────────────────────────────────────
    hsv    = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h      = hsv[:, :, 0].flatten()   # 0-179
    s      = hsv[:, :, 1].flatten()   # 0-255
    v      = hsv[:, :, 2].flatten()   # 0-255
    n_px   = len(h)

    mean_s = float(np.mean(s))
    saturation = "Monochrome"
    for threshold, label in SATURATION_LABELS:
        if mean_s >= threshold:
            saturation = label
            break

    # Separate chromatic (s>50) and achromatic pixels
    chromatic_mask = s > 50
    h_chrom        = h[chromatic_mask]
    chrom_count    = len(h_chrom)

    dominant_colors = []

    if chrom_count > n_px * 0.08:   # at least 8% chromatic content
        # Count pixels per hue range
        hue_counts = {}
        for color_name, ranges in HUE_RANGES:
            count = sum(
                int(np.sum((h_chrom >= lo) & (h_chrom < hi)))
                for lo, hi in ranges
            )
            hue_counts[color_name] = count

        # Top chromatic colors (≥15% of chromatic pixels)
        for color_name, count in sorted(hue_counts.items(), key=lambda x: -x[1]):
            if count / chrom_count >= 0.15 and len(dominant_colors) < 3:
                dominant_colors.append(color_name)

        # Color mood: compare warm vs cool pixel counts
        warm_count = sum(hue_counts.get(c, 0) for c in ("Red", "Orange", "Yellow", "Pink"))
        cool_count = sum(hue_counts.get(c, 0) for c in ("Green", "Teal", "Blue", "Purple"))

        if warm_count > cool_count * 1.6:
            color_mood = "Warm Tones"
        elif cool_count > warm_count * 1.6:
            color_mood = "Cool Tones"
        else:
            color_mood = "Neutral Tones"
    else:
        color_mood = "Neutral Tones"

    # Achromatic: black and white based on value channel
    black_ratio = float(np.sum(v < 55) / n_px)
    white_ratio = float(np.sum(v > 210) / n_px)
    grey_ratio  = float(np.sum((v >= 55) & (v <= 210) & ~chromatic_mask) / n_px)

    if black_ratio > 0.25:
        dominant_colors.append("Black")
    if white_ratio > 0.25:
        dominant_colors.append("White")
    if grey_ratio > 0.35 and "Grey" not in dominant_colors:
        dominant_colors.append("Grey")

    if not dominant_colors:
        dominant_colors.append("Neutral")

    # Deduplicate, keep max 4
    seen = set()
    dominant_colors = [c for c in dominant_colors if not (c in seen or seen.add(c))][:4]

    return {
        "exposure":        exposure,
        "saturation":      saturation,
        "color_mood":      color_mood,
        "dominant_colors": dominant_colors,
    }

```

---

## SOURCE: modules/metadata.py

```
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
    Return True only when BOTH conditions are met:
      1. The "AI Processed" keyword is present  (keywords were written)
      2. XMP:Rating is set to a non-zero value  (star rating was written)

    Requiring both means a partial previous run (keywords but no rating,
    or neither) will be re-processed rather than skipped. Re-processing
    is safe because every write operation is idempotent:
      - Keywords use +=  (ExifTool skips duplicates automatically)
      - Caption only writes if the field is currently empty
      - Rating only writes if currently 0 or absent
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

        # Only require the AI Processed marker - rating may legitimately
        # be absent (score 0-29 range left unrated intentionally).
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

    # ── People / objects / vehicles ───────────────────────────────────────────
    detection = analysis.get("detection")
    if detection:
        add("People", detection["people_label"])
        for vehicle in detection["vehicles"]: add("Vehicles", vehicle)
        for obj     in detection["objects"]:  add("Objects",  obj)

        # Base animal keywords (YOLO type - always written)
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
        # Dominant colors  - AI Tags|Colors|Blue
        for color in ce.get("dominant_colors", []):
            add("Colors", color)

        # Color mood       - AI Tags|Colors|Warm Tones
        mood = ce.get("color_mood")
        if mood:
            add("Colors", mood)

        # Saturation       - AI Tags|Saturation|Vibrant Colors
        sat = ce.get("saturation")
        if sat:
            add("Saturation", sat)

        # Exposure         - AI Tags|Exposure|Bright
        exp = ce.get("exposure")
        if exp:
            add("Exposure", exp)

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
        # ── Star rating (XMP:Rating 1-5) ──────────────────────────────────
        # Native Bridge / Lightroom star field - shows in Filter panel immediately.
        # We only write it if the image has no existing rating (0 or absent)
        # so we never overwrite ratings the user has already set manually.
        from modules.focus import compute_star_rating
        stars = compute_star_rating(focus, detection)

        # stars == 0 means "leave unrated - user decides"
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

        # ── Focus bucket keyword ───────────────────────────────────────────
        # e.g. AI Tags|Focus Score|75-89 (Sharp)
        bucket = focus.get("bucket", "")
        if bucket:
            cmd += [f"-XMP:Subject+=Focus Score|{bucket}"]
            cmd += [f"-IPTC:Keywords+=Focus Score|{bucket}"]
            cmd += [f"-XMP:HierarchicalSubject+=AI Tags|Focus Score|{bucket}"]

        # Numeric score + region stored for reference
        score  = focus.get("score", "")
        eyes   = focus.get("eyes_sharp", "")
        region = focus.get("focus_region", "")
        cmd += [f"-XMP:Instructions=FocusScore:{score} Eyes:{eyes} Region:{region}"]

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

```

---

## SOURCE: modules/pipeline.py

```
"""
modules/pipeline.py
───────────────────
Processing order:
  Phase 1 - YOLO detection      (GPU, batched)
  Phase 2 - Subject-aware focus (CPU, uses YOLO boxes)
  Phase 3 - CLIP classification (GPU, per animal type + color/exposure)
  Phase 4 - BLIP captioning     (GPU, batched)

Each phase has its own exception handling so a failure in one phase
is logged with a full traceback and that image gets a safe fallback
value rather than crashing the entire run.
"""

from __future__ import annotations
import logging
import traceback
from pathlib import Path
from typing import Callable, Iterator, List

logger = logging.getLogger(__name__)


class AnalysisPipeline:

    def __init__(self, cfg):
        self.cfg        = cfg
        self.detector   = None
        self.captioner  = None
        self.classifier = None
        self._stop_event = None

    def load_models(self, progress_cb: Callable[[str], None] | None = None):
        def notify(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        from modules.detector   import ObjectDetector
        from modules.captioner  import ImageCaptioner
        from modules.classifier import ImageClassifier

        device = self.cfg.GPU_DEVICE if self.cfg.GPU_ENABLED else "cpu"

        notify("Loading YOLOv8 detection model...")
        self.detector = ObjectDetector(
            model_name = self.cfg.YOLO_MODEL,
            device     = device,
            confidence = self.cfg.YOLO_CONFIDENCE,
        )

        notify("Loading CLIP classification model...")
        self.classifier = ImageClassifier(
            model_name = self.cfg.CLIP_MODEL,
            device     = device,
        )

        notify("Loading BLIP captioning model...")
        self.captioner = ImageCaptioner(
            model_name = self.cfg.BLIP_MODEL,
            device     = device,
        )

        notify("Loading MediaPipe Face Mesh...")
        from modules.focus import _load_face_mesh
        mesh_ok = _load_face_mesh()
        if not mesh_ok:
            notify("  MediaPipe unavailable - install mediapipe. Eye detection disabled.")

        notify("Models ready ✓")

    def set_stop_event(self, event):
        self._stop_event = event

    def run(self, image_paths: List[str],
            callback: Callable[[str, dict, int, int], None] | None = None
            ) -> Iterator[tuple[str, dict]]:

        total      = len(image_paths)
        batch_size = self.cfg.BATCH_SIZE

        # ── Phase 1: YOLO detection (GPU, batched) ────────────────────────────
        logger.info(f"Phase 1/4 - Object detection ({total} images) ...")
        all_detections: dict = {}

        for batch_start in range(0, total, batch_size):
            if self._stop_requested(): return
            batch = image_paths[batch_start : batch_start + batch_size]
            try:
                dets = (self.detector.analyse_batch(batch)
                        if self.detector else [None] * len(batch))
                # Pair results back to paths safely - never unpack the items,
                # just index into the list positionally
                for idx_in_batch in range(len(batch)):
                    path = batch[idx_in_batch]
                    det  = dets[idx_in_batch] if idx_in_batch < len(dets) else None
                    all_detections[path] = det
            except Exception:
                tb = traceback.format_exc()
                logger.error(f"Phase 1 batch failed:\n{tb}")
                for path in batch:
                    all_detections[path] = None

        # ── Phase 2: Subject-aware focus (CPU) ────────────────────────────────
        logger.info(f"Phase 2/4 - Focus detection ({total} images) ...")
        from modules.focus import detect_focus
        all_focus: dict = {}

        for path in image_paths:
            if self._stop_requested(): return
            try:
                all_focus[path] = detect_focus(
                    path,
                    detection_result = all_detections.get(path),
                    threshold        = self.cfg.FOCUS_THRESHOLD,
                )
            except Exception:
                tb = traceback.format_exc()
                logger.error(f"Phase 2 focus failed for {Path(path).name}:\n{tb}")
                all_focus[path] = None

        # ── Phase 3: CLIP + color analysis (GPU + CPU) ────────────────────────
        logger.info(f"Phase 3/4 - CLIP classification + color analysis ...")
        from modules.classifier import analyze_colors_and_exposure
        from modules.raw_loader import load_any_as_pil
        all_classification: dict = {}

        for path in image_paths:
            if self._stop_requested(): return
            try:
                det     = all_detections.get(path) or {}
                animals = det.get("animals", []) if isinstance(det, dict) else []
                pil_img = load_any_as_pil(path)

                animal_types   = {}
                color_exposure = {}

                if pil_img is not None:
                    if animals and self.classifier:
                        try:
                            animal_types = self.classifier.classify_animals(pil_img, animals)
                        except Exception:
                            tb = traceback.format_exc()
                            logger.error(f"CLIP failed for {Path(path).name}:\n{tb}")

                    try:
                        color_exposure = analyze_colors_and_exposure(pil_img)
                    except Exception:
                        tb = traceback.format_exc()
                        logger.error(f"Color analysis failed for {Path(path).name}:\n{tb}")

                all_classification[path] = {
                    "animal_types":   animal_types,
                    "color_exposure": color_exposure,
                }

            except Exception:
                tb = traceback.format_exc()
                logger.error(f"Phase 3 failed for {Path(path).name}:\n{tb}")
                all_classification[path] = {}

        # ── Phase 4: BLIP captioning (GPU, batched) ───────────────────────────
        logger.info(f"Phase 4/4 - Captioning (batches of {batch_size}) ...")
        img_index = 0

        for batch_start in range(0, total, batch_size):
            if self._stop_requested(): return

            batch = image_paths[batch_start : batch_start + batch_size]

            try:
                cap_results = (self.captioner.caption_batch(batch)
                               if self.captioner else [None] * len(batch))
            except Exception:
                tb = traceback.format_exc()
                logger.error(f"Phase 4 caption batch failed:\n{tb}")
                cap_results = [None] * len(batch)

            for pos_in_batch in range(len(batch)):
                path    = batch[pos_in_batch]
                caption = None
                try:
                    caption = cap_results[pos_in_batch]
                except (IndexError, TypeError):
                    pass

                analysis = {
                    "focus":          all_focus.get(path),
                    "detection":      all_detections.get(path),
                    "classification": all_classification.get(path, {}),
                    "caption":        caption,
                }

                try:
                    if callback:
                        callback(path, analysis, img_index + 1, total)
                except Exception:
                    pass   # never let a UI callback crash the pipeline

                yield path, analysis
                img_index += 1

        if self.cfg.GPU_ENABLED:
            import torch
            torch.cuda.empty_cache()

    def _stop_requested(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

```

---

## SOURCE: modules/quality.py (unused - kept for reference)

```
"""
modules/quality.py
──────────────────
Perceptual image quality assessment using two complementary models:

  MUSIQ (Multi-Scale Image Quality Transformer - Google, 2021)
  ─────────────────────────────────────────────────────────────
  A transformer trained on millions of human quality ratings (MOS scores).
  It understands blur, noise, compression, exposure, and composition
  as a human would - NOT as an edge-density algorithm.
  Output: 0-100  (higher = better perceptual quality)

  Typical real-world ranges on photographs:
    75-100  Excellent - stock-worthy, technically clean
    55-74   Good - keeper quality
    35-54   Acceptable - usable with caveats
    15-34   Poor - visible blur, noise, or exposure problems
    0-14    Bad - severely degraded

  MediaPipe Face Mesh - eye landmark detection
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
    Score a PIL image with MUSIQ. Returns 0-100 or None on failure.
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
        # pyiqa MUSIQ outputs roughly in 0-100 range (MOS scale)
        return round(max(0.0, min(100.0, val)), 1)
    except Exception as e:
        logger.error(f"MUSIQ scoring failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  MediaPipe Face Mesh - eye region extraction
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
        return None   # facing away - don't reward with high focus score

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

```

---

## SOURCE: label_helper.py

```
"""
label_helper.py - Cat Eye Labelling Helper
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
      _DSC1234_cat0.txt   (YOLO format bounding box - rough eye guess)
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
# You will correct these in Roboflow - this is just a starting point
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
    print(f"Stars:      {min_stars}-{max_stars}")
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
    print("Loading YOLO model...")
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

        # ── Run YOLO - detect cats ────────────────────────────────────────────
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
            print(f"  - No cat detected, skipping")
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
                print(f"  - Cat crop too small ({crop_w}×{crop_h}), skipping")
                continue

            # ── Save cropped JPEG ─────────────────────────────────────────────
            out_name  = f"{name}_cat{ci}"
            img_out   = IMAGES_DIR / f"{out_name}.jpg"
            pil_crop  = Image.fromarray(crop_rgb)
            pil_crop.save(str(img_out), "JPEG", quality=92)

            # ── Save YOLO label (.txt) with rough eye-region guess ────────────
            # Format: class_id cx cy w h  (all normalised 0-1 relative to crop)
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

```

---

## SOURCE: convert_labels.py

```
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

```

---

## SOURCE: train_cat_eyes.py

```
"""
train_cat_eyes.py - Train YOLOv8 cat eye detector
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

    # Start from YOLOv8 nano - fast to train, small, accurate enough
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
        # Augmentation - important for generalising to varied lighting/angles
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
        print("  3. Restart PhotoTagger - cat eyes will now get 3-star ratings")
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

```

---

## SOURCE: requirements.txt

```
# PhotoTagger - Python Dependencies
# Install with:  pip install -r requirements.txt
#
# PyTorch must be installed FIRST with CUDA support:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# (cu121 = CUDA 12.1 - matches RTX 3090 drivers; adjust if needed)

# ── Core AI / CV ──────────────────────────────────────────────────────────────
ultralytics>=8.2.0          # YOLOv8 - object & animal detection
transformers>=4.40.0        # HuggingFace - BLIP captioning model
accelerate>=0.29.0          # HuggingFace accelerator (speeds up model load)
Pillow>=10.0.0              # Image loading for BLIP

# ── Computer Vision ───────────────────────────────────────────────────────────
opencv-python>=4.9.0        # Focus / sharpness detection (Laplacian)

# ── RAW file support ──────────────────────────────────────────────────────────
rawpy>=0.18.0               # Decode CR2/CR3/NEF/ARW/etc for focus analysis
imageio>=2.34.0             # rawpy dependency

# ── System / utilities ────────────────────────────────────────────────────────
psutil>=5.9.0               # Process priority management

# ── Notes ─────────────────────────────────────────────────────────────────────
# ExifTool is NOT a Python package - download the Windows binary from:
#   https://exiftool.org
# Place exiftool.exe in your PATH or in PhotoTagger/tools/exiftool.exe

# ── Bridge extension server ─────────────────────────────────────────────────
flask>=3.0.0             # Local REST API server for the Bridge CEP panel
flask-cors>=4.0.0        # Allow cross-origin requests from CEP's HTML context

# ── Image Quality Assessment ──────────────────────────────────────────────────
pyiqa>=0.1.10            # IQA model zoo - provides MUSIQ, CLIP-IQA, NIQE etc.
mediapipe>=0.10.0        # Google Face Mesh - precise eye landmark detection

```

---

## SOURCE: extension/CSXS/manifest.xml

```
<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<ExtensionManifest
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
  ExtensionBundleId="com.phototagger.bridge"
  ExtensionBundleVersion="1.0.0"
  Version="8.0">

  <ExtensionList>
    <Extension Id="com.phototagger.bridge.panel" Version="1.0.0"/>
  </ExtensionList>

  <ExecutionEnvironment>
    <HostList>
      <!-- KBRG = Adobe Bridge. [12.0,99.9] covers Bridge 2022 through future versions -->
      <Host Name="KBRG" Version="[12.0,99.9]"/>
    </HostList>
    <LocaleList>
      <Locale Code="All"/>
    </LocaleList>
    <RequiredRuntimeList>
      <RequiredRuntime Name="CSXS" Version="11.0"/>
    </RequiredRuntimeList>
  </ExecutionEnvironment>

  <DispatchInfoList>
    <Extension Id="com.phototagger.bridge.panel">
      <DispatchInfo>
        <Resources>
          <MainPath>./index.html</MainPath>
          <ScriptPath>./jsx/bridge.jsx</ScriptPath>
          <CEFCommandLine>
            <!-- Allow Node.js APIs (child_process, fs, path) so we can launch Python -->
            <Parameter>--allow-file-access-from-files</Parameter>
            <Parameter>--enable-nodejs</Parameter>
          </CEFCommandLine>
        </Resources>
        <Lifecycle>
          <AutoVisible>true</AutoVisible>
        </Lifecycle>
        <UI>
          <Type>Panel</Type>
          <Menu>
            <MenuItem>PhotoTagger AI</MenuItem>
          </Menu>
          <Geometry>
            <Size>
              <Height>640</Height>
              <Width>340</Width>
            </Size>
            <MinSize>
              <Height>400</Height>
              <Width>280</Width>
            </MinSize>
          </Geometry>
          <Icons>
            <Icon Type="Normal">./icons/icon_16.png</Icon>
          </Icons>
        </UI>
      </DispatchInfo>
    </Extension>
  </DispatchInfoList>

</ExtensionManifest>

```

---

## SOURCE: extension/index.html

```
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PhotoTagger AI</title>
  <link rel="stylesheet" href="css/style.css">
</head>
<body>

  <!-- Header -->
  <div class="header">
    <div class="header-title">
      <span class="icon">📷</span>
      <div>
        <div class="title">PhotoTagger <span class="title-ai">AI</span></div>
        <div class="subtitle">Focus · People · Animals · Scene</div>
      </div>
    </div>
    <div id="serverBadge" class="badge badge-offline">Server offline</div>
  </div>

  <!-- Folder row -->
  <div class="section">
    <div class="row">
      <input type="text" id="folderInput" class="folder-input" placeholder="Folder path..." readonly>
      <button class="btn btn-sm" id="btnFromBridge" title="Use current Bridge folder">↺ Bridge</button>
    </div>
  </div>

  <!-- Options -->
  <div class="section options-row">
    <label class="chk"><input type="checkbox" id="chkSkip" checked> Skip already tagged</label>
    <label class="chk"><input type="checkbox" id="chkCaption" checked> Write caption</label>
    <label class="chk"><input type="checkbox" id="chkSubfolders" checked> Subfolders</label>
  </div>

  <!-- Stats -->
  <div class="stats-grid">
    <div class="stat"><div class="stat-val" id="statFound">-</div><div class="stat-lbl">Found</div></div>
    <div class="stat"><div class="stat-val" id="statProcessed">-</div><div class="stat-lbl">Processed</div></div>
    <div class="stat"><div class="stat-val" id="statTagged">-</div><div class="stat-lbl">Tagged</div></div>
    <div class="stat"><div class="stat-val" id="statErrors">-</div><div class="stat-lbl">Errors</div></div>
    <div class="stat"><div class="stat-val" id="statSkipped">-</div><div class="stat-lbl">Skipped</div></div>
    <div class="stat"><div class="stat-val" id="statElapsed">-</div><div class="stat-lbl">Elapsed</div></div>
  </div>

  <!-- Progress -->
  <div class="section">
    <div class="progress-bar-wrap">
      <div class="progress-bar" id="progressBar" style="width:0%"></div>
    </div>
    <div class="current-file" id="currentFile"></div>
  </div>

  <!-- Log -->
  <div class="log-header">Activity Log</div>
  <div class="log" id="log"></div>

  <!-- Buttons -->
  <div class="btn-row">
    <button class="btn btn-primary" id="btnStart" disabled>▶ Tag Folder</button>
    <button class="btn btn-danger"  id="btnStop"  disabled>■ Stop</button>
    <button class="btn btn-sm"      id="btnRefresh" title="Tell Bridge to reload metadata">↻ Refresh Bridge</button>
  </div>

  <!-- Model status footer -->
  <div class="footer" id="modelStatus">Loading models...</div>

  <script src="js/CSInterface.js"></script>
  <script src="js/main.js"></script>
</body>
</html>

```

---

## SOURCE: extension/css/style.css

```
/* PhotoTagger Bridge Panel - matches Bridge dark UI */

* { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:      #1f1f1f;
  --bg2:     #2d2d2d;
  --bg3:     #383838;
  --accent:  #7c6af7;
  --accent2: #a89cf7;
  --success: #50fa7b;
  --warning: #f1fa8c;
  --error:   #ff5555;
  --fg:      #d4d4d4;
  --fg-dim:  #888;
  --border:  #444;
  --font:    "Segoe UI", system-ui, sans-serif;
  --mono:    "Consolas", "Courier New", monospace;
}

body {
  background: var(--bg);
  color: var(--fg);
  font-family: var(--font);
  font-size: 11px;
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

/* ── Header ─────────────────────────────────────────────────────────── */
.header {
  background: var(--bg2);
  padding: 8px 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.header-title { display: flex; align-items: center; gap: 8px; }
.icon { font-size: 20px; }
.title { font-size: 14px; font-weight: 600; color: var(--fg); }
.title-ai { color: var(--accent); }
.subtitle { font-size: 9px; color: var(--fg-dim); margin-top: 1px; }

/* ── Badges ─────────────────────────────────────────────────────────── */
.badge {
  font-size: 9px;
  padding: 2px 7px;
  border-radius: 10px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}
.badge-online  { background: #1a3a24; color: var(--success); }
.badge-loading { background: #3a3010; color: var(--warning); }
.badge-offline { background: #3a1010; color: var(--error); }

/* ── Sections ────────────────────────────────────────────────────────── */
.section {
  padding: 6px 10px;
  flex-shrink: 0;
}

/* ── Folder row ─────────────────────────────────────────────────────── */
.row { display: flex; gap: 5px; align-items: center; }
.folder-input {
  flex: 1;
  background: var(--bg3);
  border: 1px solid var(--border);
  color: var(--fg);
  font-family: var(--mono);
  font-size: 10px;
  padding: 4px 6px;
  border-radius: 3px;
  outline: none;
  min-width: 0;
}
.folder-input:focus { border-color: var(--accent); }

/* ── Options ────────────────────────────────────────────────────────── */
.options-row {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  padding-top: 4px;
  padding-bottom: 4px;
}
.chk {
  display: flex;
  align-items: center;
  gap: 4px;
  cursor: pointer;
  color: var(--fg-dim);
  font-size: 10px;
  user-select: none;
}
.chk input { accent-color: var(--accent); cursor: pointer; }

/* ── Stats grid ─────────────────────────────────────────────────────── */
.stats-grid {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  background: var(--bg2);
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.stat {
  text-align: center;
  padding: 5px 2px;
  border-right: 1px solid var(--border);
}
.stat:last-child { border-right: none; }
.stat-val { font-size: 14px; font-weight: 700; color: var(--accent); }
.stat-lbl { font-size: 8px; color: var(--fg-dim); margin-top: 1px; text-transform: uppercase; }

/* ── Progress ────────────────────────────────────────────────────────── */
.progress-bar-wrap {
  background: var(--bg3);
  border-radius: 3px;
  height: 6px;
  overflow: hidden;
}
.progress-bar {
  height: 100%;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  border-radius: 3px;
  transition: width 0.4s ease;
}
.current-file {
  font-family: var(--mono);
  font-size: 9px;
  color: var(--fg-dim);
  margin-top: 3px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  height: 13px;
}

/* ── Log ─────────────────────────────────────────────────────────────── */
.log-header {
  font-size: 9px;
  color: var(--fg-dim);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  padding: 4px 10px 2px;
  flex-shrink: 0;
}
.log {
  flex: 1;
  overflow-y: auto;
  padding: 4px 10px;
  font-family: var(--mono);
  font-size: 10px;
  line-height: 1.5;
  background: var(--bg);
  min-height: 0;
}
.log::-webkit-scrollbar { width: 4px; }
.log::-webkit-scrollbar-track { background: var(--bg); }
.log::-webkit-scrollbar-thumb { background: var(--bg3); border-radius: 2px; }

.log-line { padding: 0; }
.log-time  { color: var(--fg-dim); margin-right: 6px; }
.level-success { color: var(--success); }
.level-warning { color: var(--warning); }
.level-error   { color: var(--error); }
.level-dim     { color: var(--fg-dim); }
.level-info    { color: var(--fg); }

/* ── Buttons ─────────────────────────────────────────────────────────── */
.btn-row {
  display: flex;
  gap: 6px;
  padding: 7px 10px;
  border-top: 1px solid var(--border);
  flex-shrink: 0;
  background: var(--bg2);
}
.btn {
  border: none;
  border-radius: 3px;
  cursor: pointer;
  font-family: var(--font);
  font-size: 10px;
  padding: 5px 12px;
  transition: opacity 0.15s;
}
.btn:disabled { opacity: 0.35; cursor: not-allowed; }
.btn-primary  { background: var(--accent); color: #fff; font-weight: 600; flex: 1; }
.btn-primary:not(:disabled):hover { background: var(--accent2); }
.btn-danger   { background: #7a2020; color: #ffaaaa; }
.btn-danger:not(:disabled):hover { background: #992525; }
.btn-sm       { background: var(--bg3); color: var(--fg-dim); padding: 5px 8px; }
.btn-sm:not(:disabled):hover { background: var(--border); color: var(--fg); }

/* ── Footer ──────────────────────────────────────────────────────────── */
.footer {
  font-size: 9px;
  color: var(--fg-dim);
  text-align: center;
  padding: 3px 10px 4px;
  background: var(--bg2);
  border-top: 1px solid var(--border);
  flex-shrink: 0;
}

```

---

## SOURCE: extension/js/main.js

```
/**
 * main.js - PhotoTagger Bridge Panel Logic
 * ─────────────────────────────────────────
 * Communicates with the local Python Flask server on localhost:7842.
 * Uses CSInterface to talk to Bridge via ExtendScript.
 */

const API      = "http://127.0.0.1:7842";
const POLL_MS  = 1200;   // status poll interval

let cs;              // CSInterface instance
let pollTimer;       // setInterval handle
let lastLogLen = 0;  // for incremental log display
let currentFolder = "";

// ── Initialise ───────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  cs = new CSInterface();

  // Wire up buttons
  document.getElementById("btnFromBridge").addEventListener("click", pullFolderFromBridge);
  document.getElementById("btnStart")     .addEventListener("click", startTagging);
  document.getElementById("btnStop")      .addEventListener("click", stopTagging);
  document.getElementById("btnRefresh")   .addEventListener("click", refreshBridgeMetadata);

  // Pull the current Bridge folder immediately on panel open
  pullFolderFromBridge();

  // Start server health check loop
  startPolling();
});

// ── Server communication ─────────────────────────────────────────────────────

async function apiFetch(path, options = {}) {
  try {
    const r = await fetch(API + path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    return await r.json();
  } catch (e) {
    return null;   // server not running
  }
}

function startPolling() {
  pollTimer = setInterval(pollStatus, POLL_MS);
  pollStatus();   // immediate first check
}

async function pollStatus() {
  const data = await apiFetch("/status");

  if (!data) {
    setBadge("offline");
    document.getElementById("modelStatus").textContent =
      "Server offline - run run_server.bat";
    document.getElementById("btnStart").disabled = true;
    return;
  }

  // Server is alive
  if (data.models_loading) {
    setBadge("loading");
    document.getElementById("modelStatus").textContent = "Loading AI models...";
    document.getElementById("btnStart").disabled = true;
  } else if (data.models_loaded) {
    setBadge("online");
    document.getElementById("modelStatus").textContent =
      "Models ready  ·  ExifTool: " + (data.exiftool ? "✓" : "✗ missing");
    document.getElementById("btnStart").disabled = data.running || !currentFolder;
  } else {
    setBadge("offline");
    document.getElementById("modelStatus").textContent = "Models not loaded";
  }

  // Update stats
  setStatText("statFound",     data.found     || "-");
  setStatText("statProcessed", data.processed || "-");
  setStatText("statTagged",    data.tagged    || "-");
  setStatText("statErrors",    data.errors    || "-");
  setStatText("statSkipped",   data.skipped   || "-");
  setStatText("statElapsed",   data.elapsed   || "-");

  // Progress
  document.getElementById("progressBar").style.width = (data.progress || 0) + "%";
  document.getElementById("currentFile").textContent  = data.current_file || "";

  // Stop button
  document.getElementById("btnStop").disabled = !data.running;
  if (data.running) {
    document.getElementById("btnStart").disabled = true;
  }

  // Append new log lines
  appendLog(data.log || []);

  // Auto-refresh Bridge metadata when job completes
  if (data.done && !data.running && currentFolder) {
    refreshBridgeMetadata();
    data.done = false;  // prevent repeated refresh
  }
}

// ── Actions ───────────────────────────────────────────────────────────────────

function pullFolderFromBridge() {
  if (!cs) return;
  cs.evalScript("getCurrentFolder()", (result) => {
    if (result && result !== "EvalScript error." && result.trim() !== "") {
      currentFolder = result.trim();
      document.getElementById("folderInput").value = currentFolder;
      document.getElementById("btnStart").disabled = false;
    }
  });
}

async function startTagging() {
  if (!currentFolder) {
    alert("No folder selected. Click '↺ Bridge' to use the current Bridge folder.");
    return;
  }
  lastLogLen = 0;   // reset log display
  clearLog();

  const body = {
    folder:        currentFolder,
    skip_tagged:   document.getElementById("chkSkip").checked,
    write_caption: document.getElementById("chkCaption").checked,
  };

  const r = await apiFetch("/start", {
    method: "POST",
    body: JSON.stringify(body),
  });

  if (r && !r.ok) {
    appendLogLine({ time: "--:--:--", msg: "Error: " + r.msg, level: "error" });
  }

  document.getElementById("btnStart").disabled = true;
  document.getElementById("btnStop") .disabled = false;
}

async function stopTagging() {
  await apiFetch("/stop", { method: "POST" });
  document.getElementById("btnStop").disabled = true;
}

function refreshBridgeMetadata() {
  if (!cs || !currentFolder) return;
  const path = currentFolder.replace(/\//g, "\\\\");
  cs.evalScript(`refreshFolderMetadata("${path}")`, (r) => {
    appendLogLine({ time: ts(), msg: "Bridge metadata refreshed.", level: "dim" });
  });
}

// ── Log display ───────────────────────────────────────────────────────────────

function appendLog(entries) {
  const newEntries = entries.slice(lastLogLen);
  lastLogLen = entries.length;
  newEntries.forEach(appendLogLine);
}

function appendLogLine(entry) {
  const log   = document.getElementById("log");
  const line  = document.createElement("div");
  line.className = "log-line";

  const timeSpan = document.createElement("span");
  timeSpan.className = "log-time";
  timeSpan.textContent = entry.time;

  const msgSpan = document.createElement("span");
  msgSpan.className = "level-" + (entry.level || "info");
  msgSpan.textContent = entry.msg;

  line.appendChild(timeSpan);
  line.appendChild(msgSpan);
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
}

function clearLog() {
  document.getElementById("log").innerHTML = "";
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function setBadge(state) {
  const b = document.getElementById("serverBadge");
  b.className = "badge badge-" + state;
  b.textContent = state === "online"  ? "Server online"  :
                  state === "loading" ? "Loading models..." :
                                        "Server offline";
}

function setStatText(id, val) {
  document.getElementById(id).textContent = val;
}

function ts() {
  return new Date().toTimeString().slice(0, 8);
}

```

---

## SOURCE: extension/jsx/bridge.jsx

```
/**
 * bridge.jsx - ExtendScript for Adobe Bridge
 * ─────────────────────────────────────────────
 * These functions are called from main.js via CSInterface.evalScript().
 * They have direct access to Bridge's internal object model.
 */

/**
 * Returns the path of the currently active folder in Bridge.
 * Returns empty string if no folder is open.
 */
function getCurrentFolder() {
    try {
        var nav = app.document.navBar;
        if (nav && nav.folder) {
            return nav.folder.fsName;
        }
        // Fallback: try the document's current container
        var doc = app.document;
        if (doc && doc.presentationMode === "browser") {
            var thumb = doc.thumbnail;
            if (thumb) {
                var p = thumb.spec.fsName;
                // If it's a file, return its parent folder
                var f = new File(p);
                if (f.exists) return f.parent.fsName;
                var d = new Folder(p);
                if (d.exists) return d.fsName;
            }
        }
        return "";
    } catch (e) {
        return "";
    }
}

/**
 * Returns the paths of all currently selected files/thumbnails in Bridge.
 * Returns a JSON string array (easier to pass across the script boundary).
 */
function getSelectedFilePaths() {
    try {
        var sel = app.document.selections;
        var paths = [];
        for (var i = 0; i < sel.length; i++) {
            var spec = sel[i].spec;
            if (spec) {
                paths.push(spec.fsName);
            }
        }
        return JSON.stringify(paths);
    } catch (e) {
        return "[]";
    }
}

/**
 * Returns the folder containing the currently selected items.
 */
function getSelectionFolder() {
    try {
        var sel = app.document.selections;
        if (sel && sel.length > 0) {
            var spec = sel[0].spec;
            if (spec) {
                var f = new File(spec.fsName);
                return f.parent.fsName;
            }
        }
        return getCurrentFolder();
    } catch (e) {
        return getCurrentFolder();
    }
}

/**
 * Tell Bridge to re-read metadata from disk for files in the given folder.
 * Call this after tagging completes so Bridge shows the new keywords immediately.
 */
function refreshFolderMetadata(folderPath) {
    try {
        var folder = new Folder(folderPath);
        if (folder.exists) {
            // Force Bridge to re-cache thumbnails and metadata for this folder
            app.document.thumbnailCacheDir = folder;
            app.document.visibleThumbnails; // trigger refresh
        }
        return "ok";
    } catch (e) {
        return "error: " + e.message;
    }
}

/**
 * Navigate Bridge to a specific folder.
 */
function navigateToFolder(folderPath) {
    try {
        var folder = new Folder(folderPath);
        if (folder.exists) {
            app.document.thumbnail = new Thumbnail(folder);
        }
        return "ok";
    } catch (e) {
        return "error: " + e.message;
    }
}

```
