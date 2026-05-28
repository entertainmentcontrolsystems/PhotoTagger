# PhotoTagger
**AI-powered photo metadata tagger for Adobe Lightroom Classic & Bridge**

Scans a folder of photos, analyses each one with local AI models, and writes
universally compatible XMP/IPTC metadata — no cloud, no subscription.

---

## What it tags

| Category | Detail |
|---|---|
| **Focus** | Sharp / Blurry (Laplacian variance score) |
| **People** | No People / 1 Person / 2 People / Group |
| **Animals** | Dog, Cat, Bird, Horse, Cow, Elephant, Bear, Zebra, Giraffe… |
| **Vehicles** | Car, Truck, Bicycle, Boat, Airplane… |
| **Objects** | Backpack, Surfboard, Sports Ball, Laptop, Book… |
| **Caption** | Natural-language description (e.g. "A dog running on a grassy field") |

---

## Keyword structure in Lightroom

All tags appear under a root **AI Tags** folder in the Lightroom keyword panel:

```
AI Tags/
├── Focus/
│   ├── Sharp
│   └── Blurry
├── People/
│   ├── No People
│   ├── 1 Person
│   ├── 2 People
│   └── Group
├── Animals/
│   └── Dog  (Cat, Horse, etc.)
├── Vehicles/
│   └── Car
├── Objects/
│   └── Surfboard
└── AI Processed   ← marker so re-runs skip this image
```

The **Description / Caption** field is also populated with an AI-generated
sentence, visible in Lightroom's metadata panel and Bridge's info panel.

---

## Supported file types

JPEG, PNG, TIFF, BMP, WebP, CR2, CR3, NEF, ARW, ORF, RW2, DNG, RAF, PEF

RAW files get an XMP sidecar (`.xmp`) next to them rather than being
modified — Lightroom and Bridge read these automatically.

---

## Requirements

| Component | Version |
|---|---|
| Python | 3.11+ |
| CUDA | 12.1 (RTX 3090) |
| ExifTool | Any recent (separate download) |
| RAM | 8 GB minimum, 16 GB recommended |
| VRAM | 6 GB minimum, 24 GB (your 3090) works great |

---

## Installation

### 1. Install ExifTool
Download the **Windows Executable** from https://exiftool.org  
Either:
- Add it to your system `PATH`, **or**
- Place `exiftool.exe` in the `tools\` subfolder

### 2. Install Python dependencies
```bat
install.bat
```
This creates a `venv`, installs PyTorch with CUDA 12.1, then installs all
other dependencies.  Expect ~3 GB of downloads on first run.

### 3. Launch
```bat
run.bat
```

---

## First run — model downloads

The first time you click **Load Models**, two AI model weight files are
downloaded from the internet:

| Model | Size | Purpose |
|---|---|---|
| YOLOv8x | ~131 MB | Object / animal / person detection |
| BLIP Large | ~1.9 GB | Natural-language scene captioning |

These are cached by the libraries and not downloaded again.

---

## Performance on your hardware

| Stage | Typical speed (RTX 3090) |
|---|---|
| Focus detection (CPU) | ~200–400 images/min |
| YOLO detection (GPU, batch 8) | ~60–100 images/min |
| BLIP caption (GPU) | ~15–25 images/min |

Overall throughput is **~15–25 images/minute** bottlenecked by BLIP captioning.  
For 1,000 photos expect ~45–60 minutes.

The process priority is set to **Below Normal** automatically — your desktop
stays responsive throughout.

---

## Configuration

Edit `config.py` to change:

| Setting | Default | Notes |
|---|---|---|
| `BATCH_SIZE` | 8 | Raise for speed if VRAM allows |
| `YOLO_CONFIDENCE` | 0.35 | Lower = more detections, more false positives |
| `FOCUS_THRESHOLD` | 100 | Laplacian variance cutoff |
| `SKIP_ALREADY_TAGGED` | True | Skip images with the AI Processed marker |
| `SIDECAR_FOR_RAW` | True | Write `.xmp` sidecars for RAW files |
| `KEYWORD_ROOT` | "AI Tags" | Root folder name in Lightroom |

---

## Lightroom — making tags visible after first import

If Lightroom has already imported the photos before tagging:

1. Select all photos → **Metadata → Read Metadata from Files**  
   (This tells Lightroom to pick up the new XMP tags)

2. Your new **AI Tags** keyword hierarchy will appear in the Keyword List panel.

For RAW files, Lightroom reads the `.xmp` sidecar automatically.

---

## Architecture

```
main.py              GUI (Tkinter) + worker thread orchestration
config.py            All tunable settings
modules/
  focus.py           Laplacian variance sharpness detection (OpenCV)
  detector.py        YOLOv8 object/animal/person detection (ultralytics)
  captioner.py       BLIP image captioning (HuggingFace transformers)
  metadata.py        ExifTool wrapper — writes XMP/IPTC metadata
  pipeline.py        Batch orchestrator, GPU memory management
```

---

## Troubleshooting

**ExifTool not found**  
Confirm `exiftool.exe` is in PATH: open a terminal and run `exiftool -ver`

**CUDA out of memory**  
Reduce `BATCH_SIZE` in `config.py` (try 4 or 2)

**RAW files not analysed for focus**  
Install rawpy: `pip install rawpy`  
(included in requirements.txt but may fail on some systems — ignore if not using RAW)

**Tags not showing in Lightroom**  
Select photos → Metadata → Read Metadata from Files

**Slow captioning**  
BLIP processes one image at a time on GPU. This is normal.  
Disable captions (`WRITE_CAPTION = False` in config.py) for 3–4× speed.
