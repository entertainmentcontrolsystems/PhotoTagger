"""
test_arw.py
───────────
Quick sanity check for ARW (and other RAW) file support.
Run from the PhotoTagger folder with the venv active:

    python test_arw.py path\to\your\file.arw
"""

import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python test_arw.py path\\to\\file.arw")
    sys.exit(1)

path = sys.argv[1]
print(f"\nTesting: {path}\n")

# ── 1. rawpy ────────────────────────────────────────────────────────────────
print("[ 1/3 ] rawpy decode …", end=" ", flush=True)
try:
    from modules.raw_loader import load_as_rgb_numpy
    rgb = load_as_rgb_numpy(path)
    if rgb is None:
        print("FAILED — see error above")
    else:
        print(f"OK  shape={rgb.shape}  dtype={rgb.dtype}")
except Exception as e:
    print(f"FAILED: {e}")

# ── 2. Focus detection ───────────────────────────────────────────────────────
print("[ 2/3 ] Focus detection …", end=" ", flush=True)
try:
    from modules.focus import detect_focus
    result = detect_focus(path)
    if result is None:
        print("FAILED — could not read image")
    else:
        print(f"OK  label={result['label']}  score={result['score']:.1f}")
except Exception as e:
    print(f"FAILED: {e}")

# ── 3. PIL load (for captioner) ──────────────────────────────────────────────
print("[ 3/3 ] PIL load …", end=" ", flush=True)
try:
    from modules.raw_loader import load_any_as_pil
    img = load_any_as_pil(path)
    if img is None:
        print("FAILED")
    else:
        print(f"OK  size={img.size}  mode={img.mode}")
except Exception as e:
    print(f"FAILED: {e}")

print("\nAll tests done. If any FAILED, check that rawpy is installed:")
print("  pip install rawpy")
