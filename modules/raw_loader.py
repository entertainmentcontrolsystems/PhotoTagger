"""
modules/raw_loader.py
─────────────────────
Central image loader used by focus.py, captioner.py, and anywhere
else that needs pixel data.

Key rule: RAW files (ARW, CR2, NEF, etc.) go DIRECTLY to rawpy.
          We never let OpenCV or PIL attempt to open them — ARW files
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
        logger.error("rawpy is not installed — cannot read RAW files.  Fix: pip install rawpy")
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
    RAW files go directly to rawpy — never through OpenCV — to avoid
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
    RAW files go directly to rawpy — never through PIL.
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
    """Public alias — decode a RAW file to an RGB numpy array (uint8, H×W×3)."""
    return _load_raw_via_rawpy(path, half_size=half_size)


def load_as_pil(path: str, half_size: bool = True):
    """Decode a RAW file and return a PIL Image. Returns None on failure."""
    from PIL import Image
    rgb = _load_raw_via_rawpy(path, half_size=half_size)
    if rgb is None:
        return None
    return Image.fromarray(rgb)
