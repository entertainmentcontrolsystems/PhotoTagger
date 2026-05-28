"""
index_images.py — CLIP image index builder for PhotoTagger search
──────────────────────────────────────────────────────────────────
Scans a folder of images, encodes each with CLIP, and saves a FAISS
index + manifest for fast semantic search.

The index lives at:
  clip_index/
    images.index    — FAISS flat IP index (L2-normalised = cosine sim)
    manifest.json   — ordered list of image paths matching index rows
    meta.json       — model name + build timestamp

Usage (command line):
  python index_images.py --folder "D:/Photos" --output clip_index

Usage (from code):
  from index_images import build_index
  build_index(folder="D:/Photos", output_dir=Path("clip_index"),
              progress_cb=lambda n, t, p: print(f"{n}/{t}"))

Incremental updates: re-run on the same output_dir and only new/changed
files are added (checked by path; mtime not tracked in this version).
"""

from __future__ import annotations
import argparse
import json
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

def _extract_features(raw_output):
    """
    Safely extract a plain float32 tensor from a CLIP feature call.
    Newer transformers versions sometimes return BaseModelOutputWithPooling
    instead of a plain tensor — handle both cases.
    """
    import torch
    import torch.nn.functional as F
    # If it's already a tensor, use it directly
    if isinstance(raw_output, torch.Tensor):
        return F.normalize(raw_output.float(), dim=-1)
    # BaseModelOutputWithPooling / similar — try common attribute names
    for attr in ("pooler_output", "last_hidden_state"):
        val = getattr(raw_output, attr, None)
        if val is not None:
            if val.dim() == 3:   # (batch, seq, dim) — take CLS token
                val = val[:, 0, :]
            return F.normalize(val.float(), dim=-1)
    raise ValueError(f"Cannot extract feature tensor from {type(raw_output)}")


from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

META_FILE     = "meta.json"
MANIFEST_FILE = "manifest.json"
INDEX_FILE    = "images.index"
MODEL_ID      = "openai/clip-vit-large-patch14"

SUPPORTED_EXTS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp",
    ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".dng", ".raf",
}
RAW_EXTS = {
    ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".dng", ".raf",
}


def _load_image(path: str) -> Image.Image | None:
    """Load any supported image including RAW via rawpy."""
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        pass
    if Path(path).suffix.lower() in RAW_EXTS:
        try:
            import rawpy
            with rawpy.imread(path) as raw:
                rgb = raw.postprocess(use_camera_wb=True, half_size=True,
                                      output_bps=8)
            return Image.fromarray(rgb)
        except Exception:
            pass
    return None


def _collect_images(folder: str, recursive: bool = True) -> list[str]:
    root = Path(folder)
    if recursive:
        paths = [p for p in root.rglob("*")
                 if p.suffix.lower() in SUPPORTED_EXTS]
    else:
        paths = [p for p in root.iterdir()
                 if p.suffix.lower() in SUPPORTED_EXTS]
    return sorted(str(p.as_posix()) for p in paths)


def build_index(
    folder:      str,
    output_dir:  Path,
    recursive:   bool = True,
    batch_size:  int  = 64,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[int, int]:
    """
    Build or update the CLIP index for a folder.

    Returns (added, total) — number of new images indexed and total in index.
    progress_cb(current, total, current_path) called per batch.
    """
    import faiss

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load existing index if present ────────────────────────────────────────
    manifest_path = output_dir / MANIFEST_FILE
    index_path    = output_dir / INDEX_FILE
    meta_path     = output_dir / META_FILE

    existing_paths: set[str] = set()
    existing_vecs:  list     = []

    if manifest_path.exists() and index_path.exists():
        with open(manifest_path) as f:
            old_manifest = json.load(f)
        existing_paths = set(old_manifest)
        # Load existing vectors
        old_index = faiss.read_index(str(index_path))
        if old_index.ntotal > 0:
            existing_vecs = [old_index.reconstruct(i)
                             for i in range(old_index.ntotal)]
        logger.info(f"Loaded existing index: {len(existing_paths)} images")

    # ── Collect new images ────────────────────────────────────────────────────
    all_paths = _collect_images(folder, recursive)
    new_paths = [p for p in all_paths if p not in existing_paths]
    logger.info(f"Found {len(all_paths)} images, {len(new_paths)} new")

    if not new_paths and existing_paths:
        logger.info("Index is up to date.")
        return 0, len(existing_paths)

    # ── Load CLIP model ───────────────────────────────────────────────────────
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model     = CLIPModel.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    # ── Encode new images in batches ──────────────────────────────────────────
    new_vecs: list      = []
    good_paths: list    = []
    processed = 0
    total_new = len(new_paths)

    for batch_start in range(0, total_new, batch_size):
        batch_paths = new_paths[batch_start : batch_start + batch_size]
        images      = []
        valid_paths = []

        for p in batch_paths:
            img = _load_image(p)
            if img is not None:
                images.append(img)
                valid_paths.append(p)

        if not images:
            processed += len(batch_paths)
            continue

        try:
            inputs = processor(images=images, return_tensors="pt",
                               padding=True).to(device)
            with torch.no_grad():
                feats = _extract_features(model.get_image_features(**inputs))
            vecs  = feats.cpu().float().numpy()

            for vec, path in zip(vecs, valid_paths):
                new_vecs.append(vec)
                good_paths.append(path)

        except Exception as e:
            logger.error(f"Batch encode failed: {e}")

        processed += len(batch_paths)
        if progress_cb and valid_paths:
            progress_cb(processed, total_new, valid_paths[-1])

    # ── Build combined FAISS index ────────────────────────────────────────────
    dim = 768   # CLIP ViT-L/14 embedding dim

    all_vecs  = existing_vecs + new_vecs
    all_paths_list = list(existing_paths) + good_paths

    # Rebuild ordered to match: existing manifest order + new
    if manifest_path.exists():
        with open(manifest_path) as f:
            old_ordered = json.load(f)
        # Preserve order of existing entries
        all_paths_list = old_ordered + good_paths
        # existing_vecs are already in old_ordered order from reconstruct above

    all_vecs_np = np.array(all_vecs, dtype=np.float32)

    index = faiss.IndexFlatIP(dim)   # inner product = cosine on L2-normalised vecs
    if len(all_vecs_np) > 0:
        index.add(all_vecs_np)

    # ── Save ──────────────────────────────────────────────────────────────────
    faiss.write_index(index, str(index_path))
    with open(manifest_path, "w") as f:
        json.dump(all_paths_list, f)
    with open(meta_path, "w") as f:
        json.dump({
            "model":   MODEL_ID,
            "built":   time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total":   index.ntotal,
        }, f)

    logger.info(f"Index saved: {index.ntotal} total, {len(new_vecs)} added")
    return len(new_vecs), index.ntotal


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",    required=True)
    parser.add_argument("--output",    default="clip_index")
    parser.add_argument("--batch",     type=int, default=64)
    parser.add_argument("--no-recursive", action="store_true")
    args = parser.parse_args()

    added, total = build_index(
        folder     = args.folder,
        output_dir = Path(args.output),
        recursive  = not args.no_recursive,
        batch_size = args.batch,
        progress_cb = lambda n, t, p: print(
            f"\r  {n}/{t} — {Path(p).name}", end="", flush=True),
    )
    print(f"\nDone — {added} added, {total} total in index.")
