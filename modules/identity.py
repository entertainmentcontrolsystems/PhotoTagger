"""
modules/identity.py
───────────────────
Subject re-identification — recognises recurring people and cats across sessions.

Architecture:
  People  — InsightFace ArcFace embeddings (512-d float32 vectors)
  Cats    — CLIP ViT-L/14 embeddings of cat body crop (768-d float32 vectors)
             (no dedicated cat re-ID model exists; CLIP coat-pattern embeddings
              work well for distinctly different cats, adequate for 1-2 subjects)

Database: SQLite at PhotoTagger/identity_db.sqlite
  Table: subjects
    id          INTEGER PRIMARY KEY
    subject_type TEXT    — "person" or "cat"
    name        TEXT    — display name or "Unknown Person 001" placeholder
    confirmed   INTEGER — 1 if user has named this subject, 0 if auto-generated
    embedding   BLOB    — numpy float32 array serialised as bytes
    sample_crop BLOB    — JPEG thumbnail for display in UI (~15KB)
    first_seen  TEXT    — ISO datetime
    last_seen   TEXT    — ISO datetime
    sighting_count INTEGER

  Table: sightings
    id          INTEGER PRIMARY KEY
    subject_id  INTEGER — FK → subjects.id
    image_path  TEXT
    confidence  REAL
    seen_at     TEXT

Confidence tiers:
  >= 0.75  confirmed match  — tag automatically
  0.50-0.74 uncertain match — flag for user review with "?" suffix
  < 0.50   new subject      — create Unknown placeholder
"""

from __future__ import annotations
import io
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "identity_db.sqlite"

# Confidence thresholds — read from config.py if available, fall back to sensible ArcFace defaults.
# ArcFace cosine similarity: same person typically 0.55–0.70, different people 0.30–0.55.
# A 0.50 floor means a large fraction of strangers match the closest DB subject.
# 0.68/0.58 is the ArcFace-optimised starting point.
def _load_thresholds():
    try:
        import config as _cfg
        certain = float(getattr(_cfg, "IDENTITY_CONF_CERTAIN", 0.68))
        unsure  = float(getattr(_cfg, "IDENTITY_CONF_UNSURE",  0.58))
        # Sanity-check the values
        if 0.0 <= unsure <= certain <= 1.0:
            return certain, unsure
    except Exception:
        pass
    return 0.68, 0.58

CONF_CERTAIN, CONF_UNSURE = _load_thresholds()

# InsightFace / CLIP model handles (loaded once)
_face_app       = None   # DeepFace module reference
_face_app_tried = False
_clip_model    = None
_clip_proc     = None
_clip_tried    = False


# ─────────────────────────────────────────────────────────────────────────────
#  Database setup
# ─────────────────────────────────────────────────────────────────────────────

def get_db() -> sqlite3.Connection:
    """Return a connection to the identity database, creating it if needed."""
    db = sqlite3.connect(str(DB_PATH))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS subjects (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_type   TEXT    NOT NULL,
            name           TEXT    NOT NULL,
            confirmed      INTEGER NOT NULL DEFAULT 0,
            embedding      BLOB    NOT NULL,
            sample_crop    BLOB,
            first_seen     TEXT    NOT NULL,
            last_seen      TEXT    NOT NULL,
            sighting_count INTEGER NOT NULL DEFAULT 1
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS sightings (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_id INTEGER NOT NULL,
            image_path TEXT    NOT NULL,
            confidence REAL    NOT NULL,
            seen_at    TEXT    NOT NULL
        )
    """)
    db.commit()
    return db


def _emb_to_blob(emb: np.ndarray) -> bytes:
    return emb.astype(np.float32).tobytes()


def _blob_to_emb(blob: bytes, dim: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32)
    # Reshape if needed — older entries may be flat
    return arr.reshape(-1) if arr.shape[0] == dim else arr


def _pil_to_jpeg_bytes(img: Image.Image, size: int = 120) -> bytes:
    """Shrink and JPEG-encode a PIL image for storage as a UI thumbnail."""
    img = img.copy()
    img.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _next_unknown_name(db: sqlite3.Connection, subject_type: str) -> str:
    """Generate the next sequential Unknown placeholder name.
    
    Uses MAX(id) to compute the next number — monotonic and immune to
    confirmed/unconfirmed count drift. The row count approach had an
    off-by-one bug where confirming names caused number reuse.
    """
    prefix = "Unknown Person" if subject_type == "person" else "Unknown Cat"
    row = db.execute(
        "SELECT MAX(id) as max_id FROM subjects WHERE subject_type=?",
        (subject_type,)
    ).fetchone()
    max_id = row["max_id"] or 0
    return f"{prefix} {max_id + 1:03d}"


# ─────────────────────────────────────────────────────────────────────────────
#  Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_face_model(device: str = "cuda") -> bool:
    """
    Load DeepFace with ArcFace backend for human face embeddings.
    DeepFace has Python 3.13 wheels; InsightFace does not.
    First call triggers a ~92MB ArcFace model download, cached locally.
    """
    global _face_app, _face_app_tried
    if _face_app_tried:
        return _face_app is not None
    _face_app_tried = True
    try:
        from deepface import DeepFace
        # Warm up — triggers model download if not cached
        import numpy as np
        dummy = np.zeros((112, 112, 3), dtype=np.uint8)
        DeepFace.represent(dummy, model_name="ArcFace",
                           detector_backend="skip", enforce_detection=False)
        _face_app = DeepFace   # store the module reference
        logger.info("DeepFace ArcFace model loaded.")
        return True
    except Exception as e:
        logger.warning(f"DeepFace not available: {e}. Person re-ID disabled.")
        _face_app = None
        return False


def load_clip_model(device: str = "cuda", model_name: str | None = None) -> bool:
    """
    Load CLIP model for cat body embedding.
    Uses the same model name as the classifier (from config) so both
    share the same VRAM footprint rather than loading two separate models.
    """
    global _clip_model, _clip_proc, _clip_tried
    if _clip_tried:
        return _clip_model is not None
    _clip_tried = True
    try:
        import torch
        from transformers import CLIPProcessor, CLIPModel
        # Use config model name if not specified — defaults to base-patch32
        if model_name is None:
            try:
                import config as _cfg
                model_name = getattr(_cfg, "CLIP_MODEL", "openai/clip-vit-base-patch32")
            except Exception:
                model_name = "openai/clip-vit-base-patch32"
        _clip_proc  = CLIPProcessor.from_pretrained(model_name)
        _clip_model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype       = torch.float16 if "cuda" in device else torch.float32,
            low_cpu_mem_usage = True,
        ).to(device)
        _clip_model.eval()
        logger.info(f"CLIP model loaded for cat re-ID ({model_name}).")
        return True
    except Exception as e:
        logger.warning(f"CLIP not available for cat re-ID: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  Embedding extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_face_embedding(rgb_array: np.ndarray,
                            person_box: list) -> tuple[np.ndarray | None,
                                                        np.ndarray | None]:
    """
    Extract DeepFace ArcFace embedding from a person crop.
    Returns (embedding_512d, face_crop_rgb) or (None, None) on failure.
    DeepFace handles detection internally; we pass the person crop
    from YOLO so the search area is already constrained.
    """
    if _face_app is None:
        return None, None

    h, w = rgb_array.shape[:2]
    bx, by, bw, bh = [int(v) for v in person_box]
    x1 = max(0, bx);    y1 = max(0, by)
    x2 = min(w, bx+bw); y2 = min(h, by+bh)
    roi = rgb_array[y1:y2, x1:x2]

    if roi.size == 0:
        return None, None

    try:
        results = _face_app.represent(
            roi,
            model_name        = "ArcFace",
            detector_backend  = "opencv",   # fast, good enough inside YOLO crop
            enforce_detection = True,        # reject when no face found — don't embed garbage
            align             = True,
        )
    except Exception as e:
        logger.debug(f"DeepFace represent failed: {e}")
        return None, None

    if not results:
        return None, None

    # Use highest-confidence result
    best    = max(results, key=lambda r: r.get("face_confidence", 0))
    
    # Reject embeddings from low-confidence face detections — OpenCV often
    # hallucinates faces on textures and the resulting embeddings encode noise.
    face_conf = best.get("face_confidence", 0)
    if face_conf < 0.30:
        logger.debug(f"Face detection confidence too low ({face_conf:.2f}) — rejecting")
        return None, None

    raw_emb = np.array(best["embedding"], dtype=np.float32)

    # L2 normalise so cosine similarity = dot product
    norm = np.linalg.norm(raw_emb)
    emb  = raw_emb / (norm + 1e-8)

    # Extract face crop for thumbnail using facial_area from DeepFace
    fa = best.get("facial_area", {})
    if fa:
        fx, fy = fa.get("x", 0), fa.get("y", 0)
        fw, fh = fa.get("w", roi.shape[1]), fa.get("h", roi.shape[0])
        margin = int(fh * 0.15)
        fx1 = max(0, fx - margin);  fy1 = max(0, fy - margin)
        fx2 = min(roi.shape[1], fx + fw + margin)
        fy2 = min(roi.shape[0], fy + fh + margin)
        face_crop = roi[fy1:fy2, fx1:fx2]
    else:
        face_crop = roi   # fallback — use full person crop

    return emb, face_crop


def extract_cat_embedding(rgb_array: np.ndarray,
                           animal_box: list) -> tuple[np.ndarray | None,
                                                       np.ndarray | None]:
    """
    Extract CLIP embedding from a cat body crop.
    Returns (embedding_768d, cat_crop_rgb) or (None, None) on failure.
    """
    if _clip_model is None or _clip_proc is None:
        return None, None

    import torch
    h, w = rgb_array.shape[:2]
    bx, by, bw, bh = [int(v) for v in animal_box]
    x1 = max(0, bx);    y1 = max(0, by)
    x2 = min(w, bx+bw); y2 = min(h, by+bh)
    roi = rgb_array[y1:y2, x1:x2]

    if roi.size == 0:
        return None, None

    pil_img = Image.fromarray(roi)

    try:
        device = next(_clip_model.parameters()).device
        inputs = _clip_proc(images=pil_img, return_tensors="pt").to(device)
        with torch.inference_mode():
            raw = _clip_model.get_image_features(**inputs)
            # Handle both plain tensor and BaseModelOutputWithPooling
            import torch.nn.functional as F
            if isinstance(raw, torch.Tensor):
                feat = raw
            else:
                feat = getattr(raw, "pooler_output", None) or                        getattr(raw, "last_hidden_state", raw)[:, 0, :]
            feat = F.normalize(feat.float(), dim=-1)
            emb  = feat[0].cpu().numpy()
    except Exception as e:
        logger.debug(f"CLIP cat embedding failed: {e}")
        return None, None

    return emb, roi


# ─────────────────────────────────────────────────────────────────────────────
#  Matching
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors."""
    return float(np.dot(a, b))


def find_match(db: sqlite3.Connection, embedding: np.ndarray,
               subject_type: str,
               exclude_ids: set | None = None) -> tuple[sqlite3.Row | None, float]:
    """
    Find the best matching subject in the database.
    Returns (subject_row, similarity) or (None, 0.0) if no subjects exist.
    
    exclude_ids: set of subject IDs to skip — used for per-photo exclusivity
                 so two different people in one photo can't both claim the
                 same identity.
    """
    rows = db.execute(
        "SELECT * FROM subjects WHERE subject_type=? AND (dismissed IS NULL OR dismissed=0)",
        (subject_type,)
    ).fetchall()

    if not rows:
        return None, 0.0

    exclude = exclude_ids or set()
    emb_dim = embedding.shape[0]
    best_row  = None
    best_sim  = -1.0

    for row in rows:
        if row["id"] in exclude:
            continue
        stored = _blob_to_emb(row["embedding"], emb_dim)
        if stored.shape != embedding.shape:
            continue
        sim = _cosine_similarity(embedding, stored)
        if sim > best_sim:
            best_sim = sim
            best_row = row

    return best_row, best_sim


def update_embedding(db: sqlite3.Connection, subject_id: int,
                     new_emb: np.ndarray, alpha: float | None = None):
    """
    Exponential moving average update of stored embedding.
    Alpha defaults to config.IDENTITY_EMA_ALPHA (0.05) — slow and stable.
    Update only happens when the subject has been seen more than once
    (sighting_count > 1) so the very first sighting is preserved cleanly.
    """
    if alpha is None:
        try:
            import config as _cfg
            alpha = getattr(_cfg, "IDENTITY_EMA_ALPHA", 0.02)
        except Exception:
            alpha = 0.02
    row = db.execute(
        "SELECT embedding, sighting_count FROM subjects WHERE id=?",
        (subject_id,)
    ).fetchone()
    if not row:
        return
    # Don't update on first sighting — preserve the initial embedding
    if row["sighting_count"] <= 1:
        return
    stored  = np.frombuffer(row["embedding"], dtype=np.float32).copy()
    updated = (1 - alpha) * stored + alpha * new_emb
    updated = updated / (np.linalg.norm(updated) + 1e-8)
    db.execute("UPDATE subjects SET embedding=? WHERE id=?",
               (_emb_to_blob(updated), subject_id))


# ─────────────────────────────────────────────────────────────────────────────
#  Main identification function
# ─────────────────────────────────────────────────────────────────────────────

def identify_subject(embedding: np.ndarray, crop_rgb: np.ndarray,
                     subject_type: str, image_path: str,
                     db: sqlite3.Connection,
                     exclude_ids: set | None = None,
                     seen_today: set | None = None) -> dict:
    """
    Match embedding against database, create new subject if needed.
    
    exclude_ids: set of subject IDs already claimed by other boxes in this
                 same photo — prevents two different people matching the same
                 identity (per-photo exclusivity).
    seen_today:  set of (subject_id, image_path) tuples already recorded as
                 a sighting in this run — prevents duplicate sighting rows
                 inflating the count when multiple boxes match the same subject.

    Returns:
        {
            "subject_id":   int,
            "name":         str,    e.g. "Sarah" or "Unknown Person 001"
            "confirmed":    bool,   True if user has named this subject
            "confidence":   float,  similarity score 0-1
            "status":       str,    "certain" | "uncertain" | "new"
            "keyword":      str,    the keyword to write to XMP
        }
    """
    now = datetime.utcnow().isoformat()
    best_row, sim = find_match(db, embedding, subject_type, exclude_ids=exclude_ids)

    if best_row is not None and sim >= CONF_UNSURE:
        # ── Existing subject matched ───────────────────────────────────────
        subject_id = best_row["id"]
        name       = best_row["name"]
        confirmed  = bool(best_row["confirmed"])
        status     = "certain" if sim >= CONF_CERTAIN else "uncertain"

        # Update rolling average embedding and metadata
        update_embedding(db, subject_id, embedding)
        db.execute("""
            UPDATE subjects
            SET last_seen=?, sighting_count=sighting_count+1
            WHERE id=?
        """, (now, subject_id))

    else:
        # ── New subject — create Unknown placeholder ───────────────────────
        name       = _next_unknown_name(db, subject_type)
        confirmed  = False
        status     = "new"
        sim        = 0.0

        crop_pil  = Image.fromarray(crop_rgb)
        crop_jpeg = _pil_to_jpeg_bytes(crop_pil)

        cur = db.execute("""
            INSERT INTO subjects
              (subject_type, name, confirmed, embedding, sample_crop,
               first_seen, last_seen, sighting_count)
            VALUES (?, ?, 0, ?, ?, ?, ?, 1)
        """, (subject_type, name, _emb_to_blob(embedding),
               crop_jpeg, now, now))
        subject_id = cur.lastrowid

    # Record sighting — only once per subject per photo per run.
    # Multiple YOLO person boxes matching the same subject in one image
    # should not create duplicate sighting rows or inflate sighting_count.
    sighting_key = (subject_id, image_path)
    seen = seen_today or set()
    if sighting_key not in seen:
        seen.add(sighting_key)
        db.execute("""
            INSERT INTO sightings (subject_id, image_path, confidence, seen_at)
            VALUES (?, ?, ?, ?)
        """, (subject_id, image_path, round(sim, 4), now))
        db.commit()

    # Build keyword — uncertain matches get "?" suffix to flag for review
    if status == "uncertain":
        keyword = f"{name}?"
    else:
        keyword = name

    return {
        "subject_id": subject_id,
        "name":       name,
        "confirmed":  confirmed,
        "confidence": round(sim, 4),
        "status":     status,
        "keyword":    keyword,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Database management helpers (used by UI)
# ─────────────────────────────────────────────────────────────────────────────

def rename_subject(subject_id: int, new_name: str, db: sqlite3.Connection):
    """Rename a subject and mark it as confirmed."""
    db.execute("""
        UPDATE subjects SET name=?, confirmed=1 WHERE id=?
    """, (new_name.strip(), subject_id))
    db.commit()


def merge_subjects(keep_id: int, remove_id: int, db: sqlite3.Connection):
    """
    Merge two subjects that are the same person/cat.
    Reassigns all sightings to keep_id, deletes remove_id.
    Averages the embeddings.
    """
    # Average embeddings
    rows = db.execute(
        "SELECT embedding FROM subjects WHERE id IN (?,?)", (keep_id, remove_id)
    ).fetchall()
    if len(rows) == 2:
        e1 = np.frombuffer(rows[0]["embedding"], dtype=np.float32)
        e2 = np.frombuffer(rows[1]["embedding"], dtype=np.float32)
        if e1.shape == e2.shape:
            avg = (e1 + e2) / 2
            avg = avg / (np.linalg.norm(avg) + 1e-8)
            db.execute("UPDATE subjects SET embedding=? WHERE id=?",
                       (_emb_to_blob(avg), keep_id))

    # Reassign sightings
    db.execute("UPDATE sightings SET subject_id=? WHERE subject_id=?",
               (keep_id, remove_id))

    # Update sighting count on keep
    count = db.execute("SELECT COUNT(*) as n FROM sightings WHERE subject_id=?",
                       (keep_id,)).fetchone()["n"]
    db.execute("UPDATE subjects SET sighting_count=? WHERE id=?",
               (count, keep_id))

    db.execute("DELETE FROM subjects WHERE id=?", (remove_id,))
    db.commit()


def get_all_subjects(db: sqlite3.Connection,
                     subject_type: str | None = None) -> list:
    """Return all subjects, optionally filtered by type."""
    if subject_type:
        return db.execute(
            "SELECT * FROM subjects WHERE subject_type=? ORDER BY confirmed DESC, name",
            (subject_type,)
        ).fetchall()
    return db.execute(
        "SELECT * FROM subjects ORDER BY subject_type, confirmed DESC, name"
    ).fetchall()


def get_unconfirmed(db: sqlite3.Connection) -> list:
    """Return all unconfirmed (Unknown) subjects for the review UI."""
    return db.execute(
        "SELECT * FROM subjects WHERE confirmed=0 ORDER BY subject_type, name"
    ).fetchall()


def get_recent_sightings(db: sqlite3.Connection, subject_id: int,
                          limit: int = 5) -> list:
    """Return the most recent image paths for a subject."""
    return db.execute("""
        SELECT image_path, confidence, seen_at
        FROM sightings WHERE subject_id=?
        ORDER BY seen_at DESC LIMIT ?
    """, (subject_id, limit)).fetchall()
