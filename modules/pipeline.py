"""
modules/pipeline.py
───────────────────
Streaming chunk-based pipeline for memory-efficient processing of large archives.

Architecture:
  The image list is divided into CHUNK_SIZE chunks. Each chunk is processed
  completely end-to-end before moving to the next, so memory usage is bounded
  by chunk size rather than total archive size.

  Within each chunk, phases run sequentially:
    1. YOLO detection      (GPU, batched within chunk)
    2. Subject-aware focus (CPU, per-image)
    3. CLIP classification (GPU, per-image with animals)
    4. BLIP captioning     (GPU, batched within chunk)
    5. Identity re-ID      (GPU, per-image — RGB decoded fresh, not cached)

  After each chunk, GPU memory is freed and Python GC is nudged.

Memory profile at CHUNK_SIZE=50 with 24MP ARW (half-size decode ~6MB RGB):
  RGB arrays:      50 × 6MB  = 300MB peak (freed after identity)
  YOLO results:    ~10MB per chunk
  Focus results:   ~1MB per chunk
  Total peak:      ~400MB RAM per chunk  (vs 43GB for 1200 images at once)

CHUNK_SIZE is auto-tuned from available VRAM:
  < 8GB  VRAM → 25  images
  8–16GB VRAM → 50  images
  > 16GB VRAM → 100 images
"""

from __future__ import annotations
import gc
import logging
import traceback
from pathlib import Path
from typing import Callable, Iterator, List

import numpy as np

logger = logging.getLogger(__name__)


def _auto_chunk_size() -> int:
    """Choose chunk size based on available GPU VRAM."""
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 20:
                return 100
            if vram_gb >= 8:
                return 50
            return 25
    except Exception:
        pass
    return 25   # CPU fallback


class AnalysisPipeline:

    def __init__(self, cfg):
        self.cfg         = cfg
        self.detector    = None
        self.captioner   = None
        self.classifier  = None
        self._stop_event = None
        # Respect config override, fall back to auto-detection
        cfg_chunk = getattr(cfg, "CHUNK_SIZE", None)
        self._chunk_size = int(cfg_chunk) if cfg_chunk else _auto_chunk_size()

    def load_models(self, progress_cb: Callable[[str], None] | None = None):
        def notify(msg):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        def free_gpu():
            """Release unused GPU memory between model loads."""
            if self.cfg.GPU_ENABLED:
                try:
                    import torch
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                except Exception:
                    pass
            gc.collect()

        def ensure_cached(model_id: str, retries: int = 3):
            """
            Pre-download a HuggingFace model to local cache before loading.
            Uses snapshot_download with retry so a failed download can resume
            rather than crashing mid-load. Forces legacy HTTP (no XetHub).
            """
            import os
            # Disable HuggingFace's new XetHub storage — it can drop connections
            # mid-transfer. Legacy HTTP is slower but reliable.
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            # Longer timeout for large files on slower connections
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

            try:
                from huggingface_hub import snapshot_download
                from huggingface_hub.utils import (
                    EntryNotFoundError, RepositoryNotFoundError
                )
                for attempt in range(1, retries + 1):
                    try:
                        snapshot_download(
                            repo_id       = model_id,
                            ignore_patterns = ["*.msgpack", "flax_model*",
                                               "tf_model*", "rust_model*"],
                        )
                        return True
                    except Exception as e:
                        if attempt < retries:
                            notify(f"  Download attempt {attempt} failed: {e} — retrying…")
                        else:
                            notify(f"  Download failed after {retries} attempts: {e}")
                            return False
            except ImportError:
                pass  # huggingface_hub not available — let from_pretrained handle it
            return True

        from modules.detector   import ObjectDetector
        from modules.captioner  import ImageCaptioner
        from modules.classifier import ImageClassifier

        device = self.cfg.GPU_DEVICE if self.cfg.GPU_ENABLED else "cpu"

        # Log available VRAM
        if self.cfg.GPU_ENABLED:
            try:
                import torch
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                notify(f"VRAM: {total_gb:.0f} GB available on "
                       f"{torch.cuda.get_device_name(0)}")
            except Exception:
                pass

        notify("Loading YOLOv8 detection model…")
        try:
            self.detector = ObjectDetector(
                model_name = self.cfg.YOLO_MODEL,
                device     = device,
                confidence = self.cfg.YOLO_CONFIDENCE,
            )
        except Exception as e:
            notify(f"  YOLO GPU load failed ({e}) — retrying on CPU")
            self.detector = ObjectDetector(
                model_name = self.cfg.YOLO_MODEL,
                device     = "cpu",
                confidence = self.cfg.YOLO_CONFIDENCE,
            )
        free_gpu()

        notify("Loading CLIP classification model…")
        notify(f"  Verifying cache for {self.cfg.CLIP_MODEL}…")
        ensure_cached(self.cfg.CLIP_MODEL)
        try:
            self.classifier = ImageClassifier(
                model_name = self.cfg.CLIP_MODEL,
                device     = device,
            )
        except Exception as e:
            notify(f"  CLIP GPU load failed ({e}) — retrying on CPU")
            self.classifier = ImageClassifier(
                model_name = self.cfg.CLIP_MODEL,
                device     = "cpu",
            )
        free_gpu()

        notify("Loading BLIP captioning model…")
        notify(f"  Verifying cache for {self.cfg.BLIP_MODEL}…")
        notify("  (First run downloads ~600MB — may take a minute)")
        ensure_cached(self.cfg.BLIP_MODEL)
        try:
            self.captioner = ImageCaptioner(
                model_name = self.cfg.BLIP_MODEL,
                device     = device,
            )
        except Exception as e:
            notify(f"  BLIP GPU load failed ({e}) — retrying on CPU (slower)")
            self.captioner = ImageCaptioner(
                model_name = self.cfg.BLIP_MODEL,
                device     = "cpu",
            )
        free_gpu()

        notify("Loading MediaPipe Face Mesh…")
        from modules.focus import _load_face_mesh
        mesh_ok = _load_face_mesh()
        if not mesh_ok:
            notify("  MediaPipe unavailable — install mediapipe")

        notify("Loading DeepFace ArcFace (person re-ID)…")
        from modules.identity import load_face_model, load_clip_model
        face_ok = load_face_model(device=device)
        if not face_ok:
            notify("  DeepFace unavailable — uv pip install deepface tf-keras")
            notify("  Person re-ID disabled for this session")
        free_gpu()

        notify("Loading CLIP for cat re-ID…")
        clip_ok = load_clip_model(device=device)
        if not clip_ok:
            # Try CPU fallback
            clip_ok = load_clip_model(device="cpu")
            if clip_ok:
                notify("  CLIP cat re-ID running on CPU (slower)")
            else:
                notify("  CLIP cat re-ID unavailable")
        free_gpu()

        # Log final VRAM usage
        if self.cfg.GPU_ENABLED:
            try:
                import torch
                used      = torch.cuda.memory_allocated(0) / (1024**3)
                reserved  = torch.cuda.memory_reserved(0)  / (1024**3)
                total     = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                free      = total - reserved
                notify(f"Models loaded — VRAM used: {used:.1f} GB, "
                       f"free: {free:.1f} GB / {total:.0f} GB total")
            except Exception:
                pass

        chunk_size = _auto_chunk_size()
        notify(f"Models ready ✓  (chunk size: {chunk_size} images, "
               f"{'GPU' if self.cfg.GPU_ENABLED else 'CPU'} mode)")

    def set_stop_event(self, event):
        self._stop_event = event

    def _stop_requested(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _free_gpu(self):
        """Release GPU memory and run Python GC between chunks."""
        if self.cfg.GPU_ENABLED:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()

    # ─────────────────────────────────────────────────────────────────────────
    #  Main entry point
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, image_paths: List[str],
            callback: Callable[[str, dict, int, int], None] | None = None,
            run_identity: bool = True
            ) -> Iterator[tuple[str, dict]]:
        """
        Process all images in streaming chunks.
        Yields (path, analysis_dict) for each image as it completes.
        Memory usage is bounded by chunk size regardless of total archive size.
        """
        total      = len(image_paths)
        chunk_size = self._chunk_size
        processed  = 0

        logger.info(
            f"Processing {total} images in chunks of {chunk_size} "
            f"({'identity enabled' if run_identity else 'identity disabled'})"
        )

        # Open identity DB once for the whole run if identity is enabled
        identity_db = None
        if run_identity:
            try:
                from modules.identity import get_db
                identity_db = get_db()
            except Exception as e:
                logger.error(f"Identity DB unavailable: {e}")
                run_identity = False

        for chunk_start in range(0, total, chunk_size):
            if self._stop_requested():
                return

            chunk = image_paths[chunk_start : chunk_start + chunk_size]
            logger.info(
                f"Chunk {chunk_start//chunk_size + 1}/"
                f"{(total + chunk_size - 1)//chunk_size} "
                f"— images {chunk_start+1}–{min(chunk_start+chunk_size, total)}/{total}"
            )

            for path, analysis in self._process_chunk(
                chunk, run_identity, identity_db
            ):
                if self._stop_requested():
                    return

                processed += 1
                if callback:
                    try:
                        callback(path, analysis, processed, total)
                    except Exception:
                        pass

                yield path, analysis

            # Free GPU memory and RAM between chunks
            self._free_gpu()

    # ─────────────────────────────────────────────────────────────────────────
    #  Single chunk processing
    # ─────────────────────────────────────────────────────────────────────────

    def _process_chunk(self, chunk: List[str],
                       run_identity: bool,
                       identity_db) -> Iterator[tuple[str, dict]]:
        """
        Process one chunk of images through all 5 phases.
        All intermediate data is local to this method — it is freed
        as soon as the method returns.
        """
        batch_size = self.cfg.BATCH_SIZE
        n          = len(chunk)

        # ── Phase 1: YOLO detection ───────────────────────────────────────────
        detections: dict = {}
        for bs in range(0, n, batch_size):
            if self._stop_requested(): return
            batch = chunk[bs : bs + batch_size]
            try:
                dets = (self.detector.analyse_batch(batch)
                        if self.detector else [None] * len(batch))
                for i, path in enumerate(batch):
                    detections[path] = dets[i] if i < len(dets) else None
            except Exception:
                logger.error(f"YOLO chunk failed:\n{traceback.format_exc()}")
                for path in batch:
                    detections[path] = None

        # ── Phase 2: Focus detection ──────────────────────────────────────────
        from modules.focus import detect_focus
        focus_results: dict = {}
        for path in chunk:
            if self._stop_requested(): return
            try:
                focus_results[path] = detect_focus(
                    path,
                    detection_result = detections.get(path),
                    threshold        = self.cfg.FOCUS_THRESHOLD,
                )
            except Exception:
                logger.error(f"Focus failed {Path(path).name}:\n"
                             f"{traceback.format_exc()}")
                focus_results[path] = None

        # ── Phase 3: CLIP classification + colour analysis ────────────────────
        from modules.classifier import analyze_colors_and_exposure
        from modules.raw_loader import load_any_as_pil
        classifications: dict = {}
        for path in chunk:
            if self._stop_requested(): return
            try:
                det     = detections.get(path) or {}
                animals = det.get("animals", []) if isinstance(det, dict) else []
                pil_img = load_any_as_pil(path)

                animal_types   = {}
                color_exposure = {}
                if pil_img is not None:
                    if animals and self.classifier:
                        try:
                            animal_types = self.classifier.classify_animals(
                                pil_img, animals)
                        except Exception:
                            logger.error(f"CLIP failed {Path(path).name}:\n"
                                         f"{traceback.format_exc()}")
                    try:
                        color_exposure = analyze_colors_and_exposure(pil_img)
                    except Exception:
                        pass
                    # Explicitly free PIL image
                    pil_img.close()
                    del pil_img

                classifications[path] = {
                    "animal_types":   animal_types,
                    "color_exposure": color_exposure,
                }
            except Exception:
                logger.error(f"Phase 3 failed {Path(path).name}:\n"
                             f"{traceback.format_exc()}")
                classifications[path] = {}

        # ── Phase 4: BLIP captioning ──────────────────────────────────────────
        captions: dict = {}
        for bs in range(0, n, batch_size):
            if self._stop_requested(): return
            batch = chunk[bs : bs + batch_size]
            try:
                cap_results = (self.captioner.caption_batch(batch)
                               if self.captioner else [None] * len(batch))
            except Exception:
                logger.error(f"Caption batch failed:\n{traceback.format_exc()}")
                cap_results = [None] * len(batch)
            for i, path in enumerate(batch):
                captions[path] = cap_results[i] if i < len(cap_results) else None

        # ── Phase 5: Identity re-ID ───────────────────────────────────────────
        # RGB is loaded fresh here rather than cached from Phase 4,
        # keeping peak memory bounded: only one image's RGB lives at a time.
        identities: dict = {}
        if run_identity and identity_db is not None:
            identities = self._identify_chunk(chunk, detections, identity_db)

        # ── Yield results ─────────────────────────────────────────────────────
        from modules.focus import compute_quality_score
        for path in chunk:
            focus = focus_results.get(path)
            det = detections.get(path)
            cls_result = classifications.get(path, {})
            color_data = cls_result.get("color_exposure", {})

            analysis = {
                "focus":          focus,
                "detection":      det,
                "classification": cls_result,
                "caption":        captions.get(path),
                "identity":       identities.get(path, {}),
                "quality":        compute_quality_score(focus, det, color_data),
            }
            yield path, analysis

    # ─────────────────────────────────────────────────────────────────────────
    #  Identity phase — processes one image at a time to minimise RAM
    # ─────────────────────────────────────────────────────────────────────────

    def _identify_chunk(self, chunk: List[str],
                        detections: dict,
                        db) -> dict:
        """
        Run identity re-ID for one chunk.
        RGB arrays are decoded one image at a time and freed immediately
        after embedding extraction — no accumulation.
        """
        from modules import identity as id_mod
        from modules.raw_loader import load_any_as_pil

        results = {}

        cat_class_names = {
            "cat","Tabby Cat","Tuxedo Cat","Calico Cat","Black Cat",
            "White Cat","Grey Cat","Orange Cat","Tortoiseshell Cat",
            "Siamese Cat","Persian Cat","Bengal Cat","Maine Coon Cat",
            "Ragdoll Cat","British Shorthair Cat","Scottish Fold Cat",
            "Spotted Cat","Striped Cat",
        }

        for path in chunk:
            if self._stop_requested():
                break

            det          = detections.get(path) or {}
            person_boxes = det.get("person_boxes", []) if isinstance(det, dict) else []
            animal_boxes = det.get("animal_boxes", []) if isinstance(det, dict) else []
            det_animals  = set(det.get("animals") or [])
            has_cat      = bool(det_animals & cat_class_names) or \
                           "cat" in " ".join(det_animals).lower()

            # Skip identity entirely if nothing interesting detected
            if not person_boxes and not (has_cat and animal_boxes):
                continue

            # Decode RGB for this image only
            pil_img = load_any_as_pil(path)
            if pil_img is None:
                continue

            rgb = np.array(pil_img.convert("RGB"))
            pil_img.close()
            del pil_img

            people_ids = []
            cat_ids    = []
            
            # Per-photo exclusivity: once a subject is claimed by one box,
            # remove it from the candidate pool for remaining boxes in the
            # same image. Prevents "everyone is Bre" data loss.
            claimed_person_ids: set = set()
            claimed_cat_ids: set    = set()
            # Per-run dedup: one sighting row per subject per photo, regardless
            # of how many YOLO boxes matched that subject.
            seen_today: set = set()

            # Person re-ID
            if person_boxes and id_mod._face_app is not None:
                for box in person_boxes:
                    try:
                        emb, crop = id_mod.extract_face_embedding(rgb, box)
                        if emb is not None and crop is not None:
                            result = id_mod.identify_subject(
                                emb, crop, "person", path, db,
                                exclude_ids=claimed_person_ids,
                                seen_today=seen_today)
                            people_ids.append(result)
                            claimed_person_ids.add(result["subject_id"])
                    except Exception:
                        logger.debug(traceback.format_exc())

            # Cat re-ID
            if has_cat and animal_boxes and id_mod._clip_model is not None:
                for box in animal_boxes:
                    try:
                        emb, crop = id_mod.extract_cat_embedding(rgb, box)
                        if emb is not None and crop is not None:
                            result = id_mod.identify_subject(
                                emb, crop, "cat", path, db,
                                exclude_ids=claimed_cat_ids,
                                seen_today=seen_today)
                            cat_ids.append(result)
                            claimed_cat_ids.add(result["subject_id"])
                    except Exception:
                        logger.debug(traceback.format_exc())

            # Free RGB immediately — don't let it accumulate
            del rgb

            if people_ids or cat_ids:
                results[path] = {"people": people_ids, "cats": cat_ids}

        return results
