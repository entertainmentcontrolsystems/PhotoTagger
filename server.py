"""
server.py — PhotoTagger Local API Server
─────────────────────────────────────────
Flask REST API that wraps the analysis pipeline.
The Adobe Bridge CEP extension talks to this server on localhost:7842.

Endpoints:
  GET  /health           — check server is alive, returns model load status
  POST /load_models      — load AI models (call once on startup)
  POST /start            — start tagging a folder
  GET  /status           — current job progress (poll every ~1s)
  POST /stop             — request job stop
  GET  /log              — retrieve recent log entries (last N lines)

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
        _log("Loading AI models…")
        _pipeline = AnalysisPipeline(config)
        _pipeline.load_models(progress_cb=lambda m: _log(m))
        _exiftool = find_exiftool(config.EXIFTOOL_PATH)
        if _exiftool:
            _log(f"ExifTool found: {_exiftool}", "success")
        else:
            _log("ExifTool NOT found — metadata writing will fail.", "warning")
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
        _log(f"Done — {_job['tagged']} tagged, {_job['skipped']} skipped, "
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
    _log("PhotoTagger server starting on port 7842…")
    # Auto-load models on server start
    t = threading.Thread(target=_load_models_thread, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)
