"""
main.py — PhotoTagger
─────────────────────
AI-powered photo metadata tagger for Adobe Lightroom Classic and Bridge.

Analyzes focus quality, people, animals, objects, and scene content — then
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
from modules.pipeline    import AnalysisPipeline
from modules.metadata    import write_metadata, is_already_tagged, find_exiftool
from modules.identity_ui import IdentityPanel
from search_panel import SearchPanel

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
                # Use Path to normalize separators — avoids D:/folder\_file.ARW
                paths.append(Path(root, f).as_posix())
    return sorted(paths)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

class PhotoTaggerApp:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PhotoTagger — AI Metadata")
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
        self.root.rowconfigure(5, weight=1)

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
        tk.Button(picker, text="Browse…", command=self._browse,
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

        self.identity_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Identity recognition",
                       variable=self.identity_var,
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
            val = tk.Label(grp, text="—", font=("Segoe UI Semibold", 18),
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

        # ── Tab notebook (Tagger / Identities) ──────────────────────────────
        style = ttk.Style()
        style.configure("Dark.TNotebook",
                        background=BG, borderwidth=0)
        style.configure("Dark.TNotebook.Tab",
                        background=BG2, foreground=FG_DIM,
                        padding=[14, 4])
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", BG)],
                  foreground=[("selected", FG)])

        self._notebook = ttk.Notebook(self.root, style="Dark.TNotebook")
        self._notebook.grid(row=5, column=0, sticky="nsew", padx=0, pady=0)
        self.root.rowconfigure(5, weight=1)

        # Tab 1 — main activity log (move log into tab)
        log_tab = tk.Frame(self._notebook, bg=BG)
        log_tab.columnconfigure(0, weight=1)
        log_tab.rowconfigure(1, weight=1)
        self._notebook.add(log_tab, text="  Activity Log  ")

        tk.Label(log_tab, text="Activity Log", font=FONT_HEAD,
                 bg=BG, fg=FG_DIM).grid(row=0, column=0, sticky="w",
                                         padx=18, pady=(4, 0))

        self.log_text = tk.Text(log_tab, height=12, font=FONT_MONO,
                                 bg=BG2, fg=FG, insertbackground=FG,
                                 relief="flat", wrap="none",
                                 state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=18, pady=4)

        log_sb = ttk.Scrollbar(log_tab, command=self.log_text.yview)
        log_sb.grid(row=1, column=1, sticky="ns", pady=4)
        self.log_text.configure(yscrollcommand=log_sb.set)

        self.log_text.tag_configure("info",    foreground=FG)
        self.log_text.tag_configure("success", foreground=SUCCESS)
        self.log_text.tag_configure("warning", foreground=WARNING)
        self.log_text.tag_configure("error",   foreground=ERROR)
        self.log_text.tag_configure("dim",     foreground=FG_DIM)

        # Tab 2 — identity review
        self._identity_panel = None   # lazy-loaded when tab is first shown
        self._id_tab_frame   = tk.Frame(self._notebook, bg=BG)
        # Must configure tab frame to expand — otherwise children don't fill it
        self._id_tab_frame.columnconfigure(0, weight=1)
        self._id_tab_frame.rowconfigure(0, weight=1)
        self._notebook.add(self._id_tab_frame, text="  Identities  ")

        # Tab 3 — CLIP semantic search
        self._search_tab_frame = tk.Frame(self._notebook, bg=BG)
        self._search_tab_frame.columnconfigure(0, weight=1)
        self._search_tab_frame.rowconfigure(0, weight=1)
        self._search_panel = None   # lazy-loaded
        self._notebook.add(self._search_tab_frame, text="  Search  ")

        self._notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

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
        self.btn_load.configure(state="disabled", text="Loading…")
        self._log("Loading AI models — this takes ~30 s on first run (downloads weights)…",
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
            kwargs={"run_identity": self.identity_var.get()},
            daemon=True
        )
        self.worker_thread.start()

    def _worker(self, folder: str, run_identity: bool = True):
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
            chunk_size = getattr(config, "CHUNK_SIZE", None) or 50

            def on_image_done(path, analysis, idx, total):
                pct = (idx / total) * 100
                self._set_progress(pct, path)
                elapsed = int(time.time() - start_time)
                mins, secs = divmod(elapsed, 60)
                self._update_stat("elapsed",
                                  f"{mins}m{secs:02d}s" if mins else f"{secs}s")
                # Show chunk progress in current file label
                chunk_num = (idx - 1) // chunk_size + 1
                total_chunks = (total + chunk_size - 1) // chunk_size
                short = Path(path).name
                self._set_progress(pct,
                    f"Chunk {chunk_num}/{total_chunks} — {short}")

            for img_path, analysis in self.pipeline.run(images, callback=on_image_done, run_identity=run_identity):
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
                    quality = analysis.get("quality", {})
                    if focus:
                        parts.append(f"{focus['label']} ({focus['score']})")
                    if quality:
                        parts.append(f"Q:{quality.get('quality_score', '?')}")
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
                    # Add identity names to summary — deduplicated
                    identity = analysis.get("identity", {})
                    seen_ids = set()
                    for p in identity.get("people", []):
                        kw = p.get("keyword", "")
                        if kw and kw not in seen_ids:
                            seen_ids.add(kw)
                            parts.append(kw)
                    for c in identity.get("cats", []):
                        kw = c.get("keyword", "")
                        if kw and kw not in seen_ids:
                            seen_ids.add(kw)
                            parts.append(kw)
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
            self._log("Fatal error — full traceback:", "error")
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
                f"Done — {stats['tagged']} tagged, {stats['skipped']} skipped, "
                f"{stats['errors']} errors  ({elapsed_str})",
                "success" if stats["errors"] == 0 else "warning"
            )
            self.msg_queue.put(("done",))
            
            # Auto-refresh identity panel after run if identity was active
            if run_identity:
                self.msg_queue.put(("identity_refresh",))

    def _stop_worker(self):
        self.stop_event.set()
        self._log("Stop requested…", "warning")
        self.btn_stop.configure(state="disabled")

    def _on_tab_changed(self, event):
        """Lazy-load identity panel when user first clicks the Identities tab."""
        tab_idx = self._notebook.index(self._notebook.select())
        if tab_idx == 1 and self._identity_panel is None:
            if self.exiftool_path:
                self._identity_panel = IdentityPanel(
                    self._id_tab_frame,
                    exiftool_path = self.exiftool_path,
                    keyword_root  = config.KEYWORD_ROOT,
                    on_status     = self._set_status,
                )
                self._identity_panel.grid(row=0, column=0, sticky="nsew")
            else:
                tk.Label(
                    self._id_tab_frame,
                    text="ExifTool is required for identity keyword rewriting. Install ExifTool and restart PhotoTagger.",
                    bg=BG, fg=WARNING, font=FONT_MAIN
                ).pack(expand=True)
        if tab_idx == 1 and self._identity_panel:
            self._identity_panel.refresh(auto=True)

        if tab_idx == 2 and self._search_panel is None:
            from pathlib import Path as _Path
            index_dir = _Path(__file__).parent / "clip_index"
            self._search_panel = SearchPanel(
                parent     = self._search_tab_frame,
                index_dir  = index_dir,
                on_action  = self._on_search_action,
            )
            self._search_panel.grid(row=0, column=0, sticky="nsew")

    def _on_search_action(self, action: str, paths: list):
        """Handle actions from the Search panel."""
        import subprocess, sys, os
        if action == "reveal":
            for p in paths:
                if sys.platform == "win32":
                    subprocess.run(["explorer", "/select,", p.replace("/", "\\")])
                else:
                    subprocess.run(["xdg-open", str(__import__("pathlib").Path(p).parent)])
        elif action == "open":
            for p in paths:
                if sys.platform == "win32":
                    os.startfile(p.replace("/", "\\"))
                else:
                    subprocess.run(["xdg-open", p])
        elif action == "tag":
            # Set folder to parent of first selected image and start tagging
            if paths:
                from pathlib import Path as _P
                folder = str(_P(paths[0]).parent)
                self.folder_var.set(folder)
                self._log(
                    f"Search: {len(paths)} image(s) selected from {folder} — "
                    "click Start Tagging to process", "info")
                self._notebook.select(0)   # switch back to Activity Log tab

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

                elif kind == "identity_refresh":
                    if self._identity_panel is not None:
                        try:
                            self._identity_panel.refresh(auto=True)
                        except Exception:
                            pass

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
