"""
search_panel.py — CLIP semantic search panel for PhotoTagger v3
Named collections, configurable result count, folder management.
"""

import json
import queue
import shutil
import threading
from pathlib import Path
from typing import Callable

import tkinter as tk
from tkinter import filedialog, ttk, messagebox, simpledialog
from PIL import Image, ImageTk


# ── Colours ───────────────────────────────────────────────────────────────────
THUMB_BG   = "#1e1e2e"
CARD_BG    = "#2a2a3e"
SELECT_COL = "#7c6af7"
FG         = "#cdd6f4"
FG_DIM     = "#6c7086"
ACCENT     = "#7c6af7"
BG3        = "#383850"
SUCCESS    = "#50fa7b"
WARNING    = "#f1fa8c"
ERROR      = "#ff5555"
FONT       = ("Segoe UI", 10)
FONT_SM    = ("Segoe UI", 9)
FONT_XS    = ("Segoe UI", 8)
FONT_BOLD  = ("Segoe UI Semibold", 10)
FONT_MONO  = ("Consolas", 9)

THUMB_SIZE = (180, 135)


def _extract_features(raw_output):
    """Safely extract float32 tensor from CLIP output regardless of transformers version."""
    import torch
    import torch.nn.functional as F
    if isinstance(raw_output, torch.Tensor):
        return F.normalize(raw_output.float(), dim=-1)
    for attr in ("pooler_output", "last_hidden_state"):
        val = getattr(raw_output, attr, None)
        if val is not None:
            if val.dim() == 3:
                val = val[:, 0, :]
            return F.normalize(val.float(), dim=-1)
    raise ValueError(f"Cannot extract features from {type(raw_output)}")


def make_thumbnail(path: str) -> ImageTk.PhotoImage | None:
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(THUMB_SIZE, Image.LANCZOS)
        return ImageTk.PhotoImage(img)
    except Exception:
        pass
    try:
        import rawpy
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
        img = Image.fromarray(rgb)
        img.thumbnail(THUMB_SIZE, Image.LANCZOS)
        return ImageTk.PhotoImage(img)
    except Exception:
        return None


# ── Collection management ─────────────────────────────────────────────────────

COLLECTIONS_FILE = "collections.json"   # relative to base_dir


def load_collections(base_dir: Path) -> dict:
    """
    Load named collections from disk.
    Format: { "name": { "folders": [...], "index_dir": "clip_index/name" } }
    """
    path = base_dir / COLLECTIONS_FILE
    if path.exists():
        with open(path) as f:
            return json.load(f)
    # Migrate legacy single index if it exists
    legacy = base_dir / "clip_index"
    if legacy.exists() and (legacy / "meta.json").exists():
        return {"Default": {
            "folders": [],
            "index_dir": str(legacy),
            "description": "Migrated from legacy index",
        }}
    return {}


def save_collections(base_dir: Path, collections: dict):
    with open(base_dir / COLLECTIONS_FILE, "w") as f:
        json.dump(collections, f, indent=2)


def get_index_dir(base_dir: Path, collection_name: str) -> Path:
    """Get the index directory for a named collection."""
    safe = collection_name.replace(" ", "_").replace("/", "_")
    return base_dir / "clip_index" / safe


# ── CLIP model cache ──────────────────────────────────────────────────────────

_clip_cache: dict = {}


def _get_clip(index_dir: Path):
    key = str(index_dir)
    if key in _clip_cache:
        return _clip_cache[key]

    import faiss, torch, numpy as np
    from transformers import CLIPModel, CLIPProcessor
    import os
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    meta_path = index_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No index at {index_dir}. Build one first via ⚙ Manage Collections.")
    with open(meta_path) as f:
        meta = json.load(f)
    with open(index_dir / "manifest.json") as f:
        paths = json.load(f)

    faiss_index = faiss.read_index(str(index_dir / "images.index"))
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model_id  = meta["model"]
    processor = CLIPProcessor.from_pretrained(model_id)
    model     = CLIPModel.from_pretrained(
        model_id,
        torch_dtype=__import__("torch").float16 if device == "cuda"
                    else __import__("torch").float32,
    ).to(device).eval()

    _clip_cache[key] = dict(
        index=faiss_index, paths=paths, model=model,
        processor=processor, device=device)
    return _clip_cache[key]


def _invalidate_cache(index_dir: Path):
    _clip_cache.pop(str(index_dir), None)


def _text_search(index_dir: Path, query: str, top_k: int) -> list[dict]:
    import torch
    c = _get_clip(index_dir)
    inputs = c["processor"](text=[query], return_tensors="pt",
                             padding=True).to(c["device"])
    with torch.no_grad():
        feats = _extract_features(c["model"].get_text_features(**inputs))
    dists, idxs = c["index"].search(feats.cpu().numpy(), top_k)
    return [{"path": c["paths"][i], "score": float(d)}
            for d, i in zip(dists[0], idxs[0]) if i >= 0]


def _image_search(index_dir: Path, ref_path: str, top_k: int) -> list[dict]:
    import torch
    c = _get_clip(index_dir)
    img    = Image.open(ref_path).convert("RGB")
    inputs = c["processor"](images=[img], return_tensors="pt").to(c["device"])
    with torch.no_grad():
        feats = _extract_features(c["model"].get_image_features(**inputs))
    dists, idxs = c["index"].search(feats.cpu().numpy(), top_k)
    return [{"path": c["paths"][i], "score": float(d)}
            for d, i in zip(dists[0], idxs[0]) if i >= 0]


# ── Result card ───────────────────────────────────────────────────────────────

class ResultCard(tk.Frame):
    def __init__(self, master, result, on_toggle, **kw):
        super().__init__(master, bg=CARD_BG, cursor="hand2",
                         highlightthickness=1, highlightbackground=BG3, **kw)
        self.path      = result["path"]
        self.score     = result["score"]
        self.selected  = False
        self.on_toggle = on_toggle
        self._thumb    = None
        self._build()
        self._bind_all(self)

    def _build(self):
        self.canvas = tk.Canvas(self, width=THUMB_SIZE[0], height=THUMB_SIZE[1],
                                bg="#333", highlightthickness=0)
        self.canvas.pack(padx=6, pady=(6, 2))
        name  = Path(self.path).name
        short = name if len(name) <= 24 else name[:11] + "…" + name[-10:]
        tk.Label(self, text=short, bg=CARD_BG, fg=FG,
                 font=FONT_MONO, anchor="center",
                 wraplength=THUMB_SIZE[0]).pack(fill="x", padx=6)
        pct = int(self.score * 100)
        bar = "▮" * int(self.score * 14) + "▯" * (14 - int(self.score * 14))
        tk.Label(self, text=f"{bar} {pct}%", bg=CARD_BG, fg=FG_DIM,
                 font=FONT_XS).pack(pady=(0, 6))

    def _bind_all(self, w):
        w.bind("<Button-1>", self._click)
        for c in w.winfo_children():
            self._bind_all(c)

    def load_thumb(self, photo):
        self._thumb = photo
        if photo:
            self.canvas.create_image(THUMB_SIZE[0]//2, THUMB_SIZE[1]//2,
                                     anchor="center", image=photo)
        else:
            self.canvas.create_text(THUMB_SIZE[0]//2, THUMB_SIZE[1]//2,
                                    text="?", fill="#666", font=("", 24))

    def _click(self, _e=None):
        self.selected = not self.selected
        col = SELECT_COL if self.selected else BG3
        self.configure(highlightbackground=col,
                       highlightthickness=2 if self.selected else 1)
        self.on_toggle(self.path, self.selected)
        return "break"

    def set_selected(self, val):
        if self.selected != val:
            self._click()


# ── Collection manager dialog ─────────────────────────────────────────────────

class CollectionManagerDialog(tk.Toplevel):
    """
    Modal dialog for managing named photo collections.
    Each collection has a name, a list of folders, and its own CLIP index.
    """

    def __init__(self, parent, base_dir: Path, on_change: Callable):
        super().__init__(parent)
        self.base_dir  = base_dir
        self.on_change = on_change
        self.title("Manage Collections")
        self.configure(bg=THUMB_BG)
        self.geometry("680x520")
        self.resizable(True, True)
        self.grab_set()

        self._collections = load_collections(base_dir)
        self._selected    = None
        self._build()
        self._refresh_list()

    def _build(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ── Left: collection list ─────────────────────────────────────────────
        left = tk.Frame(self, bg=THUMB_BG, width=200)
        left.grid(row=0, column=0, sticky="nsew", padx=(8,4), pady=8)
        left.grid_propagate(False)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        tk.Label(left, text="Collections", font=FONT_BOLD,
                 bg=THUMB_BG, fg=FG).grid(row=0, column=0, sticky="w", pady=(0,4))

        self._listbox = tk.Listbox(left, bg=CARD_BG, fg=FG,
                                    selectbackground=ACCENT,
                                    font=FONT_SM, relief="flat",
                                    highlightthickness=0)
        self._listbox.grid(row=1, column=0, sticky="nsew")
        self._listbox.bind("<<ListboxSelect>>", self._on_select)

        btn_row = tk.Frame(left, bg=THUMB_BG)
        btn_row.grid(row=2, column=0, sticky="ew", pady=(4,0))
        tk.Button(btn_row, text="+ New", command=self._new_collection,
                  bg=ACCENT, fg="white", relief="flat", padx=8, pady=3,
                  font=FONT_SM, cursor="hand2").pack(side="left")
        tk.Button(btn_row, text="✕ Delete", command=self._delete_collection,
                  bg="#3a1a1a", fg=ERROR, relief="flat", padx=8, pady=3,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(4,0))

        # ── Right: collection detail ──────────────────────────────────────────
        right = tk.Frame(self, bg=THUMB_BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(4,8), pady=8)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        tk.Label(right, text="Folders in this collection",
                 font=FONT_BOLD, bg=THUMB_BG, fg=FG).grid(
                     row=0, column=0, sticky="w")
        tk.Label(right,
                 text="Each collection gets its own index — search only shows results from selected collection",
                 font=FONT_XS, bg=THUMB_BG, fg=FG_DIM).grid(
                     row=1, column=0, sticky="w", pady=(0,4))

        # Folder list
        fl_frame = tk.Frame(right, bg=CARD_BG)
        fl_frame.grid(row=2, column=0, sticky="nsew")
        fl_frame.columnconfigure(0, weight=1)
        fl_frame.rowconfigure(0, weight=1)

        self._folder_lb = tk.Listbox(fl_frame, bg=CARD_BG, fg=FG,
                                      selectbackground=ACCENT,
                                      font=FONT_MONO, relief="flat",
                                      highlightthickness=0)
        self._folder_lb.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(fl_frame, command=self._folder_lb.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._folder_lb.configure(yscrollcommand=sb.set)

        folder_btns = tk.Frame(right, bg=THUMB_BG)
        folder_btns.grid(row=3, column=0, sticky="ew", pady=(4,0))
        tk.Button(folder_btns, text="+ Add Folder",
                  command=self._add_folder,
                  bg=BG3, fg=FG, relief="flat", padx=8, pady=3,
                  font=FONT_SM, cursor="hand2").pack(side="left")
        tk.Button(folder_btns, text="− Remove Selected",
                  command=self._remove_folder,
                  bg=BG3, fg=FG_DIM, relief="flat", padx=8, pady=3,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(4,0))

        # Index status + build button
        self._index_status = tk.Label(right, text="",
                                       font=FONT_SM, bg=THUMB_BG, fg=FG_DIM)
        self._index_status.grid(row=4, column=0, sticky="w", pady=(8,0))

        self._progress_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self._progress_var,
                 font=FONT_XS, bg=THUMB_BG, fg=FG_DIM,
                 anchor="w").grid(row=5, column=0, sticky="ew")

        btn_row2 = tk.Frame(right, bg=THUMB_BG)
        btn_row2.grid(row=6, column=0, sticky="ew", pady=(4,0))
        tk.Button(btn_row2, text="⚙ Build / Update Index",
                  command=self._build_index,
                  bg=ACCENT, fg="white", relief="flat", padx=12, pady=5,
                  font=FONT_BOLD, cursor="hand2").pack(side="left")
        tk.Button(btn_row2, text="🗑 Delete Index",
                  command=self._delete_index,
                  bg=BG3, fg=FG_DIM, relief="flat", padx=8, pady=5,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(8,0))

        # Close
        tk.Button(self, text="Close", command=self._close,
                  bg=BG3, fg=FG, relief="flat", padx=16, pady=4,
                  font=FONT_SM, cursor="hand2").grid(
                      row=1, column=0, columnspan=2, pady=(0,8))

    def _refresh_list(self):
        self._listbox.delete(0, "end")
        for name in self._collections:
            self._listbox.insert("end", name)

    def _on_select(self, _e=None):
        sel = self._listbox.curselection()
        if not sel:
            return
        self._selected = self._listbox.get(sel[0])
        coll = self._collections[self._selected]
        self._folder_lb.delete(0, "end")
        for f in coll.get("folders", []):
            self._folder_lb.insert("end", f)
        self._update_index_status()

    def _update_index_status(self):
        if not self._selected:
            return
        idx_dir = get_index_dir(self.base_dir, self._selected)
        meta    = idx_dir / "meta.json"
        if meta.exists():
            with open(meta) as f:
                m = json.load(f)
            self._index_status.configure(
                text=f"✓ Index: {m.get('total','?')} images  ·  "
                     f"built {m.get('built','')[:10]}",
                fg=SUCCESS)
        else:
            self._index_status.configure(
                text="No index yet — click Build to create one", fg=WARNING)

    def _new_collection(self):
        name = simpledialog.askstring("New Collection",
                                       "Collection name (e.g. 'Professional', 'Personal'):",
                                       parent=self)
        if not name or not name.strip():
            return
        name = name.strip()
        if name in self._collections:
            messagebox.showwarning("Exists", f"'{name}' already exists.")
            return
        self._collections[name] = {"folders": []}
        save_collections(self.base_dir, self._collections)
        self._refresh_list()
        self.on_change()

    def _delete_collection(self):
        if not self._selected:
            return
        if not messagebox.askyesno("Delete",
                f"Delete collection '{self._selected}'?\n\n"
                "The index files will also be removed. Photos are NOT deleted."):
            return
        idx_dir = get_index_dir(self.base_dir, self._selected)
        if idx_dir.exists():
            shutil.rmtree(idx_dir)
        del self._collections[self._selected]
        save_collections(self.base_dir, self._collections)
        self._selected = None
        self._refresh_list()
        self._folder_lb.delete(0, "end")
        self._index_status.configure(text="")
        self.on_change()

    def _add_folder(self):
        if not self._selected:
            messagebox.showinfo("Select Collection",
                                "Select or create a collection first.")
            return
        folder = filedialog.askdirectory(title="Add folder to collection")
        if not folder:
            return
        folders = self._collections[self._selected].setdefault("folders", [])
        if folder not in folders:
            folders.append(folder)
            save_collections(self.base_dir, self._collections)
            self._folder_lb.insert("end", folder)

    def _remove_folder(self):
        if not self._selected:
            return
        sel = self._folder_lb.curselection()
        if not sel:
            return
        folder = self._folder_lb.get(sel[0])
        self._collections[self._selected]["folders"].remove(folder)
        save_collections(self.base_dir, self._collections)
        self._folder_lb.delete(sel[0])

    def _build_index(self):
        if not self._selected:
            messagebox.showinfo("Select Collection",
                                "Select a collection first.")
            return
        folders = self._collections[self._selected].get("folders", [])
        if not folders:
            messagebox.showwarning("No Folders",
                "Add at least one folder to this collection before building.")
            return

        idx_dir = get_index_dir(self.base_dir, self._selected)
        self._progress_var.set("Starting index build…")
        self._index_status.configure(text="Building…", fg=WARNING)

        def worker():
            try:
                from index_images import build_index
                import os
                os.environ["HF_HUB_DISABLE_XET"] = "1"
                total_added = 0
                total_imgs  = 0
                for folder in folders:
                    self._progress_var.set(
                        f"Indexing {Path(folder).name}…")
                    def cb(n, t, p, _f=folder):
                        self._progress_var.set(
                            f"{Path(_f).name}: {n}/{t} — {Path(p).name}")
                    added, total = build_index(
                        folder     = folder,
                        output_dir = idx_dir,
                        progress_cb = cb,
                    )
                    total_added += added
                    total_imgs   = total
                _invalidate_cache(idx_dir)
                self._progress_var.set(
                    f"Done — {total_added} new, {total_imgs} total")
                self.after(0, self._update_index_status)
                self.after(0, self.on_change)
            except Exception as e:
                self._progress_var.set(f"Error: {e}")
                self._index_status.configure(text="Build failed", fg=ERROR)

        threading.Thread(target=worker, daemon=True).start()

    def _delete_index(self):
        if not self._selected:
            return
        idx_dir = get_index_dir(self.base_dir, self._selected)
        if not idx_dir.exists():
            return
        if messagebox.askyesno("Delete Index",
                f"Delete the index for '{self._selected}'?\n"
                "You can rebuild it at any time. Photos are NOT deleted."):
            shutil.rmtree(idx_dir)
            _invalidate_cache(idx_dir)
            self._update_index_status()
            self.on_change()

    def _close(self):
        self.on_change()
        self.destroy()


# ── Main search panel ─────────────────────────────────────────────────────────

class SearchPanel(tk.Frame):

    def __init__(self, parent, index_dir: Path,
                 on_action: Callable, top_k: int = 30, **kw):
        super().__init__(parent, bg=THUMB_BG, **kw)
        # base_dir is one level up from legacy index_dir
        self.base_dir  = index_dir.parent if index_dir.name == "clip_index" \
                         else index_dir
        self.on_action = on_action
        self._top_k    = top_k
        self._cards:   list[ResultCard] = []
        self._selected: set[str] = set()
        self._q = queue.Queue()
        self._loading = False
        self._collections: dict = {}
        self._active_collection: str | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build()
        self._poll()
        self._refresh_collections()

    def _build(self):
        # ── Top bar ───────────────────────────────────────────────────────────
        top = tk.Frame(self, bg=CARD_BG, pady=6, padx=8)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)

        # Collection selector
        coll_frame = tk.Frame(top, bg=CARD_BG)
        coll_frame.grid(row=0, column=0, sticky="ew", padx=(0,8))
        tk.Label(coll_frame, text="Collection:", font=FONT_SM,
                 bg=CARD_BG, fg=FG_DIM).pack(side="left", padx=(0,4))
        self._coll_var = tk.StringVar(value="— none —")
        self._coll_menu = ttk.Combobox(coll_frame, textvariable=self._coll_var,
                                        state="readonly", width=18,
                                        font=FONT_SM)
        self._coll_menu.pack(side="left")
        self._coll_menu.bind("<<ComboboxSelected>>", self._on_collection_change)

        tk.Button(coll_frame, text="⚙ Manage",
                  command=self._open_manager,
                  bg=BG3, fg=FG_DIM, relief="flat", padx=8, pady=2,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(4,0))

        # Search entry
        entry_wrap = tk.Frame(top, bg=BG3, highlightthickness=1,
                               highlightbackground=ACCENT)
        entry_wrap.grid(row=0, column=1, sticky="ew", padx=(0,6))
        self._entry = tk.Entry(entry_wrap, font=FONT, bg=BG3, fg=FG,
                               insertbackground=FG, relief="flat", bd=6)
        self._entry.pack(fill="x", ipady=4)
        self._entry.insert(0, "Describe what you're looking for…")
        self._entry.config(fg=FG_DIM)
        self._entry.bind("<FocusIn>",  self._clear_ph)
        self._entry.bind("<FocusOut>", self._restore_ph)
        self._entry.bind("<Return>",   self._on_search)
        self._ph_active = True

        # Search buttons
        btn_frame = tk.Frame(top, bg=CARD_BG)
        btn_frame.grid(row=0, column=2, sticky="e")
        tk.Button(btn_frame, text="🔍 Search", command=self._on_search,
                  bg=ACCENT, fg="white", relief="flat", padx=10, pady=4,
                  font=FONT_BOLD, cursor="hand2").pack(side="left", padx=(0,4))
        tk.Button(btn_frame, text="⌕ Similar Image",
                  command=self._on_img_search,
                  bg=BG3, fg=FG_DIM, relief="flat", padx=8, pady=4,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(0,4))

        # Result count control
        count_frame = tk.Frame(top, bg=CARD_BG)
        count_frame.grid(row=1, column=0, columnspan=3, sticky="ew",
                         pady=(4,0))
        tk.Label(count_frame, text="Results:", font=FONT_SM,
                 bg=CARD_BG, fg=FG_DIM).pack(side="left")
        self._count_var = tk.IntVar(value=self._top_k)
        for n in (30, 50, 100, 200, 500):
            tk.Radiobutton(count_frame, text=str(n), variable=self._count_var,
                           value=n, bg=CARD_BG, fg=FG_DIM,
                           selectcolor=CARD_BG, activebackground=CARD_BG,
                           activeforeground=FG, font=FONT_SM).pack(
                               side="left", padx=2)

        self._status_var = tk.StringVar(value="")
        tk.Label(count_frame, textvariable=self._status_var,
                 bg=CARD_BG, fg=FG_DIM, font=FONT_SM).pack(
                     side="right", padx=8)

        # ── Scrollable results grid ───────────────────────────────────────────
        outer = tk.Frame(self, bg=THUMB_BG)
        outer.grid(row=1, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(outer, bg=THUMB_BG, highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(outer, orient="vertical", command=self._canvas.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=sb.set)

        self._grid = tk.Frame(self._canvas, bg=THUMB_BG)
        self._cwin = self._canvas.create_window((0,0), window=self._grid,
                                                 anchor="nw")
        self._grid.bind("<Configure>",
            lambda e: self._canvas.configure(
                scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>",
            lambda e: self._canvas.itemconfig(self._cwin, width=e.width))
        self._canvas.bind("<MouseWheel>",
            lambda e: self._canvas.yview_scroll(-1*(e.delta//120), "units"))

        # ── Action bar ────────────────────────────────────────────────────────
        actions = tk.Frame(self, bg=CARD_BG, pady=5, padx=8)
        actions.grid(row=2, column=0, sticky="ew")

        self._sel_lbl = tk.Label(actions, text="0 selected",
                                  bg=CARD_BG, fg=FG_DIM, font=FONT_SM)
        self._sel_lbl.pack(side="left")
        tk.Button(actions, text="Select All / None",
                  command=self._toggle_all,
                  bg=BG3, fg=FG_DIM, relief="flat", padx=8, pady=2,
                  font=FONT_SM, cursor="hand2").pack(side="left", padx=(8,0))

        for label, action, col in [
            ("▶ Tag Selected",        "tag",    ACCENT),
            ("⎋ Open in Viewer",      "open",   BG3),
            ("📁 Reveal in Explorer", "reveal", BG3),
        ]:
            tk.Button(actions, text=label,
                      command=lambda a=action: self._dispatch(a),
                      bg=col, fg="white" if col == ACCENT else FG,
                      relief="flat", padx=10, pady=2,
                      font=FONT_SM, cursor="hand2"
                      ).pack(side="right", padx=(4,0))

    # ── Collections ───────────────────────────────────────────────────────────

    def _refresh_collections(self):
        self._collections = load_collections(self.base_dir)
        names = list(self._collections.keys())
        self._coll_menu["values"] = names
        if names and self._active_collection not in names:
            self._active_collection = names[0]
            self._coll_var.set(names[0])
            self._update_status()
        elif not names:
            self._coll_var.set("— no collections —")
            self._active_collection = None
            self._status_var.set(
                "No collections yet — click ⚙ Manage to create one")

    def _on_collection_change(self, _e=None):
        self._active_collection = self._coll_var.get()
        self._clear_results()
        self._update_status()

    def _update_status(self):
        if not self._active_collection:
            return
        idx_dir = get_index_dir(self.base_dir, self._active_collection)
        meta    = idx_dir / "meta.json"
        if meta.exists():
            with open(meta) as f:
                m = json.load(f)
            self._status_var.set(
                f"✓ {self._active_collection}: {m.get('total','?')} images indexed")
        else:
            self._status_var.set(
                f"'{self._active_collection}' has no index yet — use ⚙ Manage to build one")

    def _open_manager(self):
        CollectionManagerDialog(self, self.base_dir,
                                on_change=self._refresh_collections)

    # ── Placeholder ───────────────────────────────────────────────────────────

    def _clear_ph(self, _e=None):
        if self._ph_active:
            self._entry.delete(0, "end")
            self._entry.config(fg=FG)
            self._ph_active = False

    def _restore_ph(self, _e=None):
        if not self._entry.get().strip():
            self._entry.insert(0, "Describe what you're looking for…")
            self._entry.config(fg=FG_DIM)
            self._ph_active = True

    # ── Search ────────────────────────────────────────────────────────────────

    def _on_search(self, _e=None):
        q = self._entry.get().strip()
        if not q or self._ph_active:
            return
        if not self._active_collection:
            self._status_var.set("Select a collection first.")
            return
        self._start_search(query=q)

    def _on_img_search(self):
        path = filedialog.askopenfilename(
            title="Choose reference image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.arw *.cr2 *.nef *.webp")])
        if path:
            self._entry.delete(0, "end")
            self._entry.insert(0, Path(path).name)
            self._ph_active = False
            self._start_search(ref_image=path)

    def _start_search(self, query="", ref_image=""):
        if self._loading or not self._active_collection:
            return
        idx_dir = get_index_dir(self.base_dir, self._active_collection)
        self._loading = True
        self._clear_results()
        top_k = self._count_var.get()
        self._status_var.set(f"Searching '{self._active_collection}'…")

        def worker():
            try:
                results = (_image_search(idx_dir, ref_image, top_k)
                           if ref_image
                           else _text_search(idx_dir, query, top_k))
                self._q.put(("results", results))
            except Exception as e:
                self._q.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # ── Queue ─────────────────────────────────────────────────────────────────

    def _poll(self):
        try:
            while True:
                kind, data = self._q.get_nowait()
                if kind == "results":
                    self._render(data)
                elif kind == "thumb":
                    path, photo = data
                    for card in self._cards:
                        if card.path == path:
                            card.load_thumb(photo)
                            break
                elif kind == "error":
                    self._status_var.set(data)
                    self._loading = False
        except queue.Empty:
            pass
        self.after(50, self._poll)

    # ── Render ────────────────────────────────────────────────────────────────

    def _render(self, results):
        self._loading = False
        n = len(results)
        self._status_var.set(
            f"{n} result{'s' if n != 1 else ''} from "
            f"'{self._active_collection}'")

        cw   = self._canvas.winfo_width()
        cols = max(2, min(8, cw // (THUMB_SIZE[0] + 20))) if cw > 1 else 4

        for i, result in enumerate(results):
            r, c = divmod(i, cols)
            card = ResultCard(self._grid, result, on_toggle=self._on_toggle)
            card.grid(row=r, column=c, padx=5, pady=5, sticky="nw")
            self._cards.append(card)
            path = result["path"]
            def load(p=path):
                photo = make_thumbnail(p)
                self._q.put(("thumb", (p, photo)))
            threading.Thread(target=load, daemon=True).start()

    def _clear_results(self):
        for card in self._cards:
            card.destroy()
        self._cards.clear()
        self._selected.clear()
        self._update_sel()

    # ── Selection ─────────────────────────────────────────────────────────────

    def _on_toggle(self, path, selected):
        if selected:
            self._selected.add(path)
        else:
            self._selected.discard(path)
        self._update_sel()

    def _toggle_all(self):
        all_sel = len(self._selected) == len(self._cards) and self._cards
        for card in self._cards:
            card.set_selected(not all_sel)

    def _update_sel(self):
        n = len(self._selected)
        self._sel_lbl.config(text=f"{n} selected" if n else "0 selected")

    # ── Action dispatch ───────────────────────────────────────────────────────

    def _dispatch(self, action):
        paths = list(self._selected)
        if not paths:
            self._status_var.set("Select at least one result first.")
            return
        self.on_action(action, paths)
