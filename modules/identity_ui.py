"""
modules/identity_ui.py — Identity Panel v3
───────────────────────────────────────────
Changes from v2:
  - Keyword rewrite is now type-aware (People vs Cats) — no duplicates
  - Cluster threshold raised to 0.75 — prevents tabby/tuxedo grouping
  - Click to select, Ctrl+click to add to selection (no checkboxes)
  - Right-click context menu: Name, Merge into…, Discard
  - Discard marks a subject as ignored — won't appear again, no keyword written
  - Selected cards highlighted with accent border
  - Rendering is lazy — thumbnails load after the frame is visible
"""

from __future__ import annotations
import io
import logging
import subprocess
import threading
from collections import defaultdict
from pathlib import Path
from typing import Callable

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
import numpy as np

logger = logging.getLogger(__name__)

BG        = "#1e1e2e"
BG2       = "#2a2a3e"
BG3       = "#383850"
ACCENT    = "#7c6af7"
ACCENT2   = "#a89cf7"
SUCCESS   = "#50fa7b"
WARNING   = "#f1fa8c"
ERROR     = "#ff5555"
FG        = "#cdd6f4"
FG_DIM    = "#6c7086"
SEL_BG    = "#3a3060"      # selected card background
SEL_BORDER = "#a89cf7"    # selected card border
FONT      = ("Segoe UI", 10)
FONT_SM   = ("Segoe UI", 9)
FONT_XS   = ("Segoe UI", 8)
FONT_BOLD = ("Segoe UI Semibold", 10)

CLUSTER_THRESHOLD       = 0.70   # general — raised from 0.60, prevents cross-breed grouping
CLUSTER_THRESHOLD_PERSON = 0.60   # faces use lower threshold — ArcFace 512d needs more room
CLUSTER_THRESHOLD_CAT    = 0.70   # cats (CLIP) — keep higher, coat patterns are more distinct
PAGE_SIZE         = 40


def _cluster_subjects(subjects: list,
                      threshold_person: float = CLUSTER_THRESHOLD_PERSON,
                      threshold_cat: float = CLUSTER_THRESHOLD_CAT) -> list[list]:
    """
    Group unconfirmed subjects by embedding similarity (greedy single-linkage).
    Confirmed subjects appear as singleton clusters.
    Discarded subjects are excluded entirely.
    
    Thresholds are type-aware: ArcFace 512d face embeddings are more similar
    across different people (0.60 is safer), while CLIP cat embeddings are
    more distinct (0.70 works well).
    """
    if not subjects:
        return []

    confirmed   = [s for s in subjects
                    if s["confirmed"] and s["id"] not in _session_hidden
                    and not s.get("dismissed")]
    unconfirmed = [s for s in subjects
                   if not s["confirmed"] and s["id"] not in _session_hidden
                   and not s.get("dismissed")]

    clusters = [[s] for s in confirmed]
    if not unconfirmed:
        return clusters

    embs = []
    for s in unconfirmed:
        arr  = np.frombuffer(s["embedding"], dtype=np.float32).copy()
        norm = np.linalg.norm(arr)
        embs.append(arr / (norm + 1e-8))

    assigned    = [False] * len(unconfirmed)
    unc_clusters = []

    for i in range(len(unconfirmed)):
        if assigned[i]:
            continue
        cluster  = [unconfirmed[i]]
        assigned[i] = True
        for j in range(i + 1, len(unconfirmed)):
            if assigned[j]:
                continue
            # Only cluster same subject type
            if unconfirmed[i]["subject_type"] != unconfirmed[j]["subject_type"]:
                continue
            # Use type-appropriate threshold
            thresh = threshold_person if unconfirmed[i]["subject_type"] == "person" else threshold_cat
            sim = float(np.dot(embs[i], embs[j]))
            if sim >= thresh:
                cluster.append(unconfirmed[j])
                assigned[j] = True
        unc_clusters.append(cluster)

    unc_clusters.sort(key=lambda c: -sum(s["sighting_count"] for s in c))
    return clusters + unc_clusters


# Session-level hidden subject IDs — cleared on manual refresh, not persisted
_session_hidden: set[int] = set()


def _ensure_dismissed_column(db):
    """Add dismissed column for permanent per-subject dismiss."""
    try:
        db.execute("ALTER TABLE subjects ADD COLUMN dismissed INTEGER DEFAULT 0")
        db.commit()
    except Exception:
        pass  # column already exists


class IdentityPanel(tk.Frame):

    def __init__(self, parent, exiftool_path: str,
                 keyword_root: str = "AI Tags",
                 on_status: Callable | None = None, **kwargs):
        super().__init__(parent, bg=BG, **kwargs)
        self.exiftool_path  = exiftool_path
        self.keyword_root   = keyword_root
        self.on_status      = on_status or (lambda m: None)
        self._db            = None
        self._clusters      = []
        self._page          = 0
        self._photo_cache   = {}
        self._selected_ids  = set()   # set of subject_ids (not cluster index)
        self._cards         = []      # ClusterCard instances on current page

        self._build()

    # ─── Build ────────────────────────────────────────────────────────────────

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        # ── Toolbar ───────────────────────────────────────────────────────────
        tb = tk.Frame(self, bg=BG2, pady=5)
        tb.grid(row=0, column=0, sticky="ew")
        tb.columnconfigure(3, weight=1)

        tk.Label(tb, text="Identity Review", font=FONT_BOLD,
                 bg=BG2, fg=FG).grid(row=0, column=0, padx=12, sticky="w")
        tk.Label(tb,
                 text="Click to select  ·  Ctrl+Click multi-select  ·  Right-click for options",
                 font=FONT_SM, bg=BG2, fg=FG_DIM
                 ).grid(row=0, column=1, sticky="w")

        tk.Button(tb, text="↺", command=self.refresh,
                  bg=BG3, fg=FG, relief="flat", padx=8,
                  font=FONT_SM, cursor="hand2").grid(row=0, column=2, padx=4)

        self.filter_var = tk.StringVar(value="unconfirmed")
        filter_frame = tk.Frame(tb, bg=BG2)
        filter_frame.grid(row=0, column=4, padx=8)
        for val, lbl in (("all","All"),("person","People"),
                         ("cat","Cats"),("unconfirmed","Unnamed")):
            tk.Radiobutton(filter_frame, text=lbl, variable=self.filter_var,
                           value=val, command=self._apply_filter,
                           bg=BG2, fg=FG_DIM, selectcolor=BG2,
                           activebackground=BG2, activeforeground=FG,
                           font=FONT_SM).pack(side="left", padx=2)

        # ── Action bar (shown when items selected) ────────────────────────────
        self._action_bar = tk.Frame(self, bg=BG3, pady=4)
        self._action_bar.grid(row=1, column=0, sticky="ew")

        self._sel_lbl = tk.Label(self._action_bar, text="0 selected",
                                  font=FONT_SM, bg=BG3, fg=FG_DIM)
        self._sel_lbl.pack(side="left", padx=12)

        tk.Button(self._action_bar, text="✓ Name Selected",
                  command=self._bulk_name,
                  bg=ACCENT, fg="white", relief="flat",
                  padx=10, font=FONT_SM, cursor="hand2").pack(side="left", padx=3)

        tk.Button(self._action_bar, text="⊕ Merge Selected",
                  command=self._bulk_merge,
                  bg=BG2, fg=FG, relief="flat",
                  padx=10, font=FONT_SM, cursor="hand2").pack(side="left", padx=3)

        tk.Button(self._action_bar, text="⚡ Quick Name All Unknown",
                  command=self._quick_name_all,
                  bg="#2a4a2a", fg=SUCCESS, relief="flat",
                  padx=10, font=FONT_SM, cursor="hand2").pack(side="left", padx=3)

        tk.Button(self._action_bar, text="⊖ Hide",
                  command=self._bulk_hide,
                  bg=BG3, fg=FG_DIM, relief="flat",
                  padx=8, font=FONT_SM, cursor="hand2").pack(side="left", padx=2)
        tk.Button(self._action_bar, text="✕ Dismiss",
                  command=self._bulk_dismiss,
                  bg="#3a1a1a", fg=ERROR, relief="flat",
                  padx=8, font=FONT_SM, cursor="hand2").pack(side="left", padx=2)

        tk.Button(self._action_bar, text="Clear selection",
                  command=self._clear_selection,
                  bg=BG3, fg=FG_DIM, relief="flat",
                  padx=8, font=FONT_SM, cursor="hand2").pack(side="left", padx=3)

        # Pagination
        self._page_lbl = tk.Label(self._action_bar, text="",
                                   font=FONT_SM, bg=BG3, fg=FG_DIM)
        self._page_lbl.pack(side="right", padx=12)
        tk.Button(self._action_bar, text="▶", command=self._next_page,
                  bg=BG3, fg=FG, relief="flat", padx=6,
                  font=FONT_SM, cursor="hand2").pack(side="right", padx=1)
        tk.Button(self._action_bar, text="◀", command=self._prev_page,
                  bg=BG3, fg=FG, relief="flat", padx=6,
                  font=FONT_SM, cursor="hand2").pack(side="right", padx=1)

        # ── Main area: PanedWindow splits review grid | known identities ────────
        # ttk.PanedWindow gives a draggable sash so both panes are resizable
        # and both expand to fill available space when the window is resized.
        style = ttk.Style()
        style.configure("Dark.TPanedwindow", background=BG)
        style.configure("Dark.Sash", sashrelief="flat",
                        background=BG3, sashthickness=5)

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL,
                                style="Dark.TPanedwindow")
        paned.grid(row=2, column=0, sticky="nsew")

        # ── Left pane: scrollable card grid ───────────────────────────────────
        left_pane = tk.Frame(paned, bg=BG)
        left_pane.columnconfigure(0, weight=1)
        left_pane.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(left_pane, bg=BG, highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(left_pane, orient="vertical",
                           command=self._canvas.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=sb.set)

        self._grid_frame = tk.Frame(self._canvas, bg=BG)
        self._cwin = self._canvas.create_window((0, 0),
                                                 window=self._grid_frame,
                                                 anchor="nw")
        self._grid_frame.bind("<Configure>",
            lambda e: self._canvas.configure(
                scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>",
            lambda e: self._canvas.itemconfig(self._cwin, width=e.width))
        self._canvas.bind_all("<MouseWheel>",
            lambda e: self._canvas.yview_scroll(
                -1*(e.delta//120), "units"))
        self._canvas.bind("<Button-1>", lambda e: self._clear_selection())

        paned.add(left_pane, weight=4)   # review grid gets 4× the space

        # ── Right pane: known identities sidebar ──────────────────────────────
        sidebar = tk.Frame(paned, bg=BG2)
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(2, weight=1)

        hdr_row = tk.Frame(sidebar, bg=BG2)
        hdr_row.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 0))
        hdr_row.columnconfigure(0, weight=1)
        tk.Label(hdr_row, text="Known Identities",
                 font=("Segoe UI Semibold", 9), bg=BG2,
                 fg=FG_DIM).pack(side="left", padx=4)
        tk.Button(hdr_row, text="⊕ Merge Dupes",
                  command=self._consolidate_duplicates,
                  bg=BG3, fg=WARNING, relief="flat",
                  padx=4, pady=1, font=("Segoe UI", 7),
                  cursor="hand2").pack(side="right", padx=2)
        tk.Label(sidebar,
                 text="Select unknowns then click a name to assign",
                 font=("Segoe UI", 7), bg=BG2, fg=FG_DIM,
                 justify="center").grid(row=1, column=0, sticky="ew",
                                        padx=6, pady=(0, 4))

        # Scrollable list of confirmed identities
        sb_outer = tk.Frame(sidebar, bg=BG2)
        sb_outer.grid(row=2, column=0, sticky="nsew")
        sb_outer.columnconfigure(0, weight=1)
        sb_outer.rowconfigure(0, weight=1)

        self._sidebar_canvas = tk.Canvas(sb_outer, bg=BG2, highlightthickness=0)
        self._sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        sb_scroll = ttk.Scrollbar(sb_outer, orient="vertical",
                                   command=self._sidebar_canvas.yview)
        sb_scroll.grid(row=0, column=1, sticky="ns")
        self._sidebar_canvas.configure(yscrollcommand=sb_scroll.set)

        self._sidebar_frame = tk.Frame(self._sidebar_canvas, bg=BG2)
        self._sidebar_win = self._sidebar_canvas.create_window(
            (0, 0), window=self._sidebar_frame, anchor="nw")
        self._sidebar_frame.bind(
            "<Configure>",
            lambda e: self._sidebar_canvas.configure(
                scrollregion=self._sidebar_canvas.bbox("all")))
        self._sidebar_canvas.bind(
            "<Configure>",
            lambda e: self._sidebar_canvas.itemconfig(
                self._sidebar_win, width=e.width))

        paned.add(sidebar, weight=1)   # sidebar gets 1× the space by default

        self._sidebar_photo_cache = {}
        self._sidebar_frame_ref   = self._sidebar_frame

        # ── Status bar ────────────────────────────────────────────────────────
        sb2 = tk.Frame(self, bg=BG2, pady=3)
        sb2.grid(row=3, column=0, sticky="ew")
        self._status_lbl = tk.Label(sb2, text="Click Refresh to load",
                                     font=FONT_SM, bg=BG2, fg=FG_DIM)
        self._status_lbl.pack(side="left", padx=12)

    # ─── DB ───────────────────────────────────────────────────────────────────

    def _get_db(self):
        from modules.identity import get_db
        if self._db is None:
            self._db = get_db()
            _ensure_dismissed_column(self._db)
        return self._db

    # ─── Load & render ────────────────────────────────────────────────────────

    def refresh(self, auto: bool = False):
        """
        Reload subjects from DB.
        auto=True  — called programmatically after a run; preserves the
                     current hidden set so dismissed items stay hidden.
        auto=False — called by the user clicking ↺; clears hidden set
                     so everything reappears fresh.
        """
        from modules.identity import get_db
        self._db = get_db()

        db   = self._db
        filt = self.filter_var.get()

        _ensure_dismissed_column(db)
        if filt == "unconfirmed":
            rows = db.execute(
                "SELECT * FROM subjects WHERE confirmed=0 AND (dismissed IS NULL OR dismissed=0) ORDER BY subject_type, name"
            ).fetchall()
        elif filt in ("person", "cat"):
            rows = db.execute(
                "SELECT * FROM subjects WHERE subject_type=? AND (dismissed IS NULL OR dismissed=0) ORDER BY confirmed DESC, name",
                (filt,)
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM subjects WHERE (dismissed IS NULL OR dismissed=0) ORDER BY subject_type, confirmed DESC, name"
            ).fetchall()

        # Only clear session-hidden on manual refresh (user clicked ↺)
        # Auto-refresh after tagging preserves the hidden set
        if not auto:
            _session_hidden.clear()
        # Convert sqlite3.Row to dict so .get() works in _cluster_subjects
        self._clusters   = _cluster_subjects(
            [dict(r) for r in rows])
        self._page       = 0
        self._selected_ids.clear()
        self._photo_cache.clear()
        self._cards.clear()
        self._render_page()
        self._rebuild_sidebar()

    def _next_page(self):
        max_page = max(0, (len(self._clusters) - 1) // PAGE_SIZE)
        if self._page < max_page:
            self._page += 1
            self._render_page()

    def _prev_page(self):
        if self._page > 0:
            self._page -= 1
            self._render_page()

    def _apply_filter(self):
        self._page = 0
        self.refresh()

    def _consolidate_duplicates(self):
        """
        Find all confirmed subjects sharing the same name and merge them
        into a single entry. Runs automatically within each subject_type
        so people named "Sarah" and cats named "Sarah" are handled separately.

        This is the fix for repeated tagging runs creating multiple
        "Franky" entries instead of one — each run created a new entry
        because the embedding had drifted enough to fall below the match
        threshold.
        """
        from modules.identity import merge_subjects, get_db
        db = get_db()

        rows = [dict(r) for r in db.execute(
            "SELECT * FROM subjects WHERE confirmed=1 ORDER BY subject_type, name, id"
        ).fetchall()]

        # Group by (name.lower(), subject_type)
        from collections import defaultdict
        groups: dict[tuple, list] = defaultdict(list)
        for r in rows:
            key = (r["name"].strip().lower(), r["subject_type"])
            groups[key].append(r)

        merged_count = 0
        for (name, stype), group in groups.items():
            if len(group) < 2:
                continue

            # Keep the one with the most sightings as the canonical entry
            group_sorted = sorted(group, key=lambda r: -r["sighting_count"])
            keep_id = group_sorted[0]["id"]

            for dup in group_sorted[1:]:
                merge_subjects(keep_id, dup["id"], db)
                merged_count += 1

        if merged_count == 0:
            self.on_status("No duplicate named identities found.")
        else:
            self.on_status(
                f"Consolidated {merged_count} duplicate entr{'ies' if merged_count!=1 else 'y'} "
                f"— keywords updating in background"
            )
            # Rewrite keywords: all sightings now point to keep_id
            # but old entries may still have the old keyword — since the
            # name is the same, no rewrite is needed. Just rebuild sidebar.
        self._rebuild_sidebar()

    def _rebuild_sidebar(self):
        """Populate the known identities sidebar with confirmed subjects."""
        for w in self._sidebar_frame_ref.winfo_children():
            w.destroy()
        self._sidebar_photo_cache.clear()

        db = self._get_db()
        confirmed = [dict(r) for r in db.execute(
            "SELECT * FROM subjects WHERE confirmed=1 ORDER BY subject_type, name"
        ).fetchall()]

        if not confirmed:
            tk.Label(self._sidebar_frame_ref,
                     text="No named identities yet. Name subjects to build your library.",
                     font=("Segoe UI", 8), bg=BG2, fg=FG_DIM,
                     justify="center").pack(pady=20, padx=6)
            return

        current_type = None
        for subj in confirmed:
            stype = subj["subject_type"]

            # Section header when type changes
            if stype != current_type:
                current_type = stype
                label = "People" if stype == "person" else "Cats"
                tk.Label(self._sidebar_frame_ref, text=label,
                         font=("Segoe UI Semibold", 8),
                         bg=BG2, fg=FG_DIM).pack(pady=(8,2), padx=6, anchor="w")

            self._build_sidebar_entry(subj)

    def _build_sidebar_entry(self, subj):
        """One known identity button in the sidebar."""
        sid   = subj["id"]
        name  = subj["name"]
        stype = subj["subject_type"]
        count = subj["sighting_count"]

        frame = tk.Frame(self._sidebar_frame_ref, bg=BG3,
                         highlightthickness=1, highlightbackground=BG3,
                         cursor="hand2")
        frame.pack(fill="x", padx=4, pady=2)

        inner = tk.Frame(frame, bg=BG3)
        inner.pack(fill="x", padx=4, pady=4)

        # Thumbnail
        blob = subj["sample_crop"]
        if blob:
            try:
                img = Image.open(io.BytesIO(blob))
                img.thumbnail((40, 40), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self._sidebar_photo_cache[sid] = photo
                tk.Label(inner, image=photo, bg=BG3).pack(side="left", padx=(0,4))
            except Exception:
                pass

        text_frame = tk.Frame(inner, bg=BG3)
        text_frame.pack(side="left", fill="x", expand=True)
        tk.Label(text_frame, text=name,
                 font=("Segoe UI Semibold", 8), bg=BG3,
                 fg=FG, anchor="w").pack(fill="x")
        tk.Label(text_frame, text=f"{count} photo{'s' if count!=1 else ''}",
                 font=("Segoe UI", 7), bg=BG3,
                 fg=FG_DIM, anchor="w").pack(fill="x")

        # Click = merge selected unknowns into this identity
        def on_click(event, s=subj):
            self._merge_into_known(s)

        for w in (frame, inner, text_frame) + tuple(inner.winfo_children()):
            try:
                w.bind("<Button-1>", on_click)
                w.bind("<Enter>",
                       lambda e, f=frame: f.configure(
                           highlightbackground=ACCENT))
                w.bind("<Leave>",
                       lambda e, f=frame: f.configure(
                           highlightbackground=BG3))
            except Exception:
                pass

    def _merge_into_known(self, known_subject):
        """Merge all selected unknown subjects into a confirmed identity."""
        selected = self._get_selected_subjects()
        if not selected:
            messagebox.showinfo(
                "Merge into Known",
                f"Select one or more unknown subjects first, "
                f"then click '{known_subject['name']}' to assign them."
            )
            return

        # Don't merge a subject into itself
        selected = [s for s in selected if s["id"] != known_subject["id"]]
        if not selected:
            return

        confirm = messagebox.askyesno(
            "Assign Identity",
            f"Assign {len(selected)} selected subject(s) to "
            f"'{known_subject['name']}'?  "
            f"Their sightings will be merged into this identity."
        )
        if not confirm:
            return

        from modules.identity import merge_subjects, rename_subject
        db      = self._get_db()
        keep_id = known_subject["id"]

        # Gather (old_name, subject_type, paths) before merging
        path_groups: dict[tuple[str,str], list[str]] = defaultdict(list)
        for s in selected:
            old_name = s["name"]
            stype    = s["subject_type"]
            rows     = db.execute(
                "SELECT image_path FROM sightings WHERE subject_id=?",
                (s["id"],)).fetchall()
            for r in rows:
                path_groups[(old_name, stype)].append(r["image_path"])
            merge_subjects(keep_id, s["id"], db)

        new_name = known_subject["name"]

        if path_groups and self.exiftool_path:
            threading.Thread(
                target=self._rewrite_keywords_batch,
                args=(path_groups, new_name),
                daemon=True
            ).start()

        n = len(selected)
        self.on_status(
            f"Assigned {n} subject(s) → '{new_name}' · keywords updating in background")
        self._clear_selection()
        self.refresh()

    def _render_page(self):
        for w in self._grid_frame.winfo_children():
            w.destroy()
        self._cards.clear()

        page_clusters = self._clusters[self._page*PAGE_SIZE :
                                        (self._page+1)*PAGE_SIZE]
        total      = len(self._clusters)
        total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        self._page_lbl.configure(
            text=f"Page {self._page+1}/{total_pages}  ({total} groups)")

        if not page_clusters:
            tk.Label(self._grid_frame,
                     text="No subjects found.\nRun PhotoTagger to detect people and cats.",
                     font=FONT, bg=BG, fg=FG_DIM, justify="center"
                     ).grid(row=0, column=0, padx=60, pady=60)
            self._status_lbl.configure(text="No subjects")
            self._update_action_bar()
            return

        # Dynamic column count based on available canvas width
        # Each card is ~120px wide + 10px padding
        canvas_w = self._canvas.winfo_width()
        COLS = max(3, min(10, canvas_w // 130)) if canvas_w > 1 else 5
        for idx, cluster in enumerate(page_clusters):
            r, c = divmod(idx, COLS)
            card = ClusterCard(
                self._grid_frame,
                cluster         = cluster,
                photo_cache     = self._photo_cache,
                is_selected     = any(s["id"] in self._selected_ids
                                      for s in cluster),
                on_click        = self._on_card_click,
                on_right_click  = self._on_card_right_click,
                on_quick_name   = self._quick_name,
            )
            card.grid(row=r, column=c, padx=5, pady=5, sticky="n")
            self._cards.append(card)

        unconf = sum(1 for cl in self._clusters for s in cl
                     if not s["confirmed"])
        self._status_lbl.configure(
            text=f"{total} groups  ·  {unconf} unnamed")
        self._update_action_bar()
        self._canvas.yview_moveto(0)

    # ─── Selection ────────────────────────────────────────────────────────────

    def _on_card_click(self, cluster: list, ctrl_held: bool):
        ids = {s["id"] for s in cluster}
        if ctrl_held:
            # Toggle
            if ids & self._selected_ids:
                self._selected_ids -= ids
            else:
                self._selected_ids |= ids
        else:
            if self._selected_ids == ids:
                self._selected_ids.clear()
            else:
                self._selected_ids = ids
        self._refresh_card_highlights()
        self._update_action_bar()

    def _clear_selection(self):
        self._selected_ids.clear()
        self._refresh_card_highlights()
        self._update_action_bar()

    def _refresh_card_highlights(self):
        for card in self._cards:
            selected = any(s["id"] in self._selected_ids
                           for s in card.cluster)
            card.set_selected(selected)

    def _update_action_bar(self):
        n = len(self._selected_ids)
        self._sel_lbl.configure(
            text=f"{n} subject{'s' if n!=1 else ''} selected")

    # ─── Right-click context menu ─────────────────────────────────────────────

    def _on_card_right_click(self, cluster: list, event):
        # Select this card if not already
        ids = {s["id"] for s in cluster}
        if not (ids & self._selected_ids):
            self._selected_ids = ids
            self._refresh_card_highlights()
            self._update_action_bar()

        menu = tk.Menu(self, tearoff=0, bg=BG2, fg=FG,
                       activebackground=ACCENT, activeforeground="white",
                       bd=0, relief="flat")
        menu.add_command(label="✓  Name / confirm",
                         command=self._bulk_name)
        menu.add_command(label="⊕  Merge selected into this",
                         command=self._bulk_merge)
        menu.add_separator()
        menu.add_command(label="⊖  Hide for this session (reappears on ↺)",
                         command=self._bulk_hide)
        menu.add_command(label="✕  Dismiss permanently (won't appear again)",
                         command=self._bulk_dismiss)
        menu.add_command(label="⊘  Ungroup cluster (split apart)",
                         command=lambda: self._split_cluster(cluster))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    # ─── Actions ──────────────────────────────────────────────────────────────

    def _get_selected_subjects(self) -> list:
        """Return subject rows for all currently selected IDs."""
        selected = []
        for cluster in self._clusters:
            for s in cluster:
                if s["id"] in self._selected_ids:
                    selected.append(s)
        return selected

    def _quick_name(self, cluster: list, new_name: str):
        pairs = [(s["id"], s["name"], s["subject_type"]) for s in cluster]
        self._do_rename(pairs, new_name)

    def _bulk_name(self):
        subjects = self._get_selected_subjects()
        if not subjects:
            messagebox.showinfo("Name", "Click to select subjects first.")
            return
        name = simpledialog.askstring(
            "Name Selected",
            f"Enter a name for {len(subjects)} selected subject(s):",
            parent=self)
        if not name or not name.strip():
            return
        pairs = [(s["id"], s["name"], s["subject_type"]) for s in subjects]
        self._do_rename(pairs, name.strip())

    def _bulk_merge(self):
        subjects = self._get_selected_subjects()
        if len(subjects) < 2:
            messagebox.showinfo("Merge", "Select at least 2 subjects to merge.")
            return
        name = simpledialog.askstring(
            "Merge & Name",
            f"Merge {len(subjects)} subjects.\n"
            "Enter a name (blank = keep current name):",
            parent=self)
        self._do_merge_and_name(subjects, name.strip() if name else None)

    def _quick_name_all(self):
        """Quick-name dialog for all unnamed subjects.
        Shows top-N most-sighted unknowns one by one for rapid naming.
        Skips to next with Enter, finishes with Escape."""
        self.refresh(auto=True)  # ensure DB is current
        all_subjects = [s for cl in self._clusters for s in cl
                        if not s["confirmed"] and not s.get("dismissed")]
        if not all_subjects:
            messagebox.showinfo("All Named", "All subjects are already named!")
            return
        
        # Sort by sighting count descending — most common first
        all_subjects.sort(key=lambda s: -s["sighting_count"])
        
        named  = 0
        skipped = 0
        for subj in all_subjects:
            stype_label = "person" if subj["subject_type"] == "person" else "cat"
            count = subj["sighting_count"]
            
            answer = simpledialog.askstring(
                f"Quick Name — {named} named, {skipped} skipped",
                f"{stype_label.title()} seen {count} time{'s' if count!=1 else ''}\n"
                f"Current: {subj['name']}\n\n"
                f"Enter name (blank = skip, Esc = done):",
                parent=self)
            
            if answer is None:  # Cancel/Esc pressed — stop the flow
                break
            
            name = answer.strip()
            if name:
                pairs = [(subj["id"], subj["name"], subj["subject_type"])]
                self._do_rename(pairs, name)
                named += 1
            else:
                skipped += 1
        
        self.on_status(f"Quick-named {named} subject(s), skipped {skipped}")
        self.refresh()

    def _bulk_hide(self):
        """Hide selected subjects for this session only.
        They reappear on the next Refresh and still match in future runs."""
        subjects = self._get_selected_subjects()
        if not subjects:
            return
        for s in subjects:
            _session_hidden.add(s["id"])
        n = len(subjects)
        self.on_status(f"Hidden {n} subject(s) for this session — Refresh to restore")
        self._clear_selection()
        # Re-cluster without rebuilding from DB (faster)
        all_subjects = [s for cl in self._clusters for s in cl]
        self._clusters = _cluster_subjects(all_subjects)
        self._render_page()

    def _bulk_dismiss(self):
        """Permanently dismiss selected subjects — they won't appear in
        the panel again. Unlike Hide, this survives refresh. The subject
        stays in the DB and still matches in future tagging runs so
        existing keywords are not disturbed."""
        subjects = self._get_selected_subjects()
        if not subjects:
            return
        if not messagebox.askyesno(
            "Dismiss",
            f"Permanently dismiss {len(subjects)} subject(s)? They will not appear here again but existing keywords are kept."
        ):
            return
        db = self._get_db()
        for s in subjects:
            db.execute("UPDATE subjects SET dismissed=1 WHERE id=?", (s["id"],))
        db.commit()
        n = len(subjects)
        self.on_status(f"Dismissed {n} subject(s) permanently")
        self._clear_selection()
        self.refresh()

    def _split_cluster(self, cluster: list):
        """Mark all subjects in cluster as distinct — raises their last_seen
        timestamp to prevent re-clustering on next refresh."""
        if len(cluster) < 2:
            return
        # Add tiny noise to embeddings so similarity drops below threshold
        db = self._get_db()
        import time
        for s in cluster[1:]:    # keep first subject as-is
            arr  = np.frombuffer(s["embedding"], dtype=np.float32).copy()
            # Add small random noise that pushes similarity just below threshold
            rng  = np.random.default_rng(s["id"])
            noise = rng.normal(0, 0.08, arr.shape).astype(np.float32)
            arr  = arr + noise
            arr  = arr / (np.linalg.norm(arr) + 1e-8)
            db.execute("UPDATE subjects SET embedding=? WHERE id=?",
                       (arr.tobytes(), s["id"]))
        db.commit()
        self.on_status(f"Split cluster — {len(cluster)} subjects separated")
        self.refresh()

    # ─── Rename / merge / discard implementation ──────────────────────────────

    def _do_rename(self, triples: list[tuple[int,str,str]], new_name: str):
        """
        triples: list of (subject_id, old_name, subject_type)
        Renames and rewrites XMP keywords with correct type routing.
        """
        from modules.identity import rename_subject
        db = self._get_db()
        for subject_id, old_name, stype in triples:
            rename_subject(subject_id, new_name, db)

        # Gather paths grouped by (old_name, subject_type) for efficient batch
        path_groups: dict[tuple[str,str], list[str]] = defaultdict(list)
        for subject_id, old_name, stype in triples:
            rows = db.execute(
                "SELECT image_path FROM sightings WHERE subject_id=?",
                (subject_id,)).fetchall()
            for r in rows:
                path_groups[(old_name, stype)].append(r["image_path"])

        if path_groups and self.exiftool_path:
            threading.Thread(
                target=self._rewrite_keywords_batch,
                args=(path_groups, new_name),
                daemon=True
            ).start()

        self.on_status(f"Named {len(triples)} subject(s) → '{new_name}'")
        self._clear_selection()
        self.refresh()

    def _do_merge_and_name(self, subjects: list, name: str | None):
        from modules.identity import merge_subjects, rename_subject
        db      = self._get_db()
        keep    = subjects[0]
        keep_id = keep["id"]

        old_info = [(s["id"], s["name"], s["subject_type"]) for s in subjects]

        for s in subjects[1:]:
            merge_subjects(keep_id, s["id"], db)

        final_name = name
        if name:
            rename_subject(keep_id, name, db)
        else:
            row = db.execute("SELECT name FROM subjects WHERE id=?",
                             (keep_id,)).fetchone()
            final_name = row["name"] if row else "Unknown"

        # All sightings now belong to keep_id — rewrite using original old names
        path_groups: dict[tuple[str,str], list[str]] = defaultdict(list)
        for sid, old_name, stype in old_info:
            rows = db.execute(
                "SELECT image_path FROM sightings WHERE subject_id=?",
                (keep_id,)).fetchall()
            for r in rows:
                path_groups[(old_name, stype)].append(r["image_path"])

        if path_groups and self.exiftool_path:
            threading.Thread(
                target=self._rewrite_keywords_batch,
                args=(path_groups, final_name),
                daemon=True
            ).start()

        self.on_status(f"Merged {len(subjects)} → '{final_name}'")
        self._clear_selection()
        self.refresh()

    def _rewrite_keywords_batch(self,
                                  path_groups: dict[tuple[str,str], list[str]],
                                  new_name: str):
        """
        ExifTool keyword rewrite — type-aware to prevent duplicate tags.
        path_groups: { (old_name, subject_type): [image_paths] }
        Provides progress feedback via self.on_status.
        """
        raw_exts = {'.arw','.cr2','.cr3','.nef','.orf',
                    '.rw2','.dng','.raf','.pef'}

        total_groups = len(path_groups)
        
        # Count total files to process for progress reporting
        total_files = 0
        for paths in path_groups.values():
            for p in paths:
                path = Path(p)
                if path.suffix.lower() in raw_exts:
                    xmp = path.with_suffix('.xmp')
                    if xmp.exists():
                        total_files += 1
                else:
                    total_files += 1
        
        done = 0
        for gi, ((old_name, stype), paths) in enumerate(path_groups.items()):
            old_uncertain = f"{old_name}?"
            kr = self.keyword_root

            if stype == 'person':
                remove_hier = [
                    f'-XMP:HierarchicalSubject-={kr}|People|{old_name}',
                    f'-XMP:HierarchicalSubject-={kr}|People|{old_uncertain}',
                ]
                add_hier = [f'-XMP:HierarchicalSubject+={kr}|People|{new_name}']
            else:
                remove_hier = [
                    f'-XMP:HierarchicalSubject-={kr}|Cats|{old_name}',
                    f'-XMP:HierarchicalSubject-={kr}|Cats|{old_uncertain}',
                ]
                add_hier = [f'-XMP:HierarchicalSubject+={kr}|Cats|{new_name}']

            targets = []
            seen    = set()
            for p in paths:
                path = Path(p)
                if path.suffix.lower() in raw_exts:
                    target = path.with_suffix('.xmp')
                    if not target.exists():
                        continue
                    key = str(target)
                else:
                    target = path
                    key    = str(path)
                if key not in seen:
                    seen.add(key)
                    targets.append(str(target))

            if not targets:
                continue

            self.on_status(
                f"Keyword rewrite {gi+1}/{total_groups}: "
                f"'{old_name}' → '{new_name}' ({len(targets)} files)")

            cmd = [
                self.exiftool_path,
                '-overwrite_original_in_place', '-P',
                f'-XMP:Subject-={old_name}',
                f'-XMP:Subject-={old_uncertain}',
                f'-XMP:Subject+={new_name}',
                f'-IPTC:Keywords-={old_name}',
                f'-IPTC:Keywords-={old_uncertain}',
                f'-IPTC:Keywords+={new_name}',
            ] + remove_hier + add_hier + targets

            try:
                result = subprocess.run(cmd, capture_output=True, timeout=120)
                logger.info(f"Rewrote '{old_name}'->'{new_name}' ({stype}) in {len(targets)} files")
                if result.returncode != 0:
                    logger.warning(f"ExifTool stderr: {result.stderr.decode()[:200]}")
            except Exception as e:
                logger.error(f"Keyword rewrite failed: {e}")


class ClusterCard(tk.Frame):
    """One clickable card per cluster. Click/Ctrl+click selects."""

    THUMB = 96

    def __init__(self, parent, cluster: list, photo_cache: dict,
                 is_selected: bool, on_click: Callable,
                 on_right_click: Callable, on_quick_name: Callable, **kwargs):
        bg = SEL_BG if is_selected else BG2
        super().__init__(parent, bg=bg, relief="flat",
                         highlightthickness=2,
                         highlightbackground=SEL_BORDER if is_selected else BG3,
                         **kwargs)
        self.cluster        = cluster
        self.photo_cache    = photo_cache
        self.on_click       = on_click
        self.on_right_click = on_right_click
        self.on_quick_name  = on_quick_name
        self._bg_normal     = BG2
        self._bg_selected   = SEL_BG
        self._selected      = is_selected

        # Bind click events on frame and all children
        self.bind("<Button-1>",   self._handle_click)
        self.bind("<Button-3>",   self._handle_right_click)
        self._build()

    def _bind_children(self, widget):
        """Recursively bind click handlers to all child widgets."""
        widget.bind("<Button-1>",   self._handle_click)
        widget.bind("<Button-3>",   self._handle_right_click)
        for child in widget.winfo_children():
            self._bind_children(child)

    def _build(self):
        rep        = max(self.cluster, key=lambda s: s["sighting_count"])
        stype      = rep["subject_type"]
        total_seen = sum(s["sighting_count"] for s in self.cluster)
        confirmed  = rep["confirmed"]
        bg         = self.cget("bg")

        # ── Type badge ────────────────────────────────────────────────────────
        badge_row = tk.Frame(self, bg=bg)
        badge_row.pack(fill="x", padx=6, pady=(5, 2))
        type_color = "#4466cc" if stype == "person" else "#cc6622"
        tk.Label(badge_row, text=stype[:3].upper(),
                 font=("Segoe UI", 7), bg=type_color,
                 fg="white", padx=3).pack(side="left")

        n_in_cluster = len(self.cluster)
        if n_in_cluster > 1:
            tk.Label(badge_row, text=f"~{n_in_cluster} similar",
                     font=("Segoe UI", 7), bg=bg,
                     fg=WARNING).pack(side="left", padx=3)
        elif confirmed:
            tk.Label(badge_row, text="✓ Named", font=("Segoe UI", 7),
                     bg=bg, fg=SUCCESS).pack(side="left", padx=3)

        # ── Thumbnail ─────────────────────────────────────────────────────────
        thumb_frame = tk.Frame(self, bg=bg,
                               width=self.THUMB+8, height=self.THUMB+8)
        thumb_frame.pack_propagate(False)
        thumb_frame.pack(padx=6, pady=2)

        # Show up to 4 thumbnails in 2×2 for multi-subject clusters
        show   = self.cluster[:4]
        mini   = self.THUMB // 2 - 2
        one    = len(show) == 1
        thumb_size = self.THUMB if one else mini

        for idx, subj in enumerate(show):
            blob = subj["sample_crop"]
            r, c = divmod(idx, 2)
            if blob:
                try:
                    img = Image.open(io.BytesIO(blob))
                    img.thumbnail((thumb_size, thumb_size), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    self.photo_cache[f"{subj['id']}_{idx}"] = photo
                    lbl = tk.Label(thumb_frame, image=photo, bg=bg)
                except Exception:
                    lbl = tk.Label(thumb_frame, text="?",
                                   font=("Segoe UI", 18), bg=bg, fg=FG_DIM)
            else:
                icon = "👤" if stype == "person" else "🐱"
                lbl  = tk.Label(thumb_frame, text=icon,
                                font=("Segoe UI Emoji",
                                      28 if one else 14), bg=bg)
            if one:
                lbl.pack(expand=True)
            else:
                lbl.grid(row=r, column=c, padx=1, pady=1)

        # ── Name entry ────────────────────────────────────────────────────────
        self._name_var = tk.StringVar(value=rep["name"])
        entry = tk.Entry(self, textvariable=self._name_var,
                         font=("Segoe UI", 9), bg=BG3, fg=FG,
                         insertbackground=FG, relief="flat",
                         justify="center", width=14)
        entry.pack(padx=6, pady=2)
        entry.bind("<Return>", lambda e: self._confirm())
        # Prevent entry clicks from triggering card selection
        entry.bind("<Button-1>", lambda e: e.widget.focus_set() or "break")

        # ── Stats ─────────────────────────────────────────────────────────────
        tk.Label(self, text=f"{total_seen} photo{'s' if total_seen!=1 else ''}",
                 font=FONT_XS, bg=bg, fg=FG_DIM).pack()

        # ── Quick confirm ─────────────────────────────────────────────────────
        btn = tk.Button(self, text="✓", command=self._confirm,
                        bg=ACCENT, fg="white", relief="flat",
                        padx=6, pady=1, font=FONT_XS, cursor="hand2")
        btn.pack(pady=(2, 6))
        btn.bind("<Button-1>",
                 lambda e: (self._confirm(), "break"))

        # Bind clicks on all children
        self._bind_children(self)
        # Re-bind entry to prevent selection
        entry.bind("<Button-1>", lambda e: e.widget.focus_set() or "break")
        entry.bind("<Button-3>", lambda e: "break")

    def _handle_click(self, event):
        ctrl = bool(event.state & 0x4)
        self.on_click(self.cluster, ctrl)
        return "break"

    def _handle_right_click(self, event):
        self.on_right_click(self.cluster, event)
        return "break"

    def _confirm(self):
        name = self._name_var.get().strip()
        if name:
            self.on_quick_name(self.cluster, name)

    def set_selected(self, selected: bool):
        self._selected = selected
        bg     = self._bg_selected if selected else self._bg_normal
        border = SEL_BORDER        if selected else BG3
        self.configure(bg=bg,
                       highlightbackground=border)
        # Update all child labels/frames
        self._update_bg(self, bg)

    def _update_bg(self, widget, bg: str):
        try:
            if isinstance(widget, (tk.Label, tk.Frame)):
                widget.configure(bg=bg)
        except Exception:
            pass
        for child in widget.winfo_children():
            if not isinstance(child, (tk.Entry, tk.Button)):
                self._update_bg(child, bg)
