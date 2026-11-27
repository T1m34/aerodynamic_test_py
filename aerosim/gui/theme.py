"""Couleurs et style (thème sombre) pour Tkinter et matplotlib."""

import tkinter as tk
from tkinter import ttk

import matplotlib

BG = "#0f1720"
PANEL = "#16212d"
FG = "#e6edf3"
ACC = "#38bdf8"
ACC2 = "#f59e0b"
ACC3 = "#a78bfa"
GRID = "#2b3a4a"
ENTRY_BG = "#0b1219"
RED = "#ef4444"
GREEN = "#34d399"
DIM = "#8b9bb0"


def apply_matplotlib_theme():
    matplotlib.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
        "text.color": FG, "grid.color": GRID, "axes.grid": True,
        "font.size": 9, "axes.titleweight": "bold", "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
    })


def apply_tk_theme(root):
    root.configure(bg=BG)
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL)
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(16, 6))
    style.map("TNotebook.Tab", background=[("selected", ACC)], foreground=[("selected", BG)])
    style.configure("TLabel", background=PANEL, foreground=FG)
    style.configure("TFrame", background=PANEL)
    style.configure("TLabelframe", background=PANEL, foreground=ACC)
    style.configure("TLabelframe.Label", background=PANEL, foreground=ACC, font=("Segoe UI", 10, "bold"))
    style.configure("Accent.TButton", background=ACC, foreground=BG, font=("Segoe UI", 10, "bold"), padding=8)
    style.map("Accent.TButton", background=[("active", "#7dd3fc")])
    style.configure("TEntry", fieldbackground=ENTRY_BG, foreground=FG, insertcolor=FG)
    style.configure("TCombobox", fieldbackground=ENTRY_BG, foreground=FG, background=PANEL, arrowcolor=FG)
    style.map("TCombobox", fieldbackground=[("readonly", ENTRY_BG)], foreground=[("readonly", FG)],
              selectbackground=[("readonly", ENTRY_BG)], selectforeground=[("readonly", FG)])
    style.configure("Res.TLabel", background=ENTRY_BG, foreground=ACC2, font=("Consolas", 10), padding=8)
