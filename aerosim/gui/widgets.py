"""Briques d'interface réutilisées par tous les onglets."""

import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .theme import PANEL, FG, ACC, ACC2, ENTRY_BG, RED, GREEN, DIM

LEFT_WIDTH = 340


class UI:
    """Fenêtre principale + carnet d'onglets, partagé par tous les onglets."""

    def __init__(self, root, notebook):
        self.root = root
        self.nb = notebook

    def make_tab(self, title, index=None, side_figure=False):
        """Crée un onglet : panneau de saisie (défilant) à gauche, graphique à droite.
        index : position de l'onglet (None = à la fin).
        side_figure : ajoute une 2e figure indépendante à droite (elle n'est pas redessinée
                      quand on fait tourner la 3D → bien plus fluide).
        Retourne (panneau_gauche, figure, canvas) ou, avec side_figure,
        (panneau_gauche, figure, canvas, figure2, canvas2)."""
        frame = ttk.Frame(self.nb)
        if index is None:
            self.nb.add(frame, text=title)
        else:
            self.nb.insert(index, frame, text=title)
        left = _scrollable_panel(frame)
        right = ttk.Frame(frame)
        right.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=8)
        fig = Figure(figsize=(8, 6), dpi=100)
        area = ttk.Frame(right)                      # zone des figures
        canvas = FigureCanvasTkAgg(fig, master=area)
        tb = NavigationToolbar2Tk(canvas, right, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        area.pack(fill="both", expand=True)
        if not side_figure:
            canvas.get_tk_widget().pack(fill="both", expand=True)
            return left, fig, canvas
        area.columnconfigure(0, weight=3, uniform="f")
        area.columnconfigure(1, weight=2, uniform="f")
        area.rowconfigure(0, weight=1)
        canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        fig2 = Figure(figsize=(5, 6), dpi=100)
        canvas2 = FigureCanvasTkAgg(fig2, master=area)
        canvas2.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        return left, fig, canvas, fig2, canvas2

    def safe(self, fn):
        """Enveloppe un calcul : curseur d'attente + boîte d'erreur au lieu d'un plantage."""
        def wrapper():
            try:
                self.root.config(cursor="watch")
                self.root.update_idletasks()
                fn()
            except Exception as ex:
                messagebox.showerror("Erreur", str(ex))
            finally:
                self.root.config(cursor="")
        return wrapper


def _scrollable_panel(parent):
    """Panneau gauche avec barre de défilement (molette de la souris)."""
    outer = ttk.Frame(parent, width=LEFT_WIDTH)
    outer.pack(side="left", fill="y", padx=(8, 4), pady=8)
    outer.pack_propagate(False)
    cv = tk.Canvas(outer, bg=PANEL, highlightthickness=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
    cv.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    cv.pack(side="left", fill="both", expand=True)
    inner = ttk.Frame(cv)
    win = cv.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
    cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width))

    def wheel(e):
        if inner.winfo_height() > cv.winfo_height():
            cv.yview_scroll(int(-e.delta / 120), "units")
    outer.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", wheel))
    outer.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))
    return inner


def fields(parent, title, spec, box=None):
    """Groupe de champs de saisie. spec = [(clé, libellé, valeur par défaut), …].
    box : cadre existant où ajouter les champs (sinon un nouveau cadre est créé)."""
    if box is None:
        box = ttk.LabelFrame(parent, text=title)
        box.pack(fill="x", pady=4)
    row0 = box.grid_size()[1]
    vars_ = {}
    for i, (key, label, default) in enumerate(spec):
        ttk.Label(box, text=label).grid(row=row0 + i, column=0, sticky="w", padx=6, pady=2)
        v = tk.StringVar(value=str(default))
        ttk.Entry(box, textvariable=v, width=10).grid(row=row0 + i, column=1, sticky="e", padx=6, pady=2)
        vars_[key] = v
    box.columnconfigure(0, weight=1)
    return vars_


def getf(vars_, key):
    """Lit un champ en float (accepte la virgule décimale)."""
    try:
        return float(vars_[key].get().replace(",", "."))
    except ValueError:
        raise ValueError(f"Valeur invalide pour « {key} »")


class ResultBox(tk.Text):
    """Zone de résultats colorée.
    Conventions de mise en forme, ligne par ligne :
      « ── Titre ── »  → titre en bleu
      « ✔ … »          → vert     « ✘ … » → rouge     « ⚠ … » → orange
      « ␣␣explication » (2 espaces au début) → gris, plus petit
    """

    def __init__(self, parent):
        super().__init__(parent, bg=ENTRY_BG, fg=FG, font=("Consolas", 10), relief="flat",
                         wrap="word", padx=8, pady=8, height=4, width=10,
                         highlightthickness=0, cursor="arrow", borderwidth=0)
        self.tag_configure("head", foreground=ACC, font=("Consolas", 10, "bold"), spacing1=6)
        self.tag_configure("ok", foreground=GREEN, font=("Consolas", 10, "bold"))
        self.tag_configure("bad", foreground=RED, font=("Consolas", 10, "bold"))
        self.tag_configure("warn", foreground=ACC2, font=("Consolas", 10, "bold"))
        self.tag_configure("dim", foreground=DIM, font=("Consolas", 9))
        super().configure(state="disabled")

    def config(self, cnf=None, **kw):
        if "text" in kw:
            self._set_text(kw.pop("text"))
        if cnf or kw:
            return super().configure(cnf, **kw)

    configure = config

    def _set_text(self, text):
        lines = text.split("\n")
        super().configure(state="normal")
        self.delete("1.0", "end")
        for line in lines:
            s = line.strip()
            if s.startswith("──"):
                tag = "head"
            elif s.startswith("✔"):
                tag = "ok"
            elif s.startswith("✘"):
                tag = "bad"
            elif s.startswith("⚠"):
                tag = "warn"
            elif line.startswith("  "):
                tag = "dim"
            else:
                tag = ()
            self.insert("end", line + "\n", tag)
        # hauteur ajustée au contenu (≈ 36 caractères par ligne)
        super().configure(height=sum(1 + len(l) // 36 for l in lines) + 1, state="disabled")


def result_box(parent):
    box = ResultBox(parent)
    box.pack(fill="x", pady=(6, 0))
    return box


def action_button(parent, text, command, before=None):
    ttk.Button(parent, text=text, style="Accent.TButton",
               command=command).pack(fill="x", pady=6, before=before)
