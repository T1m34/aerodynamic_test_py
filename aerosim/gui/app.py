"""Fenêtre principale d'AeroSim."""

import matplotlib
matplotlib.use("TkAgg")  # doit être fait avant d'importer les onglets

import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402

from . import theme  # noqa: E402
from . import tab_propeller, tab_wing, tab_rocket, tab_atmosphere, tab_model3d  # noqa: E402
from .widgets import UI  # noqa: E402


def run_gui():
    theme.apply_matplotlib_theme()

    root = tk.Tk()
    root.title("AeroSim — Simulateur aérodynamique")
    root.geometry("1360x880")
    theme.apply_tk_theme(root)

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)
    ui = UI(root, nb)

    # chaque build() crée son onglet et renvoie sa fonction de calcul
    calcs = [
        tab_propeller.build(ui),
        tab_wing.build(ui),
        tab_rocket.build(ui),
        tab_atmosphere.build(ui),
        tab_model3d.build(ui),   # s'insère en premier onglet
    ]

    # calcul initial de chaque onglet (le 3D d'abord, c'est l'onglet affiché)
    for calc in [calcs[-1]] + calcs[:-1]:
        ui.safe(calc)()
    root.mainloop()
