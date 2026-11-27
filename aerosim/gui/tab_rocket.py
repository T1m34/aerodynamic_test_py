"""Onglet « Fusée »."""

import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from ..constants import G0
from ..physics import rocket_sim
from .theme import ACC, ACC2, ACC3, RED
from .widgets import fields, getf, result_box, action_button

PRESETS = {
    "Personnalisé": None,
    "Fusée à eau / mini (C6)": dict(m=0.08, F=6, t=1.7, isp=80, cd=0.6, d=0.025, ang=88),
    "Modélisme (G80)": dict(m=1.2, F=80, t=1.6, isp=180, cd=0.5, d=0.054, ang=87),
    "Amateur (L1000)": dict(m=12, F=1000, t=3.0, isp=200, cd=0.45, d=0.1, ang=86),
    "Sonde expérimentale": dict(m=150, F=20000, t=10, isp=230, cd=0.35, d=0.3, ang=85),
}


def motor_class(Itot):
    """Classe moteur (A = 1.26–2.5 N·s, chaque lettre ×2)."""
    if Itot <= 0:
        return "?"
    if Itot <= 1.25:
        return "½A"
    k = max(0, int(math.ceil(math.log2(Itot / 2.5))))
    return chr(ord("A") + k)


def build(ui):
    left, fig, canvas = ui.make_tab("  Fusée  ")
    preset = tk.StringVar(value="Modélisme (G80)")
    pbox = ttk.LabelFrame(left, text="Préréglage")
    pbox.pack(fill="x", pady=4)
    cb = ttk.Combobox(pbox, textvariable=preset, values=list(PRESETS), state="readonly")
    cb.pack(fill="x", padx=6, pady=4)
    rv = fields(left, "Fusée & moteur", [
        ("m", "Masse à vide (kg)", 1.2),
        ("F", "Poussée moyenne (N)", 80),
        ("t", "Durée combustion (s)", 1.6),
        ("isp", "Impulsion spécifique Isp (s)", 180),
        ("cd", "Coeff. traînée Cd", 0.5),
        ("d", "Diamètre (m)", 0.054),
        ("ang", "Angle de lancement (°)", 87),
        ("h0", "Altitude du pas de tir (m)", 0),
    ])
    res = result_box(left)

    def apply_preset(_e=None):
        p = PRESETS.get(preset.get())
        if p:
            for k, v in p.items():
                rv[k].set(str(v))
    cb.bind("<<ComboboxSelected>>", apply_preset)

    def calc():
        m = getf(rv, "m"); F = getf(rv, "F"); t = getf(rv, "t"); isp = getf(rv, "isp")
        cd = getf(rv, "cd"); d = getf(rv, "d"); ang = getf(rv, "ang"); h0 = getf(rv, "h0")
        if t <= 0 or isp <= 0 or m <= 0:
            raise ValueError("Masse, durée et Isp doivent être > 0")
        s = rocket_sim(m, F, t, isp, cd, d, ang, h0=h0, dt=0.005 if t < 5 else 0.01)
        m0 = m + s["m_prop"]
        twr = F / (m0 * G0)
        i_ap = int(np.argmax(s["y"]))
        dv_ideal = isp * G0 * math.log(m0 / m)
        Itot = F * t
        txt = (f"Masse ergols    : {s['m_prop']:.3f} kg\n"
               f"Masse au départ : {m0:.3f} kg\n"
               f"Impulsion tot.  : {Itot:.0f} N·s (classe {motor_class(Itot)})\n"
               f"Poussée/Poids   : {twr:.2f}\n"
               f"Δv idéal (Tsiolkovski) : {dv_ideal:.0f} m/s\n\n"
               f"── Résultats de vol ──\n"
               f"Apogée          : {s['y'][i_ap] - h0:.0f} m\n"
               f"Temps à l'apogée: {s['t'][i_ap]:.1f} s\n"
               f"Vitesse max     : {s['v'].max():.0f} m/s ({s['v'].max() * 3.6:.0f} km/h)\n"
               f"Mach max        : {s['mach'].max():.2f}\n"
               f"Accél. max      : {s['a'].max() / G0:.1f} g\n"
               f"Traînée max     : {s['drag'].max():.0f} N\n"
               f"Portée          : {s['x'][-1]:.0f} m\n"
               f"Durée du vol    : {s['t'][-1]:.1f} s")
        if twr < 1:
            txt += "\n\n✘ Poussée/Poids < 1 : la fusée ne décolle pas !"
        elif twr < 5:
            txt += "\n\n⚠ P/P < 5 : vitesse en sortie de rampe faible"
        res.config(text=txt)

        t_view = min(s["t"][-1], max(t * 4, s["t"][i_ap]))
        fig.clear()
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(s["x"], s["y"] - h0, color=ACC, lw=2)
        ax1.plot(s["x"][i_ap], s["y"][i_ap] - h0, "o", color=ACC2)
        ax1.annotate(f"{s['y'][i_ap] - h0:.0f} m", (s["x"][i_ap], s["y"][i_ap] - h0),
                     textcoords="offset points", xytext=(6, -12), color=ACC2)
        ax1.set_title("Trajectoire"); ax1.set_xlabel("Distance (m)"); ax1.set_ylabel("Altitude (m)")
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(s["t"], s["v"], color=ACC3, lw=2, label="Vitesse")
        ax2b = ax2.twinx()
        ax2b.plot(s["t"], s["mach"], color=ACC2, lw=1, ls="--")
        ax2b.set_ylabel("Mach", color=ACC2); ax2b.grid(False)
        ax2.axvline(t, color=RED, ls=":", lw=1)
        ax2.set_title("Vitesse & Mach"); ax2.set_xlabel("t (s)"); ax2.set_ylabel("m/s")
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(s["t"], s["thrust"], color=ACC, lw=2, label="Poussée")
        ax3.plot(s["t"], s["drag"], color=RED, lw=2, label="Traînée")
        ax3.plot(s["t"], s["m"] * G0, color=ACC2, lw=1, ls="--", label="Poids")
        ax3.set_title("Forces"); ax3.set_xlabel("t (s)"); ax3.set_ylabel("N"); ax3.legend(fontsize=8)
        ax3.set_xlim(0, t_view)
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(s["t"], s["a"] / G0, color=ACC2, lw=2)
        ax4.set_title("Accélération ressentie"); ax4.set_xlabel("t (s)"); ax4.set_ylabel("g")
        ax4.set_xlim(0, t_view)
        fig.tight_layout()
        canvas.draw()

    action_button(left, "🚀  Lancer la simulation", ui.safe(calc), before=res)
    return calc
