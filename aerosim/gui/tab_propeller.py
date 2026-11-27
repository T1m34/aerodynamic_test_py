"""Onglet « Hélice / Drone »."""

import math

import numpy as np

from ..constants import G0
from ..physics import isa, propeller_bemt, momentum_ideal_power
from .theme import ACC, ACC2, ACC3
from .widgets import fields, getf, result_box, action_button


def build(ui):
    left, fig, canvas = ui.make_tab("  Hélice / Drone  ")
    pv = fields(left, "Hélice", [
        ("D", "Diamètre (pouces)", 10),
        ("P", "Pas (pouces)", 4.5),
        ("B", "Nombre de pales", 2),
        ("c", "Corde / rayon", 0.22),
        ("rpm", "Régime (tr/min)", 8000),
        ("rpmmax", "Régime max (tr/min)", 12000),
    ])
    pv2 = fields(left, "Conditions & drone", [
        ("V", "Vitesse d'avance (m/s)", 0),
        ("h", "Altitude (m)", 0),
        ("nm", "Nombre de moteurs", 4),
        ("mass", "Masse drone (kg)", 1.2),
    ])
    res = result_box(left)

    def calc():
        D = getf(pv, "D") * 0.0254
        P = getf(pv, "P") * 0.0254
        B = int(getf(pv, "B"))
        c = getf(pv, "c")
        rpm = getf(pv, "rpm")
        rpmmax = getf(pv, "rpmmax")
        V = getf(pv2, "V")
        h = getf(pv2, "h")
        nm = max(1, int(getf(pv2, "nm")))
        mass = getf(pv2, "mass")
        rho = isa(h)[2]

        r = propeller_bemt(D, P, B, c, rpm, V, rho)
        Pid = momentum_ideal_power(r["T"], D, rho, V)
        hover = V < 0.5
        FM = Pid / r["P"] if r["P"] > 0 and hover else float("nan")

        # balayage en régime
        rpms = np.linspace(1000, rpmmax, 30)
        sweep = [propeller_bemt(D, P, B, c, x, V, rho, n_el=25) for x in rpms]
        TT = np.array([s["T"] for s in sweep])
        PP = np.array([s["P"] for s in sweep])

        # balayage en vitesse
        Vmax = 1.1 * P * rpm / 60
        Vs = np.linspace(0, max(Vmax, 1), 30)
        sweep = [propeller_bemt(D, P, B, c, rpm, vv, rho, n_el=25) for vv in Vs]
        TV = np.array([s["T"] for s in sweep])
        EV = np.array([s["eta"] for s in sweep])
        keep = TV > 0                     # on coupe la zone « moulinet » (poussée négative)
        Vs, TV, EV = Vs[keep], TV[keep], EV[keep]

        weight = mass * G0
        Ttot_max = TT[-1] * nm
        twr = Ttot_max / weight if weight > 0 else float("inf")
        hover_rpm = np.interp(weight / nm, TT, rpms) if TT[-1] >= weight / nm else float("nan")
        hover_P = np.interp(hover_rpm, rpms, PP) * nm if not math.isnan(hover_rpm) else float("nan")

        txt = (f"── Point de fonctionnement ──\n"
               f"Poussée     : {r['T']:.2f} N  ({r['T'] / G0 * 1000:.0f} gf)\n"
               f"Couple      : {r['Q']:.4f} N·m\n"
               f"Puissance   : {r['P']:.1f} W\n"
               f"Avancement J: {r['J']:.3f}\n"
               f"Ct / Cp     : {r['Ct']:.4f} / {r['Cp']:.4f}\n"
               f"Rendement η : {r['eta'] * 100:.1f} %\n")
        if hover:
            txt += f"Figure de mérite : {FM:.2f}\n"
        txt += (f"\n── Drone ({nm} moteurs) ──\n"
                f"Poids        : {weight:.1f} N\n"
                f"Poussée max  : {Ttot_max:.1f} N\n"
                f"Rapport P/P  : {twr:.2f}\n"
                f"Régime vol stationnaire : "
                + (f"{hover_rpm:.0f} tr/min\nPuissance stationnaire : {hover_P:.0f} W"
                   if not math.isnan(hover_rpm) else "NE DÉCOLLE PAS"))
        res.config(text=txt)

        fig.clear()
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(rpms, TT, color=ACC, lw=2, label="Poussée / hélice")
        ax1.axhline(weight / nm, color=ACC2, ls="--", label="Poids / moteur")
        ax1.plot([rpm], [r["T"]], "o", color="white")
        ax1.set_title("Poussée vs régime"); ax1.set_xlabel("tr/min"); ax1.set_ylabel("N")
        ax1.legend(fontsize=8)
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(rpms, PP, color=ACC3, lw=2)
        ax2.set_title("Puissance absorbée vs régime"); ax2.set_xlabel("tr/min"); ax2.set_ylabel("W")
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(Vs, TV, color=ACC, lw=2)
        ax3.set_title(f"Poussée vs vitesse ({rpm:.0f} tr/min)"); ax3.set_xlabel("V (m/s)"); ax3.set_ylabel("N")
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(Vs, EV * 100, color=ACC2, lw=2)
        ax4.set_title("Rendement propulsif"); ax4.set_xlabel("V (m/s)"); ax4.set_ylabel("η (%)")
        ax4.set_ylim(0, 100)
        fig.tight_layout()
        canvas.draw()

    action_button(left, "▶  Calculer", ui.safe(calc), before=res)
    return calc
