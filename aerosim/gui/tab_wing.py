"""Onglet « Aile / Profil »."""

import math

import numpy as np

from ..constants import G0
from ..physics import isa, wing_coeffs
from .theme import ACC, ACC2, ACC3, RED
from .widgets import fields, getf, result_box, action_button


def build(ui):
    left, fig, canvas = ui.make_tab("  Aile / Profil  ")
    wv = fields(left, "Géométrie de l'aile", [
        ("S", "Surface alaire (m²)", 16.2),
        ("b", "Envergure (m)", 11.0),
        ("e", "Coeff. d'Oswald e", 0.8),
        ("cl0", "CL à α=0 (cambrure)", 0.3),
        ("stall", "Angle décrochage (°)", 15),
        ("cd0", "CD0 (traînée parasite)", 0.027),
    ])
    wv2 = fields(left, "Vol", [
        ("V", "Vitesse (m/s)", 55),
        ("alpha", "Angle d'attaque (°)", 4),
        ("h", "Altitude (m)", 1000),
        ("m", "Masse avion (kg)", 1100),
    ])
    res = result_box(left)

    def calc():
        S = getf(wv, "S"); b = getf(wv, "b"); e = getf(wv, "e")
        cl0 = getf(wv, "cl0"); stall = getf(wv, "stall"); cd0 = getf(wv, "cd0")
        V = getf(wv2, "V"); alpha = getf(wv2, "alpha"); h = getf(wv2, "h"); m = getf(wv2, "m")
        AR = b ** 2 / S
        T_, p_, rho, a_snd = isa(h)
        q = 0.5 * rho * V ** 2
        CL, CD, CDi, clmax = wing_coeffs(alpha, AR, e, cl0, alpha_stall=stall, cd0=cd0)
        CL = float(CL); CD = float(CD); CDi = float(CDi)
        L = q * S * CL; Dr = q * S * CD
        W = m * G0
        Vs = math.sqrt(2 * W / (rho * S * clmax))
        CL_ld = math.sqrt(cd0 * math.pi * e * AR)
        LDmax = CL_ld / (2 * cd0)
        V_ld = math.sqrt(2 * W / (rho * S * CL_ld))
        Re = rho * V * (S / b) / 1.79e-5

        txt = (f"Allongement AR : {AR:.2f}\n"
               f"ρ = {rho:.3f} kg/m³   q = {q:.0f} Pa\n"
               f"Mach = {V / a_snd:.3f}   Re ≈ {Re:.2e}\n\n"
               f"── À α = {alpha:.1f}° ──\n"
               f"CL = {CL:.3f}   CD = {CD:.4f}\n"
               f"CDi (induite) = {CDi:.4f}\n"
               f"Portance  L = {L:.0f} N ({L / G0:.0f} kgf)\n"
               f"Traînée   D = {Dr:.0f} N\n"
               f"Finesse L/D = {CL / CD:.1f}\n"
               f"Puissance nécessaire = {Dr * V / 1000:.1f} kW\n"
               f"{'✔ L ≥ Poids : l’avion monte' if L >= W else '✘ L < Poids : l’avion descend'}\n\n"
               f"── Performances ──\n"
               f"CLmax = {clmax:.2f}\n"
               f"V décrochage = {Vs:.1f} m/s ({Vs * 3.6:.0f} km/h)\n"
               f"Finesse max = {LDmax:.1f} à {V_ld:.1f} m/s")
        res.config(text=txt)

        al = np.linspace(-6, 25, 300)
        CLa, CDa, _, _ = wing_coeffs(al, AR, e, cl0, alpha_stall=stall, cd0=cd0)
        Vr = np.linspace(max(Vs * 0.9, 1), max(V * 2, Vs * 3), 200)
        CLv = 2 * W / (rho * Vr ** 2 * S)
        CDv = cd0 + CLv ** 2 / (math.pi * e * AR)
        Dv = 0.5 * rho * Vr ** 2 * S * CDv
        Dpar = 0.5 * rho * Vr ** 2 * S * cd0
        Dind = Dv - Dpar

        fig.clear()
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(al, CLa, color=ACC, lw=2)
        ax1.axvline(stall, color=RED, ls=":", label="Décrochage")
        ax1.plot([alpha], [CL], "o", color="white")
        ax1.set_title("CL vs α"); ax1.set_xlabel("α (°)"); ax1.set_ylabel("CL"); ax1.legend(fontsize=8)
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(CDa, CLa, color=ACC3, lw=2)
        ax2.plot([CD], [CL], "o", color="white")
        ax2.set_title("Polaire CL(CD)"); ax2.set_xlabel("CD"); ax2.set_ylabel("CL")
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(al, CLa / CDa, color=ACC2, lw=2)
        ax3.set_title("Finesse L/D vs α"); ax3.set_xlabel("α (°)"); ax3.set_ylabel("L/D")
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(Vr, Dv, color=ACC, lw=2, label="Totale")
        ax4.plot(Vr, Dpar, color=ACC2, ls="--", label="Parasite")
        ax4.plot(Vr, Dind, color=ACC3, ls="--", label="Induite")
        ax4.axvline(Vs, color=RED, ls=":", label="V décrochage")
        ax4.set_title("Traînée en vol palier"); ax4.set_xlabel("V (m/s)"); ax4.set_ylabel("N")
        ax4.legend(fontsize=8)
        fig.tight_layout()
        canvas.draw()

    action_button(left, "▶  Calculer", ui.safe(calc), before=res)
    return calc
