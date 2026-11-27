"""Onglet « Atmosphère ISA »."""

import numpy as np

from ..physics import isa
from .theme import ACC, ACC2, ACC3, GREEN
from .widgets import fields, getf, result_box, action_button


def build(ui):
    left, fig, canvas = ui.make_tab("  Atmosphère ISA  ")
    av = fields(left, "Altitude", [("h", "Altitude (m)", 3000)])
    res = result_box(left)

    def calc():
        h = getf(av, "h")
        T, p, rho, a = isa(h)
        res.config(text=(f"Altitude    : {h:.0f} m\n"
                         f"Température : {T - 273.15:.1f} °C ({T:.1f} K)\n"
                         f"Pression    : {p / 100:.1f} hPa\n"
                         f"Densité ρ   : {rho:.4f} kg/m³\n"
                         f"  ({rho / 1.225 * 100:.1f} % du niveau mer)\n"
                         f"Vit. du son : {a:.1f} m/s ({a * 3.6:.0f} km/h)"))
        hs = np.linspace(0, 40000, 400)
        data = np.array([isa(x) for x in hs])
        fig.clear()
        curves = [("Température (°C)", data[:, 0] - 273.15, ACC2),
                  ("Pression (hPa)", data[:, 1] / 100, ACC),
                  ("Densité (kg/m³)", data[:, 2], ACC3),
                  ("Vitesse du son (m/s)", data[:, 3], GREEN)]
        for i, (title, d, col) in enumerate(curves):
            ax = fig.add_subplot(1, 4, i + 1)
            ax.plot(d, hs / 1000, color=col, lw=2)
            ax.axhline(h / 1000, color="white", ls=":", lw=1)
            ax.set_title(title, fontsize=9); ax.set_xlabel(title.split("(")[-1].rstrip(")"))
            if i == 0:
                ax.set_ylabel("Altitude (km)")
        fig.tight_layout()
        canvas.draw()

    action_button(left, "▶  Calculer", ui.safe(calc), before=res)
    return calc
