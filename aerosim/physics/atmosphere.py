"""Atmosphère standard internationale (ISA)."""

import math

from ..constants import G0, R_AIR, GAMMA


def isa(h):
    """Atmosphère standard ISA (0–47 km). Retourne T [K], p [Pa], rho [kg/m³], a [m/s]."""
    h = max(0.0, min(h, 47000.0))
    if h <= 11000:
        T = 288.15 - 0.0065 * h
        p = 101325.0 * (T / 288.15) ** 5.25588
    elif h <= 20000:
        T = 216.65
        p = 22632.1 * math.exp(-G0 * (h - 11000) / (R_AIR * T))
    else:
        T = 216.65 + 0.001 * (h - 20000)
        p = 5474.89 * (T / 216.65) ** (-G0 / (0.001 * R_AIR))
        if h > 32000:
            T32 = 228.65
            p32 = 5474.89 * (T32 / 216.65) ** (-G0 / (0.001 * R_AIR))
            T = T32 + 0.0028 * (h - 32000)
            p = p32 * (T / T32) ** (-G0 / (0.0028 * R_AIR))
    rho = p / (R_AIR * T)
    a = math.sqrt(GAMMA * R_AIR * T)
    return T, p, rho, a
