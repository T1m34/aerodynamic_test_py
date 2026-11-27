"""Trajectoire 2D d'une fusée."""

import math

import numpy as np

from ..constants import G0
from .atmosphere import isa


def rocket_sim(m_dry, thrust, burn, isp, Cd, diam, angle_deg, h0=0.0,
               rail=1.5, dt=0.01, t_max=1200.0):
    """
    Trajectoire 2D d'une fusée (point matériel), traînée avec densité ISA,
    correction de compressibilité simple sur Cd (Prandtl-Glauert / pic transsonique).
    Masse d'ergol déduite de : m_p = F·t / (Isp·g0)
    """
    m_prop = thrust * burn / (isp * G0)
    mdot = m_prop / burn if burn > 0 else 0.0
    A = math.pi * diam ** 2 / 4
    th = math.radians(angle_deg)
    x, y = 0.0, h0
    vx, vy = 0.0, 0.0
    m = m_dry + m_prop
    t = 0.0
    out = {k: [] for k in ("t", "x", "y", "v", "a", "mach", "drag", "thrust", "m")}
    on_rail = True
    while t < t_max:
        v = math.hypot(vx, vy)
        T_, p_, rho, a_snd = isa(y)
        mach = v / a_snd
        # Cd fonction du Mach (bosse transsonique)
        if mach < 0.8:
            cd = Cd
        elif mach < 1.2:
            cd = Cd * (1 + 1.2 * math.sin(math.pi * (mach - 0.8) / 0.8))
        else:
            cd = Cd * 2.2 / math.sqrt(mach / 1.2)
        F = thrust if t < burn else 0.0
        drag = 0.5 * rho * v * v * cd * A
        # direction : rail puis gravity turn (alignée sur la vitesse)
        if on_rail or v < 1e-3:
            ux, uy = math.cos(th), math.sin(th)
        else:
            ux, uy = vx / v, vy / v
        ax = (F * ux - drag * ux) / m
        ay = (F * uy - drag * uy) / m - G0
        if on_rail and ay < 0 and vy <= 0 and t < burn and F * uy < m * G0:
            ax = ay = 0.0  # poussée insuffisante pour décoller
        for k, val in zip(out.keys(), (t, x, y, v, math.hypot(ax, ay + G0), mach, drag, F, m)):
            out[k].append(val)
        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        if on_rail and math.hypot(x, y - h0) > rail:
            on_rail = False
        if t < burn:
            m -= mdot * dt
        t += dt
        if y < h0 and t > burn + 0.5:
            break
        if t > burn and F == 0 and x == 0 and y == h0:
            break
    res = {k: np.array(v) for k, v in out.items()}
    res["m_prop"] = m_prop
    return res
