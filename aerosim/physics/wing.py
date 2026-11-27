"""Aile finie : ligne portante de Prandtl + modèle de décrochage."""

import math

import numpy as np


def wing_coeffs(alpha_deg, AR, e=0.85, cl0=0.25, a0=2 * math.pi,
                alpha_stall=15.0, cd0=0.02):
    """
    Coefficients 3D d'une aile finie (théorie de la ligne portante de Prandtl)
    avec modèle de décrochage. alpha en degrés (scalaire ou array).
    Retourne CL, CD, CDi, CLmax.
    """
    alpha = np.radians(np.asarray(alpha_deg, dtype=float))
    a3d = a0 / (1 + a0 / (math.pi * e * AR))
    cl_lin = cl0 + a3d * alpha
    a_s = math.radians(alpha_stall)
    clmax = cl0 + a3d * a_s
    # Post-décrochage : mélange vers une plaque plane (CL = sin2α)
    sig = 1 / (1 + np.exp(-(np.abs(alpha) - a_s - math.radians(2.0)) / math.radians(0.8)))
    cl_flat = 1.1 * np.sin(2 * alpha)
    CL = (1 - sig) * cl_lin + sig * np.minimum(np.abs(cl_flat), clmax * 0.75) * np.sign(alpha + 1e-12)
    CDi = CL ** 2 / (math.pi * e * AR)
    CD_sep = sig * 1.6 * np.sin(alpha) ** 2
    CD = cd0 + CDi + CD_sep
    # CLmax réel = maximum de la courbe
    al_s = np.radians(np.linspace(0, alpha_stall + 8, 400))
    sg = 1 / (1 + np.exp(-(al_s - a_s - math.radians(2.0)) / math.radians(0.8)))
    clmax = float(np.max((1 - sg) * (cl0 + a3d * al_s)
                         + sg * np.minimum(1.1 * np.abs(np.sin(2 * al_s)), clmax * 0.75)))
    return CL, CD, CDi, clmax
