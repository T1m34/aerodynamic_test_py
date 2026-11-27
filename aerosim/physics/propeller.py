"""Hélice : théorie de l'élément de pale (BEMT) et théorie de Froude."""

import math

import numpy as np


def propeller_bemt(D, pitch, B, chord_ratio, rpm, V, rho,
                   cl_a=5.7, cl_max=1.2, cd0=0.012, k_cd=0.02, n_el=40):
    """
    Théorie de l'élément de pale + quantité de mouvement (BEMT) avec
    correction de pertes en bout de pale de Prandtl.
      D           diamètre [m]
      pitch       pas géométrique [m]
      B           nombre de pales
      chord_ratio corde / rayon (moyenne, distribution elliptique simplifiée)
      rpm         régime [tr/min]
      V           vitesse d'avancement [m/s]
    Retourne dict : T [N], Q [N·m], P [W], eta, J, Ct, Cp
    """
    R = D / 2.0
    n = rpm / 60.0
    omega = 2 * math.pi * n
    if n <= 0:
        return dict(T=0.0, Q=0.0, P=0.0, eta=0.0, J=0.0, Ct=0.0, Cp=0.0)
    r_hub = 0.12 * R
    r = np.linspace(r_hub, R * 0.999, n_el)
    dr = r[1] - r[0]
    # Distribution de corde : max vers 0.6R, décroît en bout
    x = r / R
    c = chord_ratio * R * (1.2 * np.sqrt(np.clip(1 - x ** 2, 0.02, 1)) * (0.6 + 0.6 * x))
    theta = np.arctan(pitch / (2 * np.pi * r))   # vrillage géométrique

    T = 0.0
    Q = 0.0
    for i in range(n_el):
        ri, ci, th = r[i], c[i], theta[i]
        vi, ap = 0.5 * math.sqrt(max(omega * ri * 0.05, 0.01)), 0.0
        dT = dQ = 0.0
        for _ in range(300):
            Va = V + vi                       # vitesse axiale au disque
            Vt = omega * ri * (1 - ap)        # vitesse tangentielle
            phi = math.atan2(Va, Vt)
            alpha = th - phi
            # Polaire du profil avec décrochage doux
            a_st = cl_max / cl_a
            if abs(alpha) <= a_st:
                cl = cl_a * alpha
                cd = cd0 + k_cd * cl ** 2
            else:
                cl = math.copysign(cl_max, alpha) * max(0.6, 1 - 2 * (abs(alpha) - a_st))
                cd = cd0 + k_cd * cl_max ** 2 + 1.2 * math.sin(abs(alpha) - a_st) ** 2
            Cx = cl * math.cos(phi) - cd * math.sin(phi)   # axial
            Cy = cl * math.sin(phi) + cd * math.cos(phi)   # tangentiel
            # Perte en bout de pale (Prandtl)
            sphi = max(abs(math.sin(phi)), 1e-3)
            f = B / 2 * (R - ri) / (ri * sphi)
            F = max(2 / math.pi * math.acos(min(1.0, math.exp(-f))), 1e-2)
            W2 = Va ** 2 + Vt ** 2
            dT = 0.5 * rho * W2 * B * ci * Cx * dr
            dQ = 0.5 * rho * W2 * B * ci * Cy * ri * dr
            # Quantité de mouvement : dT = 4πr ρ F (V+vi) vi dr
            k = max(dT, 0.0) / (4 * math.pi * ri * rho * F * dr)
            vi_new = -V / 2 + math.sqrt(V * V / 4 + k)
            ap_new = dQ / (4 * math.pi * ri ** 3 * rho * F * max(Va, 1e-3) * omega * dr)
            ap_new = min(max(ap_new, 0.0), 0.4)
            if abs(vi_new - vi) < 1e-5 and abs(ap_new - ap) < 1e-6:
                break
            vi = 0.6 * vi + 0.4 * vi_new
            ap = 0.6 * ap + 0.4 * ap_new
        T += dT
        Q += dQ
    P = Q * omega
    eta = min(T * V / P, 1.0) if P > 1e-9 and T > 0 else 0.0
    J = V / (n * D)
    Ct = T / (rho * n ** 2 * D ** 4)
    Cp = P / (rho * n ** 3 * D ** 5)
    return dict(T=T, Q=Q, P=P, eta=eta, J=J, Ct=Ct, Cp=Cp)


def momentum_ideal_power(T, D, rho, V=0.0):
    """Puissance idéale (théorie de Froude) pour produire T."""
    A = math.pi * D ** 2 / 4
    if T <= 0:
        return 0.0
    vi = -V / 2 + math.sqrt((V / 2) ** 2 + T / (2 * rho * A))
    return T * (V + vi)
