#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AeroSim — Simulateur aérodynamique tout-en-un
=============================================
Onglets :
  0. Modèle 3D      : charge un STL/OBJ (PLY, GLB… avec trimesh) et calcule traînée,
                      portance, carte de pression, poussée/puissance nécessaires,
                      stabilité (centre de poussée vs centre de gravité)
  1. Hélice / Drone : poussée, couple, puissance, rendement (théorie BEMT)
  2. Aile / Profil  : portance, traînée, finesse, polaire, vitesse de décrochage
  3. Fusée          : poussée, traînée, trajectoire 2D, apogée, Mach max
  4. Atmosphère     : modèle ISA (densité, pression, température, vitesse du son)

Dépendances : Python 3.8+, numpy, matplotlib (tkinter inclus avec Python)
    pip install numpy matplotlib
Lancement :
    python aero_sim.py
"""

import math
import numpy as np

G0 = 9.80665          # m/s²
R_AIR = 287.05        # J/(kg·K)
GAMMA = 1.4


# ═════════════════════════════════════════════════════════════════════════
#  PHYSIQUE
# ═════════════════════════════════════════════════════════════════════════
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


# ---------------------------------------------------------------- Hélice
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
    r = propeller_bemt_batch(D, pitch, B, chord_ratio, rpm, V, rho,
                             cl_a, cl_max, cd0, k_cd, n_el)
    return {k: float(v[0]) for k, v in r.items()}


def propeller_bemt_batch(D, pitch, B, chord_ratio, rpm, V, rho,
                         cl_a=5.7, cl_max=1.2, cd0=0.012, k_cd=0.02, n_el=40, max_iter=300):
    """
    Version vectorisée de la BEMT : rpm et V peuvent être des tableaux (diffusés
    l'un contre l'autre). Tous les cas × tous les éléments de pale sont itérés
    en même temps avec numpy. Retourne un dict de tableaux 1D.
    """
    rpm, V = np.broadcast_arrays(np.atleast_1d(np.asarray(rpm, float)),
                                 np.atleast_1d(np.asarray(V, float)))
    rpm = rpm.ravel(); V = V.ravel()
    R = D / 2.0
    n = rpm / 60.0
    valid = n > 0
    n_s = np.where(valid, n, 1.0)                     # évite les divisions par 0
    omega = 2 * np.pi * n_s
    r = np.linspace(0.12 * R, R * 0.999, n_el)
    dr = r[1] - r[0]
    # Distribution de corde : max vers 0.6R, décroît en bout
    x = r / R
    c = chord_ratio * R * (1.2 * np.sqrt(np.clip(1 - x ** 2, 0.02, 1)) * (0.6 + 0.6 * x))
    theta = np.arctan(pitch / (2 * np.pi * r))       # vrillage géométrique
    f0 = B / 2 * (R - r) / r                          # facteur de Prandtl (÷ sin φ)
    a_st = cl_max / cl_a
    cd_st = cd0 + k_cd * cl_max ** 2

    om = omega[:, None]
    Vc = V[:, None]
    omr = om * r                                      # (Ncas, n_el)
    vi = 0.5 * np.sqrt(np.maximum(omr * 0.05, 0.01))
    ap = np.zeros_like(vi)
    done = np.zeros(vi.shape, dtype=bool)
    kq = 0.5 * rho * B * c * dr
    for _ in range(max_iter):
        Va = Vc + vi                                  # vitesse axiale au disque
        Vt = omr * (1 - ap)                           # vitesse tangentielle
        phi = np.arctan2(Va, Vt)
        alpha = theta - phi
        aa = np.abs(alpha)
        lin = aa <= a_st
        # Polaire du profil avec décrochage doux
        cl = np.where(lin, cl_a * alpha,
                      np.copysign(cl_max, alpha) * np.maximum(0.6, 1 - 2 * (aa - a_st)))
        cd = np.where(lin, cd0 + k_cd * cl * cl, cd_st + 1.2 * np.sin(aa - a_st) ** 2)
        sp, cp = np.sin(phi), np.cos(phi)
        Cx = cl * cp - cd * sp                        # axial
        Cy = cl * sp + cd * cp                        # tangentiel
        # Perte en bout de pale (Prandtl)
        sphi = np.maximum(np.abs(sp), 1e-3)
        F = np.maximum(2 / np.pi * np.arccos(np.minimum(1.0, np.exp(-f0 / sphi))), 1e-2)
        W2 = Va * Va + Vt * Vt
        dT = kq * W2 * Cx
        dQ = kq * W2 * Cy * r
        # Quantité de mouvement : dT = 4πr ρ F (V+vi) vi dr
        k = np.maximum(dT, 0.0) / (4 * np.pi * r * rho * F * dr)
        vi_new = -Vc / 2 + np.sqrt(Vc * Vc / 4 + k)
        ap_new = dQ / (4 * np.pi * r ** 3 * rho * F * np.maximum(Va, 1e-3) * om * dr)
        ap_new = np.clip(ap_new, 0.0, 0.4)
        done |= (np.abs(vi_new - vi) < 1e-5) & (np.abs(ap_new - ap) < 1e-6)
        if done.all():
            break
        # les éléments convergés restent figés (même résultat que la version scalaire)
        vi = np.where(done, vi, 0.6 * vi + 0.4 * vi_new)
        ap = np.where(done, ap, 0.6 * ap + 0.4 * ap_new)
    T = np.where(valid, dT.sum(1), 0.0)
    Q = np.where(valid, dQ.sum(1), 0.0)
    P = Q * omega
    ok = valid & (P > 1e-9) & (T > 0)
    eta = np.where(ok, np.minimum(T * V / np.where(ok, P, 1.0), 1.0), 0.0)
    J = np.where(valid, V / (n_s * D), 0.0)
    Ct = np.where(valid, T / (rho * n_s ** 2 * D ** 4), 0.0)
    Cp = np.where(valid, P / (rho * n_s ** 3 * D ** 5), 0.0)
    return dict(T=T, Q=Q, P=P, eta=eta, J=J, Ct=Ct, Cp=Cp)


def momentum_ideal_power(T, D, rho, V=0.0):
    """Puissance idéale (théorie de Froude) pour produire T."""
    A = math.pi * D ** 2 / 4
    if T <= 0:
        return 0.0
    vi = -V / 2 + math.sqrt((V / 2) ** 2 + T / (2 * rho * A))
    return T * (V + vi)


# ---------------------------------------------------------------- Aile
def wing_coeffs(alpha_deg, AR, e=0.85, cl0=0.25, a0=2 * math.pi,
                alpha_stall=15.0, cd0=0.02):
    """
    Coefficients 3D d'une aile finie (théorie de la ligne portante de Prandtl)
    avec modèle de décrochage. alpha en degrés (scalaire ou array).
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
    clmax = float(np.max((1 - sg) * (cl0 + a3d * al_s) + sg * np.minimum(1.1 * np.abs(np.sin(2 * al_s)), clmax * 0.75)))
    return CL, CD, CDi, clmax


# ---------------------------------------------------------------- Fusée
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
    keys = ("t", "x", "y", "v", "a", "mach", "drag", "thrust", "m")
    rows = []                                      # un tuple par pas (plus rapide que 9 append)
    on_rail = True
    cth, sth = math.cos(th), math.sin(th)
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
            ux, uy = cth, sth
        else:
            ux, uy = vx / v, vy / v
        ax = (F * ux - drag * ux) / m
        ay = (F * uy - drag * uy) / m - G0
        if on_rail and ay < 0 and vy <= 0 and t < burn and F * uy < m * G0:
            ax = ay = 0.0  # poussée insuffisante pour décoller
        rows.append((t, x, y, v, math.hypot(ax, ay + G0), mach, drag, F, m))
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
        if t > burn and on_rail and v < 1e-6 and abs(y - h0) < 1e-9:
            break                                    # n'a jamais décollé
    arr = np.array(rows, dtype=float).reshape(-1, len(keys))
    res = {k: arr[:, i] for i, k in enumerate(keys)}
    res["m_prop"] = m_prop
    return res


# ═════════════════════════════════════════════════════════════════════════
#  AÉRODYNAMIQUE SUR MODÈLE 3D (STL / OBJ / PLY / GLB…)
# ═════════════════════════════════════════════════════════════════════════
#  Méthode « panneaux » rapide (pas de CFD) :
#   • face au vent   : Newton modifié   Cp = Cp_max · cos²θ
#   • face sous le vent : dépression de sillage  Cp = Cp_b · |cosθ|⁴
#     (calibré : plaque ⟂ CD≈1.2, cube CD≈1.0, sphère CD≈0.5)
#   • frottement : plaque plane (laminaire / turbulent selon Re) sur la surface mouillée
#   • objet portant (aile / avion) : portance par la ligne portante de Prandtl
#     sur la surface en plan + traînée induite.
#  Cp_max = 1 en subsonique, valeur du choc normal (Rayleigh-Pitot) en supersonique.

def load_mesh(path):
    """Charge un fichier 3D → tableau de triangles (N, 3, 3)."""
    ext = path.lower().rsplit(".", 1)[-1]
    try:
        import trimesh  # facultatif : PLY, GLB/GLTF, 3MF, OFF…
        m = trimesh.load(path, force="mesh")
        return np.asarray(m.triangles, dtype=float)
    except ImportError:
        pass
    if ext == "stl":
        return _load_stl(path)
    if ext == "obj":
        return _load_obj(path)
    raise ValueError(f"Format .{ext} non supporté sans trimesh.\n"
                     "Formats natifs : STL, OBJ.\n"
                     "Pour PLY/GLB/GLTF/3MF : pip install trimesh")


def _load_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if 84 + n * 50 == len(data):  # STL binaire
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data, dtype=dt, count=n, offset=84)["v"].astype(float)
    # STL ASCII
    verts = [list(map(float, l.split()[1:4])) for l in data.decode("utf-8", "ignore").splitlines()
             if l.strip().startswith("vertex")]
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def _load_obj(path):
    v, tris = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                idx = [int(t.split("/")[0]) for t in p[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                for k in range(1, len(idx) - 1):  # triangulation en éventail
                    tris.append((idx[0], idx[k], idx[k + 1]))
    v = np.array(v, dtype=float)
    return v[np.array(tris)]


def save_stl(path, tris):
    """Écrit un STL binaire."""
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.zeros(len(tris), dtype=dt)
    arr["n"], arr["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"AeroSim STL".ljust(80, b" "))
        f.write(len(tris).to_bytes(4, "little"))
        f.write(arr.tobytes())


# ---------------------------------------------------- formes de démonstration
def _revolve(profile, n=48):
    """Surface de révolution autour de X. profile = [(x, r), …] du nez à la queue."""
    tris = []
    th = np.linspace(0, 2 * np.pi, n + 1)
    for (x0, r0), (x1, r1) in zip(profile[:-1], profile[1:]):
        for a, b in zip(th[:-1], th[1:]):
            p00 = (x0, r0 * np.cos(a), r0 * np.sin(a)); p01 = (x0, r0 * np.cos(b), r0 * np.sin(b))
            p10 = (x1, r1 * np.cos(a), r1 * np.sin(a)); p11 = (x1, r1 * np.cos(b), r1 * np.sin(b))
            if r0 > 1e-9:
                tris.append((p00, p10, p01))
            if r1 > 1e-9:
                tris.append((p01, p10, p11))
    return np.array(tris, dtype=float)


def _box(c, s):
    cx, cy, cz = c; sx, sy, sz = (np.array(s) / 2)
    v = np.array([[cx + i * sx, cy + j * sy, cz + k * sz] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(f)]


def _wing(x_le, span, chord, thick, z=0.0, sweep=0.0, n=24):
    """Aile à profil NACA 00xx (extrudée)."""
    xs = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    yt = 5 * thick * (0.2969 * np.sqrt(xs) - 0.126 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1036 * xs ** 4)
    up = np.c_[xs, yt]; lo = np.c_[xs, -yt]
    prof = np.vstack([up[::-1], lo[1:]])            # contour fermé (bord de fuite → BA → BF)
    tris = []
    ys = [-span / 2, 0.0, span / 2]
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for i in range(len(prof) - 1):
            def P(y, k):
                return (x_le + abs(y) * sweep - prof[k][0] * chord, y, z + prof[k][1] * chord)
            tris.append((P(y0, i), P(y1, i), P(y0, i + 1)))
            tris.append((P(y0, i + 1), P(y1, i), P(y1, i + 1)))
    for y in (-span / 2, span / 2):                 # saumons
        for i in range(1, len(prof) - 2):
            a = (x_le + abs(y) * sweep - prof[0][0] * chord, y, z + prof[0][1] * chord)
            b = (x_le + abs(y) * sweep - prof[i][0] * chord, y, z + prof[i][1] * chord)
            c = (x_le + abs(y) * sweep - prof[i + 1][0] * chord, y, z + prof[i + 1][1] * chord)
            tris.append((a, c, b) if y > 0 else (a, b, c))
    return np.array(tris, dtype=float)


def demo_mesh(name):
    if name == "Sphère Ø1 m":
        t = np.linspace(0, np.pi, 30)
        return _revolve([(0.5 * np.cos(a), 0.5 * np.sin(a)) for a in t])
    if name == "Cube 1 m":
        return _box((0, 0, 0), (1, 1, 1))
    if name == "Fusée (1.2 m)":
        prof = [(0.0, 0.0)] + [(-0.25 * k / 10, 0.04 * math.sqrt(1 - (1 - k / 10) ** 2)) for k in range(1, 11)]  # ogive
        prof += [(-1.2, 0.04), (-1.2, 0.0)]
        body = _revolve(prof, 40)
        fins = []
        for ang in (0, 90, 180, 270):
            a = np.radians(ang)
            R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            f = _box((-1.10, 0.0, 0.10), (0.18, 0.004, 0.12))
            fins.append(f @ R.T)
        return np.vstack([body] + fins)
    if name == "Avion léger (8 m)":
        fus = _revolve([(0, 0), (-0.3, 0.45), (-1.5, 0.6), (-3.5, 0.5), (-6.5, 0.15), (-6.6, 0)], 32)
        wing = _wing(-1.6, 10.0, 1.5, 0.15, z=0.3)
        ht = _wing(-5.8, 3.2, 0.8, 0.10, z=0.1)
        vt = _wing(-5.6, 2.4, 0.9, 0.10)
        vt = vt[:, :, [0, 2, 1]]; vt[:, :, 2] = np.abs(vt[:, :, 2]) * 0.5 + 0.1  # dérive verticale
        return np.vstack([fus, wing, ht, vt])
    if name == "Voiture (4 m)":
        body = _box((0, 0, 0.55), (4.2, 1.8, 0.7))
        cab = _box((-0.3, 0, 1.15), (2.0, 1.6, 0.5))
        return np.vstack([body, cab])
    raise ValueError(name)


AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "pouce": 0.0254, "pied": 0.3048}


class MeshAero:
    """Modèle 3D prêt pour le calcul (repère corps : X avant, Y gauche, Z haut)."""

    def __init__(self, tris, unit="m", fwd="+X", up="+Z"):
        f = np.array(AXES[fwd], float); u = np.array(AXES[up], float)
        if abs(f @ u) > 0.5:
            raise ValueError("L'axe « avant » et l'axe « haut » doivent être différents")
        Rm = np.array([f, np.cross(u, f), u])          # lignes = axes corps exprimés dans le fichier
        t = np.asarray(tris, float) * UNITS[unit]
        t = t @ Rm.T
        t -= t.reshape(-1, 3).mean(axis=0)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        A2 = np.linalg.norm(n, axis=1)
        ok = A2 > 1e-14
        t, n, A2 = t[ok], n[ok], A2[ok]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        if vol < 0:                                     # normales vers l'intérieur → on inverse
            n = -n; vol = -vol
        self.tris = t
        self.n = n / A2[:, None]
        self.A = A2 / 2
        self.c = t.mean(axis=1)
        self.volume = vol
        self.S_wet = self.A.sum()
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        self.dims = hi - lo
        self.L = self.dims[0]                           # longueur dans le sens de l'écoulement
        self.span = self.dims[1]
        self.S_plan = 0.5 * np.sum(self.A * np.abs(self.n[:, 2]))   # surface en plan
        self.S_front = 0.5 * np.sum(self.A * np.abs(self.n[:, 0]))  # maître-couple
        # centre de volume (≈ centre de gravité si densité uniforme)
        v6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
        self.cg = (v6[:, None] * t.sum(axis=1)).sum(0) / (4 * v6.sum()) if abs(v6.sum()) > 1e-15 else self.c.mean(0)
        # Centre de poussée latéral : méthode de la silhouette (« cardboard cutout »),
        # centroïde de la surface vue de dessus — indépendant de l'écoulement → calculé une fois.
        wz = self.A * np.abs(self.n[:, 2])
        self.x_cp = float((wz * self.c[:, 0]).sum() / max(wz.sum(), 1e-30))
        self._geo_cache = {}

    def _geometry(self, alpha, beta):
        """Intégrales géométriques ne dépendant que de la direction de l'écoulement
        (mises en cache : les balayages en vitesse deviennent quasi gratuits)."""
        key = (round(alpha, 9), round(beta, 9))
        g = self._geo_cache.get(key)
        if g is not None:
            return g
        d, ldir, sdir = self.directions(alpha, beta)
        u = -d                                           # écoulement de l'air vu de l'objet
        c = self.n @ u
        cw = -c                                          # >0 : face au vent
        c2 = cw * cw
        wind = cw > 0
        A = self.A
        Sw = np.where(wind, A * c2, 0.0) @ self.n        # Σ A cos²θ n   (au vent)
        Sl = np.where(wind, 0.0, A * c2 * c2) @ self.n   # Σ A cos⁴θ n   (sous le vent)
        # frottement : Σ A t̂, avec t̂ = (u − (n·u) n) / sin θ
        s = np.sqrt(np.maximum(1 - c2, 0.0))
        ok = s > 1e-9
        wt = np.where(ok, A / np.where(ok, s, 1.0), 0.0)
        St = u * wt.sum() - (wt * c) @ self.n
        g = (d, ldir, sdir, cw, Sw, Sl, St)
        if len(self._geo_cache) > 512:
            self._geo_cache.clear()
        self._geo_cache[key] = g
        return g

    @staticmethod
    def directions(alpha_deg, beta_deg):
        a, b = math.radians(alpha_deg), math.radians(beta_deg)
        d = np.array([math.cos(a) * math.cos(b), math.sin(b), -math.sin(a) * math.cos(b)])  # sens du déplacement
        up = np.array([0, 0, 1.0])
        lift = up - (up @ d) * d
        lift /= np.linalg.norm(lift)
        side = np.cross(lift, d)
        return d, lift, side

    def solve(self, V, alpha=0.0, beta=0.0, h=0.0, lifting=False, cl_a0=2 * math.pi,
              cl0=0.0, e=0.8, alpha_stall=15.0, cp_base=-0.2, full=True):
        """full=False : ne calcule pas la carte Cp par face (pour les balayages)."""
        T_, p_, rho, a_snd = isa(h)
        mu = 1.458e-6 * T_ ** 1.5 / (T_ + 110.4)
        M = V / a_snd
        q = 0.5 * rho * V * V
        d, ldir, sdir, cw, Sw, Sl, St = self._geometry(alpha, beta)
        # Cp_max : 1 en subsonique (+ compressibilité), Rayleigh-Pitot en supersonique
        if M < 1:
            cpmax = 1 + M ** 2 / 4 + M ** 4 / 40
        else:
            g = GAMMA
            p02_p1 = ((g + 1) ** 2 * M ** 2 / (4 * g * M ** 2 - 2 * (g - 1))) ** (g / (g - 1)) * \
                     (1 - g + 2 * g * M ** 2) / (g + 1)
            cpmax = 2 / (g * M ** 2) * (p02_p1 - 1)
        cb = -1 / (M * M) if M > 1 else cp_base          # vide de culot en supersonique
        Cp = None
        if full:
            Cp = np.where(cw > 0, cpmax * cw * cw, cb * (cw * cw) ** 2)
        Fp = -q * (cpmax * Sw + cb * Sl)                 # Σ forces de pression
        # frottement
        Re = max(rho * V * max(self.L, 1e-6) / mu, 1.0)
        Cf = 1.328 / math.sqrt(Re) if Re < 5e5 else 0.074 / Re ** 0.2 - 1742 / Re
        Cf = max(Cf, 1e-4) / (1 + 0.144 * M * M) ** 0.65
        Ff = Cf * q * St                                 # Σ forces de frottement
        F = Fp + Ff
        Dp = -(Fp @ d); Df = -(Ff @ d)
        L = F @ ldir; Y = F @ sdir
        Di = 0.0
        AR = self.span ** 2 / max(self.S_plan, 1e-9)
        if lifting:                                     # ligne portante de Prandtl
            beta_c = math.sqrt(max(1 - M * M, 0.2))
            a3 = cl_a0 / (beta_c + cl_a0 / (math.pi * e * AR))
            al = math.radians(alpha)
            a_s = math.radians(alpha_stall)
            CLl = cl0 + a3 * al
            if abs(al) > a_s:
                CLl = (cl0 + a3 * math.copysign(a_s, al)) * max(0.55, 1 - 3 * (abs(al) - a_s))
            L = q * self.S_plan * CLl
            Di = q * self.S_plan * CLl ** 2 / (math.pi * e * AR)
        D = Dp + Df + Di
        x_cp = self.x_cp
        return dict(rho=rho, q=q, M=M, Re=Re, Cf=Cf, D=D, Dp=Dp, Df=Df, Di=Di, L=L, Y=Y,
                    CD_front=D / (q * self.S_front) if q > 0 else 0,
                    CD_plan=D / (q * self.S_plan) if q > 0 else 0,
                    CL=L / (q * self.S_plan) if q > 0 else 0,
                    Cp=Cp, x_cp=x_cp, AR=AR, P=D * V)


# ═════════════════════════════════════════════════════════════════════════
#  VISUALISEUR 3D façon CAO (sans dépendance : numpy + Pillow + tkinter)
# ═════════════════════════════════════════════════════════════════════════
def weld(tris):
    """Soude les sommets identiques → (sommets uniques (V,3), indices des faces (N,3))."""
    N = len(tris)
    v = tris.reshape(-1, 3)
    lo = v.min(0)
    span = max(float((v.max(0) - lo).max()), 1e-12)
    q = np.round((v - lo) / span * (2 ** 20 - 1)).astype(np.int64)
    _, first, inv = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2],
                              return_index=True, return_inverse=True)
    return v[first], inv.reshape(N, 3).astype(np.int64)


def decimate(verts, fidx, target=8000):
    """Simplification par regroupement de sommets sur une grille (rapide, sans trous).
    Retourne (triangles (n,3,3), indices des faces d'origine conservées) ou None."""
    lo = verts.min(0)
    span = max(float((verts.max(0) - lo).max()), 1e-12)
    for res in (96, 64, 48, 36, 28, 20, 14, 10, 6):
        q = np.minimum(((verts - lo) / span * res).astype(np.int64), res - 1)
        _, cid = np.unique((q[:, 0] * res + q[:, 1]) * res + q[:, 2], return_inverse=True)
        cid = cid.ravel()
        cnt = np.bincount(cid)
        rep = np.stack([np.bincount(cid, weights=verts[:, k]) for k in range(3)], 1) / cnt[:, None]
        f = cid[fidx]
        ok = np.flatnonzero((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]))
        fs = np.sort(f[ok], axis=1)
        m = len(rep)
        _, first = np.unique((fs[:, 0] * m + fs[:, 1]) * m + fs[:, 2], return_index=True)
        keep = ok[np.sort(first)]
        if len(keep) <= target:
            return rep[f[keep]], keep
    return None


def feature_edges(fidx, n, angle_deg=30.0):
    """Arêtes vives (angle dièdre > angle_deg) et bords libres, à partir des faces soudées.
    Retourne flags (N,3) : arête k de la face = (v_k, v_k+1) à dessiner, et closed."""
    N = len(fidx)
    if N == 0:
        return np.zeros((0, 3), bool), False
    vid = fidx
    a, b = vid, np.roll(vid, -1, axis=1)
    ek = (np.minimum(a, b) * (int(vid.max()) + 1) + np.maximum(a, b)).ravel()
    _, inv, cnt = np.unique(ek, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    fn = np.repeat(n, 3, axis=0)
    s = np.stack([np.bincount(inv, weights=fn[:, k], minlength=len(cnt)) for k in range(3)], 1)
    cos_t = (np.einsum("ij,ij->i", s, s) - 2) / 2        # |n1+n2|² = 2 + 2cos θ
    sharp = (cnt != 2) | (cos_t < math.cos(math.radians(angle_deg)))
    return sharp[inv].reshape(N, 3), bool(np.all(cnt == 2))


class Viewer3D:
    """
    Visualiseur 3D temps réel dans un Canvas tkinter, rendu logiciel numpy + Pillow.
      • Orbite : clic gauche (ou Maj + clic molette)   • Pan : clic droit / clic molette
      • Zoom : molette, vers le curseur                • Ajuster : double-clic, F ou Origine
      • ViewCube cliquable (vues animées), maison = vue d'accueil
      • Ombrage, arêtes vives, grille au sol, sonde de pression au survol
    Pendant un mouvement : rendu rapide (niveau de détail réduit) ;
    à l'arrêt : rendu final antialiasé, progressif (n'interrompt jamais l'interface).
    """
    FAST_MAX = 6000          # faces dessinées pendant un mouvement
    HQ_MAX = 120000          # faces max au rendu final
    CHUNK = 6000             # faces par tranche du rendu final
    HOME = (math.radians(-35), math.radians(24))
    CUBE = (("+X", "AVANT", (1, 0, 0)), ("-X", "ARRIÈRE", (-1, 0, 0)),
            ("+Y", "GAUCHE", (0, 1, 0)), ("-Y", "DROITE", (0, -1, 0)),
            ("+Z", "HAUT", (0, 0, 1)), ("-Z", "DESSOUS", (0, 0, -1)))
    VIEWS = {"+X": (0.0, 0.0), "-X": (math.pi, 0.0), "+Y": (math.pi / 2, 0.0),
             "-Y": (-math.pi / 2, 0.0), "+Z": (math.pi, math.pi / 2), "-Z": (0.0, -math.pi / 2)}

    def __init__(self, parent, bg="#0f1720", fg="#e6edf3", acc="#38bdf8"):
        import tkinter as tk
        from PIL import Image, ImageDraw, ImageTk
        self._Image, self._ImageDraw, self._ImageTk = Image, ImageDraw, ImageTk
        self.fg, self.acc = fg, acc
        self.cv = tk.Canvas(parent, bg=bg, highlightthickness=0, takefocus=1)
        self._img_id = self.cv.create_image(0, 0, anchor="nw")
        self._photo = None
        self._bg_cache = {}
        self.tris = None
        self.az, self.el = self.HOME
        self.scale, self.pan, self.target = 100.0, np.zeros(2), np.zeros(3)
        self.center, self.radius = np.zeros(3), 1.0
        self.flow = None              # direction de déplacement (l'air vient de là)
        self.cg = None
        self.show_edges = True
        self.probe_fn = None          # face → texte (sonde)
        self.info = ""
        self._legend = None; self._legend_photo = None
        self._need_fit = True
        self._fast_job = self._hq_job = self._gen = self._anim_job = self._probe_job = None
        self._drag = None
        self._last = None             # données de picking du dernier rendu
        cv = self.cv
        cv.bind("<Configure>", lambda e: self.request())
        cv.bind("<ButtonPress-1>", lambda e: self._press(e, "orbit"))
        cv.bind("<ButtonPress-2>", lambda e: self._press(e, "orbit" if e.state & 1 else "pan"))
        cv.bind("<ButtonPress-3>", lambda e: self._press(e, "pan"))
        for b in (1, 2, 3):
            cv.bind(f"<B{b}-Motion>", self._move)
            cv.bind(f"<ButtonRelease-{b}>", self._release)
        cv.bind("<Double-Button-1>", lambda e: self.fit())
        cv.bind("<Double-Button-2>", lambda e: self.fit())
        cv.bind("<MouseWheel>", self._wheel)
        cv.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.2))   # Linux
        cv.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1 / 1.2))
        cv.bind("<Motion>", self._hover)
        cv.bind("<Leave>", lambda e: self.cv.delete("probe"))
        for k in ("f", "F", "<Home>"):
            cv.bind(k if k.startswith("<") else f"<KeyPress-{k}>", lambda e: self.fit())
        cv.bind("<Enter>", lambda e: self.cv.focus_set())
        for key, _, _ in self.CUBE:
            cv.tag_bind(f"vc{key}", "<Button-1>", lambda e, k=key: self.goto_view(k))
            cv.tag_bind(f"vc{key}", "<Enter>", lambda e, k=key: self.cv.itemconfig(f"vcf{k}", fill="#7dd3fc"))
            cv.tag_bind(f"vc{key}", "<Leave>", lambda e, k=key: self.cv.itemconfig(f"vcf{k}", fill=self._cube_fill.get(k, "#cfd8e3")))
        cv.tag_bind("vchome", "<Button-1>", lambda e: self.goto_view("home"))
        self._cube_fill = {}

    # ------------------------------------------------------------ données
    def set_mesh(self, tris, n, A, keep_view=False):
        self.tris = np.ascontiguousarray(tris, dtype=float)
        self.n, self.A = np.asarray(n, float), np.asarray(A, float)
        self.full = self._prepare(self.tris, self.n, self.A, np.arange(len(self.tris)))
        self.closed = self.full["closed"]
        # niveau de détail réduit pour les mouvements (gros maillages seulement)
        self.lod = None
        if len(self.tris) > self.FAST_MAX * 1.5:
            dec = decimate(self.full["verts"], self.full["fidx"], target=self.FAST_MAX * 1.4)
            if dec is not None and len(dec[1]):
                t2, keep = dec
                nn = np.cross(t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0])
                a2 = np.linalg.norm(nn, axis=1)
                ok = a2 > 1e-30
                self.lod = self._prepare(t2[ok], nn[ok] / a2[ok, None], a2[ok] / 2, keep[ok])
        v = self.tris.reshape(-1, 3)
        lo, hi = v.min(0), v.max(0)
        self.center, self.radius = (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
        self.zmin = float(lo[2])
        self.colors = np.tile(np.array([184.0, 196.0, 210.0]), (len(self.tris), 1))   # « aluminium »
        if not keep_view:
            self.az, self.el = self.HOME
            self._need_fit = True
        self.request()

    @staticmethod
    def _prepare(tris, n, A, src):
        verts, fidx = weld(tris)
        flags, closed = feature_edges(fidx, n)
        ef = (flags[:, 0] * 1 + flags[:, 1] * 2 + flags[:, 2] * 4).astype(np.int8)
        return dict(verts=verts, fidx=fidx, n=n, A=A, eflags=ef, closed=closed, src=src)

    def set_colors(self, rgb=None, legend=None):
        """rgb : (N,3) 0–255 par face, ou None (matériau). legend : (titre, couleurs 256×3, [(frac, texte)…])."""
        if self.tris is None:
            return
        self.colors = (np.tile(np.array([184.0, 196.0, 210.0]), (len(self.tris), 1)) if rgb is None
                       else np.asarray(rgb, float))
        self._legend = legend
        self._legend_photo = None
        if legend is not None:
            cols = np.asarray(legend[1], np.uint8)[::-1]
            img = self._Image.fromarray(np.repeat(cols[:, None, :], 16, axis=1)).resize((16, 220))
            self._legend_photo = self._ImageTk.PhotoImage(img)
        self.request(fast=False)

    def set_overlay(self, flow=None, cg=None, info=None):
        self.flow = None if flow is None else np.asarray(flow, float)
        self.cg = None if cg is None else np.asarray(cg, float)
        if info is not None:
            self.info = info
        self.request(fast=False)

    # ------------------------------------------------------------ caméra
    def _basis(self):
        ca, sa, ce, se = math.cos(self.az), math.sin(self.az), math.cos(self.el), math.sin(self.el)
        e = np.array([ce * ca, ce * sa, se])          # vers la caméra
        r = np.array([-sa, ca, 0.0])                   # droite écran
        return np.array([r, np.cross(e, r), e])        # lignes : droite, haut, profondeur

    def _size(self):
        return self.cv.winfo_width(), self.cv.winfo_height()

    def _fit_values(self):
        W, H = self._size()
        return self.center.copy(), np.zeros(2), 0.36 * min(W, H) / self.radius

    def fit(self, animate=True):
        t, p, s = self._fit_values()
        if animate:
            self._animate(target=t, pan=p, scale=s)
        else:
            self.target, self.pan, self.scale = t, p, s
            self.request()

    def goto_view(self, key):
        if key == "home":
            az, el = self.HOME
            t, p, s = self._fit_values()
            self._animate(az=az, el=el, target=t, pan=p, scale=s)
        else:
            az, el = self.VIEWS[key]
            self._animate(az=az, el=el)

    def _animate(self, dur=0.35, **end):
        import time
        start = dict(az=self.az, el=self.el, target=self.target.copy(), pan=self.pan.copy(), scale=self.scale)
        if "az" in end:   # chemin angulaire le plus court
            end["az"] = self.az + ((end["az"] - self.az + math.pi) % (2 * math.pi) - math.pi)
        t0 = time.perf_counter()
        if self._anim_job:
            self.cv.after_cancel(self._anim_job)

        def step():
            k = min((time.perf_counter() - t0) / dur, 1.0)
            k2 = k * k * (3 - 2 * k)                    # smoothstep
            for name, v1 in end.items():
                v0 = start[name]
                val = v0 + (np.asarray(v1) - v0) * k2 if name in ("target", "pan") else v0 + (v1 - v0) * k2
                setattr(self, name, val)
            self.request()
            self._anim_job = self.cv.after(15, step) if k < 1 else None
        step()

    # ------------------------------------------------------------ souris
    def _press(self, e, mode):
        tags = self.cv.gettags("current")
        if any(t.startswith("vc") for t in tags):
            self._drag = None
            return
        self.cv.focus_set()
        self._drag = (mode, e.x, e.y)
        self.cv.delete("probe")
        self.cv.config(cursor="fleur")

    def _move(self, e):
        if not self._drag:
            return
        mode, x0, y0 = self._drag
        dx, dy = e.x - x0, e.y - y0
        self._drag = (mode, e.x, e.y)
        if mode == "orbit":
            self.az -= dx * 0.009
            self.el = min(max(self.el + dy * 0.009, -math.pi / 2), math.pi / 2)
        else:
            self.pan = self.pan + (dx, dy)
        self.request()

    def _release(self, e):
        self._drag = None
        self.cv.config(cursor="")

    def _wheel(self, e):
        self._zoom_at(e.x, e.y, 1.15 ** (e.delta / 120))

    def _zoom_at(self, x, y, f):
        W, H = self._size()
        c = np.array([W / 2, H / 2])
        m = np.array([x, y], float)
        v = (m - c - self.pan) / self.scale
        self.scale = min(max(self.scale * f, 1e-6), 1e9)
        self.pan = m - c - v * self.scale             # le point sous le curseur reste fixe
        self.request()

    # ------------------------------------------------------------ rendu
    def request(self, fast=True):
        """Demande un rendu. fast=True : aperçu immédiat puis rendu final au repos."""
        self._cancel_hq()
        if fast:
            if self._fast_job is None:
                self._fast_job = self.cv.after_idle(self._do_fast)
            self._hq_job = self.cv.after(200, self._start_hq)
        else:
            self._hq_job = self.cv.after_idle(self._start_hq)

    def _cancel_hq(self):
        if self._hq_job:
            self.cv.after_cancel(self._hq_job)
            self._hq_job = None
        self._gen = None

    def _do_fast(self):
        self._fast_job = None
        for _ in self._render(fast=True):
            pass

    def _start_hq(self):
        self._hq_job = None
        if self._drag or self._anim_job:      # encore en mouvement : on attend
            self._hq_job = self.cv.after(150, self._start_hq)
            return
        self._gen = self._render(fast=False)
        self._step_hq()

    def _step_hq(self):
        g = self._gen
        if g is None:
            return
        try:
            next(g)
        except StopIteration:
            self._gen = None
            return
        if self._gen is g:
            self._hq_job = self.cv.after(1, self._step_hq)

    def _background(self, W, H):
        key = (W, H)
        img = self._bg_cache.get(key)
        if img is None:
            t = np.linspace(0, 1, H)[:, None]
            top, bot = np.array([40, 54, 70]), np.array([12, 18, 26])
            col = (top * (1 - t) + bot * t).astype(np.uint8)
            img = self._Image.fromarray(np.repeat(col[:, None, :], W, axis=1).reshape(H, W, 3), "RGB")
            if len(self._bg_cache) > 4:
                self._bg_cache.clear()
            self._bg_cache[key] = img
        return img

    def _render(self, fast):
        W, H = self._size()
        if W < 20 or H < 20:
            return
        if self._need_fit and self.tris is not None:
            self.target, self.pan, self.scale = self._fit_values()
            self._need_fit = False
        ss = 1 if fast else 2                          # suréchantillonnage (antialiasing)
        Wi, Hi = W * ss, H * ss
        img = self._background(Wi, Hi).copy()
        dr = self._ImageDraw.Draw(img)
        poly, lines = dr.draw.draw_polygon, dr.draw.draw_lines
        M = self._basis()
        sc = self.scale * ss
        cx, cy = (W / 2 + self.pan[0]) * ss, (H / 2 + self.pan[1]) * ss

        def proj(p):
            P = (np.asarray(p, float) - self.target) @ M.T
            return cx + P[..., 0] * sc, cy - P[..., 1] * sc, P[..., 2]

        last = None
        if self.tris is not None and len(self.tris):
            self._draw_grid(dr, proj, ss)
            arrows = self._flow_arrows(proj, ss)
            c_depth = proj(self.center)[2]
            for a in arrows:                           # flèches derrière l'objet
                if a[2] < c_depth:
                    self._draw_arrow(dr, a, ss)
            D = self.lod if (fast and self.lod is not None) else self.full
            closed = D["closed"]
            nz = D["n"] @ M[2]
            idx = np.flatnonzero(nz > 0) if closed else np.arange(len(nz))   # faces arrière masquées
            vx, vy, vz = proj(D["verts"])              # chaque sommet projeté une seule fois
            F = D["fidx"][idx]
            sx, sy, sz = vx[F], vy[F], vz[F]           # (n,3)
            on = ((sx.max(1) >= 0) & (sx.min(1) <= Wi) & (sy.max(1) >= 0) & (sy.min(1) <= Hi))
            idx, sx, sy, sz = idx[on], sx[on], sy[on], sz[on]
            cap = self.FAST_MAX if fast else self.HQ_MAX
            if len(idx) > cap:                         # garde-fou : les plus grandes faces
                sel = np.argpartition(-D["A"][idx], cap)[:cap]
                idx, sx, sy, sz = idx[sel], sx[sel], sy[sel], sz[sel]
            order = np.argsort(sz.sum(1), kind="stable")   # peintre : du fond vers l'avant
            idx, sx, sy = idx[order], sx[order], sy[order]
            # ombrage : lumière clé (haut-gauche, côté caméra) + spéculaire
            L = -0.35 * M[0] + 0.45 * M[1] + 0.82 * M[2]; L /= np.linalg.norm(L)
            Hh = L + M[2]; Hh /= np.linalg.norm(Hh)
            nn = D["n"][idx]
            dif = nn @ L
            spc = nn @ Hh
            if not closed:
                dif, spc = np.abs(dif), np.abs(spc)
            dif = np.clip(dif, 0, 1)
            spc = np.clip(spc, 0, 1) ** 40 * 70
            src = D["src"][idx]                        # indices des faces d'origine
            col = self.colors[src] * (0.38 + 0.62 * dif)[:, None] + spc[:, None]
            c = np.clip(col, 0, 255).astype(np.int64)
            inks = (c[:, 0] | (c[:, 1] << 8) | (c[:, 2] << 16)).tolist()
            lim = 4.0 * max(Wi, Hi)
            X, Y = np.clip(sx, -lim, lim), np.clip(sy, -lim, lim)
            pts = np.stack([X[:, 0], Y[:, 0], X[:, 1], Y[:, 1], X[:, 2], Y[:, 2]], 1).tolist()
            efl = (D["eflags"][idx] if self.show_edges else np.zeros(len(idx), np.int8)).tolist()
            eink = 20 | (26 << 8) | (34 << 16)
            ew = ss
            for i, (p, k, f) in enumerate(zip(pts, inks, efl)):
                poly(p, k, 1)
                if f:
                    if f & 1:
                        lines((p[0], p[1], p[2], p[3]), eink, ew)
                    if f & 2:
                        lines((p[2], p[3], p[4], p[5]), eink, ew)
                    if f & 4:
                        lines((p[4], p[5], p[0], p[1]), eink, ew)
                if not fast and i % self.CHUNK == self.CHUNK - 1:
                    yield                              # rend la main à tkinter
            for a in arrows:                           # flèches devant l'objet
                if a[2] >= c_depth:
                    self._draw_arrow(dr, a, ss)
            last = (src, sx / ss, sy / ss)
        if ss > 1:
            img = img.reduce(ss)
        if self._photo is not None and (self._photo.width(), self._photo.height()) == img.size:
            self._photo.paste(img)
        else:
            self._photo = self._ImageTk.PhotoImage(img)
            self.cv.itemconfig(self._img_id, image=self._photo)
        self._last = last
        self._draw_overlays(W, H, M, proj)

    def _draw_grid(self, dr, proj, ss):
        R = self.radius
        step = 10 ** math.floor(math.log10(R / 2))
        for m_ in (1, 2, 5):
            if R / (step * m_) < 6:
                step *= m_
                break
        n = int(math.ceil(2.5 * R / step))
        cx, cy = round(self.center[0] / step) * step, round(self.center[1] / step) * step
        z = self.zmin - 0.002 * R
        ext = n * step
        segs = []
        for i in range(-n, n + 1):
            segs.append(((cx + i * step, cy - ext, z), (cx + i * step, cy + ext, z)))
            segs.append(((cx - ext, cy + i * step, z), (cx + ext, cy + i * step, z)))
        P = np.array(segs)
        sx, sy, _ = proj(P)
        lim = 1e5
        ink = 52 | (68 << 8) | (86 << 16)
        for (x0, x1), (y0, y1) in zip(np.clip(sx, -lim, lim).tolist(), np.clip(sy, -lim, lim).tolist()):
            dr.draw.draw_lines((x0, y0, x1, y1), ink, ss)

    def _flow_arrows(self, proj, ss):
        if self.flow is None:
            return []
        d = self.flow / np.linalg.norm(self.flow)
        up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([0, 1.0, 0])
        a = np.cross(d, up); a /= np.linalg.norm(a)
        b = np.cross(a, d)
        R = self.radius
        # étendue du modèle dans le sens de l'écoulement (flèches juste devant l'objet)
        hd = float(((self.full["verts"] - self.center) @ d).max())
        out = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                off = (i * a + j * b) * R * 0.35
                p1 = self.center + d * (hd + 0.12 * R) + off
                p0 = p1 + d * R * 0.45
                x, y, z = proj(np.array([p0, p1]))
                out.append(((x[0], y[0], x[1], y[1]), (i, j), float(z.mean())))
        return out

    def _draw_arrow(self, dr, a, ss):
        (x0, y0, x1, y1), (i, j), _ = a
        main = (i == 0 and j == 0)
        col = (56, 189, 248) if main else (56, 150, 200)
        ink = col[0] | (col[1] << 8) | (col[2] << 16)
        w = (3 if main else 2) * ss
        dr.draw.draw_lines((x0, y0, x1, y1), ink, w)
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1:
            return
        ux, uy = dx / L, dy / L
        h = (14 if main else 10) * ss
        dr.draw.draw_polygon((x1 + ux * h * 0.4, y1 + uy * h * 0.4,
                              x1 - ux * h * 0.6 - uy * h * 0.45, y1 - uy * h * 0.6 + ux * h * 0.45,
                              x1 - ux * h * 0.6 + uy * h * 0.45, y1 - uy * h * 0.6 - ux * h * 0.45), ink, 1)

    def _draw_overlays(self, W, H, M, proj):
        cv = self.cv
        cv.delete("ov")
        font = ("Segoe UI", 8)
        # --- ViewCube
        s, ox, oy = 30, W - 72, 72
        faces = []
        for key, label, nf in self.CUBE:
            nf = np.array(nf, float)
            depth = nf @ M[2]
            if depth <= 0.03:
                continue
            ax_ = [k for k in range(3) if nf[k] == 0]
            a, b = np.eye(3)[ax_[0]], np.eye(3)[ax_[1]]
            cs = [nf + s1 * a + s2 * b for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            pts = []
            for c in cs:
                pts += [ox + (c @ M[0]) * s, oy - (c @ M[1]) * s]
            faces.append((depth, key, label, pts, nf))
        faces.sort()
        for depth, key, label, pts, nf in faces:
            g = int(150 + 80 * depth)
            fill = f"#{g:02x}{min(g + 8, 255):02x}{min(g + 18, 255):02x}"
            self._cube_fill[key] = fill
            cv.create_polygon(pts, fill=fill, outline="#5b6b7d", width=1,
                              tags=("ov", f"vc{key}", f"vcf{key}"))
            if depth > 0.35:
                cxf, cyf = ox + (nf @ M[0]) * s, oy - (nf @ M[1]) * s
                cv.create_text(cxf, cyf, text=label, fill="#1b2633", font=("Segoe UI", 7, "bold"),
                               tags=("ov", f"vc{key}"))
        cv.create_text(ox - s - 18, oy - s - 10, text="⌂", fill=self.fg, font=("Segoe UI", 14),
                       tags=("ov", "vchome"))
        # --- trièdre
        tx, ty, tl = 46, H - 46, 30
        for v, name, col in (((1, 0, 0), "X", "#ef4444"), ((0, 1, 0), "Y", "#22c55e"), ((0, 0, 1), "Z", "#3b82f6")):
            v = np.array(v, float)
            ex, ey = tx + (v @ M[0]) * tl, ty - (v @ M[1]) * tl
            cv.create_line(tx, ty, ex, ey, fill=col, width=2, tags="ov")
            cv.create_text(ex + (ex - tx) * 0.25, ey + (ey - ty) * 0.25, text=name, fill=col,
                           font=("Segoe UI", 8, "bold"), tags="ov")
        # --- centre de gravité (symbole CAO)
        if self.cg is not None and self.tris is not None:
            x = W / 2 + self.pan[0] + ((self.cg - self.target) @ M[0]) * self.scale
            y = H / 2 + self.pan[1] - ((self.cg - self.target) @ M[1]) * self.scale
            r = 7
            for k, c in enumerate(("#ffffff", "#111111", "#ffffff", "#111111")):
                cv.create_arc(x - r, y - r, x + r, y + r, start=90 * k, extent=90, fill=c,
                              outline="", tags="ov")
            cv.create_oval(x - r, y - r, x + r, y + r, outline="#ffffff", tags="ov")
            cv.create_text(x + r + 4, y, text="CG", anchor="w", fill="#ffffff", font=font, tags="ov")
        # --- légende
        if self._legend is not None and self._legend_photo is not None:
            title, _, ticks = self._legend
            lx, ly = 18, 46
            cv.create_text(lx, ly - 12, text=title, anchor="w", fill=self.fg,
                           font=("Segoe UI", 9, "bold"), tags="ov")
            cv.create_image(lx, ly, image=self._legend_photo, anchor="nw", tags="ov")
            cv.create_rectangle(lx, ly, lx + 16, ly + 220, outline="#5b6b7d", tags="ov")
            for frac, txt in ticks:
                yy = ly + 220 * (1 - frac)
                cv.create_line(lx + 16, yy, lx + 21, yy, fill=self.fg, tags="ov")
                cv.create_text(lx + 25, yy, text=txt, anchor="w", fill=self.fg, font=font, tags="ov")
        # --- infos & aide
        if self.info:
            cv.create_text(W - 12, H - 30, text=self.info, anchor="se", fill="#9fb0c2", font=font, tags="ov")
        cv.create_text(W - 12, H - 10, anchor="se", fill="#6b7d90", font=font, tags="ov",
                       text="Orbite : clic gauche   ·   Pan : clic droit / molette   ·   "
                            "Zoom : molette   ·   Ajuster : double-clic / F")

    # ------------------------------------------------------------ sonde
    def _hover(self, e):
        if self._drag or self.probe_fn is None:
            return
        if self._probe_job:
            self.cv.after_cancel(self._probe_job)
        self._probe_job = self.cv.after(25, lambda: self._probe(e.x, e.y))

    def _probe(self, px, py):
        self._probe_job = None
        self.cv.delete("probe")
        if self._last is None or self._drag:
            return
        idx, sx, sy = self._last
        if len(idx) == 0:
            return
        near = (sx.min(1) <= px) & (sx.max(1) >= px) & (sy.min(1) <= py) & (sy.max(1) >= py)
        cand = np.flatnonzero(near)
        if len(cand) == 0:
            return
        x0, x1, x2 = sx[cand, 0], sx[cand, 1], sx[cand, 2]
        y0, y1, y2 = sy[cand, 0], sy[cand, 1], sy[cand, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        l1 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
        l2 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
        inside = (l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)
        hit = np.flatnonzero(inside)
        if len(hit) == 0:
            return
        k = cand[hit[-1]]                       # le plus proche (dessiné en dernier)
        face = int(idx[k])
        txt = self.probe_fn(face)
        if not txt:
            return
        cv = self.cv
        cv.create_polygon(sx[k, 0], sy[k, 0], sx[k, 1], sy[k, 1], sx[k, 2], sy[k, 2],
                          fill="", outline="#fde047", width=2, tags="probe")
        t = cv.create_text(px + 16, py + 14, text=txt, anchor="nw", fill="#0b1219",
                           font=("Consolas", 9), tags="probe")
        x0_, y0_, x1_, y1_ = cv.bbox(t)
        r = cv.create_rectangle(x0_ - 6, y0_ - 4, x1_ + 6, y1_ + 4, fill="#fde047", outline="", tags="probe")
        cv.tag_lower(r, t)


# ═════════════════════════════════════════════════════════════════════════
#  INTERFACE GRAPHIQUE
# ═════════════════════════════════════════════════════════════════════════
def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    BG = "#0f1720"
    PANEL = "#16212d"
    FG = "#e6edf3"
    ACC = "#38bdf8"
    ACC2 = "#f59e0b"
    ACC3 = "#a78bfa"
    GRID = "#2b3a4a"

    matplotlib.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
        "text.color": FG, "grid.color": GRID, "axes.grid": True,
        "font.size": 9, "axes.titleweight": "bold", "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
    })

    root = tk.Tk()
    root.title("AeroSim — Simulateur aérodynamique")
    root.geometry("1360x880")
    root.minsize(1000, 650)
    root.configure(bg=BG)
    # Grand écran : fenêtre maximisée ; F11 = plein écran, Échap = quitter le plein écran
    try:
        root.state("zoomed")
    except tk.TclError:
        try:
            root.attributes("-zoomed", True)
        except tk.TclError:
            pass

    def toggle_fullscreen(_e=None):
        root.attributes("-fullscreen", not root.attributes("-fullscreen"))
    root.bind("<F11>", toggle_fullscreen)
    root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL)
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(16, 6))
    style.map("TNotebook.Tab", background=[("selected", ACC)], foreground=[("selected", BG)])
    style.configure("TLabel", background=PANEL, foreground=FG)
    style.configure("TFrame", background=PANEL)
    style.configure("TLabelframe", background=PANEL, foreground=ACC)
    style.configure("TLabelframe.Label", background=PANEL, foreground=ACC, font=("Segoe UI", 10, "bold"))
    style.configure("Accent.TButton", background=ACC, foreground=BG, font=("Segoe UI", 10, "bold"), padding=8)
    style.map("Accent.TButton", background=[("active", "#7dd3fc")])
    style.configure("TEntry", fieldbackground="#0b1219", foreground=FG, insertcolor=FG)
    style.configure("TCombobox", fieldbackground="#0b1219", foreground=FG, background=PANEL, arrowcolor=FG)
    style.map("TCombobox", fieldbackground=[("readonly", "#0b1219")], foreground=[("readonly", FG)],
              selectbackground=[("readonly", "#0b1219")], selectforeground=[("readonly", FG)])
    style.configure("Res.TLabel", background="#0b1219", foreground=ACC2, font=("Consolas", 10), padding=8)

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)

    # ------------------------------------------------------------ helpers
    def make_tab(title):
        frame = ttk.Frame(nb)
        nb.add(frame, text=title)
        left = ttk.Frame(frame, width=330)
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        left.pack_propagate(False)
        right = ttk.Frame(frame)
        right.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=8)
        fig = Figure(figsize=(8, 6), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=right)
        tb = NavigationToolbar2Tk(canvas, right, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return left, fig, canvas

    def fields(parent, title, spec):
        box = ttk.LabelFrame(parent, text=title)
        box.pack(fill="x", pady=4)
        vars_ = {}
        for i, (key, label, default) in enumerate(spec):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky="w", padx=6, pady=2)
            v = tk.StringVar(value=str(default))
            ttk.Entry(box, textvariable=v, width=10).grid(row=i, column=1, sticky="e", padx=6, pady=2)
            vars_[key] = v
        box.columnconfigure(0, weight=1)
        return vars_

    def getf(vars_, key):
        try:
            return float(vars_[key].get().replace(",", "."))
        except ValueError:
            raise ValueError(f"Valeur invalide pour « {key} »")

    def result_box(parent):
        lbl = ttk.Label(parent, text="", style="Res.TLabel", justify="left", anchor="nw")
        lbl.pack(fill="both", expand=True, pady=(6, 0))
        return lbl

    def safe(fn):
        def wrapper():
            try:
                root.config(cursor="watch")
                root.update_idletasks()
                fn()
            except Exception as ex:
                messagebox.showerror("Erreur", str(ex))
            finally:
                root.config(cursor="")
        return wrapper

    # ═════════════════════════════════════════════════════ 1. HÉLICE / DRONE
    left, fig_p, cv_p = make_tab("  Hélice / Drone  ")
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
    res_p = result_box(left)

    def calc_prop():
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
        FM = Pid / r["P"] if r["P"] > 0 and V < 0.5 else float("nan")

        rpms = np.linspace(1000, rpmmax, 30)
        rr = propeller_bemt_batch(D, P, B, c, rpms, V, rho, n_el=25)   # tout le balayage d'un coup
        TT, PP = rr["T"], rr["P"]

        Vmax = 1.1 * P * rpm / 60
        Vs = np.linspace(0, max(Vmax, 1), 30)
        rr = propeller_bemt_batch(D, P, B, c, rpm, Vs, rho, n_el=25)
        TV, EV = rr["T"], rr["eta"]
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
               f"Rendement η : {r['eta'] * 100:.1f} %\n"
               f"Figure de mérite : {FM:.2f}\n" if V < 0.5 else
               f"── Point de fonctionnement ──\n"
               f"Poussée     : {r['T']:.2f} N  ({r['T'] / G0 * 1000:.0f} gf)\n"
               f"Couple      : {r['Q']:.4f} N·m\n"
               f"Puissance   : {r['P']:.1f} W\n"
               f"Avancement J: {r['J']:.3f}\n"
               f"Ct / Cp     : {r['Ct']:.4f} / {r['Cp']:.4f}\n"
               f"Rendement η : {r['eta'] * 100:.1f} %\n")
        txt += (f"\n── Drone ({nm} moteurs) ──\n"
                f"Poids        : {weight:.1f} N\n"
                f"Poussée max  : {Ttot_max:.1f} N\n"
                f"Rapport P/P  : {twr:.2f}\n"
                f"Régime vol stationnaire : "
                + (f"{hover_rpm:.0f} tr/min\nPuissance stationnaire : {hover_P:.0f} W"
                   if not math.isnan(hover_rpm) else "NE DÉCOLLE PAS"))
        res_p.config(text=txt)

        fig_p.clear()
        ax1 = fig_p.add_subplot(2, 2, 1)
        ax1.plot(rpms, TT, color=ACC, lw=2, label="Poussée / hélice")
        ax1.axhline(weight / nm, color=ACC2, ls="--", label="Poids / moteur")
        ax1.plot([rpm], [r["T"]], "o", color="white")
        ax1.set_title("Poussée vs régime"); ax1.set_xlabel("tr/min"); ax1.set_ylabel("N")
        ax1.legend(fontsize=8)
        ax2 = fig_p.add_subplot(2, 2, 2)
        ax2.plot(rpms, PP, color=ACC3, lw=2)
        ax2.set_title("Puissance absorbée vs régime"); ax2.set_xlabel("tr/min"); ax2.set_ylabel("W")
        ax3 = fig_p.add_subplot(2, 2, 3)
        ax3.plot(Vs, TV, color=ACC, lw=2)
        ax3.set_title(f"Poussée vs vitesse ({rpm:.0f} tr/min)"); ax3.set_xlabel("V (m/s)"); ax3.set_ylabel("N")
        ax4 = fig_p.add_subplot(2, 2, 4)
        ax4.plot(Vs, EV * 100, color=ACC2, lw=2)
        ax4.set_title("Rendement propulsif"); ax4.set_xlabel("V (m/s)"); ax4.set_ylabel("η (%)")
        ax4.set_ylim(0, 100)
        fig_p.tight_layout()
        cv_p.draw()

    ttk.Button(left, text="▶  Calculer", style="Accent.TButton",
               command=safe(calc_prop)).pack(fill="x", pady=6, before=res_p)

    # ═════════════════════════════════════════════════════ 2. AILE
    left, fig_w, cv_w = make_tab("  Aile / Profil  ")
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
    res_w = result_box(left)

    def calc_wing():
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
        res_w.config(text=txt)

        al = np.linspace(-6, 25, 300)
        CLa, CDa, _, _ = wing_coeffs(al, AR, e, cl0, alpha_stall=stall, cd0=cd0)
        Vr = np.linspace(max(Vs * 0.9, 1), max(V * 2, Vs * 3), 200)
        CLv = 2 * W / (rho * Vr ** 2 * S)
        CDv = cd0 + CLv ** 2 / (math.pi * e * AR)
        Dv = 0.5 * rho * Vr ** 2 * S * CDv
        Dpar = 0.5 * rho * Vr ** 2 * S * cd0
        Dind = Dv - Dpar

        fig_w.clear()
        ax1 = fig_w.add_subplot(2, 2, 1)
        ax1.plot(al, CLa, color=ACC, lw=2)
        ax1.axvline(stall, color="#ef4444", ls=":", label="Décrochage")
        ax1.plot([alpha], [CL], "o", color="white")
        ax1.set_title("CL vs α"); ax1.set_xlabel("α (°)"); ax1.set_ylabel("CL"); ax1.legend(fontsize=8)
        ax2 = fig_w.add_subplot(2, 2, 2)
        ax2.plot(CDa, CLa, color=ACC3, lw=2)
        ax2.plot([CD], [CL], "o", color="white")
        ax2.set_title("Polaire CL(CD)"); ax2.set_xlabel("CD"); ax2.set_ylabel("CL")
        ax3 = fig_w.add_subplot(2, 2, 3)
        ax3.plot(al, CLa / CDa, color=ACC2, lw=2)
        ax3.set_title("Finesse L/D vs α"); ax3.set_xlabel("α (°)"); ax3.set_ylabel("L/D")
        ax4 = fig_w.add_subplot(2, 2, 4)
        ax4.plot(Vr, Dv, color=ACC, lw=2, label="Totale")
        ax4.plot(Vr, Dpar, color=ACC2, ls="--", label="Parasite")
        ax4.plot(Vr, Dind, color=ACC3, ls="--", label="Induite")
        ax4.axvline(Vs, color="#ef4444", ls=":", label="V décrochage")
        ax4.set_title("Traînée en vol palier"); ax4.set_xlabel("V (m/s)"); ax4.set_ylabel("N")
        ax4.legend(fontsize=8)
        fig_w.tight_layout()
        cv_w.draw()

    ttk.Button(left, text="▶  Calculer", style="Accent.TButton",
               command=safe(calc_wing)).pack(fill="x", pady=6, before=res_w)

    # ═════════════════════════════════════════════════════ 3. FUSÉE
    left, fig_r, cv_r = make_tab("  Fusée  ")
    PRESETS = {
        "Personnalisé": None,
        "Fusée à eau / mini (C6)": dict(m=0.08, F=6, t=1.7, isp=80, cd=0.6, d=0.025, ang=88),
        "Modélisme (G80)": dict(m=1.2, F=80, t=1.6, isp=180, cd=0.5, d=0.054, ang=87),
        "Amateur (L1000)": dict(m=12, F=1000, t=3.0, isp=200, cd=0.45, d=0.1, ang=86),
        "Sonde expérimentale": dict(m=150, F=20000, t=10, isp=230, cd=0.35, d=0.3, ang=85),
    }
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
    res_r = result_box(left)

    def apply_preset(_e=None):
        p = PRESETS.get(preset.get())
        if p:
            for k, v in p.items():
                rv[k].set(str(v))
    cb.bind("<<ComboboxSelected>>", apply_preset)

    def calc_rocket():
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
        # classe moteur (A = 1.26–2.5 N·s, chaque lettre ×2)
        cls = "?"
        if Itot > 0:
            k = max(0, int(math.ceil(math.log2(Itot / 2.5))))
            cls = chr(ord("A") + k) if Itot > 1.25 else "½A"
        txt = (f"Masse ergols    : {s['m_prop']:.3f} kg\n"
               f"Masse au départ : {m0:.3f} kg\n"
               f"Impulsion tot.  : {Itot:.0f} N·s (classe {cls})\n"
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
        res_r.config(text=txt)

        fig_r.clear()
        ax1 = fig_r.add_subplot(2, 2, 1)
        ax1.plot(s["x"], s["y"] - h0, color=ACC, lw=2)
        ax1.plot(s["x"][i_ap], s["y"][i_ap] - h0, "o", color=ACC2)
        ax1.annotate(f"{s['y'][i_ap] - h0:.0f} m", (s["x"][i_ap], s["y"][i_ap] - h0),
                     textcoords="offset points", xytext=(6, -12), color=ACC2)
        ax1.set_title("Trajectoire"); ax1.set_xlabel("Distance (m)"); ax1.set_ylabel("Altitude (m)")
        ax2 = fig_r.add_subplot(2, 2, 2)
        ax2.plot(s["t"], s["v"], color=ACC3, lw=2, label="Vitesse")
        ax2b = ax2.twinx()
        ax2b.plot(s["t"], s["mach"], color=ACC2, lw=1, ls="--")
        ax2b.set_ylabel("Mach", color=ACC2); ax2b.grid(False)
        ax2.axvline(t, color="#ef4444", ls=":", lw=1)
        ax2.set_title("Vitesse & Mach"); ax2.set_xlabel("t (s)"); ax2.set_ylabel("m/s")
        ax3 = fig_r.add_subplot(2, 2, 3)
        ax3.plot(s["t"], s["thrust"], color=ACC, lw=2, label="Poussée")
        ax3.plot(s["t"], s["drag"], color="#ef4444", lw=2, label="Traînée")
        ax3.plot(s["t"], s["m"] * G0, color=ACC2, lw=1, ls="--", label="Poids")
        ax3.set_title("Forces"); ax3.set_xlabel("t (s)"); ax3.set_ylabel("N"); ax3.legend(fontsize=8)
        ax3.set_xlim(0, min(s["t"][-1], max(t * 4, s["t"][i_ap])))
        ax4 = fig_r.add_subplot(2, 2, 4)
        ax4.plot(s["t"], s["a"] / G0, color=ACC2, lw=2)
        ax4.set_title("Accélération ressentie"); ax4.set_xlabel("t (s)"); ax4.set_ylabel("g")
        ax4.set_xlim(0, min(s["t"][-1], max(t * 4, s["t"][i_ap])))
        fig_r.tight_layout()
        cv_r.draw()

    ttk.Button(left, text="🚀  Lancer la simulation", style="Accent.TButton",
               command=safe(calc_rocket)).pack(fill="x", pady=6, before=res_r)

    # ═════════════════════════════════════════════════════ 4. ATMOSPHÈRE
    left, fig_a, cv_a = make_tab("  Atmosphère ISA  ")
    av = fields(left, "Altitude", [("h", "Altitude (m)", 3000)])
    res_a = result_box(left)

    def calc_atm():
        h = getf(av, "h")
        T, p, rho, a = isa(h)
        res_a.config(text=(f"Altitude    : {h:.0f} m\n"
                           f"Température : {T - 273.15:.1f} °C ({T:.1f} K)\n"
                           f"Pression    : {p / 100:.1f} hPa\n"
                           f"Densité ρ   : {rho:.4f} kg/m³\n"
                           f"  ({rho / 1.225 * 100:.1f} % du niveau mer)\n"
                           f"Vit. du son : {a:.1f} m/s ({a * 3.6:.0f} km/h)"))
        hs = np.linspace(0, 40000, 400)
        data = np.array([isa(x) for x in hs])
        fig_a.clear()
        titles = [("Température (°C)", data[:, 0] - 273.15, ACC2),
                  ("Pression (hPa)", data[:, 1] / 100, ACC),
                  ("Densité (kg/m³)", data[:, 2], ACC3),
                  ("Vitesse du son (m/s)", data[:, 3], "#34d399")]
        for i, (tt, d, col) in enumerate(titles):
            ax = fig_a.add_subplot(1, 4, i + 1)
            ax.plot(d, hs / 1000, color=col, lw=2)
            ax.axhline(h / 1000, color="white", ls=":", lw=1)
            ax.set_title(tt, fontsize=9); ax.set_xlabel(tt.split("(")[-1].rstrip(")"))
            if i == 0:
                ax.set_ylabel("Altitude (km)")
        fig_a.tight_layout()
        cv_a.draw()

    ttk.Button(left, text="▶  Calculer", style="Accent.TButton",
               command=safe(calc_atm)).pack(fill="x", pady=6, before=res_a)

    # ═════════════════════════════════════════════════════ 0. MODÈLE 3D
    import matplotlib.colors as mcolors
    cmap_cp = matplotlib.colormaps["coolwarm"]
    tab3d = ttk.Frame(nb)
    nb.insert(0, tab3d, text="  🧊 Modèle 3D  ")
    nb.select(tab3d)
    left = ttk.Frame(tab3d, width=340)
    left.pack(side="left", fill="y", padx=(8, 4), pady=8)
    left.pack_propagate(False)
    pw = ttk.PanedWindow(tab3d, orient="horizontal")
    pw.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=8)
    vwrap = ttk.Frame(pw)
    pw.add(vwrap, weight=3)
    vbar = ttk.Frame(vwrap)
    vbar.pack(fill="x", pady=(0, 4))
    viewer = Viewer3D(vwrap, bg=BG, fg=FG, acc=ACC)
    viewer.cv.pack(fill="both", expand=True)
    pwrap = ttk.Frame(pw)
    pw.add(pwrap, weight=2)
    fig_m = Figure(figsize=(5, 6), dpi=100)
    cv_m = FigureCanvasTkAgg(fig_m, master=pwrap)
    tb_m = NavigationToolbar2Tk(cv_m, pwrap, pack_toolbar=False)
    tb_m.update()
    tb_m.pack(side="bottom", fill="x")
    cv_m.get_tk_widget().pack(fill="both", expand=True)
    state = {"tris": None, "name": "", "mesh": None}

    # barre d'outils du visualiseur
    disp_var = tk.StringVar(value="Cp (coeff. de pression)")
    edges_var = tk.BooleanVar(value=True)
    ttk.Label(vbar, text=" Affichage :").pack(side="left")
    disp_cb = ttk.Combobox(vbar, textvariable=disp_var, state="readonly", width=24,
                           values=["Cp (coeff. de pression)", "Pression Δp (Pa)", "Matériau"])
    disp_cb.pack(side="left", padx=4)

    def toggle_edges():
        viewer.show_edges = edges_var.get()
        viewer.request(fast=False)
    tk.Checkbutton(vbar, text="Arêtes", variable=edges_var, command=toggle_edges,
                   bg=PANEL, fg=FG, selectcolor="#0b1219", activebackground=PANEL,
                   activeforeground=FG).pack(side="left", padx=6)
    for txt_, key_ in (("Iso ⌂", "home"), ("Avant", "+X"), ("Dessus", "+Z"), ("Côté", "-Y")):
        ttk.Button(vbar, text=txt_, width=7, command=lambda k=key_: viewer.goto_view(k)).pack(side="left", padx=1)
    ttk.Button(vbar, text="Ajuster (F)", command=viewer.fit).pack(side="left", padx=(6, 0))
    ttk.Label(vbar, text="F11 : plein écran ", foreground="#6b7d90").pack(side="right")

    mbox = ttk.LabelFrame(left, text="Modèle 3D")
    mbox.pack(fill="x", pady=4)
    demo_var = tk.StringVar(value="Fusée (1.2 m)")
    file_lbl = ttk.Label(mbox, text="", foreground=ACC2, wraplength=300)
    unit_var = tk.StringVar(value="m"); fwd_var = tk.StringVar(value="+X"); up_var = tk.StringVar(value="+Z")

    def set_tris(tris, name, unit=None):
        state["tris"], state["name"] = tris, name
        if unit:
            unit_var.set(unit)
        file_lbl.config(text=f"{name}  —  {len(tris):,} triangles".replace(",", " "))

    def open_file():
        path = filedialog.askopenfilename(
            title="Ouvrir un modèle 3D",
            filetypes=[("Modèles 3D", "*.stl *.obj *.ply *.glb *.gltf *.3mf *.off"),
                       ("STL", "*.stl"), ("OBJ", "*.obj"), ("Tous", "*.*")])
        if not path:
            return
        tris = load_mesh(path)
        if len(tris) == 0:
            raise ValueError("Aucun triangle trouvé dans ce fichier")
        ext = max(np.ptp(tris.reshape(-1, 3), axis=0))
        # devine l'unité : un objet de plus de 50 « unités » est sûrement en mm
        set_tris(tris, path.replace("\\", "/").split("/")[-1], unit="mm" if ext > 50 else "m")
        calc_mesh()

    def load_demo(_e=None):
        fwd_var.set("+X"); up_var.set("+Z")
        set_tris(demo_mesh(demo_var.get()), demo_var.get(), unit="m")
        spd = {"Fusée (1.2 m)": 80, "Avion léger (8 m)": 55, "Voiture (4 m)": 30}.get(demo_var.get(), 20)
        mv["V"].set(str(spd))
        lift_var.set(demo_var.get().startswith("Avion"))
        calc_mesh()

    ttk.Button(mbox, text="📂  Ouvrir un fichier 3D (STL, OBJ…)", command=safe(open_file)).pack(fill="x", padx=6, pady=(6, 2))
    rowd = ttk.Frame(mbox); rowd.pack(fill="x", padx=6, pady=2)
    ttk.Label(rowd, text="ou démo :").pack(side="left")
    dcb = ttk.Combobox(rowd, textvariable=demo_var, state="readonly", width=20,
                       values=["Fusée (1.2 m)", "Avion léger (8 m)", "Voiture (4 m)", "Sphère Ø1 m", "Cube 1 m"])
    dcb.pack(side="right")
    dcb.bind("<<ComboboxSelected>>", lambda e: safe(load_demo)())
    file_lbl.pack(fill="x", padx=6, pady=2)
    rowa = ttk.Frame(mbox); rowa.pack(fill="x", padx=6, pady=(2, 6))
    for txt, var, vals in (("Unité", unit_var, list(UNITS)), ("Avant", fwd_var, list(AXES)), ("Haut", up_var, list(AXES))):
        ttk.Label(rowa, text=txt).pack(side="left")
        ttk.Combobox(rowa, textvariable=var, values=vals, state="readonly", width=5).pack(side="left", padx=(2, 6))

    mv = fields(left, "Écoulement", [
        ("V", "Vitesse (m/s)", 80),
        ("alpha", "Incidence α / tangage (°)", 0),
        ("beta", "Dérapage β / lacet (°)", 0),
        ("h", "Altitude (m)", 0),
    ])
    # curseurs « en direct » : la carte de pression se met à jour pendant le glissement
    sbox = ttk.LabelFrame(left, text="Réglage en direct")
    sbox.pack(fill="x", pady=4)
    live = {"job": None, "plots": None}

    def on_slide(key, val):
        if live.get("sync"):
            return
        mv[key].set(f"{float(val):g}")
        if live["job"]:
            root.after_cancel(live["job"])
        live["job"] = root.after(15, live_update)
        if live["plots"]:
            root.after_cancel(live["plots"])
        live["plots"] = root.after(450, lambda: safe(calc_plots)())

    sliders = {}
    for i_, (key_, lab_, lo_, hi_, res_) in enumerate((("alpha", "α (°)", -20, 30, 0.5),
                                                       ("beta", "β (°)", -30, 30, 0.5),
                                                       ("V", "V (m/s)", 1, 400, 1))):
        ttk.Label(sbox, text=lab_, width=7).grid(row=i_, column=0, sticky="w", padx=6)
        sc_ = tk.Scale(sbox, from_=lo_, to=hi_, resolution=res_, orient="horizontal", showvalue=False,
                       bg=PANEL, fg=FG, troughcolor="#0b1219", highlightthickness=0, bd=0,
                       activebackground=ACC, sliderrelief="flat", length=230,
                       command=lambda v, k=key_: on_slide(k, v))
        sc_.grid(row=i_, column=1, sticky="ew", padx=(0, 6), pady=2)
        sliders[key_] = sc_
    sbox.columnconfigure(1, weight=1)

    def sync_sliders():
        live["sync"] = True                              # pas de recalcul pendant la synchro
        for k, s_ in sliders.items():
            try:
                s_.set(float(mv[k].get().replace(",", ".")))
            except ValueError:
                pass
        root.after_idle(lambda: live.update(sync=False))

    lbox = ttk.LabelFrame(left, text="Objet portant (aile / avion)")
    lbox.pack(fill="x", pady=4)
    lift_var = tk.BooleanVar(value=False)
    tk.Checkbutton(lbox, text="Calculer la portance (ligne portante)", variable=lift_var,
                   bg=PANEL, fg=FG, selectcolor="#0b1219", activebackground=PANEL,
                   activeforeground=FG).grid(row=0, column=0, columnspan=2, sticky="w", padx=4)
    ttk.Label(lbox, text="CL à α=0 / Oswald e").grid(row=1, column=0, sticky="w", padx=6)
    cl0_var = tk.StringVar(value="0.2"); e_var = tk.StringVar(value="0.8")
    fr = ttk.Frame(lbox); fr.grid(row=1, column=1, sticky="e", padx=6, pady=2)
    ttk.Entry(fr, textvariable=cl0_var, width=5).pack(side="left", padx=2)
    ttk.Entry(fr, textvariable=e_var, width=5).pack(side="left")
    lbox.columnconfigure(0, weight=1)

    btns = ttk.Frame(left); btns.pack(fill="x", pady=4)
    res_m = result_box(left)

    def export_stl():
        if state["tris"] is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".stl", filetypes=[("STL", "*.stl")],
                                            initialfile=state["name"].split(".")[0].replace(" ", "_") + ".stl")
        if path:
            save_stl(path, state["tris"])

    def get_mesh():
        key = (id(state["tris"]), unit_var.get(), fwd_var.get(), up_var.get())
        if state.get("mesh_key") != key:                # on ne reconstruit le maillage que s'il a changé
            m = MeshAero(state["tris"], unit_var.get(), fwd_var.get(), up_var.get())
            state["mesh"], state["mesh_key"] = m, key
            viewer.set_mesh(m.tris, m.n, m.A)
        return state["mesh"]

    def inputs():
        V = getf(mv, "V"); al = getf(mv, "alpha"); be = getf(mv, "beta"); h = getf(mv, "h")
        cl0 = float(cl0_var.get().replace(",", ".")); e = float(e_var.get().replace(",", "."))
        return V, al, be, h, dict(lifting=lift_var.get(), cl0=cl0, e=e)

    def fmt_tick(v, pa):
        return f"{v:+.0f}" if pa and abs(v) >= 10 else (f"{v:+.1f}" if pa else f"{v:+.2f}")

    def update_colors():
        r = state.get("r")
        if r is None:
            return
        mode = disp_var.get()
        if mode.startswith("Matériau"):
            viewer.set_colors(None)
            return
        pa = mode.startswith("Pression")
        k = r["q"] if pa else 1.0
        vals = r["Cp"] * k
        vmin = min(float(vals.min()), -0.05 * max(k, 1e-9))
        vmax = max(float(vals.max()), 0.05 * max(k, 1e-9))
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        rgb = cmap_cp(norm(vals))[:, :3] * 255
        lut = (cmap_cp(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        ticks = [(f, fmt_tick(float(norm.inverse(f)), pa)) for f in (0, 0.25, 0.5, 0.75, 1.0)]
        viewer.set_colors(rgb, ("Δp (Pa)" if pa else "Cp", lut, ticks))

    disp_cb.bind("<<ComboboxSelected>>", lambda e: update_colors())

    def probe(face):
        r = state.get("r")
        if r is None:
            return ""
        cp = float(r["Cp"][face])
        return (f"Cp  = {cp:+.3f}\n"
                f"Δp  = {cp * r['q']:+.1f} Pa\n"
                f"p   = {(r['p_amb'] + cp * r['q']) / 100:.2f} hPa")
    viewer.probe_fn = probe

    def live_update():
        """Calcul instantané : forces + carte de pression (sans les courbes)."""
        live["job"] = None
        try:
            solve_main()
        except Exception:
            pass

    def calc_mesh():
        if state["tris"] is None:
            load_demo(); return
        solve_main()
        sync_sliders()
        calc_plots()

    def solve_main():
        if state["tris"] is None:
            return
        m = get_mesh()
        V, al, be, h, kw = inputs()
        lifting = kw["lifting"]
        r = m.solve(V, al, be, h, **kw)
        r["p_amb"] = isa(h)[1]
        state["r"] = r
        update_colors()
        viewer.set_overlay(flow=MeshAero.directions(al, be)[0], cg=m.cg,
                           info=f"{state['name']}  ·  {len(m.tris):,} triangles".replace(",", " "))

        margin = (m.cg[0] - r["x_cp"])
        diam = max(m.dims[1], m.dims[2]) if not lifting else None
        txt = (f"Dimensions : {m.dims[0]:.2f} × {m.dims[1]:.2f} × {m.dims[2]:.2f} m\n"
               f"Maître-couple : {m.S_front:.4g} m²\n"
               f"Surf. en plan : {m.S_plan:.4g} m²  (AR {r['AR']:.1f})\n"
               f"Surf. mouillée: {m.S_wet:.4g} m²   Vol: {m.volume:.4g} m³\n"
               f"Mach {r['M']:.2f}   Re {r['Re']:.2e}   q {r['q']:.0f} Pa\n"
               f"── Forces ──\n"
               f"Traînée D  : {r['D']:.1f} N\n"
               f"  pres. {r['Dp']:.1f} frot. {r['Df']:.1f} ind. {r['Di']:.1f}\n"
               f"Portance L : {r['L']:.1f} N ({r['L'] / G0:.1f} kgf)\n"
               f"Latérale Y : {r['Y']:.1f} N\n"
               f"CD (maître-couple) : {r['CD_front']:.3f}\n"
               + (f"CL (surf. plan) : {r['CL']:.3f}   L/D {r['L'] / max(r['D'], 1e-9):.1f}\n" if lifting else "")
               + f"── Propulsion à {V:.0f} m/s ──\n"
               f"Poussée nécessaire : {r['D']:.1f} N\n"
               f"Puissance nécessaire : {r['P'] / 1000:.2f} kW")
        if not lifting and m.dims[0] > 2.5 * max(m.dims[1], m.dims[2]) * 0.5:
            cal = margin / max(diam * 0.5, 1e-9) if diam else 0
            txt += (f"\n── Stabilité (silhouette) ──\n"
                    f"CG {m.cg[0]:.3f} m · CP {r['x_cp']:.3f} m\n"
                    f"Marge {margin * 100:.1f} cm " + ("✔ stable" if margin > 0 else "✘ INSTABLE"))
        res_m.config(text=txt)

    def calc_plots():
        live["plots"] = None
        if state["tris"] is None:
            return
        m = get_mesh()
        V, al, be, h, kw = inputs()
        # balayages
        als = np.arange(-10, 26, 1.0)
        rs = [m.solve(V, a, be, h, full=False, **kw) for a in als]
        Ls = np.array([x["L"] for x in rs]); Ds = np.array([x["D"] for x in rs])
        Vs = np.linspace(0.5, max(2 * V, 5), 50)
        rv_ = [m.solve(v, al, be, h, full=False, **kw) for v in Vs]
        DV = np.array([x["D"] for x in rv_]); PV = np.array([x["P"] for x in rv_])

        fig_m.clear()
        a1 = fig_m.add_subplot(2, 1, 1)
        a1.plot(als, Ds, color="#ef4444", lw=2, label="Traînée")
        a1.plot(als, Ls, color=ACC, lw=2, label="Portance")
        a1.axvline(al, color="white", ls=":", lw=1)
        a1.set_title(f"Forces vs incidence ({V:.0f} m/s)"); a1.set_xlabel("α (°)"); a1.set_ylabel("N")
        a1.legend(fontsize=8)
        a2 = fig_m.add_subplot(2, 1, 2)
        a2.plot(Vs, DV, color="#ef4444", lw=2, label="Poussée nécessaire (N)")
        a2.set_xlabel("V (m/s)"); a2.set_ylabel("N")
        a2b = a2.twinx(); a2b.plot(Vs, PV / 1000, color=ACC2, lw=1.5, ls="--"); a2b.set_ylabel("Puissance (kW)", color=ACC2)
        a2b.grid(False)
        a2.axvline(V, color="white", ls=":", lw=1)
        a2.set_title("Poussée & puissance nécessaires")
        a2.legend(fontsize=8, loc="upper left")
        fig_m.tight_layout()
        cv_m.draw()

    ttk.Button(btns, text="▶  Calculer", style="Accent.TButton", command=safe(calc_mesh)).pack(side="left", fill="x", expand=True)

    def bind_return(w):                                 # Entrée dans un champ = recalcul
        for c in w.winfo_children():
            if isinstance(c, ttk.Entry):
                c.bind("<Return>", lambda e: safe(calc_mesh)())
            bind_return(c)
    bind_return(left)
    def schedule_calc(*_a):                             # changement d'unité / d'axes = recalcul
        if state["tris"] is None or live.get("calc"):
            return
        def run():
            live["calc"] = None
            safe(calc_mesh)()
        live["calc"] = root.after(50, run)
    for var_ in (unit_var, fwd_var, up_var):
        var_.trace_add("write", schedule_calc)
    ttk.Button(btns, text="💾 STL", command=safe(export_stl)).pack(side="left", padx=(4, 0))

    # calcul initial de chaque onglet
    for f in (calc_mesh, calc_prop, calc_wing, calc_rocket, calc_atm):
        safe(f)()
    root.mainloop()


if __name__ == "__main__":
    run_gui()
