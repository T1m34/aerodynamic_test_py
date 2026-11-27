"""Formes 3D de démonstration (générées par le code)."""

import math

import numpy as np


def _revolve(profile, n=48):
    """Surface de révolution autour de X. profile = [(x, r), …] du nez à la queue."""
    tris = []
    th = np.linspace(0, 2 * np.pi, n + 1)
    for (x0, r0), (x1, r1) in zip(profile[:-1], profile[1:]):
        for a, b in zip(th[:-1], th[1:]):
            p00 = (x0, r0 * np.cos(a), r0 * np.sin(a))
            p01 = (x0, r0 * np.cos(b), r0 * np.sin(b))
            p10 = (x1, r1 * np.cos(a), r1 * np.sin(a))
            p11 = (x1, r1 * np.cos(b), r1 * np.sin(b))
            if r0 > 1e-9:
                tris.append((p00, p10, p01))
            if r1 > 1e-9:
                tris.append((p01, p10, p11))
    return np.array(tris, dtype=float)


def _box(c, s):
    cx, cy, cz = c
    sx, sy, sz = np.array(s) / 2
    v = np.array([[cx + i * sx, cy + j * sy, cz + k * sz] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(f)]


def _wing(x_le, span, chord, thick, z=0.0, sweep=0.0, n=24):
    """Aile à profil NACA 00xx (extrudée)."""
    xs = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    yt = 5 * thick * (0.2969 * np.sqrt(xs) - 0.126 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1036 * xs ** 4)
    up = np.c_[xs, yt]
    lo = np.c_[xs, -yt]
    prof = np.vstack([up[::-1], lo[1:]])            # contour fermé (bord de fuite → BA → BF)

    def P(y, k):
        return (x_le + abs(y) * sweep - prof[k][0] * chord, y, z + prof[k][1] * chord)

    tris = []
    ys = [-span / 2, 0.0, span / 2]
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for i in range(len(prof) - 1):
            tris.append((P(y0, i), P(y1, i), P(y0, i + 1)))
            tris.append((P(y0, i + 1), P(y1, i), P(y1, i + 1)))
    for y in (-span / 2, span / 2):                 # saumons
        for i in range(1, len(prof) - 2):
            a, b, c = P(y, 0), P(y, i), P(y, i + 1)
            tris.append((a, c, b) if y > 0 else (a, b, c))
    return np.array(tris, dtype=float)


def _rocket():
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


def _plane():
    fus = _revolve([(0, 0), (-0.3, 0.45), (-1.5, 0.6), (-3.5, 0.5), (-6.5, 0.15), (-6.6, 0)], 32)
    wing = _wing(-1.6, 10.0, 1.5, 0.15, z=0.3)
    ht = _wing(-5.8, 3.2, 0.8, 0.10, z=0.1)
    vt = _wing(-5.6, 2.4, 0.9, 0.10)
    vt = vt[:, :, [0, 2, 1]]
    vt[:, :, 2] = np.abs(vt[:, :, 2]) * 0.5 + 0.1  # dérive verticale
    return np.vstack([fus, wing, ht, vt])


def _car():
    body = _box((0, 0, 0.55), (4.2, 1.8, 0.7))
    cab = _box((-0.3, 0, 1.15), (2.0, 1.6, 0.5))
    return np.vstack([body, cab])


def _sphere():
    t = np.linspace(0, np.pi, 30)
    return _revolve([(0.5 * np.cos(a), 0.5 * np.sin(a)) for a in t])


# nom affiché → réglages par défaut
#   V : vitesse (m/s)   alpha : incidence (°)   lifting : objet portant
#   material / shell (mm, 0 = plein) / extra (kg ajoutés : moteur, passagers…)
DEMOS = {
    "Fusée (1.2 m)": dict(make=_rocket, V=80, alpha=0, lifting=False,
                          material="Carton", shell=1.5, extra=0.25),
    "Avion léger (8 m)": dict(make=_plane, V=55, alpha=4, lifting=True,
                              material="Aluminium", shell=1.0, extra=850),
    "Voiture (4 m)": dict(make=_car, V=30, alpha=0, lifting=False,
                          material="Acier", shell=1.5, extra=900),
    "Sphère Ø1 m": dict(make=_sphere, V=20, alpha=0, lifting=False,
                        material="PLA (impression 3D)", shell=2.0, extra=0),
    "Cube 1 m": dict(make=lambda: _box((0, 0, 0), (1, 1, 1)), V=20, alpha=0, lifting=False,
                     material="Bois – contreplaqué", shell=10.0, extra=0),
}


def demo_mesh(name):
    if name not in DEMOS:
        raise ValueError(name)
    return DEMOS[name]["make"]()
