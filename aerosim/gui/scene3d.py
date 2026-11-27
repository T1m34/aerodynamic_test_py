"""
Vue 3D du modèle : couleurs de pression / traînée, éclairage, lignes d'air et flèches des forces.

Les lignes d'air sont une illustration : écoulement potentiel autour de l'ellipsoïde
qui englobe l'objet, plus un sillage turbulent derrière. Elles ne servent pas au calcul.
"""

import math

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .theme import BG, ACC, ACC2, GREEN, RED

MAX_DRAWN_TRIS = 12000


def project(M, P):
    """Projette des points 3D (N,3) avec la matrice de vue M → x, y (coordonnées 2D de l'axe), profondeur."""
    h = np.c_[P, np.ones(len(P))] @ M.T
    w = h[:, 3]
    return h[:, 0] / w, h[:, 1] / w, h[:, 2] / w


class FastPoly3D(PolyCollection):
    """
    Remplace Poly3DCollection : même rendu, mais la projection et le tri par profondeur
    sont faits en une seule opération NumPy (Poly3DCollection de matplotlib 3.10
    traite les triangles un par un : ~10× plus lent).
    """

    def __init__(self, tris, facecolors, **kw):
        super().__init__([], **kw)
        self._tris = np.asarray(tris, dtype=float)
        self._fc = np.asarray(facecolors)

    def do_3d_projection(self):
        xs, ys, zs = project(self.axes.get_proj(), self._tris.reshape(-1, 3))
        zs = zs.reshape(-1, 3)
        order = np.argsort(-zs.mean(1))                # du plus loin au plus proche
        verts = np.stack([xs, ys], -1).reshape(-1, 3, 2)[order]
        self.set_verts(verts)
        self.set_facecolor(self._fc[order])
        return zs.min() if len(zs) else np.nan

VIEW_PRESSURE = "Pression sur la surface"
VIEW_DRAG = "Traînée locale"
VIEW_PLAIN = "Uni (forme seule)"
VIEW_MODES = [VIEW_PRESSURE, VIEW_DRAG, VIEW_PLAIN]

# bleu = l'air aspire la surface, blanc = neutre, rouge = l'air appuie
CMAP_PRESSURE = mcolors.LinearSegmentedColormap.from_list(
    "aero_cp", ["#1e3a8a", "#2563eb", "#22d3ee", "#e2e8f0", "#facc15", "#f97316", "#dc2626"])
# sombre = ne freine pas, jaune = freine beaucoup
CMAP_DRAG = mcolors.LinearSegmentedColormap.from_list(
    "aero_drag", ["#1e293b", "#4c1d95", "#a21caf", "#f97316", "#fde68a"])
# lignes d'air : bleu = lent, blanc = rapide
CMAP_FLOW = mcolors.LinearSegmentedColormap.from_list(
    "aero_flow", ["#1d4ed8", "#38bdf8", "#ecfeff"])
WAKE_RGB = np.array(mcolors.to_rgb("#c084fc"))
PLAIN_RGB = "#94a3b8"

LIGHT = np.array([0.35, -0.45, 0.82])
LIGHT /= np.linalg.norm(LIGHT)


# ---------------------------------------------------------------- éclairage
def shade(rgba, normals, ambient=0.42):
    """Assombrit les facettes qui ne font pas face à la lumière (effet de relief)."""
    diff = np.clip(normals @ LIGHT, 0, 1)
    spec = diff ** 24 * 0.25                        # petit reflet brillant
    out = np.array(rgba, dtype=float, copy=True)
    k = ambient + (1 - ambient) * diff
    out[:, :3] = np.clip(out[:, :3] * k[:, None] + spec[:, None], 0, 1)
    return out


# ---------------------------------------------------------------- lignes d'air
def _sphere_flow(p, U):
    """Vitesse de l'écoulement potentiel autour d'une sphère de rayon 1 (U = vitesse à l'infini)."""
    r = np.linalg.norm(p)
    if r < 1e-6:
        return U
    return U + 0.5 * (U / r ** 3 - 3 * (U @ p) * p / r ** 5)


def _sphere_flow_vec(P, U):
    """Version vectorisée de _sphere_flow pour un tableau de points (N,3)."""
    r = np.maximum(np.linalg.norm(P, axis=1), 1e-6)[:, None]
    return U + 0.5 * (U / r ** 3 - 3 * (P @ U)[:, None] * P / r ** 5)


def streamlines(mesh, u, rings=((0.3, 6), (0.7, 8), (1.15, 10)), step=0.06):
    """
    Calcule des lignes d'air autour du modèle.
    u : direction de l'air (vue depuis l'objet).
    Retourne une liste de (points (N,3), vitesse relative (N,), sillage 0..1 (N,)).
    """
    pts_all = mesh.tris.reshape(-1, 3)
    lo, hi = pts_all.min(0), pts_all.max(0)
    ctr = (lo + hi) / 2
    semi = (hi - lo) / 2
    semi = np.maximum(semi, 0.15 * semi.max()) * 1.08   # évite un ellipsoïde trop plat

    # on travaille dans l'espace où l'ellipsoïde devient une sphère de rayon 1
    U = u / semi
    U /= np.linalg.norm(U)
    a = np.array([0, 0, 1.0]) if abs(U[2]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(U, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(U, e1)

    # points de départ de toutes les lignes
    seeds, ids = [], []
    for ring, (rad, n_ang) in enumerate(rings):
        for k in range(n_ang):
            ang = 2 * math.pi * k / n_ang + 0.4 * ring
            seeds.append(-2.6 * U + rad * (math.cos(ang) * e1 + math.sin(ang) * e2))
            ids.append((ring, k))

    # intégration RK2 de toutes les lignes en même temps
    P = np.array(seeds)
    alive = np.ones(len(P), bool)
    hist, spds, alives = [P.copy()], [np.ones(len(P))], [alive.copy()]
    for _ in range(160):
        v1 = _sphere_flow_vec(P, U)
        pm = P + 0.5 * step * v1 / np.maximum(np.linalg.norm(v1, axis=1), 1e-6)[:, None]
        v2 = _sphere_flow_vec(pm, U)
        n2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-6)
        Pn = P + step * v2 / n2[:, None]
        alive = alive & (np.linalg.norm(Pn, axis=1) >= 1.0) & (Pn @ U <= 3.0)
        P = np.where(alive[:, None], Pn, P)
        hist.append(P.copy()); spds.append(n2); alives.append(alive.copy())
        if not alive.any():
            break
    hist, spds, alives = np.array(hist), np.array(spds), np.array(alives)

    lines = []
    for i, (ring, k) in enumerate(ids):
        pts, spd = hist[alives[:, i], i], spds[alives[:, i], i]

        # sillage : derrière l'objet l'air devient turbulent
        s = pts @ U                                         # distance vers l'aval
        lat = np.linalg.norm(pts - s[:, None] * U, axis=1)  # distance à l'axe
        w = np.clip(s / 1.0, 0, 1) * np.clip((1.35 - lat) / 0.5, 0, 1)
        amp = 0.16 * w * np.clip(s, 0, 2.5)
        ph = 1.7 * k + ring
        pts = pts + amp[:, None] * (np.sin(7.0 * s + ph)[:, None] * e1
                                    + np.cos(5.3 * s + 2 * ph)[:, None] * e2)
        spd = spd * (1 - 0.6 * w)                           # l'air est ralenti dans le sillage
        lines.append((ctr + pts * semi, spd, w))
    return lines


def _flow_segments(lines, ctr, ext):
    """Découpe les lignes en segments colorés, en gardant ceux qui restent dans la vue."""
    segs, cols = [], []
    norm = mcolors.Normalize(0.3, 1.5)
    for pts, spd, w in lines:
        if len(pts) < 2:
            continue
        a, b = pts[:-1], pts[1:]
        inside = (np.abs(a - ctr) <= ext).all(1) & (np.abs(b - ctr) <= ext).all(1)
        c = CMAP_FLOW(norm(spd[:-1]))
        ww = w[:-1, None]
        c[:, :3] = (1 - ww) * c[:, :3] + ww * WAKE_RGB
        c[:, 3] = 0.9 - 0.35 * w[:-1]
        segs.append(np.stack([a, b], 1)[inside])
        cols.append(c[inside])
    if not segs:
        return np.zeros((0, 2, 3)), np.zeros((0, 4))
    return np.concatenate(segs), np.concatenate(cols)


# ---------------------------------------------------------------- dessin
def _fmt_force(F):
    F = abs(F)
    if F >= 10000:
        return f"{F / 1000:.1f} kN"
    if F >= 100:
        return f"{F:.0f} N"
    return f"{F:.2f} N" if F < 10 else f"{F:.1f} N"


def draw(fig, ax, mesh, res, alpha, beta, mode=VIEW_PRESSURE, flow=True, forces=True,
         weight=0.0, view=None):
    """Dessine le modèle dans l'axe 3D `ax`."""
    from ..mesh.aero import MeshAero

    ax.set_facecolor(BG)
    ax.set_axis_off()
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False                  # on gère nous-mêmes l'ordre d'affichage
    elev, azim = view if view else (22, -55)       # vue de l'avant-gauche, un peu en hauteur

    tri, nrm, A = mesh.tris, mesh.n, mesh.A
    if mode == VIEW_DRAG:
        val = res["dD"] / A                         # traînée par m² de surface [N/m²]
        top = np.percentile(val[val > 0], 98) if (val > 0).any() else 1.0
        norm, cmap, label = mcolors.Normalize(0, max(top, 1e-9)), CMAP_DRAG, \
            "Traînée locale (N/m²) — clair = freine beaucoup"
    elif mode == VIEW_PRESSURE:
        val = res["Cp"]
        lim = max(np.abs(val).max(), 0.3)
        norm, cmap, label = mcolors.TwoSlopeNorm(vmin=-lim * 0.5, vcenter=0, vmax=lim), CMAP_PRESSURE, \
            "Pression Cp — rouge : l'air appuie · bleu : l'air aspire"
    else:
        val, norm, cmap, label = None, None, None, None

    if len(tri) > MAX_DRAWN_TRIS:                   # allègement de l'affichage
        idx = np.argsort(-A)[:MAX_DRAWN_TRIS]
        tri, nrm = tri[idx], nrm[idx]
        val = val[idx] if val is not None else None
    if val is None:
        rgba = np.tile(mcolors.to_rgba(PLAIN_RGB), (len(tri), 1))
    else:
        rgba = cmap(norm(val))
    rgba = shade(rgba, nrm)

    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ctr = (lo + hi) / 2
    ext = max(hi - lo) / 2 * 1.12

    d, ldir, _ = MeshAero.directions(alpha, beta)
    u = -d                                          # sens de l'air

    # lignes d'air : celles derrière l'objet (vu de la caméra) passent dessous
    if flow:
        segs, cols = _flow_segments(streamlines(mesh, u), ctr, ext)
        if len(segs):
            e, a_ = math.radians(elev), math.radians(azim)
            eye = np.array([math.cos(e) * math.cos(a_), math.cos(e) * math.sin(a_), math.sin(e)])
            front = (segs.mean(1) - ctr) @ eye > 0
            for sel, z, fade in ((~front, 1, 1.0), (front, 4, 0.5)):   # devant : plus transparent
                if sel.any():
                    c = cols[sel].copy(); c[:, 3] *= fade
                    glow = c.copy(); glow[:, 3] *= 0.18
                    ax.add_collection3d(Line3DCollection(segs[sel], colors=glow, linewidths=4.0, zorder=z))
                    ax.add_collection3d(Line3DCollection(segs[sel], colors=c, linewidths=1.0, zorder=z))
    else:
        start = ctr + d * ext * 0.95
        ax.quiver(*start, *(u * ext * 0.45), color=ACC, linewidth=2.5, arrow_length_ratio=0.3, zorder=5)
        ax.text(*(start + d * 0.06 * ext), "air", color=ACC, zorder=5)

    pc = FastPoly3D(tri, rgba, edgecolors=(0, 0, 0, 0.05), linewidths=0.15, zorder=2)
    ax.add_collection(pc, autolim=False)

    # flèches des forces, partant du centre de gravité
    cg = mesh.cg
    ax.scatter(*cg, color="white", s=36, depthshade=False, zorder=6, edgecolors="black")
    ax.text(*cg, "  CG", color="white", fontsize=8, zorder=6)
    if forces:
        arrows = [(res["L"], ldir, ACC, "Portance"),
                  (res["D"], u, RED, "Traînée"),
                  (weight, np.array([0, 0, -1.0]), ACC2, "Poids")]
        fmax = max(abs(f) for f, *_ in arrows) or 1.0
        for f, direc, col, name in arrows:
            if abs(f) < 0.02 * fmax:
                continue
            vec = direc * np.sign(f) * (abs(f) / fmax) * ext * 0.8
            ax.quiver(*cg, *vec, color=col, linewidth=3, arrow_length_ratio=0.18, zorder=7)
            ax.text(*(cg + vec * 1.08), f"{name}\n{_fmt_force(f)}", color=col, fontsize=8,
                    fontweight="bold", zorder=7, ha="center")

    ax.set_xlim(ctr[0] - ext, ctr[0] + ext)
    ax.set_ylim(ctr[1] - ext, ctr[1] + ext)
    ax.set_zlim(ctr[2] - ext, ctr[2] + ext)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.35)       # zoom : matplotlib ≥ 3.6
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_title("Glisser pour tourner la vue", fontsize=8, color="#8b9bb0", pad=0)

    if cmap is not None:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", shrink=0.7, pad=0.0, aspect=35)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
