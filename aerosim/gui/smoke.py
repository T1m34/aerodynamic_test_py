"""
Fumée animée façon soufflerie.

Un peigne de buses placé devant l'objet émet en continu des particules de fumée.
Elles suivent l'écoulement autour de l'objet (écoulement potentiel autour de
l'ellipsoïde englobant). Derrière l'objet, elles entrent dans un sillage turbulent :
lâcher de tourbillons alterné (allée de Kármán), agitation aléatoire, et les
bouffées gonflent et pâlissent en se diluant.

C'est une illustration visuelle, pas un calcul CFD : les forces affichées viennent
toujours du calcul par panneaux.

Affichage : technique du « blitting ». Le fond (objet 3D + graphiques) est mémorisé
une seule fois, puis seules les particules sont redessinées à chaque image (~30 i/s).
"""

import math
import time

import numpy as np
from PIL import Image
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

FRAME_MS = 30          # ≈ 30 images / seconde (si la machine suit)
DT = 0.05              # pas de temps de la simulation (unités de l'ellipsoïde)
SUB = 2                # particules émises par buse et par image (filets plus continus)
MAX_PARTICLES = 3200

SMOKE_DARK = np.array([0.70, 0.73, 0.79])    # fumée diluée dans le sillage : tend vers le gris

# couleur selon la vitesse de l'air (relative à la vitesse de vol) :
#   rouge = l'air est presque arrêté · blanc = vitesse normale · bleu = l'air accélère
SPEED_MAX = 1.5
CMAP_SPEED = mcolors.LinearSegmentedColormap.from_list("smoke_speed", [
    (0.00, "#ef4444"), (0.25, "#f97316"), (0.45, "#facc15"),
    (0.67, "#f8fafc"), (0.82, "#67e8f9"), (1.00, "#3b82f6")])


class SmokeSim:
    """Simulation des particules de fumée (calculs dans l'espace où l'objet est une sphère de rayon 1)."""

    def __init__(self, mesh, u, nozzles=(7, 3), seed=0):
        pts = mesh.tris.reshape(-1, 3)
        lo, hi = pts.min(0), pts.max(0)
        self.ctr = (lo + hi) / 2
        semi = (hi - lo) / 2
        self.semi = np.maximum(semi, 0.15 * semi.max()) * 1.08
        U = u / self.semi
        self.U = U / np.linalg.norm(U)
        a = np.array([0, 0, 1.0]) if abs(self.U[2]) < 0.9 else np.array([0, 1.0, 0])
        self.e1 = np.cross(self.U, a); self.e1 /= np.linalg.norm(self.e1)   # horizontal
        self.e2 = np.cross(self.U, self.e1)                                  # ≈ vertical
        self.rng = np.random.default_rng(seed)

        # peigne de buses devant l'objet
        ny, nz = nozzles
        gy = np.linspace(-1.1, 1.1, ny)
        gz = np.linspace(-0.6, 0.6, nz)
        self.nozzles = np.array([-2.2 * self.U + y * self.e1 + z * self.e2 for y in gy for z in gz])

        self.P = np.zeros((0, 3))       # positions
        self.age = np.zeros(0)
        self.spread = np.zeros(0)       # dilution accumulée dans le sillage
        self.phase = np.zeros(0)        # phase propre à chaque particule (turbulence)
        self.speed = np.zeros(0)        # vitesse de l'air vue par la particule (1 = vitesse de vol)
        self.t = 0.0
        self._u_real = np.linalg.norm(self.U * self.semi)

    # -------------------------------------------------------------- physique
    def _flow(self, P):
        """Vitesse de l'écoulement potentiel autour de la sphère unité."""
        U = self.U
        r = np.maximum(np.linalg.norm(P, axis=1), 1e-3)[:, None]
        return U + 0.5 * (U / r ** 3 - 3 * (P @ U)[:, None] * P / r ** 5)

    def step(self):
        rng, U, e1, e2 = self.rng, self.U, self.e1, self.e2
        self.t += DT

        # émission : chaque buse lâche SUB particules par image, décalées le long du filet
        if len(self.P) < MAX_PARTICLES:
            base = np.vstack([self.nozzles + U * DT * j / SUB for j in range(SUB)])
            k = len(base)
            new = base + rng.normal(0, 0.008, (k, 3))
            self.P = np.vstack([self.P, new])
            self.age = np.concatenate([self.age, np.zeros(k)])
            self.spread = np.concatenate([self.spread, np.zeros(k)])
            self.phase = np.concatenate([self.phase, rng.uniform(0, 2 * math.pi, k)])
            self.speed = np.concatenate([self.speed, np.ones(k)])

        P = self.P
        v = self._flow(P)

        # sillage : zone derrière l'objet
        s = P @ U
        lat = np.linalg.norm(P - s[:, None] * U, axis=1)
        w = np.clip(s / 0.8, 0, 1) * np.clip((1.45 - lat) / 0.55, 0, 1)

        # allée de Kármán : les tourbillons se détachent alternativement à gauche et à droite
        shed = np.sin(2.4 * self.t - 2.8 * s)
        turb = (np.sin(3.1 * P[:, 1] + 2.3 * self.t + self.phase)[:, None] * e1
                + np.cos(2.7 * P[:, 2] - 1.9 * self.t + self.phase)[:, None] * e2
                + np.sin(4.3 * s - 3.1 * self.t + 2 * self.phase)[:, None] * U * 0.5)
        v = (v * (1 - 0.6 * w)[:, None]
             + (w * 0.85 * shed)[:, None] * e1
             + (w * 0.30 * np.cos(1.7 * self.t - 2.2 * s))[:, None] * e2
             + (0.55 * w)[:, None] * turb)

        # vitesse réelle de l'air (repassée de l'espace « sphère » à l'espace réel), lissée
        spd = np.linalg.norm(v * self.semi, axis=1) / self._u_real
        self.speed = 0.75 * self.speed + 0.25 * spd

        # agitation aléatoire (diffusion), quasi nulle devant l'objet, forte dans le sillage
        sigma = 0.006 + 0.40 * w
        P = P + v * DT + rng.normal(0, 1, P.shape) * (sigma * math.sqrt(DT))[:, None]

        # la fumée ne traverse pas l'objet
        r = np.linalg.norm(P, axis=1)
        inside = r < 1.0
        P[inside] *= (1.01 / r[inside])[:, None]

        self.P = P
        self.age += DT
        self.spread += w * DT

        # disparition en sortie de soufflerie
        keep = (P @ U < 2.8) & (self.age < 12) & (np.abs(P).max(1) < 3.5)
        self.P, self.age, self.spread = P[keep], self.age[keep], self.spread[keep]
        self.phase, self.speed = self.phase[keep], self.speed[keep]

    # -------------------------------------------------------------- rendu
    def render_data(self, eye):
        """Positions réelles, tailles (pt²) et couleurs RGBA des particules."""
        P = self.P
        real = self.ctr + P * self.semi
        n = len(P)
        if n == 0:
            return real, np.zeros(0), np.zeros(0), np.zeros((0, 3))
        s = P @ self.U
        dil = np.clip(self.spread * 1.6, 0, 1)                  # 0 = fumée dense, 1 = diluée
        alpha =0.45 * np.clip(self.age / 0.2, 0, 1)             # apparition
        alpha *= np.clip((2.8 - s) / 0.8, 0, 1)                  # disparition en sortie
        alpha *= 1 - 0.78 * dil                                  # les grosses bouffées sont pâles
        # derrière l'objet (vu de la caméra) : la fumée est en partie cachée
        eq = eye / self.semi
        eq /= np.linalg.norm(eq)
        depth = P @ eq
        radial = np.linalg.norm(P - depth[:, None] * eq, axis=1)
        alpha *= np.where((depth < 0) & (radial < 1.0), 0.2, 1.0)
        rgb = CMAP_SPEED(np.clip(self.speed / SPEED_MAX, 0, 1))[:, :3]
        g = 0.35 * dil[:, None]                                  # la fumée diluée grisaille un peu
        rgb = (1 - g) * rgb + g * SMOKE_DARK
        return real, alpha, dil, rgb


def add_speed_legend(fig, ax, V):
    """Petite barre de couleurs en haut de la vue 3D : couleur de la fumée ↔ vitesse de l'air."""
    ax.set_title("")                       # la légende prend la place du titre
    box = ax.get_position()
    cax =fig.add_axes([box.x0 + box.width * 0.2, box.y1 - 0.035, box.width * 0.6, 0.012])
    sm = ScalarMappable(norm=mcolors.Normalize(0, SPEED_MAX * V * 3.6), cmap=CMAP_SPEED)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Fumée : vitesse de l'air (km/h) — rouge = l'air ralentit, bleu = il accélère",
                 fontsize=7)
    cb.ax.tick_params(labelsize=7)
    cb.ax.xaxis.set_label_position("top")
    return cax


# ---------------------------------------------------------------- rendu « image floutée »
CELL = 3          # taille d'une case de la grille fine, en pixels (agrandie ensuite avec lissage)
COARSE = 4        # une case grossière = COARSE × COARSE cases fines (fumée diluée, très floue)
GAIN_FINE = 4.5   # densité visuelle des filets
GAIN_COARSE = 40  # densité visuelle des bouffées du sillage


def _blur(a, passes=1):
    """Flou [1 2 1] séparable (approximation de flou gaussien), sur les 2 premiers axes."""
    for _ in range(passes):
        p = np.concatenate([a[:1], a, a[-1:]], 0)
        a = (p[:-2] + 2 * p[1:-1] + p[2:]) * 0.25
        p = np.concatenate([a[:, :1], a, a[:, -1:]], 1)
        a = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) * 0.25
    return a


def _splat(ix, iy, w, rgb, gw, gh):
    """Accumule les particules dans une grille (gh, gw, 4) : RGB pondéré + densité."""
    idx = iy * gw + ix
    out = np.empty((gh * gw, 4), np.float32)
    out[:, 3] = np.bincount(idx, w, gh * gw)
    for c in range(3):
        out[:, c] = np.bincount(idx, w * rgb[:, c], gh * gw)
    return out.reshape(gh, gw, 4)


class SmokeAnimator:
    """
    Anime une SmokeSim par-dessus un axe 3D matplotlib intégré à Tk.

    Au lieu de dessiner chaque particule comme un rond (lent), on les « étale » dans une
    petite image, on la floute, puis matplotlib l'agrandit avec lissage et la mélange
    à l'écran (code compilé, rapide) : ça ressemble vraiment à de la fumée.
    """

    def __init__(self, fig, canvas, ax, sim):
        self.fig, self.canvas, self.ax, self.sim = fig, canvas, ax, sim
        self.widget = canvas.get_tk_widget()
        self.bg = None
        self.job = None
        self.cids = []
        self.running = False
        self.dragging = False
        # préchauffage : la fumée remplit déjà la soufflerie au démarrage
        for _ in range(110):
            sim.step()

    def start(self):
        self.running = True
        c = self.canvas
        self.cids = [c.mpl_connect("draw_event", self._grab_background),
                     c.mpl_connect("button_press_event", self._press),
                     c.mpl_connect("button_release_event", self._release)]
        c.draw()
        self.job = self.widget.after(FRAME_MS, self._tick)

    def stop(self):
        self.running = False
        if self.job is not None:
            try:
                self.widget.after_cancel(self.job)
            except Exception:
                pass
            self.job = None
        for cid in self.cids:
            self.canvas.mpl_disconnect(cid)
        self.cids = []

    # pendant qu'on tourne la vue à la souris, la fumée se met en pause (rotation fluide)
    def _press(self, event):
        if event.inaxes is self.ax:
            self.dragging = True

    def _release(self, _event):
        self.dragging = False

    def _grab_background(self, _event=None):
        """Après chaque redessin complet (rotation, redimensionnement), on mémorise le fond."""
        self.bg = self.canvas.copy_from_bbox(self.ax.bbox)   # seule la zone 3D est rafraîchie
        if not self.dragging:
            self._composite()

    def _composite(self):
        """Calcule l'image de fumée et la dessine par-dessus la zone 3D."""
        ax = self.ax
        buf = np.asarray(self.canvas.buffer_rgba())
        H, W = buf.shape[:2]
        bb = ax.bbox
        x0, x1 = max(int(bb.x0), 0), min(int(math.ceil(bb.x1)), W)
        y0, y1 = max(int(H - bb.y1), 0), min(int(math.ceil(H - bb.y0)), H)   # lignes : du haut vers le bas
        w, h = x1 - x0, y1 - y0
        if w <= 4 or h <= 4:
            return

        e, a = math.radians(ax.elev), math.radians(ax.azim)
        eye = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        real, alpha, dil, rgb = self.sim.render_data(eye)
        if len(real) == 0:
            return
        from .scene3d import project
        xs, ys, _ = project(ax.get_proj(), real)
        disp = ax.transData.transform(np.c_[xs, ys])
        px = disp[:, 0] - x0
        py = (H - disp[:, 1]) - y0

        gw, gh = -(-w // CELL), -(-h // CELL)
        ix = (px / CELL).astype(int); iy = (py / CELL).astype(int)
        ok = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
        ix, iy, alpha, dil, rgb = ix[ok], iy[ok], alpha[ok], dil[ok], rgb[ok]

        # filets nets (grille fine) + bouffées diluées (grille grossière, très floue)
        fine = _splat(ix, iy, alpha * (1 - dil) * GAIN_FINE, rgb, gw, gh)
        cw, ch = -(-gw // COARSE), -(-gh // COARSE)
        coarse = _splat(ix // COARSE, iy // COARSE, alpha * dil * GAIN_COARSE / COARSE ** 2, rgb, cw, ch)
        coarse = _blur(coarse, 2)
        coarse = np.repeat(np.repeat(coarse, COARSE, 0), COARSE, 1)[:gh, :gw]
        grid = _blur(fine + coarse, 2)

        dens = grid[..., 3]
        img = np.empty(grid.shape, np.uint8)
        img[..., :3] = np.clip(grid[..., :3] / np.maximum(dens, 1e-6)[..., None] * 255, 0, 255)
        # opacité qui sature en douceur, avec un fondu sur les bords de la zone 3D
        fx = np.clip(np.minimum(np.arange(gw), gw - 1 - np.arange(gw)) / 14, 0, 1)
        fy = np.clip(np.minimum(np.arange(gh), gh - 1 - np.arange(gh)) / 14, 0, 1)
        img[..., 3] = (1 - np.exp(-dens)) * fy[:, None] * fx[None, :] * 255

        # agrandissement lissé + mélange avec le fond : Pillow (code C, quelques ms)
        smoke_im = Image.fromarray(img, "RGBA").resize((gw * CELL, gh * CELL), Image.BILINEAR)
        if smoke_im.size != (w, h):
            smoke_im = smoke_im.crop((0, 0, w, h))
        region = buf[y0:y1, x0:x1]
        out = Image.alpha_composite(Image.fromarray(region.copy(), "RGBA"), smoke_im)
        region[...] = np.asarray(out)

    def _tick(self):
        if not self.running:
            return
        t0 = time.perf_counter()
        try:
            if self.widget.winfo_viewable() and self.bg is not None and not self.dragging:
                self.sim.step()
                self.canvas.restore_region(self.bg)
                self._composite()
                self.canvas.blit(self.ax.bbox)
        except Exception as ex:                       # on n'interrompt jamais l'appli pour un effet visuel
            print("Fumée arrêtée :", ex)
            self.stop()
            return
        # on attend seulement ce qui reste pour tenir ~30 i/s (au moins 5 ms pour laisser Tk respirer)
        spent = (time.perf_counter() - t0) * 1000
        self.job = self.widget.after(max(5, int(FRAME_MS - spent)), self._tick)
