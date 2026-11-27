"""
Aérodynamique sur modèle 3D — méthode « panneaux » rapide (pas de CFD) :
  • face au vent      : Newton modifié   Cp = Cp_max · cos²θ
  • face sous le vent : dépression de sillage  Cp = Cp_b · |cosθ|⁴
    (calibré : plaque ⟂ CD≈1.2, cube CD≈1.0, sphère CD≈0.5)
  • frottement : plaque plane (laminaire / turbulent selon Re) sur la surface mouillée
  • objet portant (aile / avion) : portance par la ligne portante de Prandtl
    sur la surface en plan + traînée induite.
Cp_max = 1 en subsonique, valeur du choc normal (Rayleigh-Pitot) en supersonique.
"""

import math

import numpy as np

from ..constants import GAMMA
from ..physics.atmosphere import isa

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "pouce": 0.0254, "pied": 0.3048}


class MeshAero:
    """Modèle 3D prêt pour le calcul (repère corps : X avant, Y gauche, Z haut)."""

    def __init__(self, tris, unit="m", fwd="+X", up="+Z", scale=1.0):
        """scale : facteur d'échelle (1 = taille du fichier, 10 = maquette au 1/10 agrandie)."""
        f = np.array(AXES[fwd], float)
        u = np.array(AXES[up], float)
        if abs(f @ u) > 0.5:
            raise ValueError("L'axe « avant » et l'axe « haut » doivent être différents")
        if scale <= 0:
            raise ValueError("L'échelle doit être > 0")
        Rm = np.array([f, np.cross(u, f), u])          # lignes = axes corps exprimés dans le fichier
        t = np.asarray(tris, float) * UNITS[unit] * scale
        t = t @ Rm.T
        t -= t.reshape(-1, 3).mean(axis=0)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        A2 = np.linalg.norm(n, axis=1)
        ok = A2 > 1e-14
        t, n, A2 = t[ok], n[ok], A2[ok]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        if vol < 0:                                     # normales vers l'intérieur → on inverse
            n = -n
            vol = -vol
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
              cl0=0.0, e=0.8, alpha_stall=15.0, cp_base=-0.2):
        T_, p_, rho, a_snd = isa(h)
        mu = 1.458e-6 * T_ ** 1.5 / (T_ + 110.4)
        M = V / a_snd
        q = 0.5 * rho * V * V
        d, ldir, sdir = self.directions(alpha, beta)
        u = -d                                           # écoulement de l'air vu de l'objet
        # Cp_max : 1 en subsonique (+ compressibilité), Rayleigh-Pitot en supersonique
        if M < 1:
            cpmax = 1 + M ** 2 / 4 + M ** 4 / 40
        else:
            g = GAMMA
            p02_p1 = ((g + 1) ** 2 * M ** 2 / (4 * g * M ** 2 - 2 * (g - 1))) ** (g / (g - 1)) * \
                     (1 - g + 2 * g * M ** 2) / (g + 1)
            cpmax = 2 / (g * M ** 2) * (p02_p1 - 1)
        cos = -(self.n @ u)                              # >0 : face au vent
        Cp = np.where(cos > 0, cpmax * cos ** 2, cp_base * np.abs(cos) ** 4)
        if M > 1:
            Cp = np.where(cos > 0, Cp, -1 / (M * M) * np.abs(cos) ** 4)  # vide de culot en supersonique
        Fp = -(Cp * q * self.A)[:, None] * self.n
        # frottement
        Re = rho * V * max(self.L, 1e-6) / mu
        Cf = 1.328 / math.sqrt(Re) if Re < 5e5 else 0.074 / Re ** 0.2 - 1742 / Re
        Cf = max(Cf, 1e-4) / (1 + 0.144 * M * M) ** 0.65
        tdir = u[None, :] - (self.n @ u)[:, None] * self.n
        tn = np.linalg.norm(tdir, axis=1, keepdims=True)
        tdir = np.where(tn > 1e-9, tdir / np.maximum(tn, 1e-12), 0)
        Ff = (Cf * q * self.A)[:, None] * tdir
        dD = -((Fp + Ff) @ d)                          # traînée apportée par chaque facette [N]
        F = Fp.sum(0) + Ff.sum(0)
        Dp = -(Fp.sum(0) @ d)
        Df = -(Ff.sum(0) @ d)
        L = F @ ldir
        Y = F @ sdir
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
        # Centre de poussée latéral : méthode de la silhouette (« cardboard cutout »),
        # centroïde de la surface vue de dessus — classique en fuséomodélisme.
        wz = self.A * np.abs(self.n[:, 2])
        x_cp = float((wz * self.c[:, 0]).sum() / wz.sum())
        return dict(rho=rho, q=q, M=M, Re=Re, Cf=Cf, D=D, Dp=Dp, Df=Df, Di=Di, L=L, Y=Y,
                    CD_front=D / (q * self.S_front) if q > 0 else 0,
                    CD_plan=D / (q * self.S_plan) if q > 0 else 0,
                    CL=L / (q * self.S_plan) if q > 0 else 0,
                    Cp=Cp, dD=dD, x_cp=x_cp, AR=AR, P=D * V)

    def speed_for_lift(self, W, alpha=0.0, beta=0.0, h=0.0, v_max=1500.0, **kw):
        """Vitesse à laquelle la portance égale le poids W (à incidence fixe).
        Retourne None si l'objet ne porte pas à cette incidence."""
        if W <= 0:
            return 0.0
        V = 10.0
        for _ in range(8):                             # L ∝ V² → converge en quelques itérations
            L = self.solve(V, alpha, beta, h, **kw)["L"]
            if L <= 1e-9:
                return None
            V_new = V * math.sqrt(W / L)
            if V_new > v_max:
                return None
            if abs(V_new - V) < 1e-3 * V:
                return V_new
            V = V_new
        return V
