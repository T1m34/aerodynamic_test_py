"""Onglet « Modèle 3D » : charge un STL/OBJ, calcule masse, portance, traînée, vitesse de vol, stabilité."""

import warnings
import tkinter as tk
from tkinter import ttk, filedialog

import numpy as np

from ..constants import G0
from ..mesh import (load_mesh, save_stl, demo_mesh, DEMOS, MeshAero, AXES, UNITS,
                    MATERIALS, structure_mass)
from .theme import PANEL, FG, ACC, ACC2, ACC3, ENTRY_BG, RED, GREEN, DIM
from .widgets import fields, getf, result_box
from . import scene3d
from .smoke import SmokeSim, SmokeAnimator, add_speed_legend


def build(ui):
    left, fig, canvas, fig2, canvas2 = ui.make_tab("  🧊 Modèle 3D  ", index=0, side_figure=True)
    ui.nb.select(0)
    state = {"tris": None, "name": "", "mesh": None, "ax3d": None, "view": None, "smoke": None}

    def check(parent, text, var, **grid):
        tk.Checkbutton(parent, text=text, variable=var, bg=PANEL, fg=FG, selectcolor=ENTRY_BG,
                       activebackground=PANEL, activeforeground=FG, command=lambda: ui.safe(calc)()
                       ).grid(sticky="w", padx=4, **grid)

    # ------------------------------------------------------------ 1. le modèle
    mbox = ttk.LabelFrame(left, text="1. Le modèle 3D")
    mbox.pack(fill="x", pady=4)
    demo_var = tk.StringVar(value="Avion léger (8 m)")
    file_lbl = ttk.Label(mbox, text="", foreground=ACC2, wraplength=300)
    unit_var = tk.StringVar(value="m")
    fwd_var = tk.StringVar(value="+X")
    up_var = tk.StringVar(value="+Z")

    ttk.Button(mbox, text="📂  Ouvrir un fichier 3D (STL, OBJ…)",
               command=lambda: ui.safe(open_file)()).pack(fill="x", padx=6, pady=(6, 2))
    rowd = ttk.Frame(mbox); rowd.pack(fill="x", padx=6, pady=2)
    ttk.Label(rowd, text="ou démo :").pack(side="left")
    dcb = ttk.Combobox(rowd, textvariable=demo_var, state="readonly", width=20, values=list(DEMOS))
    dcb.pack(side="right")
    dcb.bind("<<ComboboxSelected>>", lambda e: ui.safe(load_demo)())
    file_lbl.pack(fill="x", padx=6, pady=2)
    rowa = ttk.Frame(mbox); rowa.pack(fill="x", padx=6, pady=(2, 2))
    for txt, var, vals in (("Unité", unit_var, list(UNITS)), ("Avant", fwd_var, list(AXES)),
                           ("Haut", up_var, list(AXES))):
        ttk.Label(rowa, text=txt).pack(side="left")
        ttk.Combobox(rowa, textvariable=var, values=vals, state="readonly", width=5).pack(side="left", padx=(2, 6))
    ttk.Label(mbox, text="Unité du fichier, et quel axe du fichier\nest l'avant / le haut de l'objet.",
              foreground=DIM, font=("Segoe UI", 8)).pack(fill="x", padx=6, pady=(0, 6))

    # ------------------------------------------------------------ 2. taille et matériau
    sbox = ttk.LabelFrame(left, text="2. Taille réelle & matériau")
    sbox.pack(fill="x", pady=4)
    mat_var = tk.StringVar(value="Aluminium")
    ttk.Label(sbox, text="Matériau").grid(row=0, column=0, sticky="w", padx=6, pady=2)
    ttk.Combobox(sbox, textvariable=mat_var, values=list(MATERIALS), state="readonly",
                 width=19).grid(row=0, column=1, sticky="e", padx=6, pady=2)
    dens_lbl = ttk.Label(sbox, text="", foreground=DIM, font=("Segoe UI", 8))
    dens_lbl.grid(row=1, column=0, columnspan=2, sticky="e", padx=6)
    sv = fields(sbox, None, [
        ("scale", "Échelle (1 = taille réelle)", 1),
        ("shell", "Paroi (mm, 0 = plein)", 1.0),
        ("extra", "Masse ajoutée (kg)", 850),
    ], box=sbox)
    ttk.Label(sbox, text="Masse ajoutée = moteur, batterie,\npassagers, charge…",
              foreground=DIM, font=("Segoe UI", 8)).grid(column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

    def show_density(*_):
        dens_lbl.config(text=f"masse volumique : {MATERIALS[mat_var.get()]} kg/m³")
    mat_var.trace_add("write", show_density)
    show_density()

    # ------------------------------------------------------------ 3. vol
    mv = fields(left, "3. Conditions de vol", [
        ("V", "Vitesse (m/s)", 55),
        ("alpha", "Incidence α / tangage (°)", 4),
        ("beta", "Dérapage β / lacet (°)", 0),
        ("h", "Altitude (m)", 0),
    ])
    lbox = ttk.LabelFrame(left, text="4. Objet portant (aile / avion)")
    lbox.pack(fill="x", pady=4)
    lift_var = tk.BooleanVar(value=True)
    check(lbox, "C'est un objet qui vole avec des ailes", lift_var, row=0, column=0, columnspan=2)
    ttk.Label(lbox, text="CL à α=0 / Oswald e").grid(row=1, column=0, sticky="w", padx=6)
    lv = {"cl0": tk.StringVar(value="0.2"), "e": tk.StringVar(value="0.8")}
    fr = ttk.Frame(lbox); fr.grid(row=1, column=1, sticky="e", padx=6, pady=2)
    ttk.Entry(fr, textvariable=lv["cl0"], width=5).pack(side="left", padx=2)
    ttk.Entry(fr, textvariable=lv["e"], width=5).pack(side="left")
    lbox.columnconfigure(0, weight=1)

    # ------------------------------------------------------------ affichage
    vbox = ttk.LabelFrame(left, text="Affichage")
    vbox.pack(fill="x", pady=4)
    view_var = tk.StringVar(value=scene3d.VIEW_PRESSURE)
    vcb = ttk.Combobox(vbox, textvariable=view_var, values=scene3d.VIEW_MODES, state="readonly")
    vcb.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=4)
    vcb.bind("<<ComboboxSelected>>", lambda e: ui.safe(calc)())
    smoke_var = tk.BooleanVar(value=True)
    flow_var = tk.BooleanVar(value=False)
    forces_var = tk.BooleanVar(value=True)
    check(vbox, "💨 Fumée animée (soufflerie)", smoke_var, row=1, column=0, columnspan=2)
    check(vbox, "Lignes d'air", flow_var, row=2, column=0)
    check(vbox, "Flèches des forces", forces_var, row=2, column=1)
    vbox.columnconfigure(0, weight=1)

    btns = ttk.Frame(left); btns.pack(fill="x", pady=4)
    res = result_box(left)

    # ------------------------------------------------------------ actions
    def set_tris(tris, name, unit=None):
        state["tris"], state["name"] = tris, name
        state["view"] = None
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
        calc()

    def load_demo(_e=None):
        name = demo_var.get()
        cfg = DEMOS[name]
        fwd_var.set("+X"); up_var.set("+Z")
        set_tris(demo_mesh(name), name, unit="m")
        mv["V"].set(str(cfg["V"]))
        mv["alpha"].set(str(cfg["alpha"]))
        lift_var.set(cfg["lifting"])
        mat_var.set(cfg["material"])
        sv["scale"].set("1")
        sv["shell"].set(str(cfg["shell"]))
        sv["extra"].set(str(cfg["extra"]))
        calc()

    def export_stl():
        if state["tris"] is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".stl", filetypes=[("STL", "*.stl")],
                                            initialfile=state["name"].split(".")[0].replace(" ", "_") + ".stl")
        if path:
            save_stl(path, state["tris"])

    # ------------------------------------------------------------ calcul
    def calc():
        if state["tris"] is None:
            load_demo()
            return
        m = MeshAero(state["tris"], unit_var.get(), fwd_var.get(), up_var.get(), scale=getf(sv, "scale"))
        state["mesh"] = m
        V = getf(mv, "V"); al = getf(mv, "alpha"); be = getf(mv, "beta"); h = getf(mv, "h")
        if V <= 0:
            raise ValueError("La vitesse doit être > 0")
        lifting = lift_var.get()
        kw = dict(lifting=lifting, cl0=getf(lv, "cl0"), e=getf(lv, "e"))
        r = m.solve(V, al, be, h, **kw)

        # masse et poids
        mat = mat_var.get()
        dens = MATERIALS[mat]
        shell = getf(sv, "shell"); extra = getf(sv, "extra")
        m_struct, _ = structure_mass(m, dens, shell)
        mass = m_struct + extra
        W = mass * G0

        # vitesse de vol (portance = poids) et incidence nécessaire à la vitesse choisie
        V_fly = m.speed_for_lift(W, al, be, h, **kw)
        alpha_need = None
        if lifting:
            als = np.arange(-5, 20.01, 0.5)
            Ls = np.array([m.solve(V, a, be, h, **kw)["L"] for a in als])
            ok = np.nonzero(Ls >= W)[0]
            if len(ok) and ok[0] > 0:
                i = ok[0]
                alpha_need = np.interp(W, [Ls[i - 1], Ls[i]], [als[i - 1], als[i]])
            elif len(ok):
                alpha_need = als[0]

        # balayage en vitesse
        v_top = max(2 * V, 10.0)
        if V_fly and V_fly < 4 * V:
            v_top = max(v_top, 1.4 * V_fly)
        Vs = np.linspace(0.5, v_top, 60)
        rs = [m.solve(v, al, be, h, **kw) for v in Vs]
        LV = np.array([x["L"] for x in rs]); DV = np.array([x["D"] for x in rs]); PV = np.array([x["P"] for x in rs])

        res.config(text=_summary(m, r, V, al, lifting, mat, dens, shell, extra, m_struct, mass, W,
                                 V_fly, alpha_need, getf(sv, "scale")))

        # ---------------- graphiques
        if state["smoke"] is not None:                  # arrête l'ancienne fumée
            state["smoke"].stop()
            state["smoke"] = None
        if state["ax3d"] is not None:                   # garde l'angle de vue choisi à la souris
            state["view"] = (state["ax3d"].elev, state["ax3d"].azim)
        # figure de gauche : la vue 3D seule (marges fixes, pas de tight_layout coûteux)
        fig.clear()
        ax3d = fig.add_axes([0.0, 0.02, 1.0, 0.93], projection="3d")
        state["ax3d"] = ax3d
        scene3d.draw(fig, ax3d, m, r, al, be, mode=view_var.get(), flow=flow_var.get(),
                     forces=forces_var.get(), weight=W, view=state["view"])

        # figure de droite : les courbes (redessinée seulement au calcul)
        fig2.clear()
        gs = fig2.add_gridspec(3, 1, height_ratios=[1, 1, 0.5])
        a1 = fig2.add_subplot(gs[0])
        if not lifting and LV.max() < 0.05 * W:
            _plot_climb(a1, Vs, DV, W, V)   # pas de portance : poussée pour monter
        else:
            _plot_lift(a1, Vs, LV, W, V, V_fly, al)
        _plot_drag(fig2.add_subplot(gs[1]), Vs, DV, PV, V)
        _plot_breakdown(fig2.add_subplot(gs[2]), r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig2.tight_layout()
        canvas2.draw_idle()

        if smoke_var.get():
            d, _, _ = MeshAero.directions(al, be)
            add_speed_legend(fig, ax3d, V)
            state["smoke"] =SmokeAnimator(fig, canvas, ax3d, SmokeSim(m, -d))
            state["smoke"].start()                      # fait aussi le canvas.draw()
        else:
            canvas.draw()

    ttk.Button(btns, text="▶  Calculer", style="Accent.TButton",
               command=lambda: ui.safe(calc)()).pack(side="left", fill="x", expand=True)
    ttk.Button(btns, text="💾 STL", command=lambda: ui.safe(export_stl)()).pack(side="left", padx=(4, 0))
    return calc


# ═════════════════════════════════════════════════════ graphiques de droite
def _plot_lift(ax, Vs, LV, W, V, V_fly, al):
    """Portance selon la vitesse, comparée au poids."""
    ax.plot(Vs, LV, color=ACC, lw=2.2, label="Portance")
    ax.axhline(W, color=ACC2, ls="--", lw=1.5, label="Poids")
    ax.fill_between(Vs, LV, W, where=LV >= W, color=GREEN, alpha=0.18, label="ça vole")
    if V_fly and V_fly <= Vs[-1]:
        ax.plot([V_fly], [W], "o", color=GREEN, ms=7, zorder=5)
        ax.annotate(f"vole dès\n{V_fly * 3.6:.0f} km/h", (V_fly, W), textcoords="offset points",
                    xytext=(-10, 14), color=GREEN, fontsize=8, ha="right", fontweight="bold")
    ax.axvline(V, color="white", ls=":", lw=1)
    ax.set_title(f"Portance selon la vitesse (α = {al:g}°)")
    ax.set_xlabel("Vitesse (m/s)"); ax.set_ylabel("Force (N)")
    ax.legend(fontsize=7, loc="upper left")


def _plot_climb(ax, Vs, DV, W, V):
    """Objet sans portance : poussée nécessaire pour monter à la verticale (poids + traînée)."""
    ax.fill_between(Vs, 0, W, color=ACC2, alpha=0.15, label="Poids")
    ax.fill_between(Vs, W, W + DV, color=RED, alpha=0.25, label="+ Traînée")
    ax.plot(Vs, W + DV, color=GREEN, lw=2.2, label="Poussée mini pour monter")
    ax.axvline(V, color="white", ls=":", lw=1)
    ax.set_title("Poussée nécessaire pour monter")
    ax.set_xlabel("Vitesse (m/s)"); ax.set_ylabel("Force (N)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="upper left")


def _plot_drag(ax, Vs, DV, PV, V):
    ax.plot(Vs, DV, color=RED, lw=2.2, label="Traînée = poussée nécessaire")
    ax.fill_between(Vs, 0, DV, color=RED, alpha=0.10)
    ax.set_xlabel("Vitesse (m/s)"); ax.set_ylabel("Force (N)")
    axb = ax.twinx()
    axb.plot(Vs, PV / 1000, color=ACC3, lw=1.5, ls="--", label="Puissance (kW)")
    axb.set_ylabel("Puissance (kW)", color=ACC3)
    axb.grid(False)
    ax.axvline(V, color="white", ls=":", lw=1)
    ax.set_title("Traînée & puissance selon la vitesse")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")


def _plot_breakdown(ax, r):
    """Barre : part de la traînée due à la pression, au frottement et aux ailes."""
    parts = [("Pression (forme)", max(r["Dp"], 0), "#f97316"),
             ("Frottement (surface)", max(r["Df"], 0), "#38bdf8"),
             ("Induite (ailes)", max(r["Di"], 0), "#a78bfa")]
    tot = sum(p[1] for p in parts) or 1.0
    x0 = 0.0
    for name, val, col in parts:
        if val <= 0:
            continue
        ax.barh(0, val, left=x0, color=col, height=0.6, label=name, edgecolor=PANEL)
        if val / tot > 0.1:
            ax.text(x0 + val / 2, 0, f"{val / tot * 100:.0f} %", ha="center", va="center",
                    color="#0b1219", fontsize=8, fontweight="bold")
        x0 += val
    ax.set_yticks([]); ax.set_xlim(0, tot * 1.02)
    ax.set_title(f"D'où vient la traînée ? ({r['D']:.1f} N)")
    ax.set_xlabel("N")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.6), frameon=False)
    ax.grid(False)


# ═════════════════════════════════════════════════════ texte de résultats
def _kmh(v):
    return f"{v:.1f} m/s ({v * 3.6:.0f} km/h)"


def _kg(m):
    return f"{m:.0f}" if m >= 100 else f"{m:.2f}" if m >= 1 else f"{m:.3f}"


def _summary(m, r, V, al, lifting, mat, dens, shell, extra, m_struct, mass, W, V_fly, alpha_need, scale):
    """Texte de résultats, en langage clair."""
    L, D = r["L"], r["D"]
    if abs(L) < 0.05:
        L = 0.0                                         # évite l'affichage « -0.0 N »
    echelle = "taille réelle" if scale == 1 else f"échelle ×{scale:g}"
    lines = [
        f"── Le modèle ({echelle}) ──",
        f"Taille  : {m.dims[0]:.2f} × {m.dims[1]:.2f} × {m.dims[2]:.2f} m",
        f"Volume  : {m.volume:.4g} m³",
        f"Surface : {m.S_wet:.4g} m²",
        "── Masse ──",
        f"Matériau : {mat}",
        (f"Paroi {shell:g} mm → structure {_kg(m_struct)} kg" if shell > 0
         else f"Plein → structure {_kg(m_struct)} kg"),
        f"+ masse ajoutée {extra:g} kg",
        f"= Masse totale {_kg(mass)} kg",
        f"Poids : {W:.1f} N",
        "  le poids tire l'objet vers le bas",
        f"── À {_kmh(V)} ──",
        f"Traînée  : {D:.1f} N",
        "  freine l'objet : le moteur doit",
        "  pousser au moins autant",
        f"Portance : {L:.1f} N",
        "  soulève l'objet",
        f"Puissance: {r['P'] / 1000:.2f} kW",
        "  pour garder cette vitesse",
        "── Est-ce que ça vole ? ──",
    ]
    if W <= 0:
        lines.append("⚠ Masse nulle : indique un matériau ou une masse ajoutée")
    elif L >= W:
        lines.append(f"✔ Portance > poids : ça vole !")
        lines.append(f"  marge : {L / W:.1f} × le poids")
    else:
        lines.append(f"✘ Portance < poids : ça tombe")
        lines.append(f"  il manque {W - L:.1f} N de portance")
    if V_fly:
        lines.append(f"Vitesse mini de vol : {_kmh(V_fly)}")
        lines.append(f"  vitesse où portance = poids à α={al:g}°")
    elif W > 0:
        lines.append(f"Aucune portance à α = {al:g}°")
        lines.append("  → ne tient en l'air que par la poussée")
    if lifting and alpha_need is not None:
        lines.append(f"À {V:.0f} m/s il faut α ≈ {alpha_need:.1f}°")
    elif lifting and W > 0:
        lines.append(f"⚠ À {V:.0f} m/s, même cabré l'objet ne porte pas son poids")
    if lifting and D > 0:
        lines.append(f"Finesse L/D : {L / D:.1f}")
        lines.append(f"  en planant : 1 m de chute → {max(L / D, 0):.0f} m d'avance")
    if not lifting and W > 0:
        lines.append(f"Pour monter à la verticale :")
        lines.append(f"  poussée ≥ poids + traînée = {W + D:.1f} N")

    # stabilité : seulement pour un corps allongé non portant (fusée…)
    if not lifting and m.dims[0] > 2.5 * max(m.dims[1], m.dims[2]):
        margin = m.cg[0] - r["x_cp"]
        lines.append("── Stabilité ──")
        if margin > 0:
            lines.append(f"✔ Stable : CG {margin * 100:.1f} cm devant le CP")
        else:
            lines.append(f"✘ INSTABLE : CG {-margin * 100:.1f} cm derrière le CP")
            lines.append("  ajoute du poids à l'avant ou agrandis les ailerons")
        lines.append("  CG = centre de gravité, CP = centre de poussée de l'air")

    tot = max(r["Dp"], 0) + max(r["Df"], 0) + max(r["Di"], 0) or 1.0
    lines += [
        "── Détails techniques ──",
        f"Mach {r['M']:.2f} · Reynolds {r['Re']:.2e}",
        f"Traînée : pression {max(r['Dp'], 0) / tot * 100:.0f} % · frottement {max(r['Df'], 0) / tot * 100:.0f} %"
        + (f" · induite {max(r['Di'], 0) / tot * 100:.0f} %" if lifting else ""),
        f"CD = {r['CD_front']:.3f} (sur {m.S_front:.4g} m² de face)",
        f"Surface vue de dessus : {m.S_plan:.4g} m² (allong. {r['AR']:.1f})",
    ]
    if lifting:
        lines.append(f"CL = {r['CL']:.3f}")
    return "\n".join(lines)
