"""Matériaux et calcul de la masse d'un modèle 3D."""

# masse volumique en kg/m³
MATERIALS = {
    "Aluminium": 2700,
    "Acier": 7850,
    "Titane": 4500,
    "Fibre de carbone": 1600,
    "Fibre de verre": 1900,
    "PLA (impression 3D)": 1240,
    "ABS (plastique)": 1050,
    "Carton": 700,
    "Bois – contreplaqué": 600,
    "Bois – balsa": 160,
    "Mousse (EPP / Depron)": 35,
}


def structure_mass(mesh, density, shell_mm):
    """
    Masse de la structure du modèle.
      shell_mm = 0  → objet plein : masse = volume × densité
      shell_mm > 0  → objet creux : masse = surface × épaisseur × densité
    Retourne (masse [kg], volume de matière [m³]).
    """
    if shell_mm > 0:
        vol = mesh.S_wet * shell_mm / 1000.0
        if mesh.volume > 1e-12:                 # une coque ne peut pas dépasser le plein
            vol = min(vol, mesh.volume)
    else:
        vol = max(mesh.volume, 0.0)
    return vol * density, vol
