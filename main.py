#!/usr/bin/env python3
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
    python main.py
"""

from aerosim.gui import run_gui

if __name__ == "__main__":
    run_gui()
