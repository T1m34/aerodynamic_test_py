"""
AeroSim — Simulateur aérodynamique tout-en-un.

Structure du package :
  constants.py      constantes physiques
  physics/          calculs (sans interface)
      atmosphere.py   modèle ISA
      propeller.py    hélice (BEMT)
      wing.py         aile finie (ligne portante)
      rocket.py       trajectoire de fusée
  mesh/             modèles 3D
      io.py           lecture / écriture STL, OBJ (+ trimesh)
      demo.py         formes de démonstration
      aero.py         calcul aérodynamique par panneaux (MeshAero)
  gui/              interface Tkinter + matplotlib
      app.py          fenêtre principale
      theme.py        couleurs et style
      widgets.py      aides pour construire les formulaires
      tab_*.py        un fichier par onglet
"""
