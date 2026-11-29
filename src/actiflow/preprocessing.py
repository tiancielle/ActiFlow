"""Prétraitement d'intensité appliqué à chaque frame avant le flux optique (``config.PREPROC``).

Variantes : ``none`` (comportement d'origine), ``clahe``, ``gaussian3``, ``median3``, ``clahe+gaussian3``.
Elles sont comparées par validation croisée dans ``notebooks/06b_ablation_pretraitement.ipynb``. Les notions
correspondantes (histogrammes, filtres, etc.) sont implémentées et expliquées dans les notebooks 02b, 03a et 03b.
"""
import cv2
import numpy as np

# Noyau gaussien 3x3 : produit extérieur de [1, 2, 1]/4 par lui-même (somme = 1)
GAUSS3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float) / 16

_CLAHE = None


def _clahe():
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))   # 4x4 tuiles de 40x30 px sur 160x120
    return _CLAHE


PREPROC_VARIANTS = {
    "none":            lambda g: g,
    "clahe":           lambda g: _clahe().apply(g),
    "gaussian3":       lambda g: cv2.filter2D(g, -1, GAUSS3, borderType=cv2.BORDER_REFLECT),
    "median3":         lambda g: cv2.medianBlur(g, 3),
    "clahe+gaussian3": lambda g: cv2.filter2D(_clahe().apply(g), -1, GAUSS3, borderType=cv2.BORDER_REFLECT),
}


def apply_preproc(gray, name):
    """Applique la variante de prétraitement `name` à une frame en niveaux de gris (après redimensionnement)."""
    try:
        return PREPROC_VARIANTS[name](gray)
    except KeyError:
        raise ValueError(f"PREPROC inconnu : {name!r} (choix : {list(PREPROC_VARIANTS)})") from None
