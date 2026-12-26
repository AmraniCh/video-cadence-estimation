"""Sections 4.1 et 4.5 - Vérité terrain, cadence de référence et MAE."""
import csv

import numpy as np


def cadence_reference(images, fs):
    """f_ref = (N - 1) * fs / (n_N - n_1)   (section 4.1)"""
    return (len(images) - 1) * fs / (images[-1] - images[0])


def lire_verite_terrain(chemin):
    """CSV -> {vidéo : {"images", "N", "f_ref"}}.

    images : numéros des images marquées avec annoter.py. Si la case est vide,
    N et f_ref sont ceux du tableau 2 du rapport.
    """
    verite = {}
    with open(chemin, newline="", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            images = sorted(float(v) for v in (l["images"] or "").split())
            verite[l["video"]] = {
                "images": images,
                "N": len(images) if images else int(l["repetitions"]),
                "f_ref": float(l["f_ref"]) if l["f_ref"] else None}
    return verite


def reference(v, fs):
    """Cadence de référence : recalculée si les images sont connues."""
    return cadence_reference(v["images"], fs) if len(v["images"]) > 1 else v["f_ref"]


def mae(N_estimes, N_vrais):
    """MAE = moyenne de |N estimé - N vrai|, en répétitions (sans arrondi)."""
    return float(np.mean(np.abs(np.asarray(N_estimes) - np.asarray(N_vrais))))
