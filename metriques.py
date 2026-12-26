"""Section 4.5 - Vérité terrain et métriques d'évaluation."""
import csv

import numpy as np


def lire_verite_terrain(chemin):
    """CSV -> {nom de la vidéo : numéros d'image des répétitions}."""
    with open(chemin, newline="", encoding="utf-8") as f:
        return {l["video"]: np.array([float(v) for v in l["images"].split()])
                for l in csv.DictReader(f)}


def cadence_reference(images, fs):
    """Cadence moyenne : (nb de répétitions - 1) / durée qui les sépare."""
    return (len(images) - 1) * fs / (images[-1] - images[0])


def cadence_locale_reference(images, fs, t):
    """Cadence de référence à l'instant t : inverse de la période en cours."""
    i = np.clip(np.searchsorted(images / fs, t, side="right") - 1,
                0, len(images) - 2)
    return fs / np.diff(images)[i]


def evaluer(f_estimee, f_ref, duree):
    """Erreurs sur la cadence et sur le nombre de répétitions (f x durée)."""
    err = abs(f_estimee - f_ref)
    return {"erreur_hz": err,
            "erreur_pct": 100 * err / f_ref,
            "erreur_comptage": err * duree,
            "obo": bool(err * duree <= 1)}     # Off-By-One : à 1 répétition près


def resumer(erreurs_hz):
    e = np.asarray(erreurs_hz, dtype=float)
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2))}
