"""Section 4.2 - De la vidéo au signal x[n] (une valeur par image)."""
from pathlib import Path

import cv2
import numpy as np

MODELE = "yolo11n-pose.pt"   # téléchargé automatiquement au premier lancement
CONF_MIN = 0.3               # points moins fiables : ignorés
LISSAGE_TORSE = 1.0          # durée de lissage de la longueur du torse (s)

EPAULES, POIGNETS, HANCHES = (5, 6), (9, 10), (11, 12)    # indices COCO


def classe_video(chemin):
    """v_JumpRope_g03_c03.avi -> JumpRope (convention de nommage UCF101)."""
    return Path(chemin).stem.split("_")[1]


def extraire_points(chemin, dossier_cache, chemin_figure=None):
    """Renvoie (points, fs, nb_personnes) ; points : (images, 17, [x, y, conf]).

    Résultat mis en cache (.npz) : YOLO ne tourne qu'une fois par vidéo.
    """
    chemin = Path(chemin)
    cache = Path(dossier_cache) / f"{chemin.stem}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["points"], float(d["fs"]), d["nb_personnes"]

    from ultralytics import YOLO    # importé ici : inutile si le cache existe
    modele = YOLO(MODELE)
    capture = cv2.VideoCapture(str(chemin))
    if not capture.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo {chemin}")
    fs = capture.get(cv2.CAP_PROP_FPS)
    points, nb_personnes = [], []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        res = modele(image, verbose=False)[0]
        nb_personnes.append(len(res.boxes))
        if len(res.boxes) == 0:
            points.append(np.full((17, 3), np.nan))
            continue
        boites = res.boxes.xywh.cpu().numpy()         # on garde la plus grande
        i = int(np.argmax(boites[:, 2] * boites[:, 3]))
        points.append(res.keypoints.data[i].cpu().numpy())
        if len(points) == 1 and chemin_figure is not None:
            import matplotlib.pyplot as plt
            plt.imsave(chemin_figure, res.plot()[:, :, ::-1])   # BGR -> RVB
    capture.release()

    points, nb_personnes = np.array(points, dtype=float), np.array(nb_personnes)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, points=points, fs=fs, nb_personnes=nb_personnes)
    return points, fs, nb_personnes


def _interpoler(v):
    """Remplace les valeurs manquantes (NaN) par interpolation linéaire."""
    n, ok = np.arange(len(v)), np.isfinite(v)
    if ok.sum() < 2:
        raise ValueError("Points clés trop peu fiables sur cette vidéo")
    return np.interp(n, n[ok], v[ok])


def _moyenne(points, indices, axe):
    """Moyenne des points fiables à chaque image (NaN si aucun)."""
    v = np.where(points[:, indices, 2] >= CONF_MIN, points[:, indices, axe], np.nan)
    nb = np.isfinite(v).sum(axis=1)
    return np.where(nb > 0, np.nansum(v, axis=1) / np.maximum(nb, 1), np.nan)


def longueur_torse(points, fs):
    """Distance épaules-hanches, lissée par une moyenne glissante d'environ 1 s."""
    dx, dy = (_moyenne(points, EPAULES, a) - _moyenne(points, HANCHES, a)
              for a in (0, 1))
    l = _interpoler(np.hypot(dx, dy))
    demi = int(round(LISSAGE_TORSE * fs)) // 2
    noyau = np.ones(2 * demi + 1) / (2 * demi + 1)
    return np.convolve(np.pad(l, demi, mode="edge"), noyau, mode="valid")


def construire_signal(points, fs, classe):
    """x[n] = h[n] / l[n], selon le tableau des signaux suivis du rapport."""
    if classe == "JumpRope":              # tronc : épaules et hanches
        h = -_moyenne(points, EPAULES + HANCHES, 1)
    elif classe == "JumpingJack":         # poignets par rapport aux épaules
        h = -(_moyenne(points, POIGNETS, 1) - _moyenne(points, EPAULES, 1))
    elif classe == "BodyWeightSquats":    # hanches, signal retourné
        h = +_moyenne(points, HANCHES, 1)
    else:
        raise ValueError(f"Aucun signal défini pour la classe {classe}")
    return _interpoler(h / longueur_torse(points, fs))
