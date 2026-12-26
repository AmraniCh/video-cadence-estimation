"""Section 4.2 - De la vidéo au signal 1D.

vidéo -> YOLO-pose image par image -> 17 points clés (x, y, conf)
      -> hauteur du point clé choisi -> signal x[n] échantillonné à fs = FPS
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import detrend

MODELE = "yolov8n-pose.pt"   # téléchargé automatiquement au premier lancement
CONF_MIN = 0.5               # sous ce seuil, le point clé est jugé peu fiable

# Points clés COCO suivis pour chaque classe (moyenne gauche/droite).
# JumpingJack : le tronc monte et descend DEUX fois par cycle (ouverture puis
# fermeture), les poignets une seule fois. Il faut donc suivre les poignets.
POINTS_PAR_CLASSE = {
    "BodyWeightSquats": (11, 12),   # hanches
    "JumpRope": (5, 6),             # épaules
    "JumpingJack": (9, 10),         # poignets
}
POINTS_DEFAUT = (11, 12)


def classe_video(chemin):
    """v_JumpRope_g03_c03.avi -> JumpRope (convention de nommage UCF101)."""
    morceaux = Path(chemin).stem.split("_")
    return morceaux[1] if len(morceaux) > 1 else morceaux[0]


def extraire_points(chemin, dossier_cache, chemin_figure=None):
    """Renvoie (points, fs), points de forme (nb_images, 17, 3) : x, y, conf.

    Le résultat est mis en cache (.npz) : YOLO ne tourne qu'une fois par vidéo.
    """
    chemin = Path(chemin)
    cache = Path(dossier_cache) / f"{chemin.stem}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["points"], float(d["fs"])

    from ultralytics import YOLO    # importé ici : inutile si le cache existe
    modele = YOLO(MODELE)
    capture = cv2.VideoCapture(str(chemin))
    if not capture.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo {chemin}")
    fs = capture.get(cv2.CAP_PROP_FPS)

    points = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        res = modele(image, verbose=False)[0]
        if len(res.boxes) == 0:                       # personne non détectée
            points.append(np.full((17, 3), np.nan))
            continue
        # Plusieurs personnes (ex. reflet dans un miroir) : plus grande boîte.
        boites = res.boxes.xywh.cpu().numpy()
        i = int(np.argmax(boites[:, 2] * boites[:, 3]))
        points.append(res.keypoints.data[i].cpu().numpy())
        if len(points) == 1 and chemin_figure is not None:
            import matplotlib.pyplot as plt
            plt.imsave(chemin_figure, res.plot()[:, :, ::-1])   # BGR -> RVB
    capture.release()

    points = np.array(points, dtype=float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, points=points, fs=fs)
    return points, fs


def construire_signal(points, classe):
    """Hauteur du ou des points clés -> signal x[n] centré et réduit."""
    hauteurs = []
    n = np.arange(len(points))
    for k in POINTS_PAR_CLASSE.get(classe, POINTS_DEFAUT):
        y, conf = points[:, k, 1], points[:, k, 2]
        valide = np.nan_to_num(conf) >= CONF_MIN
        if valide.mean() < 0.5:                       # point trop peu visible
            continue
        # Points peu fiables remplacés par interpolation linéaire.
        hauteurs.append(np.interp(n, n[valide], y[valide]))
    if not hauteurs:
        raise ValueError(f"Points clés trop peu fiables pour la classe {classe}")
    x = -np.mean(hauteurs, axis=0)       # l'axe y de l'image pointe vers le bas
    x = detrend(x)                       # retire la moyenne et la dérive lente
    return x / x.std()
