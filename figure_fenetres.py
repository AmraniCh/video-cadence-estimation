"""Figures des fenêtres STFT : images de la vidéo, fenêtres, spectres.

    python figure_fenetres.py            (à lancer après main.py)

Trois fenêtres sont montrées : la première, celle du milieu et la dernière.
Figures écrites dans resultats/fenetres_*.png.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extraction_pose import classe_video, construire_signal, extraire_points
from methodes import methode_stft
from simulation import changement_rythme, signal_simule

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "resultats"
COULEURS = ("#0072B2", "#D55E00", "#009E73")
NOMS = ("Fenêtre 1 (début)", "Fenêtre 2 (milieu)", "Fenêtre 3 (fin)")


def lire_images(chemin, numeros):
    """Renvoie les images demandées (lecture séquentielle, en RVB)."""
    capture, images, n = cv2.VideoCapture(str(chemin)), {}, 0
    while n <= max(numeros):
        ok, image = capture.read()
        if not ok:
            break
        if n in numeros:
            images[n] = image[:, :, ::-1]
        n += 1
    capture.release()
    return images


def figure_fenetres(x, fs, titre, fichier, chemin=None, nb_images=6):
    s = methode_stft(x, fs)
    tw, t = s["duree_fenetre"], np.arange(len(x)) / fs
    choix = [0, len(s["t"]) // 2, len(s["t"]) - 1]

    lignes = 3 if chemin else 2
    fig = plt.figure(figsize=(10, 6.6 if chemin else 4.8), layout="constrained")
    grille = fig.add_gridspec(lignes, 1,
                              height_ratios=[1.1, 1.2, 1.2][-lignes:])
    fig.suptitle(f"{titre} - fenêtres de {tw:.1f} s")

    if chemin:      # images prises à intervalles réguliers dans la fenêtre 1
        numeros = np.linspace(0, int(tw * fs) - 1, nb_images).astype(int)
        images = lire_images(chemin, set(numeros.tolist()))
        sous = grille[0].subgridspec(1, nb_images)
        for j, n in enumerate(numeros):
            ax = fig.add_subplot(sous[j])
            ax.imshow(images[int(n)])
            ax.set_title(f"t = {n / fs:.2f} s", fontsize=9, color=COULEURS[0])
            ax.axis("off")

    ax = fig.add_subplot(grille[-2])
    ax.plot(t, x, color="0.25", lw=1.3)
    bas, pas = x.min(), 0.16 * np.ptp(x)
    for i, (k, c, nom) in enumerate(zip(choix, COULEURS, NOMS)):
        debut = s["t"][k] - tw / 2
        y = bas - (i + 1) * pas
        ax.axvspan(debut, debut + tw, color=c, alpha=0.10, lw=0)
        ax.plot([debut, debut + tw], [y, y], color=c, lw=5,
                solid_capstyle="butt")
    ax.set(title="Signal et position des trois fenêtres", xlim=(0, t[-1]),
           xlabel="Temps (s)", ylabel="Hauteur normalisée")

    ax = fig.add_subplot(grille[-1])
    for k, c, nom in zip(choix, COULEURS, NOMS):
        ax.plot(s["freqs"], s["S"][:, k], color=c,
                label=f"{nom} : {s['f_t'][k]:.2f} Hz")
        ax.axvline(s["f_t"][k], color=c, ls=":", lw=1)
    ax.set(title="Spectre de chaque fenêtre", xlim=(0, 5), ylim=(0, None),
           xlabel="Fréquence (Hz)", ylabel="Amplitude")
    ax.legend(fontsize=9)
    fig.savefig(SORTIE / fichier, dpi=170)
    plt.close(fig)
    print(f"{fichier} : Tw={tw:.2f} s, "
          + ", ".join(f"{s['t'][k] - tw / 2:.1f}-{s['t'][k] + tw / 2:.1f} s -> "
                      f"{s['f_t'][k]:.2f} Hz" for k in choix))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", default=ICI.parent / "videos pour wiam")
    args = parser.parse_args()
    SORTIE.mkdir(exist_ok=True)
    for chemin in sorted(Path(args.videos).rglob("*.avi")):
        classe = classe_video(chemin)
        points, fs = extraire_points(chemin, SORTIE / "points")
        figure_fenetres(construire_signal(points, classe), fs, classe,
                        f"fenetres_{chemin.stem}.png", chemin)
    _, x, _ = signal_simule(1.3)
    figure_fenetres(x, 25.0, "Signal simulé (constant)",
                    "fenetres_simulation_constant.png")
    _, x, _ = signal_simule(changement_rythme(1.0, 2.0, 5.0))
    figure_fenetres(x, 25.0, "Signal simulé (changement)",
                    "fenetres_simulation_changement.png")
