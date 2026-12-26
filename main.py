"""Lance toute la chaîne : signal simulé, vidéos, effet de la fenêtre STFT.

    python main.py                       (vidéos dans ../videos pour wiam)
    python main.py --videos "dossier"

Tableaux et figures sont écrits dans le dossier resultats/.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extraction_pose import classe_video, construire_signal, extraire_points
from methodes import F_MAX, estimer_tout, fenetre_auto, methode_stft
from metriques import (cadence_locale_reference, cadence_reference, evaluer,
                       lire_verite_terrain, resumer)
from simulation import changement_rythme, signal_simule

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "resultats"
METHODES = ("Pics", "FFT", "STFT")
COULEURS = {"Pics": "#D55E00", "FFT": "#0072B2", "STFT": "#009E73"}
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})


def ecrire_csv(nom, lignes):
    with open(SORTIE / nom, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        for l in lignes:
            w.writerow({k: round(float(v), 4) if isinstance(v, (float, np.floating))
                        else v for k, v in l.items()})


def figure_methodes(x, fs, res, titre, fichier, f_ref, f_ref_t=None):
    """Une ligne par méthode : pics, spectre FFT, spectrogramme STFT."""
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(3, 1, figsize=(8, 9), layout="constrained")
    fig.suptitle(f"{titre} - cadence de référence : {f_ref:.2f} Hz")

    p = res["Pics"]
    ax[0].plot(t, x, color="0.7", lw=1, label="signal brut")
    ax[0].plot(t, p["lisse"], color=COULEURS["Pics"], label="signal lissé")
    ax[0].plot(p["pics"] / fs, p["lisse"][p["pics"]], "kv", label="pics")
    ax[0].set(title=f"Pics : {p['f']:.2f} Hz", xlabel="Temps (s)",
              ylabel="Hauteur normalisée")
    ax[0].set_ylim(top=x.max() + 0.35 * np.ptp(x))
    ax[0].legend(ncol=3, loc="upper right", fontsize=8)

    r = res["FFT"]
    ax[1].plot(r["freqs"], r["amp"], color=COULEURS["FFT"])
    ax[1].axvline(f_ref, color="k", ls="--", lw=1, label="référence (moyenne)")
    ax[1].set(title=f"FFT globale : {r['f']:.2f} Hz", xlim=(0, F_MAX),
              ylim=(0, None), xlabel="Fréquence (Hz)", ylabel="Amplitude")
    ax[1].legend(fontsize=8)

    s = res["STFT"]
    visible = s["freqs"] <= F_MAX
    if len(s["t"]) > 1:
        im = ax[2].pcolormesh(s["t"], s["freqs"][visible], s["S"][visible],
                              shading="nearest", cmap="magma", rasterized=True)
        fig.colorbar(im, ax=ax[2], label="Amplitude")
    ax[2].plot(s["t"], s["f_t"], color="#56E0B0", marker=".", ms=4,
               label="cadence STFT")
    if f_ref_t is not None:
        ax[2].plot(s["t"], f_ref_t(s["t"]), "w--", lw=1.5, label="référence")
    ax[2].grid(False)
    ax[2].set(title=f"STFT (fenêtre {s['duree_fenetre']:.1f} s) : {s['f']:.2f} Hz",
              xlabel="Temps (s)", ylabel="Fréquence (Hz)", ylim=(0, F_MAX))
    ax[2].legend(fontsize=8, facecolor="0.3", labelcolor="w")
    fig.savefig(SORTIE / fichier)
    plt.close(fig)


# ------------------------------------------------- Section 5.1 : simulation
def experience_simulation(nb_tirages=100):
    print("\n=== Signal simulé ===")
    fs = 25.0
    scenarios = {"constant": 1.3, "changement": changement_rythme(1.0, 2.0, 5.0)}
    for nom, freq in scenarios.items():
        t, x, f_vraie = signal_simule(freq, fs=fs)
        figure_methodes(x, fs, estimer_tout(x, fs), f"Signal simulé ({nom})",
                        f"simulation_{nom}.png", f_vraie.mean(),
                        lambda tc: np.interp(tc, t, f_vraie))

    bruits = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    lignes = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True,
                             layout="constrained")
    for ax, (nom, freq) in zip(axes, scenarios.items()):
        for b in bruits:
            erreurs = {m: [] for m in METHODES}
            for g in range(nb_tirages):
                _, x, f_vraie = signal_simule(freq, fs=fs, bruit=b, graine=g)
                res = estimer_tout(x, fs)
                for m in METHODES:
                    erreurs[m].append(res[m]["f"] - f_vraie.mean())
            for m in METHODES:
                lignes.append({"scenario": nom, "bruit": b, "methode": m,
                               **resumer(erreurs[m])})
        for m in METHODES:
            ax.plot(bruits, [l["MAE"] for l in lignes if l["methode"] == m
                             and l["scenario"] == nom],
                    "o-", color=COULEURS[m], label=m)
        ax.set(title=f"Rythme : {nom}", xlabel="Écart-type du bruit")
    axes[0].set_ylabel("MAE sur la cadence moyenne (Hz)")
    axes[0].legend()
    fig.savefig(SORTIE / "simulation_bruit.png")
    plt.close(fig)
    ecrire_csv("simulation.csv", lignes)
    for l in lignes:
        if l["bruit"] in (0.5, 1.0, 2.0):
            print(f"{l['scenario']:<11} bruit={l['bruit']:<4} {l['methode']:<5}"
                  f" MAE={l['MAE']:.3f} Hz  RMSE={l['RMSE']:.3f} Hz")


# ----------------------------------------------------- Section 5.2 : vidéos
def experience_videos(dossier, verite):
    print("\n=== Vidéos ===")
    signaux, lignes = {}, []
    fichiers = sorted(p for p in Path(dossier).rglob("*")
                      if p.suffix.lower() in (".avi", ".mp4"))
    if not fichiers:
        raise SystemExit(f"Aucune vidéo trouvée dans : {dossier}")
    for chemin in fichiers:
        if chemin.name not in verite:
            print(f"{chemin.name} : absente de verite_terrain.csv, ignorée")
            continue
        classe = classe_video(chemin)
        points, fs = extraire_points(chemin, SORTIE / "points",
                                     SORTIE / f"pose_{chemin.stem}.png")
        x = construire_signal(points, classe)
        images = verite[chemin.name]
        f_ref, duree = cadence_reference(images, fs), len(x) / fs
        res = estimer_tout(x, fs)
        figure_methodes(x, fs, res, classe, f"video_{chemin.stem}.png", f_ref,
                        lambda t: cadence_locale_reference(images, fs, t))
        signaux[chemin.stem] = (classe, x, fs, images)
        for m in METHODES:
            lignes.append({"video": chemin.stem, "classe": classe, "methode": m,
                           "f_ref": f_ref, "f_estimee": res[m]["f"],
                           **evaluer(res[m]["f"], f_ref, duree)})
            l = lignes[-1]
            print(f"{classe:<17} {m:<5} ref={f_ref:.3f}  est={l['f_estimee']:.3f} Hz"
                  f"  erreur={l['erreur_pct']:5.1f} %"
                  f"  comptage={l['erreur_comptage']:.2f}  OBO={l['obo']}")
    if not lignes:
        raise SystemExit("Aucune vidéo annotée : compléter verite_terrain.csv")
    ecrire_csv("videos.csv", lignes)
    for m in METHODES:
        r = resumer([l["erreur_hz"] for l in lignes if l["methode"] == m])
        obo = np.mean([l["obo"] for l in lignes if l["methode"] == m])
        print(f"{'Ensemble':<17} {m:<5} MAE={r['MAE']:.3f} Hz"
              f"  RMSE={r['RMSE']:.3f} Hz  OBO={100 * obo:.0f} %")
    return signaux


# ------------------------------------------- Section 5.3 : taille de fenêtre
def experience_fenetre(signaux, durees=(1, 1.5, 2, 3, 4, 5, 6, 8)):
    """Erreur sur la cadence LOCALE, fenêtre par fenêtre, selon Tw."""
    print("\n=== Taille de la fenêtre STFT (MAE locale, Hz) ===")
    t_sim, x_sim, f_sim = signal_simule(changement_rythme(1.0, 2.0, 5.0))
    cas = {"Simulé (1 puis 2 Hz)":
           (x_sim, 25.0, lambda t: np.interp(t, t_sim, f_sim))}
    for nom, (_, x, fs, images) in signaux.items():
        cas[nom] = (x, fs, lambda t, i=images, f=fs:
                    cadence_locale_reference(i, f, t))
    lignes = []
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for nom, (x, fs, reference) in cas.items():
        tw_ok, maes = [], []
        for tw in durees:
            if tw > len(x) / fs:
                continue
            s = methode_stft(x, fs, tw)
            tw_ok.append(tw)
            maes.append(np.mean(np.abs(s["f_t"] - reference(s["t"]))))
            lignes.append({"signal": nom, "fenetre_s": tw,
                           "precision_hz": 1 / tw, "MAE_locale": maes[-1]})
        ax.plot(tw_ok, maes, "o-", label=nom)
        print(f"{nom:<28} auto={fenetre_auto(x, fs):.1f}s  "
              + "  ".join(f"{a:g}s:{b:.2f}" for a, b in zip(tw_ok, maes)))
    ax.set(xlabel="Durée de la fenêtre Tw (s)",
           ylabel="MAE de la cadence locale (Hz)", ylim=(0, None))
    ax.legend(fontsize=8)
    fig.savefig(SORTIE / "effet_fenetre.png")
    plt.close(fig)
    ecrire_csv("effet_fenetre.csv", lignes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", default="videos")
    args = parser.parse_args()
    SORTIE.mkdir(exist_ok=True)
    experience_simulation()
    signaux = experience_videos(args.videos,
                                lire_verite_terrain(ICI / "verite_terrain.csv"))
    experience_fenetre(signaux)
    print(f"\nFigures et tableaux : {SORTIE}")
