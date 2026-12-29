"""Lance toute la chaîne et écrit figures et tableaux dans resultats/.

    python main.py                       (vidéos cherchées dans le dossier du projet)
    python main.py --videos "dossier"
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extraction_pose import classe_video, construire_signal, extraire_points
from methodes import F_MAX, FENETRE, estimer_tout, methode_stft
from metriques import lire_verite_terrain, mae, reference
from simulation import CAS, FS, signal_simule
from matplotlib.transforms import Bbox
from scipy.signal import detrend

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "resultats"
METHODES = ("Pics", "FFT", "STFT")
COULEURS = {"Pics": "#D55E00", "FFT": "#0072B2", "STFT": "#009E73"}
NB_SIGNAUX = 200
BRUITS = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
DUREES = (1, 1.5, 2, 3, 4, 5, 6)        # fenêtres testées en section 5.3 (s)
# Section 5.4 : pour chaque vidéo, les méthodes dont on enregistre le graphe seul
CAS_ERREUR = {"v_JumpRope_g01_c01": ("Pics", "FFT"),
              "v_BodyWeightSquats_g12_c01": ("STFT",)}
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})


def ecrire_csv(nom, lignes):
    with open(SORTIE / nom, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating))
                     else v for k, v in l.items()} for l in lignes)


def figure_methodes(x, fs, res, titre, fichier, N_vrai, f_vraie=None,
                    f_ref=None, erreurs=()):
    """Une ligne par méthode : pics, spectre FFT, spectrogramme STFT."""
    t, D = np.arange(len(x)) / fs, len(x) / fs
    fig, ax = plt.subplots(3, 1, figsize=(8, 9), layout="constrained")
    fig.suptitle(f"{titre} - vrai nombre : {N_vrai:g}")
    p, y = res["Pics"], detrend(x)
    ax[0].plot(t, y, color="0.7", lw=1, label="signal")
    ax[0].plot(t, p["lisse"], color=COULEURS["Pics"], label="signal lissé")
    ax[0].plot(p["pics"] / fs, p["lisse"][p["pics"]], "kv", label="sommets")
    ax[0].set(title=f"Pics : {p['N']:.0f} répétitions", xlabel="Temps (s)",
              ylabel="x[n]", ylim=(None, y.max() + 0.35 * np.ptp(y)))
    ax[0].legend(ncol=3, loc="upper right", fontsize=8)
    r = res["FFT"]
    ax[1].plot(r["freqs"], r["amp"], color=COULEURS["FFT"])
    ax[1].axvline(f_ref or N_vrai / D, color="k", ls="--", lw=1,
                  label="cadence de référence")
    ax[1].set(title=f"FFT globale : {r['f']:.2f} Hz, soit {r['N']:.1f} répétitions",
              xlim=(0, F_MAX), ylim=(0, None), xlabel="Fréquence (Hz)",
              ylabel="Amplitude")
    ax[1].legend(fontsize=8)
    s = res["STFT"]
    v = s["freqs"] <= F_MAX
    im = ax[2].pcolormesh(s["t_fenetres"], s["freqs"][v], s["S"][v],
                          shading="nearest", cmap="magma", rasterized=True)
    barre = fig.colorbar(im, ax=ax[2], label="Amplitude")
    ax[2].plot(s["t"], s["f_t"], color="#56E0B0", lw=2, label="cadence STFT")
    if f_vraie is not None:
        ax[2].plot(t, f_vraie, "w--", lw=1.2, label="cadence vraie")
    elif f_ref is not None:
        ax[2].axhline(f_ref, color="w", ls="--", lw=1.2,
                      label="cadence de référence (moyenne)")
    ax[2].grid(False)
    ax[2].set_facecolor("0.25")
    ax[2].set(title=f"STFT (fenêtre {s['fenetre']:.1f} s) : {s['N']:.1f} répétitions",
              xlabel="Temps (s)", ylabel="Fréquence (Hz)", xlim=(0, D),
              ylim=(0, F_MAX))
    ax[2].legend(fontsize=8, facecolor="0.3", labelcolor="w", loc="upper right")
    fig.savefig(SORTIE / fichier)
    for m in erreurs:
        i = METHODES.index(m)
        axes = [ax[i]] + ([barre.ax] if m == "STFT" else [])
        zone = Bbox.union([a.get_tightbbox() for a in axes])
        zone = zone.transformed(fig.dpi_scale_trans.inverted()).padded(0.05)
        fig.savefig(SORTIE / f"erreur_{m.lower()}.png", bbox_inches=zone)
    plt.close(fig)


def experience_simulation():
    """Section 5.1 : MAE selon le bruit, pour les cas A, B et C."""
    print("\n=== 5.1 Signal simulé : MAE en répétitions ===")
    lignes = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (cas, (nom, _)) in zip(axes, CAS.items()):
        x, f, N = signal_simule(cas, 0.25)
        figure_methodes(x, FS, estimer_tout(x, FS), f"Cas {cas} ({nom})",
                        f"simulation_{cas}.png", round(N), f)
        for sigma in BRUITS:
            res = [estimer_tout(signal_simule(cas, sigma, g)[0], FS)
                   for g in range(NB_SIGNAUX)]
            lignes.append({"cas": cas, "sigma": sigma, "N_vrai": N,
                           **{m: mae([r[m]["N"] for r in res], N)
                              for m in METHODES}})
            l = lignes[-1]
            print(f"{cas}  sigma={sigma:<5}"
                  + "  ".join(f"{m}={l[m]:.2f}" for m in METHODES))
        for m in METHODES:
            ax.plot(BRUITS, [l[m] for l in lignes if l["cas"] == cas], "o-",
                    color=COULEURS[m], label=m)
        ax.set(title=f"Cas {cas} : {nom}", xlabel="Écart-type du bruit σ",
               ylim=(0, None))
    axes[0].set_ylabel("MAE (répétitions)")
    axes[0].legend()
    fig.savefig(SORTIE / "simulation_bruit.png")
    plt.close(fig)
    ecrire_csv("simulation.csv", lignes)


def trouver_videos(dossier, verite):
    """Cherche les vidéos du tableau 2, dans tous les sous-dossiers."""
    trouvees = {}
    for p in sorted(Path(dossier).rglob("*.avi")):
        if p.name in verite:
            trouvees.setdefault(p.name, p)
    manquantes = [n for n in verite if n not in trouvees]
    print(f"\n{len(trouvees)} vidéos trouvées sur {len(verite)}")
    if manquantes:
        print("ATTENTION, résultats partiels. Vidéos manquantes :\n  "
              + "\n  ".join(manquantes))
    if not trouvees:
        raise SystemExit(f"Aucune vidéo du tableau 2 dans : {dossier}")
    return [trouvees[n] for n in verite if n in trouvees]


def experience_videos(dossier, verite):
    """Section 5.2 : nombre de répétitions par vidéo, puis MAE par classe."""
    print("\n=== 5.2 Vidéos : nombre de répétitions ===")
    signaux, lignes = [], []
    for chemin in trouver_videos(dossier, verite):
        classe, v = classe_video(chemin), verite[chemin.name]
        points, fs, nb = extraire_points(chemin, SORTIE / "points",
                                         SORTIE / f"pose_{chemin.stem}.png")
        x = construire_signal(points, fs, classe)
        res, N, f_ref = estimer_tout(x, fs), v["N"], reference(v, fs)
        nom = chemin.stem.removeprefix("v_")
        figure_methodes(x, fs, res, nom, f"video_{chemin.stem}.png", N,
                        f_ref=f_ref, erreurs=CAS_ERREUR.get(chemin.stem, ()))
        signaux.append((classe, x, fs, N))
        lignes.append({"classe": classe, "video": nom, "images": len(x),
                       "fps": fs, "duree_s": len(x) / fs,
                       "pct_images_plusieurs_personnes": 100 * np.mean(nb > 1),
                       "N_vrai": N, **{f"N_{m}": res[m]["N"] for m in METHODES},
                       "f_ref": f_ref, **{f"f_{m}": res[m]["f"] for m in METHODES}})
        print(f"{nom:<25} vrai={N:<3}"
              + "  ".join(f"{m}={res[m]['N']:.2f}" for m in METHODES))
    ecrire_csv("videos.csv", lignes)

    print("\nMAE par classe (répétitions) ; entre parenthèses : cadence, en Hz")
    resume, classes = [], list(dict.fromkeys(l["classe"] for l in lignes))
    for c in classes + ["Ensemble"]:
        g = [l for l in lignes if c in (l["classe"], "Ensemble")]
        r = {"classe": c, "nb_videos": len(g),
             "pct_images_plusieurs_personnes":
                 100 * sum(l["pct_images_plusieurs_personnes"] / 100 * l["images"]
                           for l in g) / sum(l["images"] for l in g)}
        for m in METHODES:
            r[f"MAE_{m}"] = mae([l[f"N_{m}"] for l in g], [l["N_vrai"] for l in g])
            r[f"erreur_hz_{m}"] = mae([l[f"f_{m}"] for l in g],
                                      [l["f_ref"] for l in g])
        resume.append(r)
        print(f"{c:<17} {len(g):>2} vidéo(s)  " + "  ".join(
            f"{m}={r[f'MAE_{m}']:.2f} ({r[f'erreur_hz_{m}']:.3f})" for m in METHODES)
            + f"   plusieurs personnes : {r['pct_images_plusieurs_personnes']:.0f} %")
    ecrire_csv("classes.csv", resume)

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for i, m in enumerate(METHODES):
        barres = ax.bar(np.arange(len(resume)) + (i - 1) * 0.27,
                        [r[f"MAE_{m}"] for r in resume], 0.25,
                        color=COULEURS[m], label=m)
        ax.bar_label(barres, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(len(resume)),
                  [f"{r['classe']}\n({r['nb_videos']} vidéo(s))" for r in resume])
    ax.set(ylabel="MAE (répétitions)", title="Erreur par classe et par méthode")
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.savefig(SORTIE / "resultats_classes.png")
    plt.close(fig)
    return signaux


def experience_fenetre(signaux):
    """Section 5.3 : MAE de la STFT selon la durée de la fenêtre."""
    print("\n=== 5.3 Fenêtre STFT : MAE en répétitions ===")
    groupes = {f"Simulé {c}": [(signal_simule(c, 0.5, g)[0], FS,
                                signal_simule(c, 0)[2]) for g in range(NB_SIGNAUX)]
               for c in CAS}
    for classe, x, fs, N in signaux:
        groupes.setdefault(classe, []).append((x, fs, N))
    lignes = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for nom, groupe in groupes.items():
        # Une durée n'est testée que si elle tient dans TOUTES les vidéos.
        tw = [d for d in DUREES if all(d <= len(x) / fs for x, fs, _ in groupe)]
        e = [mae([methode_stft(x, fs, d)["N"] for x, fs, _ in groupe],
                 [N for _, _, N in groupe]) for d in tw]
        lignes += [{"signal": nom, "fenetre_s": d, "MAE": v} for d, v in zip(tw, e)]
        axes[0 if nom.startswith("Simulé") else 1].plot(tw, e, "o-", label=nom)
        print(f"{nom:<17}" + "  ".join(f"{d:g}s:{v:.2f}" for d, v in zip(tw, e)))
    for ax, titre in zip(axes, ("Signal simulé (σ = 0,5)", "Vidéos, par classe")):
        ax.axvline(FENETRE, color="0.5", ls=":", lw=1)
        ax.set(title=titre, xlabel="Durée de la fenêtre (s)",
               ylabel="MAE (répétitions)", ylim=(0, None))
        ax.legend(fontsize=8)
    fig.savefig(SORTIE / "effet_fenetre.png")
    plt.close(fig)
    ecrire_csv("effet_fenetre.csv", lignes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", default="videos",
                        help="dossier où chercher les vidéos (sous-dossiers inclus)")
    args = parser.parse_args()
    SORTIE.mkdir(exist_ok=True)
    experience_simulation()
    experience_fenetre(experience_videos(
        args.videos, lire_verite_terrain(ICI / "verite_terrain.csv")))
    print(f"\nFigures et tableaux : {SORTIE}")