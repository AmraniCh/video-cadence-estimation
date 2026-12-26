# Estimation de la fréquence d'un mouvement périodique (pics, FFT, STFT)

## Lancer

    cd code
    pip install -r requirements.txt
    python main.py
    python figure_fenetres.py      (figures des fenêtres STFT, après main.py)

Les vidéos sont lues dans `../videos pour wiam` (sinon : `python main.py --videos "dossier"`).
Au premier lancement, YOLO télécharge `yolov8n-pose.pt` (connexion nécessaire).
Les points clés sont ensuite en cache dans `resultats/points` : supprimer ce
dossier pour relancer YOLO.

## Correspondance avec le rapport

| Section | Fichier |
|---|---|
| 4.1 Données | `verite_terrain.csv`, `annoter.py` |
| 4.2 Chaîne de traitement | `extraction_pose.py` |
| 4.3 Pics, FFT globale, STFT | `methodes.py` |
| 4.4 Signal simulé | `simulation.py` |
| 4.5 Métriques | `metriques.py` |
| 5.1 Simulation | `main.py` : `simulation.csv`, `simulation_*.png` |
| 5.2 Résultats par classe | `main.py` : `videos.csv`, `video_*.png` |
| 5.3 Taille de la fenêtre | `main.py` : `effet_fenetre.csv`, `effet_fenetre.png` |
| 5.4 Cas d'erreur | `video_v_JumpRope_g03_c03.png` (FFT et changement de rythme) |

## Ajouter une vidéo

1. La placer dans le dossier des vidéos (nom UCF101 : `v_Classe_gXX_cYY.avi`).
2. `python annoter.py "chemin/video.avi"`, puis copier la ligne affichée dans
   `verite_terrain.csv`. Marquer toujours la même phase du mouvement.
3. Pour une nouvelle classe, ajouter ses points clés dans `POINTS_PAR_CLASSE`
   (`extraction_pose.py`).

Phases annotées : squat = point le plus bas ; corde = point le plus bas de
chaque rebond ; jumping jack = bras en haut.
