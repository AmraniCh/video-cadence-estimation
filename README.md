# Code conforme à la méthodologie du rapport (section 4)

    python -m pip install -r requirements.txt
    python main.py

Ou ouvrir `projet.ipynb` et exécuter les cellules dans l'ordre.
Les 15 vidéos du tableau 2 sont cherchées par leur nom dans tout le dossier du
projet (`Projet shakir`, sous-dossiers inclus). Sinon : `python main.py --videos "dossier"`.
Le programme affiche la liste des vidéos manquantes. Pour refaire tourner YOLO, supprimer
`resultats/points` (Internet nécessaire la première fois).

| Section du rapport | Fichier |
|---|---|
| 4.1 Données | `verite_terrain.csv`, `annoter.py` (aide au comptage) |
| 4.2 Pose et construction du signal | `extraction_pose.py` |
| 4.3 Pics, FFT, STFT | `methodes.py` |
| 4.4 Signal simulé (cas A, B, C) | `simulation.py` |
| 4.1 cadence de référence, 4.5 MAE | `metriques.py` |
| 5 Résultats | `main.py` : `simulation.csv`, `videos.csv`, `classes.csv`, `effet_fenetre.csv` et figures |

`verite_terrain.csv` : `images` = numéros des images marquées avec `annoter.py`.
Si la case est vide, N et f_ref viennent du tableau 2 du rapport.

Précisions que le rapport ne donne pas :
- amplitude du signal (pics) = maximum - minimum du signal lissé ;
- cadence des pics (en Hz) = même formule que la cadence de référence ;
- bords de la STFT : la première et la dernière cadence sont prolongées
  jusqu'à 0 et D, car une fenêtre complète n'y existe pas.
