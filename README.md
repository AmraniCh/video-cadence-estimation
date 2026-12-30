# Estimation de la fréquence d'un mouvement humain périodique à partir de la vidéo

Dans ce projet, nous estimons la fréquence d'un mouvement humain périodique à partir d'une vidéo, par exemple la corde à sauter ou les squats. Nous utilisons YOLO-pose déjà entraîné seulement pour obtenir les points du corps, puis nous comparons trois méthodes simples basées sur le traitement du signal : le **comptage des pics**, la **FFT** et la **STFT**.

```mermaid
flowchart LR
    V[Vidéo] --> Y[YOLO-pose<br/>17 points du corps] --> S[Signal<br/>1 valeur par image]
    S --> P[Lissage + pics]
    S --> F[FFT globale]
    S --> T[STFT]
    P --> R[Fréquence et<br/>répétitions]
    F --> R
    T --> R
```

## Résultats

Nous avons testé les trois méthodes sur 15 vidéos du dataset UCF101. Le tableau montre l'erreur moyenne (MAE) en répétitions, donc plus la valeur est petite, meilleure est la méthode :

| Classe | Pics | FFT | STFT |
| --- | --- | --- | --- |
| JumpRope | 2,00 | 1,27 | **0,74** |
| JumpingJack | 0,20 | **0,03** | 0,10 |
| BodyWeightSquats | **0,00** | 0,13 | 0,22 |
| **Ensemble** | 0,73 | 0,47 | **0,35** |

On constate que la STFT est la meilleure méthode sur l'ensemble, mais aucune méthode n'est la meilleure dans toutes les classes : la STFT convient quand le rythme change, la FFT quand le rythme est constant, et les pics quand il y a peu de bruit.

Voici un exemple avec une vidéo de corde à sauter. La personne ralentit après environ 4 s, et on constate que la STFT suit ce changement :

![Les trois méthodes sur une vidéo de corde à sauter](resultats/video_v_JumpRope_g03_c03.png)

## Installation

```bash
git clone https://github.com/AmraniCh/video-cadence-estimation.git
cd video-cadence-estimation
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Vidéos

Nous n'avons pas mis les vidéos dans ce dépôt, car elles font partie du dataset UCF101. Il faut donc télécharger [UCF101](https://www.crcv.ucf.edu/data/UCF101.php), puis mettre ces 15 vidéos dans un dossier `videos/` :

| Classe | Vidéos |
| --- | --- |
| `v_JumpRope_` | `g01_c01`, `g03_c03`, `g05_c01`, `g08_c01`, `g25_c03` |
| `v_JumpingJack_` | `g01_c01`, `g09_c02`, `g18_c03`, `g20_c03`, `g21_c04` |
| `v_BodyWeightSquats_` | `g01_c02`, `g09_c07`, `g12_c01`, `g18_c02`, `g24_c04` |

Exemple : `videos/v_JumpRope_g01_c01.avi`

## Utilisation

```bash
python main.py                        # vidéos dans videos/
python main.py --videos "dossier"     # vidéos dans un autre dossier
```

On trouve ensuite les figures et les tableaux dans `resultats/`. On peut aussi ouvrir `projet.ipynb` et exécuter les cellules dans l'ordre.

Le modèle `yolo11n-pose` est téléchargé au premier lancement. Pour refaire l'extraction des points, supprimer `resultats/points/`.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `projet.ipynb` | Notebook du projet |
| `main.py` | Lance toutes les expériences |
| `extraction_pose.py` | YOLO-pose et construction du signal |
| `methodes.py` | Pics, FFT et STFT |
| `simulation.py` | Signaux simulés, avec une fréquence connue |
| `metriques.py` | Fréquence de référence et MAE |
| `annoter.py` | Marquer les répétitions d'une vidéo à la main |
| `verite_terrain.csv` | Répétitions marquées pour les 15 vidéos |

## Auteurs

Chakir EL AMRANI et Wiam EL BAKRAOUI

Projet du module Traitement de la vidéo, Master Informatique et Télécommunications, Faculté des Sciences de Rabat (Université Mohammed V).

## Références

- Dataset : K. Soomro, A. R. Zamir et M. Shah, [UCF101](https://arxiv.org/abs/1212.0402), 2012
- Pose : [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)