import cv2
from pathlib import Path
DOSSIER = Path(r"/mnt/c/Users/AmraniCh/Downloads/archive (3)/train")

for classe in (
    #"JumpingJack", 
    "BodyWeightSquats",
    ):
    lignes = []
    for f in DOSSIER.rglob(f"v_{classe}_*.avi"):
        c = cv2.VideoCapture(str(f))
        n, fs = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS)
        if fs > 0:
            lignes.append((n / fs, f.name))
    print(f"\n{classe} : {len(lignes)} vidéos")
    for duree, nom in sorted(lignes, reverse=True)[:25]:
        print(f"{duree:5.1f} s  {nom}")