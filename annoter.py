"""Annotation manuelle d'une vidéo, pour créer la vérité terrain.

    python annoter.py "chemin/vers/video.avi"

d / a : image suivante / précédente     ESPACE : marquer une répétition
z : annuler la dernière marque          q : terminer
Marquer toujours la même phase du mouvement (ex. le point le plus bas),
puis coller la ligne affichée dans verite_terrain.csv, à la place de
l'ancienne ligne de cette vidéo.
"""
import sys
from pathlib import Path

import cv2

chemin = Path(sys.argv[1])
capture = cv2.VideoCapture(str(chemin))
images = []
while True:
    ok, image = capture.read()
    if not ok:
        break
    images.append(image)
if not images:
    sys.exit(f"Impossible de lire {chemin}")

i, marques = 0, []
while True:
    vue = cv2.resize(images[i], None, fx=2.5, fy=2.5)
    couleur = (0, 0, 255) if i in marques else (0, 200, 0)
    cv2.putText(vue, f"image {i}/{len(images) - 1}  marques : {len(marques)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    cv2.imshow("Annotation", vue)
    touche = cv2.waitKey(0) & 0xFF
    if touche == ord("d"):
        i = min(i + 1, len(images) - 1)
    elif touche == ord("a"):
        i = max(i - 1, 0)
    elif touche == ord(" ") and i not in marques:
        marques.append(i)
    elif touche == ord("z") and marques:
        marques.pop()
    elif touche == ord("q"):
        break
cv2.destroyAllWindows()
marques.sort()
fs = capture.get(cv2.CAP_PROP_FPS)
f_ref = (len(marques) - 1) * fs / (marques[-1] - marques[0]) if len(marques) > 1 else 0
print(f"{chemin.name},{' '.join(map(str, marques))},{len(marques)},{f_ref:.2f}")
