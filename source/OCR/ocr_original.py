# %%
import os
import cv2
import pytesseract
from pathlib import Path

# %%
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

# %%
# Déterminer automatiquement la racine du projet



BASE_DIR = Path(__file__).resolve().parents[2]  # .../Projet_image_processing
dossier_photos = BASE_DIR / "data" / "photos"


# %%
# Dossiers d'entrée et de sortie
dossier_photos = BASE_DIR / "data" / "photos"
dossier_brouillons = BASE_DIR / "data" / "brouillons_ocr"/"original"
dossier_brouillons.mkdir(parents=True, exist_ok=True)

# %%
print("Répertoire de travail :", Path.cwd())
print("Dossier des photos :", dossier_photos.resolve())
print("Dossier des brouillons :", dossier_brouillons.resolve())

# %%
# Parcourir toutes les photographies .jpg
for photo in sorted(dossier_photos.glob("*.jpg")):
    image = cv2.imread(str(photo))

    if image is None:
        print(f"Impossible de lire : {photo.name}")
        continue

    texte = pytesseract.image_to_string(
        image,
        lang="fra",
        config="--psm 6"
    )

    fichier = dossier_brouillons / f"{photo.stem}.txt"
    fichier.write_text(texte, encoding="utf-8")
    print(f"Texte extrait : {photo.name}")

# %%
print("Extraction terminée !")
