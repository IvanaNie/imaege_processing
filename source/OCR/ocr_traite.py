# %%
# %%
import os
import cv2
import pytesseract
from pathlib import Path

# %%
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

# %% [markdown]
# Déterminer automatiquement la racine du projet

# %%
# Déterminer automatiquement la racine du projet
BASE_DIR = Path.cwd()
print("Racine actuelle :", BASE_DIR)


# %%
# Dossiers d'entrée (images traitées par photometrie.py) et de sortie
dossier_photos = BASE_DIR / "data" / "photos_photometrie_binaire"
dossier_brouillons = BASE_DIR / "data" / "brouillons_ocr" / "traite"
dossier_brouillons.mkdir(parents=True, exist_ok=True)

# %%
print("Répertoire de travail :", Path.cwd())
print("Dossier des photos traitées :", dossier_photos.resolve())
print("Dossier des brouillons :", dossier_brouillons.resolve())

# %%
# Parcourir toutes les images traitées .png
for photo in sorted(dossier_photos.glob("*.png")):
    image = cv2.imread(str(photo), cv2.IMREAD_UNCHANGED)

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
