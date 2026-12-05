from pathlib import Path
import cv2 
import pandas as pd
import time


import geometrie
import photometrie
from OCR import ocr_original
from OCR import ocr_traite
import evaluation1

# =================================================================================
# Configuration des chemins d'acces
# =================================================================================

# Dossier contenant main.py
BASE_DIR = Path(__file__).resolve().parent
from pathlib import Path


# Dossier principal du projet
PROJECT_DIR = BASE_DIR.parent


dossier_entree = PROJECT_DIR / "data" / "photos_redressees"

# Dossier des donnees
PHOTOS_DIR = PROJECT_DIR / "data"/"photos"

TEXTES_DIR = PROJECT_DIR /"data"/"textes"
BROUILLONS_DIR = PROJECT_DIR/"data"/"brouillons_orc"

# Dossier des resultats
OUTPUT_DIR = PROJECT_DIR / "output"
INTERMEDIAIRES_DIR = OUTPUT_DIR/"intermediaires"
SCANS_DIR = OUTPUT_DIR/"scans"
RESULTAS_DIR = OUTPUT_DIR / "resultats"

# Creation des dossiers de sortie s'ils n'existent pas
for dossier in[
    INTERMEDIAIRES_DIR,
    SCANS_DIR,
    RESULTAS_DIR
] :
    dossier.mkdir(parents=True, exist_ok = True)

# =================================================================================
# VERIFICATION DES DOSSIERS
# =================================================================================

def verifier_dossiers():

    if not PHOTOS_DIR.exixts():
        raise FileExistsError(
            f"Dossier des photographiess introuvable : {PHOTOS_DIR}"

        )
    if not TEXTES_DIR.exists():
        raise FileExistsError(
            f"Dossier des textes introuvables : {TEXTES_DIR}"
        )
    print("Tous les dossiers necessaires sont disponibles.")

# =================================================================================
# CHARGEMENT DES PHOTOGRAPHIES
# =================================================================================

def charger_photographies():
    extensions = ["*.jpg" , "*.jpeg" , "*.png"]

    images = []

    for extension in extensions:
        images.extend(PHOTOS_DIRglob(extension))

    images = sorted(images)

    if len(images) == 0 :
        raise ValueError("aucune photographie trouvee")

    print(f"{len(images)} photographies trouvees.")

    return images