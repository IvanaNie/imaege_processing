# %%
import cv2
import numpy as np
from pathlib import Path


# %%
# Définit une fonction qui corrige les variations d'éclairage et d'ombre sur une image en niveaux de gris
def corriger_eclairage(gris: np.ndarray) -> np.ndarray:
    # Docstring décrivant la méthode de division par l'arrière-plan estimé
    """
    Supprime les ombres et variations d'éclairage en divisant l'image
    par une estimation lissée de son arrière-plan (papier).
    """
    # Taille du noyau proportionnelle à l'image pour capturer les ombres larges sans le texte
    # Récupère la hauteur (h) et la largeur (w) de l'image en niveaux de gris
    h, w = gris.shape
    # Calcule une taille de noyau d'au moins 31 px et forcée à un nombre impair (opérateur | 1)
    taille_noyau = max(31, (min(h, w) // 25) | 1)  # garantit un nombre impair

    # Crée un élément structurant elliptique de dimension (taille_noyau, taille_noyau)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille_noyau, taille_noyau))
    # Applique une fermeture morphologique pour effacer les traits sombres (texte) et estimer le fond clair
    fond = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, noyau)
    # Lisse l'estimation du fond avec un filtre gaussien pour supprimer les transitions brusques
    fond = cv2.GaussianBlur(fond, (taille_noyau, taille_noyau), 0)

    # Normalisation : papier -> ~255, encre -> sombre
    # Divise l'image d'origine par le fond estimé et remet à l'échelle 0-255 (scale=255)
    normalisee = cv2.divide(gris, fond, scale=255)
    # Retourne l'image à éclairage normalisé
    return normalisee


# %%
# Définit la fonction qui exécute le pipeline complet de traitement photométrique pour l'OCR
def traiter_photometrie_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Docstring résumant les 5 étapes du pipeline et les deux images retournées
    """
    Applique le pipeline photométrique complet :
1. Niveaux de gris
2. Correction d'éclairage (suppression des ombres)
3. Débruitage doux
4. Contraste local (CLAHE)
5. Seuillage adaptatif (binarisation)

    Retourne : (image_gris_corrigee, image_binarisee)
    """
    # 1. Conversion en niveaux de gris
    # Vérifie si l'image possède 3 dimensions (image couleur avec canaux, ex. BGR)
    if len(image.shape) == 3:
        # Convertit l'image BGR en niveaux de gris sur un seul canal
        gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Si l'image est déjà en niveaux de gris (2 dimensions)
    else:
        # Fait une copie de l'image pour ne pas modifier l'original par effet de bord
        gris = image.copy()

    # 2. Suppression des ombres et uniformisation du fond
    # Appelle corriger_eclairage pour uniformiser l'illumination du document
    sans_ombre = corriger_eclairage(gris)

    # 3. Débruitage doux tout en préservant les traits fins des lettres et formules
    # Applique un filtre bilatéral (diamètre 5, sigmaColor=35, sigmaSpace=35) qui lisse le bruit sans flouter les contours nets
    debruitee = cv2.bilateralFilter(sans_ombre, d=5, sigmaColor=35, sigmaSpace=35)

    # 4. Amélioration locale du contraste (CLAHE)
    # Crée un objet CLAHE (Contrast Limited Adaptive Histogram Equalization) avec limite de contraste 2.0 et grille 8x8
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Applique l'égalisation adaptative locale sur l'image débruitée
    contraste = clahe.apply(debruitee)

    # 5. Binarisation adaptative gaussienne (fenêtre adaptée à la résolution)
    # Récupère la hauteur et la largeur de l'image contrastée
    h, w = contraste.shape
    # Calcule la taille du voisinage local (impair >= 25) proportionnelle à la plus petite dimension
    bloc_size = max(25, (min(h, w) // 45) | 1)  # impair >= 25
    # Convertit l'image en noir et blanc (0 ou 255) selon un seuil calculé localement par pondération gaussienne
    binaire = cv2.adaptiveThreshold(
        # Image source en niveaux de gris contrastés
        contraste,
        # Valeur maximale attribuée aux pixels passant le seuil (blanc = 255)
        255,
        # Méthode de calcul du seuil local : moyenne pondérée gaussienne du voisinage
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        # Type de seuillage binaire standard (clair -> 255, sombre -> 0)
        cv2.THRESH_BINARY,
        # Taille de la fenêtre locale utilisée pour calculer le seuil
        blockSize=bloc_size,
        # Constante soustraite à la moyenne/pondération locale pour ajuster la sensibilité au bruit
        C=12
    )

    # Nettoyage des micro-points isolés (poussière/grain)
    # Applique un filtre médian de taille 3x3 pour éliminer le bruit poivre et sel / petits points isolés
    binaire = cv2.medianBlur(binaire, 3)

    # Retourne l'image en niveaux de gris améliorée (contraste) et l'image binarisée prête pour l'OCR
    return contraste, binaire


# %%
from pathlib import Path
import cv2


# Définit la fonction chargée de traiter par lot toutes les images redressées d'un dossier
def traiter_dossier():
    # Utilise Path.cwd() (dossier courant du notebook) au lieu de __file__
    dossier_courant = Path.cwd().resolve()

    # Remonte jusqu'à la racine du projet si le notebook est dans source ou source/OCR
    if dossier_courant.name == "OCR" and dossier_courant.parent.name == "source":
        base_dir = dossier_courant.parent.parent
    elif dossier_courant.name == "source":
        base_dir = dossier_courant.parent
    else:
        base_dir = dossier_courant

    # Chemin du dossier d'entrée contenant les images déjà redressées
    dossier_entree = base_dir / "data" / "photos_redressees"
    # Chemin du dossier de sortie pour les images en niveaux de gris corrigées
    dossier_gris = base_dir / "data" / "photos_photometrie_gris"
    # Chemin du dossier de sortie pour les images binarisées destinées à l'OCR
    dossier_binaire = base_dir / "data" / "photos_photometrie_binaire"

    # Vérifie que le dossier d'entrée existe
    if not dossier_entree.exists():
        print(f"Dossier d'entrée introuvable : {dossier_entree}")
        return

    # Crée les dossiers de sortie s'ils n'existent pas encore
    dossier_gris.mkdir(parents=True, exist_ok=True)
    dossier_binaire.mkdir(parents=True, exist_ok=True)

    # Liste triée des fichiers image valides
    extensions = {".jpg", ".jpeg", ".png"}
    images = sorted([p for p in dossier_entree.iterdir() if p.suffix.lower() in extensions])

    if not images:
        print(f"Aucune image trouvée dans {dossier_entree}")
        return

    for img_path in images:
        # Charge l'image depuis le disque via OpenCV
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Impossible de lire : {img_path.name}")
            continue

        # Applique le pipeline photométrique et récupère la version gris contrastée et la version binaire
        img_gris, img_binaire = traiter_photometrie_image(image)

        # Sauvegarde en PNG sans perte pour ne pas réintroduire d'artefacts JPEG sur le texte
        nom_png = f"{img_path.stem}.png"
        cv2.imwrite(str(dossier_gris / nom_png), img_gris)
        cv2.imwrite(str(dossier_binaire / nom_png), img_binaire)

        print(f"Photométrie OK : {img_path.name} -> {nom_png}")

    print("\nTraitement photométrique terminé !")
    print(f"- Niveaux de gris corrigés : {dossier_gris}")
    print(f"- Images binarisées (OCR) : {dossier_binaire}")


# %%
# Exécute traiter_dossier() uniquement lorsque le fichier est lancé directement en tant que script principal
traiter_dossier()
