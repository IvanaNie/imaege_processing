# %%
import cv2
import numpy as np
import pytesseract
from pathlib import Path

# %%

# # Indique à pytesseract l'emplacement exact de l'exécutable Tesseract sur Windows (chaîne brute r"..." pour éviter d'interpréter les antislashs)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# %%
# Définit une fonction qui trie 4 coordonnées (x, y) dans un ordre fixe : haut-gauche, haut-droite, bas-droite, bas-gauche
def ordonner_points(pts: np.ndarray) -> np.ndarray:
    
    """Ordonne 4 points : [haut-gauche, haut-droite, bas-droite, bas-gauche]."""
    # Crée un tableau de 4 lignes par 2 colonnes rempli de zéros en flottants 32 bits
    rect = np.zeros((4, 2), dtype="float32")
    # Calcule la somme (x + y) pour chacun des 4 points (axe 1)
    somme = pts.sum(axis=1)
    # Le point avec la plus petite somme (x + y minimal) correspond au coin haut-gauche
    rect[0] = pts[np.argmin(somme)] # renvoie l'index de la plus petite valeur
    # Le point avec la plus grande somme (x + y maximal) correspond au coin bas-droite
    rect[2] = pts[np.argmax(somme)]

    # Calcule la différence (y - x) pour chacun des 4 points (axe 1)
    diff = np.diff(pts, axis=1)
    # Le point avec la plus petite différence correspond au coin haut-droite (x grand, y petit)
    rect[1] = pts[np.argmin(diff)]
    # Le point avec la plus grande différence correspond au coin bas-gauche (x petit, y grand)
    rect[3] = pts[np.argmax(diff)]
    # Retourne les 4 points ordonnés
    return rect


# %%
# Définit une fonction qui corrige la perspective d'une image à partir de 4 coins détectés
def redresser_perspective(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
   


   
    """Applique la transformation homographique (4 points) sur l'image originale."""
    # Ordonne les 4 points d'entrée selon [haut-gauche, haut-droite, bas-droite, bas-gauche]
    rect = ordonner_points(pts)
    # Décompose les 4 coins ordonnés en variables distinctes
    (hg, hd, bd, bg) = rect # c'est ce qu'on appelle unpacking

    # Calcule la largeur cible en prenant le maximum entre la distance du bas et celle du haut
    largeur_max = max(int(np.linalg.norm(bd - bg)), int(np.linalg.norm(hd - hg)))
    # Calcule la hauteur cible en prenant le maximum entre la distance du côté droit et celle du côté gauche
    hauteur_max = max(int(np.linalg.norm(hd - bd)), int(np.linalg.norm(hg - bg)))

    # Vérifie si la zone détectée est trop petite (moins de 50 px de large ou de haut)
    if largeur_max < 50 or hauteur_max < 50:
        # Si trop petite, retourne l'image d'origine sans transformation
        return image

    # Définit les 4 coins du rectangle de destination (image redressée et alignée sur les axes)
    destination = np.array([
        # Coin haut-gauche de sortie à (0, 0)
        [0, 0],
        # Coin haut-droite de sortie
        [largeur_max - 1, 0],
        # Coin bas-droite de sortie
        [largeur_max - 1, hauteur_max - 1],
        # Coin bas-gauche de sortie
        [0, hauteur_max - 1]
    # Convertit le tableau de destination en flottants 32 bits (requis par OpenCV)
    ], dtype="float32")

    # Calcule la matrice d'homographie (3x3) reliant les 4 points source aux 4 points destination
    matrice = cv2.getPerspectiveTransform(rect, destination)
    # Applique la transformation perspective à l'image pour produire un rectangle plat de taille (largeur_max, hauteur_max)
    return cv2.warpPerspective(image, matrice, (largeur_max, hauteur_max))

# %%
# Définit une fonction pour trouver le meilleur quadrilatère (ex. document ou zone de texte) dans un masque binaire
def extraire_meilleur_quadrilatere(masque: np.ndarray, largeur: int, hauteur: int):
    # Détecte les contours externes du masque en comprimant les segments horizontaux, verticaux et diagonaux
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # masque : image binaire  a analyser
    # cv2.RETR_EXTERNAL : recupere uniquement les contours externes
    # cv2.CHAIN_APPROX_SIMPLE : simplifie le stockage des points des contours
    # Trie les contours par aire décroissante et garde au maximum les 10 plus grands
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    # Parcourt chacun des 10 plus grands contours
    for c in contours:
        # Calcule l'enveloppe convexe du contour pour lisser les indentations/irrégularités
        hull = cv2.convexHull(c)
        # Calcule le périmètre fermé de l'enveloppe convexe
        perimetre = cv2.arcLength(hull, True) # True : indique que le contour est ferme
        # Teste plusieurs tolérances d'approximation polygonale (du plus fin au plus grossier)
        for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
            # Simplifie le contour en un polygone selon la tolérance eps * perimetre
            approx = cv2.approxPolyDP(hull, eps * perimetre, True)
            # Vérifie si le polygone simplifié possède exactement 4 sommets
            if len(approx) == 4:
                # Remet le tableau de forme (4, 1, 2) en (4, 2) pour obtenir 4 couples (x, y)
                pts = approx.reshape(4, 2)
                # Valide géométriquement et dimensionnellement le quadrilatère (fonction externe définie ailleurs)
                if est_quadrilatere_valide(pts, largeur, hauteur):
                    # Retourne immédiatement les 4 points si le quadrilatère est valide
                    return pts

        # Repli propre sur le rectangle englobant orienté du contour
        # Calcule le rectangle d'aire minimale (potentiellement incliné) entourant l'enveloppe convexe
        rect_min = cv2.minAreaRect(hull) # cette fonction retourne , les coordonnees du centre, la dimension du rectangle et l orientation du rectangle
        # Convertit la structure du rectangle orienté en ses 4 coordonnées de coins
        boite = cv2.boxPoints(rect_min)
        # Vérifie si ce rectangle englobant est valide selon les critères de la fonction externe
        if est_quadrilatere_valide(boite, largeur, hauteur):
            # Retourne les 4 coins du rectangle englobant valide
            return boite

    # Si aucun contour ne produit un quadrilatère valide, retourne None
    return None


# %%
def est_quadrilatere_valide(pts: np.ndarray, largeur: int, hauteur: int) -> bool:
    """Vérifie que les 4 points forment un quadrilatère plausible autour de la feuille."""
    pts_f = pts.astype(np.float32)
    aire_quad = cv2.contourArea(pts_f)
    aire_totale = float(largeur * hauteur)

    # La feuille occupe généralement entre 15% et 82% de l'image
    if not (0.15 * aire_totale <= aire_quad <= 0.82 * aire_totale):
        return False

    rect = ordonner_points(pts_f)
    (hg, hd, bd, bg) = rect

    largeur_haut = np.linalg.norm(hd - hg)
    largeur_bas = np.linalg.norm(bd - bg)
    hauteur_gauche = np.linalg.norm(bg - hg)
    hauteur_droite = np.linalg.norm(bd - hd)

    if min(largeur_haut, largeur_bas, hauteur_gauche, hauteur_droite) < 80:
        return False

    # Évite les quadrilatères écrasés ou déformés
    if max(largeur_haut, largeur_bas) / max(min(largeur_haut, largeur_bas), 1.0) > 1.8:
        return False
    if max(hauteur_gauche, hauteur_droite) / max(min(hauteur_gauche, hauteur_droite), 1.0) > 1.8:
        return False

    w = max(largeur_haut, largeur_bas)
    h = max(hauteur_gauche, hauteur_droite)
    ratio_wh = max(w / h, h / w)
    if ratio_wh > 2.2:
        return False

    aire_boite = w * h
    if aire_boite <= 0 or (aire_quad / aire_boite) < 0.65:
        return False

    # Vérifie que le centre de gravité du quadrilatère n'est pas collé tout au bord
    cx = np.mean(pts_f[:, 0])
    cy = np.mean(pts_f[:, 1])
    if not (0.20 * largeur <= cx <= 0.80 * largeur and 0.20 * hauteur <= cy <= 0.80 * hauteur):
        return False

    return True


# %%
# Définit la fonction qui détecte le contour d'une feuille à une hauteur de travail fixe (800 px par défaut)
def detecter_contour_feuille(image: np.ndarray, hauteur_travail: int = 800):
    # Récupère la hauteur et la largeur de l'image d'origine
    hauteur_orig, largeur_orig = image.shape[:2]
    # Calcule le rapport d'échelle entre la hauteur originale et la hauteur cible
    ratio = hauteur_orig / float(hauteur_travail)
    # Calcule la largeur redimensionnée en conservant les proportions de l'image
    nouvelle_largeur = int(largeur_orig / ratio)

    # Réduit l'image aux dimensions de travail avec l'interpolation adaptée à la réduction (INTER_AREA)
    petite = cv2.resize(image, (nouvelle_largeur, hauteur_travail), interpolation=cv2.INTER_AREA)
    # Convertit l'image réduite de BGR vers niveaux de gris
    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
    # Applique un flou gaussien (noyau 11x11) pour lisser le bruit et les détails du texte
    flou = cv2.GaussianBlur(gris, (11, 11), 0)

    # Crée un élément structurant rectangulaire de 15x15 pixels pour les opérations morphologiques
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

    # Essai 1 : Otsu classique
    # Applique un seuillage binaire automatique par la méthode d'Otsu sur l'image floutée
    _, masque_otsu = cv2.threshold(flou, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ferme les petits trous internes dans les zones blanches (2 itérations)
    masque_otsu = cv2.morphologyEx(masque_otsu, cv2.MORPH_CLOSE, noyau, iterations=2)
    # Élimine les petits points blancs isolés hors des zones principales (1 itération)
    masque_otsu = cv2.morphologyEx(masque_otsu, cv2.MORPH_OPEN, noyau, iterations=1)

    # Si Otsu englobe presque tout le fond clair (> 65% de l'image), on relève le seuil
    # Vérifie si plus de 65 % des pixels du masque sont non nuls (blancs)
    if np.count_nonzero(masque_otsu) > 0.65 * masque_otsu.size:
        # Calcule le 75e percentile des niveaux de gris comme seuil plus élevé
        seuil_haut = np.percentile(flou, 75)
        # Applique un seuillage binaire avec ce nouveau seuil calculé
        _, masque_otsu = cv2.threshold(flou, seuil_haut, 255, cv2.THRESH_BINARY)
        # Réapplique la fermeture morphologique (2 itérations) sur le nouveau masque
        masque_otsu = cv2.morphologyEx(masque_otsu, cv2.MORPH_CLOSE, noyau, iterations=2)
        # Réapplique l'ouverture morphologique (1 itération) sur le nouveau masque
        masque_otsu = cv2.morphologyEx(masque_otsu, cv2.MORPH_OPEN, noyau, iterations=1)

    # Recherche les contours externes dans le masque binaire avec compression des segments colinéaires
    contours, _ = cv2.findContours(masque_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Trie les contours par aire décroissante et conserve les 8 plus grands
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    # Parcourt chacun des 8 plus grands contours
    for c in contours:
        # Calcule l'enveloppe convexe du contour pour lisser ses irrégularités
        hull = cv2.convexHull(c)
        # Calcule le rectangle englobant d'aire minimale (potentiellement incliné) autour de l'enveloppe
        rect_min = cv2.minAreaRect(hull)
        # Extrait les 4 coordonnées de coins du rectangle englobant
        boite = cv2.boxPoints(rect_min)
        # Vérifie si les 4 points forment un quadrilatère valide selon la fonction externe
        if est_quadrilatere_valide(boite, nouvelle_largeur, hauteur_travail):
            # Remet les coordonnées à l'échelle d'origine (* ratio) et indique la méthode utilisée
            return boite * ratio, "Otsu-Cible"

    # Retourne None pour les coordonnées et None pour le nom de méthode si aucun contour ne convient
    return None, None

# %%
# Définit la fonction qui redresse l'orientation globale de la page (0°, 90°, 180° ou 270°)
# Importe subprocess pour gérer proprement le délai d'attente (timeout) de Tesseract
import subprocess

# Importe pytesseract pour la détection d'orientation (OSD)
import pytesseract


# Définit une fonction qui redresse l'orientation globale (0°, 90°, 180°, 270°) sans bloquer le pipeline


def corriger_orientation(image: np.ndarray, timeout_s: int = 8) -> np.ndarray:
    """Remet la page à l'endroit (0°) si elle a été photographiée à 90°, 180° ou 270°."""
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    try:
        
        # Récupère les dimensions de l'image d'entrée
        h, w = image.shape[:2]
        # Limite la plus grande dimension à 1000 px pour accélérer OSD et éviter les blocages mémoire/temps
        echelle = min(1.0, 1000.0 / float(max(h, w)))
        if echelle < 1.0:
            # Redimensionne une copie temporaire uniquement pour estimer l'angle
            image_osd = cv2.resize(
                image,
                (int(w * echelle), int(h * echelle)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            # Conserve l'image telle quelle si elle est déjà de taille raisonnable
            image_osd = image

        # Lance Tesseract OSD avec un timeout pour ne jamais bloquer toute la boucle
        osd = pytesseract.image_to_osd(
            image_osd,
            output_type=pytesseract.Output.DICT,
            timeout=timeout_s,
        )
        # Extrait l'angle de rotation recommandé (0 par défaut)
        angle = osd.get("rotate", 0)

        # Applique la rotation correspondante sur l'image pleine résolution
        if angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        if angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except (RuntimeError, subprocess.TimeoutExpired, Exception) as err:
        # Affiche un avertissement léger sans interrompre le traitement des autres pages
        print(f"   [Info OSD] Orientation conservée (0°) : {err}")

    # Retourne l'image d'origine si aucune rotation n'est nécessaire ou en cas d'échec OSD
    return image




# %%



# Recherche la racine du projet contenant data/photos en partant du fichier courant ou du dossier de travail
def trouver_racine_projet(fichier_ref: str | None = None) -> Path:
    """Retourne la racine Projet_image_processing contenant data/photos."""
    point_depart = Path(fichier_ref).resolve().parent if fichier_ref else Path.cwd().resolve()

    for candidat in [point_depart, *point_depart.parents]:
        if (candidat / "data" / "photos").exists():
            return candidat

    return Path(r"C:\Users\JOUVENCE SARL\Desktop\Ivana\Projet_image_processing")


# Définit la fonction principale chargée de traiter toutes les images d'un dossier
def traiter_dossier():
    base_dir = trouver_racine_projet(__file__ if "__file__" in globals() else None)

    dossier_photos = base_dir / "data" / "photos"
    dossier_redressees = base_dir / "data" / "photos_redressees"
    dossier_debug = base_dir / "data" / "debug_contours"

    if not dossier_photos.exists():
        print(f"Dossier introuvable : {dossier_photos}")
        return

    dossier_redressees.mkdir(parents=True, exist_ok=True)
    dossier_debug.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png"}
    photos = sorted([p for p in dossier_photos.iterdir() if p.suffix.lower() in extensions])

    if not photos:
        print(f"Aucune image trouvée dans {dossier_photos}")
        return

    nb_ok = 0
    for photo in photos:
        image = cv2.imread(str(photo))
        if image is None:
            print(f"Impossible de lire : {photo.name}")
            continue

        coins, methode = detecter_contour_feuille(image)
        image_debug = image.copy()

        if coins is not None:
            pts_int = coins.astype(int)
            cv2.drawContours(image_debug, [pts_int], -1, (0, 255, 0), 6)
            for (x, y) in pts_int:
                cv2.circle(image_debug, (x, y), 14, (0, 0, 255), -1)

            resultat = redresser_perspective(image, coins)
            nb_ok += 1
            statut = f"OK ({methode})"
        else:
            resultat = image
            statut = "Contour 4 coins non isolé -> image conservée"

        resultat = corriger_orientation(resultat)

        cv2.imwrite(str(dossier_debug / photo.name), image_debug)
        cv2.imwrite(str(dossier_redressees / photo.name), resultat)
        print(f"{photo.name} : {statut}")

    print(f"\nTerminé : {nb_ok}/{len(photos)} feuilles détectées et redressées.")


if __name__ == "__main__":
    traiter_dossier()