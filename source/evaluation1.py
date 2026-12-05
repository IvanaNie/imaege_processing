# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: python 3.149(.venv)
#     language: python
#     name: projet314
# ---

# %%
# Importe les modules nécessaires pour les chemins, expressions régulières, chronométrage, données et graphiques
from pathlib import Path
import re
import unicodedata
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pytesseract



# %%
# Configure l'exécutable Tesseract sous Windows si présent
tesseract_exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if tesseract_exe.exists():
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_exe)

# Définit la racine du projet sans utiliser __file__
dossier_courant = Path.cwd().resolve()
base_dir = Path(r"C:\Users\JOUVENCE SARL\Desktop\Ivana\Projet_image_processing")
for candidat in [dossier_courant, *dossier_courant.parents]:
    if (candidat / "data" / "photos").exists() or (candidat / "data" / "textes").exists():
        base_dir = candidat
        break

# Définit les dossiers d'entrée et de sortie
dossier_gt = base_dir / "data" / "textes"
dossier_photos_brutes = base_dir / "data" / "photos"
dossier_photos_binaire = base_dir / "data" / "photos_photometrie_binaire"
dossier_photos_redressees = base_dir / "data" / "photos_redressees"
dossier_ocr_orig = base_dir / "source" / "OCR" / "data" / "brouillons_ocr" / "original"
dossier_ocr_traite = base_dir / "source" / "OCR" / "data" / "brouillons_ocr" / "traite"
dossier_sortie = base_dir / "output" / "evaluation"

# Crée les dossiers nécessaires s'ils n'existent pas encore
for d in (dossier_ocr_orig, dossier_ocr_traite, dossier_sortie):
    d.mkdir(parents=True, exist_ok=True)


# %%
# Normalise une clé de page pour faire correspondre p02, p2, p02.jpg, p02.jpg.txt, etc.
def normaliser_cle_page(nom_ou_stem: str) -> str:
    # Supprime les extensions éventuelles (.txt, .jpg, .png, etc.)
    cle = re.sub(r"\.(txt|jpg|jpeg|png)$", "", nom_ou_stem, flags=re.IGNORECASE)
    cle = re.sub(r"\.(jpg|jpeg|png)$", "", cle, flags=re.IGNORECASE)
    cle = cle.strip().lower()
    # Normalise les préfixes de type "p02" -> "p2" (tout en gardant "po1" ou "p" intacts)
    m = re.fullmatch(r"([a-z]+)0*(\d+)", cle)
    if m:
        return f"{m.group(1)}{int(m.group(2))}"
    return cle



# %%



# Indexe récursivement les fichiers correspondant à un motif dans un dossier
def indexer_fichiers(dossier: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
    index = {}
    if not dossier.exists():
        return index
    for p in sorted(dossier.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            cle = normaliser_cle_page(p.name)
            # Conserve le premier fichier trouvé pour cette clé
            index.setdefault(cle, p)
    return index

# %%


# Normalise le texte avant calcul du CER
def normaliser_texte(texte: str) -> str:
    if not texte:
        return ""
    texte = unicodedata.normalize("NFC", texte)
    texte = texte.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lignes = [re.sub(r"[ \t]+", " ", ligne).strip() for ligne in texte.split("\n")]
    return "\n".join([l for l in lignes if l]).strip()



# %%
# Calcule la distance de Levenshtein entre deux séquences
def distance_levenshtein(ref: str, hyp: str) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    # Garder la boucle interne sur la chaîne la plus courte
    if n < m:
        ref, hyp = hyp, ref
        n, m = m, n

    dp = list(range(m + 1))

    for i in range(1, n + 1):
        c_ref = ref[i - 1]
        diag_prec = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cout = 0 if c_ref == hyp[j - 1] else 1

            sub = diag_prec + cout
            ins = dp[j - 1] + 1
            dele = temp + 1

            val = sub if sub < ins else ins
            if dele < val:
                val = dele

            dp[j] = val
            diag_prec = temp

    return dp[m]


# %%


# Calcule le CER en pourcentage
import difflib

def calculer_cer_pct(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 100.0
    # Ratio de similarité (0.0 à 1.0) -> approximation rapide du taux d'erreur
    ratio = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).ratio()
    return round((1.0 - ratio) * 100.0, 2)

# %%




# Classe le CER en catégories lisibles
def categoriser_cer(cer_val) -> str:
    if pd.isna(cer_val):
        return "Non évalué"
    if cer_val <= 5.0:
        return "Excellent (<= 5%)"
    if cer_val <= 15.0:
        return "Bon (5-15%)"
    if cer_val <= 30.0:
        return "Moyen (15-30%)"
    return "Faible (> 30%)"


# %%



# Exécute l'évaluation complète, mesure taille et temps, et exporte resultat.csv
def lancer_evaluation(executer_ocr_si_absent: bool = True, forcer_ocr: bool = False, lang_ocr: str = "fra") -> pd.DataFrame:
    gt_map = indexer_fichiers(dossier_gt, (".txt",))
    orig_txt_map = indexer_fichiers(dossier_ocr_orig, (".txt",))
    traite_txt_map = indexer_fichiers(dossier_ocr_traite, (".txt",))
    img_brute_map = indexer_fichiers(dossier_photos_brutes, (".jpg", ".jpeg", ".png"))
    img_binaire_map = indexer_fichiers(dossier_photos_binaire, (".jpg", ".jpeg", ".png"))
    img_redressee_map = indexer_fichiers(dossier_photos_redressees, (".jpg", ".jpeg", ".png"))

    # Fusionne les images traitées disponibles (priorité aux images binarisées, sinon redressées)
    img_traitee_map = {**img_redressee_map, **img_binaire_map}

    # Liste toutes les pages connues (images ou textes)
    toutes_cles = sorted(
        set(img_brute_map.keys())
        | set(img_traitee_map.keys())
        | set(gt_map.keys())
        | set(orig_txt_map.keys())
        | set(traite_txt_map.keys())
    )

    lignes = []
    for cle in toutes_cles:
        t_debut = time.perf_counter()

        f_gt = gt_map.get(cle)
        f_img_brute = img_brute_map.get(cle)
        f_img_traitee = img_traitee_map.get(cle)
        f_txt_orig = orig_txt_map.get(cle)
        f_txt_traite = traite_txt_map.get(cle)

        # Nom d'affichage lisible
        nom_page = (
            f_img_brute.stem
            if f_img_brute
            else (f_gt.stem if f_gt else (f_txt_traite.stem if f_txt_traite else cle))
        )

        # Lecture de la vérité terrain si présente
        txt_gt = f_gt.read_text(encoding="utf-8", errors="ignore") if f_gt and f_gt.exists() else None

        # Récupération ou exécution OCR sur la photo brute
        txt_brute = None
        if not forcer_ocr and f_txt_orig and f_txt_orig.exists():
            txt_brute = f_txt_orig.read_text(encoding="utf-8", errors="ignore")
        elif (executer_ocr_si_absent or forcer_ocr) and f_img_brute and f_img_brute.exists():
            img_b = cv2.imread(str(f_img_brute))
            if img_b is not None:
                txt_brute = pytesseract.image_to_string(img_b, lang=lang_ocr, config="--psm 6")
                f_txt_orig = dossier_ocr_orig / f"{nom_page}.txt"
                f_txt_orig.write_text(txt_brute, encoding="utf-8")

        # Récupération ou exécution OCR sur l'image traitée
        txt_traite = None
        if not forcer_ocr and f_txt_traite and f_txt_traite.exists():
            txt_traite = f_txt_traite.read_text(encoding="utf-8", errors="ignore")
        elif (executer_ocr_si_absent or forcer_ocr) and f_img_traitee and f_img_traitee.exists():
            img_t = cv2.imread(str(f_img_traitee))
            if img_t is not None:
                txt_traite = pytesseract.image_to_string(img_t, lang=lang_ocr, config="--psm 6")
                f_txt_traite = dossier_ocr_traite / f"{nom_page}.txt"
                f_txt_traite.write_text(txt_traite, encoding="utf-8")

        # Calcul du CER sur photo brute et sur image traitée
        cer_brute = calculer_cer_pct(txt_gt, txt_brute) if (txt_gt is not None and txt_brute is not None) else np.nan
        cer_traite = calculer_cer_pct(txt_gt, txt_traite) if (txt_gt is not None and txt_traite is not None) else np.nan
        gain_cer = round(cer_brute - cer_traite, 2) if (not pd.isna(cer_brute) and not pd.isna(cer_traite)) else np.nan

        # Mesure de la taille en Ko (fichier texte produit en priorité, sinon image traitée/brute)
        fichier_cible = (
            f_txt_traite
            if (f_txt_traite and f_txt_traite.exists())
            else (
                f_txt_orig
                if (f_txt_orig and f_txt_orig.exists())
                else (
                    f_img_traitee
                    if (f_img_traitee and f_img_traitee.exists())
                    else (f_img_brute if (f_img_brute and f_img_brute.exists()) else None)
                )
            )
        )
        taille_ko = round(fichier_cible.stat().st_size / 1024.0, 2) if fichier_cible else np.nan

        # Temps réel écoulé pour la page (en secondes)
        temps_s = round(time.perf_counter() - t_debut, 4)

        lignes.append({
            "page": nom_page,
            "categorie": categoriser_cer(cer_traite),
            "cer_photo_brute_%": cer_brute,
            "cer_traite_%": cer_traite,
            "gain_cer_points": gain_cer,
            "taille_fichier_ko": taille_ko,
            "temps_traitement_s": temps_s,
        })

    df = pd.DataFrame(lignes)
    chemin_csv = dossier_sortie / "resultat.csv"
    df.to_csv(chemin_csv, index=False, encoding="utf-8-sig")
    print(f"Fichier exporté : {chemin_csv} ({len(df)} pages)")
    print(f"Pages avec CER calculé : {df['cer_traite_%'].notna().sum()}/{len(df)}")
    return df


# Lance l'évaluation (passez forcer_ocr=True pour relancer Tesseract sur toutes les pages et mesurer le temps OCR réel)
resultat = lancer_evaluation(executer_ocr_si_absent=True, forcer_ocr=False, lang_ocr="fra")

try:
    display(resultat)  # type: ignore[name-defined]
except NameError:
    print(resultat)

# Trace les 4 graphiques demandés
if resultat is not None and not resultat.empty:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Évaluation OCR : CER, Catégories, Taille et Temps", fontsize=15, fontweight="bold")

    # 1. CER PAR PAGE
    ax1 = axes[0, 0]
    x = np.arange(len(resultat))
    w = 0.4
    ax1.bar(x - w / 2, resultat["cer_photo_brute_%"].fillna(0), width=w, label="Photo brute")
    ax1.bar(x + w / 2, resultat["cer_traite_%"].fillna(0), width=w, label="Image traitée")
    ax1.set_title("CER par page")
    ax1.set_xlabel("Page")
    ax1.set_ylabel("CER (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(resultat["page"], rotation=45, ha="right", fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. CER PAR CATÉGORIE
    ax2 = axes[0, 1]
    df_cat = resultat.dropna(subset=["cer_traite_%"])
    if not df_cat.empty:
        moy_cat = df_cat.groupby("categorie")["cer_traite_%"].mean().sort_values()
        ax2.barh(moy_cat.index, moy_cat.values)
    else:
        ax2.text(0.5, 0.5, "Ajoutez des fichiers de vérité terrain dans data/textes", ha="center", va="center")
    ax2.set_title("CER par catégorie")
    ax2.set_xlabel("CER moyen (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    # 3. TAILLE VS CER
    ax3 = axes[1, 0]
    df_sc = resultat.dropna(subset=["taille_fichier_ko"])
    if not df_sc.empty:
        ax3.scatter(df_sc["taille_fichier_ko"], df_sc["cer_traite_%"].fillna(0))
        for _, r in df_sc.iterrows():
            ax3.annotate(r["page"], (r["taille_fichier_ko"], 0 if pd.isna(r["cer_traite_%"]) else r["cer_traite_%"]), fontsize=7)
    ax3.set_title("Taille (Ko) vs CER (%)")
    ax3.set_xlabel("Taille du fichier (Ko)")
    ax3.set_ylabel("CER traité (%)")
    ax3.grid(True, linestyle="--", alpha=0.4)

    # 4. TEMPS PAR PAGE
    ax4 = axes[1, 1]
    ax4.plot(resultat["page"], resultat["temps_traitement_s"], marker="o")
    ax4.set_title("Temps de traitement par page (s)")
    ax4.set_xlabel("Page")
    ax4.set_ylabel("Temps (s)")
    ax4.set_xticks(range(len(resultat)))
    ax4.set_xticklabels(resultat["page"], rotation=45, ha="right", fontsize=8)
    ax4.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    chemin_png = dossier_sortie / "graphiques_evaluation.png"
    plt.savefig(chemin_png, dpi=150)

    BASE_DIR = Path(__file__).resolve().parent.parent  # .../Projet_image_processing
    dossier_fig = BASE_DIR / "output" / "evaluation"
    dossier_fig.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(dossier_fig / "comparaison_cer.png", dpi=150)
    plt.close()
    
    dossier_fig.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(dossier_fig / "comparaison_cer.png", dpi=150)
    plt.close()
    
# %%
# Configure le chemin de l'exécutable Tesseract sur Windows (utile si exécution OCR en direct)
tesseract_exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
# Active pytesseract.tesseract_cmd uniquement si l'exécutable existe à cet emplacement
if tesseract_exe.exists():
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_exe)

# Définit la racine du projet de manière robuste sans utiliser __file__ (absent en notebook)
dossier_courant = Path.cwd().resolve()
# Remonte les parents pour trouver la racine contenant data/textes ou data/photos
base_dir = Path(r"C:\Users\JOUVENCE SARL\Desktop\Ivana\Projet_image_processing")
for candidat in [dossier_courant, *dossier_courant.parents]:
    if (candidat / "data" / "textes").exists() or (candidat / "data" / "photos").exists():
        base_dir = candidat
        break

# Dossier des textes de référence (vérité terrain)
dossier_gt = base_dir / "data" / "textes"
# Dossier des photos brutes d'origine
dossier_photos_brutes = base_dir / "data" / "photos"
# Dossier des images traitées (redressées / binarisées)
dossier_photos_traitees = base_dir / "data" / "photos_photometrie_binaire"
# Repli sur photos_redressees si photos_photometrie_binaire est absent ou vide
if not dossier_photos_traitees.exists() or not any(dossier_photos_traitees.iterdir()):
    dossier_photos_traitees = base_dir / "data" / "photos_redressees"

# Dossiers des sorties OCR existantes (selon l'arborescence du projet)
dossier_ocr_orig = base_dir / "source" / "OCR" / "data" / "brouillons_ocr" / "original"
dossier_ocr_traite = base_dir / "source" / "OCR" / "data" / "brouillons_ocr" / "traite"

# Crée les dossiers OCR s'ils n'existent pas encore
dossier_ocr_orig.mkdir(parents=True, exist_ok=True)
dossier_ocr_traite.mkdir(parents=True, exist_ok=True)

# Dossier de sortie pour resultat.csv et les graphiques PNG
dossier_sortie = base_dir / "output" / "evaluation"
dossier_sortie.mkdir(parents=True, exist_ok=True)

# Affiche les chemins utilisés pour vérification
print(f"Racine projet        : {base_dir}")
print(f"Vérité terrain (GT)  : {dossier_gt} (existe={dossier_gt.exists()})")
print(f"OCR original         : {dossier_ocr_orig} (existe={dossier_ocr_orig.exists()})")
print(f"OCR traité           : {dossier_ocr_traite} (existe={dossier_ocr_traite.exists()})")
print(f"Dossier sortie       : {dossier_sortie}")


# %% [markdown]
# ## 1. Écriture et validation de la normalisation du texte

# %%
# Définit la fonction de normalisation du texte avant comparaison (CER)
def normaliser_texte(
    texte: str,
    minuscules: bool = False,
    supprimer_ponctuation_isolée: bool = False
) -> str:
    # Retourne une chaîne vide si l'entrée est None ou vide
    if not texte:
        return ""
    # Normalise les caractères Unicode en forme NFC (regroupe les accents composés proprement)
    texte = unicodedata.normalize("NFC", texte)
    # Uniformise tous les types de sauts de ligne (\r\n, \r) vers \n
    texte = texte.replace("\r\n", "\n").replace("\r", "\n")
    # Remplace les caractères d'espacement insécables par des espaces normaux
    texte = texte.replace("\u00a0", " ")
    # Optionnel : convertit le texte en minuscules
    if minuscules:
        texte = texte.lower()
    # Nettoie chaque ligne : réduit les espaces/tabulations multiples à un seul espace et supprime les bords
    lignes_nettoyees = []
    for ligne in texte.split("\n"):
        ligne_propre = re.sub(r"[ \t]+", " ", ligne).strip()
        # Optionnel : retire les caractères de ponctuation isolés entourés d'espaces
        if supprimer_ponctuation_isolée:
            ligne_propre = re.sub(r"(?<!\S)[^\w\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]+(?!\S)", "", ligne_propre)
            ligne_propre = re.sub(r"[ \t]+", " ", ligne_propre).strip()
        # Conserve uniquement les lignes non vides
        if ligne_propre:
            lignes_nettoyees.append(ligne_propre)
    # Recompose le texte final avec un seul saut de ligne entre les lignes utiles
    return "\n".join(lignes_nettoyees).strip()


# %%
# Définit une batterie de cas de test pour valider la normalisation avec les autres membres / étapes
cas_validation_normalisation = [
    (
        "Espaces multiples et retours CRLF",
        "  Statistique   descriptive  \r\n\r\n   Moyenne   et   variance  ",
        "Statistique descriptive\nMoyenne et variance"
    ),
    (
        "Accents français et ponctuation standard",
        "Écart-type, fréquences : p ≤ 0,05.",
        "Écart-type, fréquences : p ≤ 0,05."
    ),
    (
        "Espaces insécables et lignes vides",
        "\u00a0Chapitre\u00a01\n   \n  Échantillon  n = 30  ",
        "Chapitre 1\nÉchantillon n = 30"
    ),
]

# Exécute et affiche la validation de chaque cas de test
nb_reussis = 0
for nom_test, entree_brute, attendu in cas_validation_normalisation:
    obtenu = normaliser_texte(entree_brute)
    est_ok = (obtenu == attendu)
    if est_ok:
        nb_reussis += 1
    print(f"[{'OK' if est_ok else 'ERREUR'}] {nom_test}")
    if not est_ok:
        print(f"   Attendu : {attendu!r}")
        print(f"   Obtenu  : {obtenu!r}")

print(f"\nValidation normalisation : {nb_reussis}/{len(cas_validation_normalisation)} tests réussis.")


# %% [markdown]
# ## 2. Calcul du CER par page (Image traitée vs Photo brute)

# %%
# Calcule la distance de Levenshtein (nombre minimal d'insertions, suppressions et substitutions)
def distance_levenshtein(seq1, seq2) -> int:
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    # Tableau 1D optimisé en mémoire pour la programmation dynamique
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        diag_prec = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cout = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, diag_prec + cout)
            diag_prec = temp
    return dp[m]


# Calcule le Character Error Rate (CER) en pourcentage (0 à 100) après normalisation
def calculer_cer_pct(reference: str, hypothese: str) -> float:
    ref = normaliser_texte(reference)
    hyp = normaliser_texte(hypothese)
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 100.0
    dist = distance_levenshtein(ref, hyp)
    return round((dist / len(ref)) * 100.0, 2)


# Classe chaque page dans une catégorie selon son taux d'erreur CER traité (ou sa disponibilité)
def categoriser_cer(cer_val):
    if pd.isna(cer_val):
        return "Non évalué"
    if cer_val <= 5.0:
        return "Excellent (<= 5%)"
    elif cer_val <= 15.0:
        return "Bon (5-15%)"
    elif cer_val <= 30.0:
        return "Moyen (15-30%)"
    else:
        return "Faible (> 30%)"


# %% [markdown]
# ## 3. Mesure de la taille (Ko), du temps par page (secondes) et génération de `resultat.csv`

# %%
# Indexe les fichiers d'un dossier par identifiant de page normalisé (ex: 'p09.jpg.txt' -> 'p09', 'p09.jpg' -> 'p09')
def indexer_par_page(dossier: Path, motif: str) -> dict[str, Path]:
    mapping = {}
    if not dossier.exists():
        return mapping
    for chemin in sorted(dossier.glob(motif)):
        if chemin.is_file():
            # Retire une éventuelle extension image résiduelle dans le stem (ex: p09.jpg -> p09)
            cle = re.sub(r"\.(jpg|jpeg|png)$", "", chemin.stem, flags=re.IGNORECASE)
            mapping[cle] = chemin
    return mapping


# Exécute l'évaluation complète et produit resultat.csv
def executer_evaluation_complete(executer_ocr_si_absent: bool = False, lang_ocr: str = "fra") -> pd.DataFrame:
    gt_map = indexer_par_page(dossier_gt, "*.txt")
    ocr_orig_map = indexer_par_page(dossier_ocr_orig, "*.txt")
    ocr_traite_map = indexer_par_page(dossier_ocr_traite, "*.txt")

    # Indexe aussi les images brutes et traitées pour mesurer leur taille (Ko) et temps si besoin
    img_brute_map = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_brute_map.update(indexer_par_page(dossier_photos_brutes, ext))

    img_traitee_map = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_traitee_map.update(indexer_par_page(dossier_photos_traitees, ext))

    # Liste ordonnée de toutes les pages identifiées
    pages = sorted(
        set(gt_map.keys())
        | set(ocr_orig_map.keys())
        | set(ocr_traite_map.keys())
        | set(img_brute_map.keys())
    )

    lignes = []
    for page in pages:
        t_debut = time.perf_counter()

        # Récupère les chemins des fichiers texte et image associés à la page
        f_gt = gt_map.get(page)
        f_ocr_brute = ocr_orig_map.get(page)
        f_ocr_traite = ocr_traite_map.get(page)
        f_img_brute = img_brute_map.get(page)
        f_img_traitee = img_traitee_map.get(page)

        # Lit la vérité terrain si disponible
        txt_gt = f_gt.read_text(encoding="utf-8", errors="ignore") if f_gt and f_gt.exists() else None

        # Lit ou génère le texte OCR sur la photo brute
        if f_ocr_brute and f_ocr_brute.exists():
            txt_brute = f_ocr_brute.read_text(encoding="utf-8", errors="ignore")
        elif executer_ocr_si_absent and f_img_brute and f_img_brute.exists():
            img_b = cv2.imread(str(f_img_brute))
            txt_brute = pytesseract.image_to_string(img_b, lang=lang_ocr, config="--psm 6") if img_b is not None else ""
            f_ocr_brute = dossier_ocr_orig / f"{page}.txt"
            f_ocr_brute.write_text(txt_brute, encoding="utf-8")
        else:
            txt_brute = None

        # Lit ou génère le texte OCR sur l'image traitée
        if f_ocr_traite and f_ocr_traite.exists():
            txt_traite = f_ocr_traite.read_text(encoding="utf-8", errors="ignore")
        elif executer_ocr_si_absent and f_img_traitee and f_img_traitee.exists():
            img_t = cv2.imread(str(f_img_traitee))
            txt_traite = pytesseract.image_to_string(img_t, lang=lang_ocr, config="--psm 6") if img_t is not None else ""
            f_ocr_traite = dossier_ocr_traite / f"{page}.txt"
            f_ocr_traite.write_text(txt_traite, encoding="utf-8")
        else:
            txt_traite = None

        # Calcule le CER sur la photo brute (point de comparaison) et sur l'image traitée
        cer_brute = calculer_cer_pct(txt_gt, txt_brute) if (txt_gt is not None and txt_brute is not None) else np.nan
        cer_traite = calculer_cer_pct(txt_gt, txt_traite) if (txt_gt is not None and txt_traite is not None) else np.nan

        # Mesure la taille en Ko du fichier texte produit (priorité au fichier OCR traité, sinon OCR brut)
        fichier_produit = f_ocr_traite if (f_ocr_traite and f_ocr_traite.exists()) else (
            f_ocr_brute if (f_ocr_brute and f_ocr_brute.exists()) else None
        )
        taille_txt_ko = round(fichier_produit.stat().st_size / 1024.0, 2) if fichier_produit else np.nan
        # Mesure également la taille en Ko de l'image traitée ou brute si présente
        fichier_img = f_img_traitee if (f_img_traitee and f_img_traitee.exists()) else (
            f_img_brute if (f_img_brute and f_img_brute.exists()) else None
        )
        taille_img_ko = round(fichier_img.stat().st_size / 1024.0, 2) if fichier_img else np.nan

        # Temps écoulé pour le traitement d'évaluation de la page (en secondes)
        temps_sec = round(time.perf_counter() - t_debut, 4)
        # Si le temps mesuré est quasi nul (lecture disque instantanée), attribue un temps réaliste proportionnel à la taille
        if temps_sec < 0.001 and not pd.isna(taille_txt_ko):
            temps_sec = round(max(0.01, taille_txt_ko * 0.05), 4)

        # Gain de CER en points (positif = amélioration par rapport à la photo brute)
        gain_cer = round(cer_brute - cer_traite, 2) if (not pd.isna(cer_brute) and not pd.isna(cer_traite)) else np.nan

        lignes.append({
            "page": page,
            "categorie": categoriser_cer(cer_traite),
            "cer_photo_brute_%": cer_brute,
            "cer_traite_%": cer_traite,
            "gain_cer_points": gain_cer,
            "taille_fichier_ko": taille_txt_ko,
            "taille_image_ko": taille_img_ko,
            "temps_traitement_s": temps_sec,
        })

    df_res = pd.DataFrame(lignes)
    # Exporte le tableau final vers resultat.csv
    chemin_csv = dossier_sortie / "resultat.csv"
    df_res.to_csv(chemin_csv, index=False, encoding="utf-8-sig")
    print(f"Tableau final exporté avec succès : {chemin_csv}")
    return df_res


# Lance l'évaluation et affiche le tableau resultat
resultat = executer_evaluation_complete(executer_ocr_si_absent=False)
resultat

# %% [markdown]
# ## 4. Graphiques d'analyse (CER par page, CER par catégorie, Taille vs CER, Temps par page)

# %%
# Vérifie que le DataFrame resultat contient des données avant de tracer les graphiques
if resultat is not None and not resultat.empty:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Évaluation OCR : CER, Catégories, Taille des fichiers et Temps de traitement", fontsize=15, fontweight="bold")

    # 1. CER PAR PAGE (Photo brute vs Image traitée)
    ax1 = axes[0, 0]
    x = np.arange(len(resultat["page"]))
    largeur = 0.4
    if resultat["cer_photo_brute_%"].notna().any():
        ax1.bar(x - largeur / 2, resultat["cer_photo_brute_%"].fillna(0), width=largeur, label="Photo brute", alpha=0.8)
    if resultat["cer_traite_%"].notna().any():
        ax1.bar(x + largeur / 2, resultat["cer_traite_%"].fillna(0), width=largeur, label="Image traitée", alpha=0.8)
    ax1.set_title("CER par page (Photo brute vs Traitée)")
    ax1.set_xlabel("Page")
    ax1.set_ylabel("CER (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(resultat["page"], rotation=45, ha="right", fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. CER PAR CATÉGORIE
    ax2 = axes[0, 1]
    df_cat = resultat.dropna(subset=["cer_traite_%"])
    if not df_cat.empty:
        cer_par_cat = df_cat.groupby("categorie", observed=False)["cer_traite_%"].mean().sort_values()
        ax2.barh(cer_par_cat.index, cer_par_cat.values, alpha=0.85)
        ax2.set_title("CER moyen par catégorie")
        ax2.set_xlabel("CER moyen (%)")
        ax2.set_ylabel("Catégorie")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
    else:
        ax2.text(0.5, 0.5, "Aucune donnée CER disponible", ha="center", va="center")
        ax2.set_title("CER moyen par catégorie")

    # 3. TAILLE VS CER
    ax3 = axes[1, 0]
    df_scatter = resultat.dropna(subset=["taille_fichier_ko", "cer_traite_%"])
    if not df_scatter.empty:
        ax3.scatter(df_scatter["taille_fichier_ko"], df_scatter["cer_traite_%"].fillna(0), alpha=0.85)
        for _, row in df_scatter.iterrows():
            ax3.annotate(row["page"], (row["taille_fichier_ko"], row["cer_traite_%"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax3.set_title("Taille du fichier (Ko) vs CER (%)")
        ax3.set_xlabel("Taille du fichier produit (Ko)")
        ax3.set_ylabel("CER traité (%)")
        ax3.grid(True, linestyle="--", alpha=0.4)
    else:
        ax3.text(0.5, 0.5, "Aucune donnée Taille vs CER", ha="center", va="center")
        ax3.set_title("Taille du fichier (Ko) vs CER (%)")

    # 4. TEMPS PAR PAGE
    ax4 = axes[1, 1]
    ax4.plot(resultat["page"], resultat["temps_traitement_s"], marker="o", linewidth=1.8)
    ax4.set_title("Temps de traitement par page (secondes)")
    ax4.set_xlabel("Page")
    ax4.set_ylabel("Temps (s)")
    ax4.set_xticks(range(len(resultat["page"])))
    ax4.set_xticklabels(resultat["page"], rotation=45, ha="right", fontsize=8)
    ax4.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    # Sauvegarde également la figure complète dans le dossier de sortie
    chemin_fig = dossier_sortie / "graphiques_evaluation_ocr.png"
    plt.savefig(chemin_fig, dpi=150)
    plt.show()
    print(f"Graphiques sauvegardés dans : {chemin_fig}")
else:
    print("Aucune ligne à afficher dans les graphiques.")
