# Projet Image Processing & OCR

## Présentation du projet

Ce projet a pour objectif de **numériser et transformer des photographies de pages imprimées ou manuscrites en texte exploitable**, tout en **mesurant la qualité de la reconnaissance optique de caractères (OCR)** avant et après traitement d'image.

Dans la pratique, photographier des pages avec un appareil photo ou un téléphone pose plusieurs défis :
- **Déformations géométriques** : angle de prise de vue incliné, perspective, rotation de la page ou cadrage imparfait.
- **Défauts photométriques** : éclairage irrégulier, ombres, contraste faible ou fond gris/texturé qui gênent la lecture automatique.
- **Limites de l'OCR brut** : un passage direct à Tesseract sur une photo brute produit souvent des erreurs de caractères, des sauts de lignes ou des caractères parasites.

Ce projet propose une approche structurée en plusieurs étapes pour **nettoyer et normaliser les images**, **extraire le texte en français avec Tesseract**, puis **évaluer objectivement l'impact des traitements** grâce au **CER (*Character Error Rate* — taux d'erreur sur les caractères)**.

---

## Objectifs principaux

1. **Corriger la géométrie des pages** : repérer le contour de la feuille, redresser la perspective et remettre la page à l'endroit lorsque c'est possible.
2. **Améliorer la qualité visuelle (photométrie / binarisation)** : préparer l'image afin de faire ressortir le texte du fond.
3. **Extraire le texte par OCR** : produire des brouillons texte à partir des images originales et des images traitées.
4. **Évaluer la fiabilité de l'extraction** : comparer les résultats OCR aux textes de référence et exporter un tableau de suivi (`resultat.csv`) incluant le CER.

---

## Démarche et organisation

Le projet sépare clairement les données, les sorties et le code source :

```text
Projet_image_processing/
├── data/
│   ├── photos/                      # Images brutes de départ (.jpg, .jpeg, .png)
│   ├── photos_redressees/           # Pages redressées géométriquement et orientées
│   ├── debug_contours/              # Images de vérification montrant les contours détectés
│   ├── photos_photometrie_binaire/  # Images après traitement photométrique / binarisation
│   └── brouillons_ocr/
│       ├── original/                # Textes extraits sur les images d'origine
│       └── traite/                  # Textes extraits sur les images traitées
├── output/
│   └── evaluation/
│       └── resultat.csv             # Synthèse d'évaluation et scores CER
├── source/
│   ├── geometrie.py                 # Détection du quadrilatère, homographie et orientation
│   ├── OCR/
│   │   └── ocr_original.py          # Extraction de texte via Tesseract (langue française)
│   ├── evaluation1.py               # Calcul des métriques d'évaluation et export CSV
│   └── main.py                      # Point d'entrée principal du projet
└── README.md