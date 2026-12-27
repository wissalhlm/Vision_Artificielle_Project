# Détection et comptage de noyaux cellulaires

Ce projet détecte, sépare, compte et mesure les **noyaux cellulaires** dans des images de microscopie,
avec des techniques classiques de vision par ordinateur (OpenCV, scikit-image), sans apprentissage profond.
Les résultats sont évalués avec les masques annotés du dataset **BBBC038** (Data Science Bowl 2018).

![Interface de l'application](docs/interface.png)

## Fonctionnalités

- Détection automatique, sur fond sombre (fluorescence) comme sur fond clair.
- Séparation des noyaux qui se touchent par watershed.
- Numérotation, comptage et mesures de chaque noyau : surface, diamètre, circularité.
- Interface web Streamlit : import d'une image, comparaison avant / après, étapes du traitement,
  téléchargement de l'image annotée.
- Évaluation automatique sur un dossier entier (F1, score DSB, erreur de comptage, etc.).

## Installation

Python 3.11 ou plus récent est nécessaire.

```bash
git clone https://github.com/wissalhlm/Vision_Artificielle_Project.git
cd Vision_Artificielle_Project
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Utilisation

### Interface

```bash
streamlit run app.py
```

Déposez une image (PNG, JPG, BMP ou TIFF), puis cliquez sur « Lancer la détection ».
Pour un premier essai, prenez une image dans `dataset/bbbc038_samples/<id>/images/`.

### Évaluation

```bash
python run_pipeline.py --sortie results/essai            # 4 échantillons fournis
python run_pipeline.py --dataset dataset/stage1_train    # dataset complet, environ 1 minute
```

Sans `--sortie`, les fichiers sont écrits dans `results/` et remplacent ceux du dataset complet.

| Fichier produit | Contenu |
|---|---|
| `metriques.csv` | une ligne par image |
| `resume_metriques.csv` | moyennes et totaux sur toutes les images |
| `resume_par_type.csv` | moyennes par type d'image |
| `apercus/` | contraste, masque, détection et vérité terrain côte à côte |

### Étapes séparées et notebooks

```bash
python src/preprocessing.py      # results/binaire_otsu.png
python src/morphology.py         # results/masque_morphologie.png
python src/detection.py          # results/noyaux_detectes.png
python src/evaluation.py         # métriques des 4 échantillons
jupyter notebook                 # notebooks/ : 1, 2, puis 3
```

Le notebook 3 utilise le dataset complet. Pour l'exécuter avec les 4 échantillons, remplacez `stage1_train`
par `bbbc038_samples` dans sa première cellule de code.

## Méthode

```text
image → prétraitement → morphologie → watershed → comptage et mesures
```

1. **Prétraitement** (`src/preprocessing.py`) : niveaux de gris, étirement du contraste, inversion si le fond
   est clair, flou gaussien 3×3, puis seuillage d'Otsu. Sur fond clair, les noyaux sont d'abord rehaussés
   par rapport au cytoplasme, et Otsu est appliqué seulement à l'intérieur des cellules.
2. **Morphologie** (`src/morphology.py`) : ouverture, remplissage des trous, suppression des objets de moins
   de 15 px. La carte de distance donne ensuite un marqueur par noyau.
3. **Détection** (`src/detection.py`) : watershed guidé par les marqueurs, filtrage par surface et par forme,
   comptage, mesures et dessin des contours numérotés.
4. **Évaluation** (`src/evaluation.py`) : comparaison avec la vérité terrain. Un noyau est correct si son IoU
   avec un noyau réel dépasse 0,5.

## Résultats

Résultats sur les **670 images** de `stage1_train` (29 461 noyaux annotés), avec les réglages par défaut.
Ce sont des moyennes par image :

| Type d'image | Images | Précision | Rappel | F1 | Score DSB | Erreur de comptage |
|---|---:|---:|---:|---:|---:|---:|
| Fluorescence | 546 | 0,86 | 0,81 | **0,83** | 0,51 | 7,0 noyaux |
| Fond clair (gris) | 16 | 0,69 | 0,47 | 0,55 | 0,25 | 31,4 noyaux |
| Couleur (H&E) | 108 | 0,11 | 0,08 | 0,09 | 0,01 | 21,4 noyaux |
| **Toutes** | **670** | **0,73** | **0,68** | **0,70** | **0,42** | **9,9 noyaux** |

- **Score DSB** : métrique de la compétition, moyenne de TP / (TP + FP + FN) pour des seuils d'IoU de 0,50 à 0,95.
- **Apport du watershed** : sur les images de fluorescence, l'erreur de comptage passe de 11,6 à 7,0 noyaux
  par image, et le F1 de 0,78 à 0,83.

![Noyaux détectés et numérotés](results/noyaux_detectes.png)

### Limites

- Les images colorées H&E ne sont pas traitées correctement : le seuillage en niveaux de gris ne suffit pas
  pour isoler les noyaux.
- Les noyaux peu lumineux peuvent être manqués, et les amas très denses restent parfois fusionnés.
- Les réglages ont été choisis sur le même dataset que celui de l'évaluation, sans jeu de test séparé.

Pistes d'amélioration : déconvolution de couleur pour les images H&E, seuillage adaptatif, réglages adaptés à la
taille des noyaux, comparaison avec un modèle d'apprentissage profond.

## Dataset

[BBBC038v1](https://bbbc.broadinstitute.org/BBBC038), Broad Bioimage Benchmark Collection, licence CC0.
Chaque image est fournie avec un masque binaire par noyau :

```text
<id>/
├── images/<id>.png
└── masks/<id_masque>.png
```

- `dataset/bbbc038_samples/` contient 4 images de fluorescence avec leurs masques, pour tester sans téléchargement.
  Elles viennent du sous-ensemble redistribué par le projet StarDist.
- **Dataset complet** : téléchargez
  [`stage1_train.zip`](https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip) et décompressez-le dans
  `dataset/stage1_train/`. Ce dossier est ignoré par Git.

Référence : Caicedo et al., *Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl*,
Nature Methods 16, 1247-1253 (2019).

## Structure du projet

```text
├── app.py                  interface Streamlit
├── run_pipeline.py         détection et évaluation sur un dossier entier
├── src/
│   ├── preprocessing.py
│   ├── morphology.py
│   ├── detection.py
│   └── evaluation.py
├── notebooks/              un notebook par partie
├── dataset/                échantillons fournis
├── results/                résultats sur le dataset complet et images d'exemple
├── docs/                   capture de l'interface
├── assets/, .streamlit/    images et thème de l'interface
├── GUIDE_EQUIPE.md         guide de travail de l'équipe
└── requirements.txt
```

## Équipe

| Partie | Responsable | Notebook |
|---|---|---|
| Prétraitement | **Wissal** | `1_Pretraitement_Wissal.ipynb` |
| Morphologie | **Hajar** | `2_Morphologie_Hajar.ipynb` |
| Détection, comptage et évaluation | **Samia** | `3_Detection_Evaluation_Samia.ipynb` |
