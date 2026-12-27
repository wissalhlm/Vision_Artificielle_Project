"""Partie 3 : évaluation de la détection contre la vérité terrain BBBC038.

Le dataset fournit un masque binaire par noyau (<id>/masks/*.png). On les
fusionne en une image d'étiquettes, puis on compare avec la prédiction :

    - erreur de comptage : |noyaux prédits - noyaux réels|, et comptage exact (0 ou 1) ;
    - précision, rappel et F1 à IoU >= 0,5 (un noyau réel et un noyau prédit
      sont appariés si leur intersection sur union dépasse le seuil) ;
    - score officiel du Data Science Bowl 2018 : moyenne, pour des seuils
      d'IoU de 0,50 à 0,95 (pas de 0,05), de TP / (TP + FP + FN) ;
    - IoU et Dice au niveau pixel (masque binaire noyaux / fond) ;
    - sur-segmentation : noyaux réels coupés en plusieurs objets prédits ;
    - sous-segmentation : objets prédits qui fusionnent plusieurs noyaux réels.
"""
from pathlib import Path

import cv2
import numpy as np

SEUILS_DSB = np.arange(0.5, 1.0, 0.05)


def charger_verite_terrain(echantillon):
    """Image d'étiquettes (0 = fond, k = k-ième noyau) à partir de <id>/masks/.

    Accepte soit un PNG binaire par noyau (format Kaggle), soit un seul
    fichier d'étiquettes (TIFF) dans le dossier masks.
    """
    fichiers = sorted(p for p in (Path(echantillon) / "masks").iterdir()
                      if p.suffix.lower() in (".png", ".tif", ".tiff"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun masque dans {echantillon}/masks")
    if len(fichiers) == 1 and fichiers[0].suffix.lower() in (".tif", ".tiff"):
        return cv2.imread(str(fichiers[0]), cv2.IMREAD_UNCHANGED).astype(np.int32)
    etiquettes = None
    for k, f in enumerate(fichiers, start=1):
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if etiquettes is None:
            etiquettes = np.zeros(m.shape, np.int32)
        etiquettes[m > 0] = k
    return etiquettes


def matrice_iou(verite, prediction):
    """Matrice IoU (nb noyaux réels x nb noyaux prédits), sans le fond."""
    # Histogramme 2D des paires d'étiquettes = intersections
    inter = matrice_intersections(verite, prediction)
    aire_v = inter.sum(axis=1, keepdims=True)
    aire_p = inter.sum(axis=0, keepdims=True)
    union = aire_v + aire_p - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou[1:, 1:]


def matrice_intersections(verite, prediction):
    """Nombre de pixels communs (nb réels + 1) x (nb prédits + 1), fond compris."""
    n_v, n_p = int(verite.max()), int(prediction.max())
    return np.histogram2d(verite.ravel(), prediction.ravel(),
                          bins=(n_v + 1, n_p + 1),
                          range=((0, n_v + 1), (0, n_p + 1)))[0]


def iou_dice_pixels(verite, prediction):
    """IoU et Dice entre les masques binaires (tous noyaux confondus)."""
    v, p = verite > 0, prediction > 0
    inter = np.logical_and(v, p).sum()
    union = np.logical_or(v, p).sum()
    total = v.sum() + p.sum()
    return (inter / union if union else 1.0), (2 * inter / total if total else 1.0)


def erreurs_segmentation(verite, prediction, recouvrement=0.5):
    """(sur-segmentés, sous-segmentés).

    Sur-segmentation : un noyau réel contient au moins 2 objets prédits dont
    chacun a plus de `recouvrement` de sa surface dans ce noyau.
    Sous-segmentation : un objet prédit contient au moins 2 noyaux réels dont
    chacun a plus de `recouvrement` de sa surface dans cet objet.
    """
    inter = matrice_intersections(verite, prediction)[1:, 1:]
    if inter.size == 0:
        return 0, 0
    aire_v = np.bincount(verite.ravel(), minlength=inter.shape[0] + 1)[1:, None]
    aire_p = np.bincount(prediction.ravel(), minlength=inter.shape[1] + 1)[None, 1:]
    part_de_p = inter / np.maximum(aire_p, 1)  # part de chaque objet prédit dans chaque réel
    part_de_v = inter / np.maximum(aire_v, 1)  # part de chaque réel dans chaque objet prédit
    sur = int(np.sum((part_de_p > recouvrement).sum(axis=1) >= 2))
    sous = int(np.sum((part_de_v > recouvrement).sum(axis=0) >= 2))
    return sur, sous


def compter_correspondances(iou, seuil):
    """(TP, FP, FN) au seuil donné. Pour seuil >= 0,5 un appariement est unique."""
    n_v, n_p = iou.shape
    tp = int(np.sum(np.any(iou > seuil, axis=1))) if n_p else 0
    return tp, n_p - tp, n_v - tp


def evaluer(verite, prediction):
    """Toutes les métriques pour une image. Retourne un dictionnaire."""
    iou = matrice_iou(verite, prediction)
    n_v, n_p = iou.shape
    tp, fp, fn = compter_correspondances(iou, 0.5)
    precision = tp / n_p if n_p else 0.0
    rappel = tp / n_v if n_v else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    scores = []
    for s in SEUILS_DSB:
        t, p, n = compter_correspondances(iou, s)
        scores.append(t / (t + p + n) if t + p + n else 1.0)
    iou_moyen = float(iou.max(axis=1).mean()) if n_v and n_p else 0.0
    iou_px, dice_px = iou_dice_pixels(verite, prediction)
    sur, sous = erreurs_segmentation(verite, prediction)
    return {"noyaux_reels": n_v, "noyaux_predits": n_p, "erreur_comptage": abs(n_p - n_v),
            "comptage_exact": int(n_p == n_v),
            "erreur_signee": n_p - n_v,
            "erreur_relative": round(abs(n_p - n_v) / n_v, 3) if n_v else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "precision": round(precision, 3),
            "rappel": round(rappel, 3), "F1": round(f1, 3),
            "iou_moyen": round(iou_moyen, 3),
            "iou_pixel": round(float(iou_px), 3), "dice_pixel": round(float(dice_px), 3),
            "score_dsb_50": round(scores[0], 3), "score_dsb_75": round(scores[5], 3),
            "score_dsb": round(float(np.mean(scores)), 3),
            "sur_segmentes": sur, "sous_segmentes": sous}


if __name__ == "__main__":
    import sys

    from detection import detecter_noyaux
    from preprocessing import charger_image, chemin_image, lister_echantillons

    racine = Path(__file__).resolve().parent.parent
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else racine / "dataset" / "bbbc038_samples"
    for echantillon in lister_echantillons(dossier):
        res = detecter_noyaux(charger_image(chemin_image(echantillon)))
        m = evaluer(charger_verite_terrain(echantillon), res["etiquettes"])
        print(echantillon.name[:12], m)
