"""Lance le pipeline complet sur un dossier BBBC038 et évalue chaque image.

Exemples (depuis la racine du projet) :

    python run_pipeline.py --sortie results/essai            # 4 échantillons fournis
    python run_pipeline.py --dataset dataset/stage1_train    # dataset complet (670 images)

Sorties :
    results/metriques.csv        une ligne de métriques par image
    results/resume_metriques.csv moyennes sur toutes les images (pour le rapport)
    results/resume_par_type.csv  moyennes par type d'image (fluorescence, fond clair, couleur)
    results/apercus/<id>.png     original | binaire | détection | vérité terrain
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

from detection import dessiner_resultat, detecter_noyaux  # noqa: E402
from evaluation import charger_verite_terrain, evaluer  # noqa: E402
from preprocessing import charger_image, chemin_image, lister_echantillons, type_image  # noqa: E402


def apercu(res, verite):
    """Bandeau de 4 images : contraste, binaire, détection, vérité terrain."""
    base = cv2.cvtColor(res["contraste"], cv2.COLOR_GRAY2BGR)
    binaire = cv2.cvtColor(res["masque"], cv2.COLOR_GRAY2BGR)
    detection = dessiner_resultat(base, res["etiquettes"], taille_min=0)
    reel = dessiner_resultat(base, verite, couleur=(255, 0, 255), numeroter=False, titre="Reels",
                             taille_min=0)
    return np.hstack([base, binaire, detection, reel])


def resumer(table):
    """Tableau (metrique, valeur) : moyennes par image + totaux sur toutes les images."""
    tp, fp, fn = table["TP"].sum(), table["FP"].sum(), table["FN"].sum()
    p_glob, r_glob = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1_glob = 2 * p_glob * r_glob / (p_glob + r_glob) if p_glob + r_glob else 0.0
    lignes = [
        ("Images évaluées", int(len(table))),
        ("Noyaux réels (total)", int(table["noyaux_reels"].sum())),
        ("Noyaux prédits (total)", int(table["noyaux_predits"].sum())),
        ("MAE comptage (noyaux)", table["erreur_comptage"].mean()),
        ("Erreur relative moyenne de comptage", table["erreur_relative"].mean()),
        ("Comptage exact (part des images)", table["comptage_exact"].mean()),
        ("Biais de comptage (prédits - réels)", table["erreur_signee"].mean()),
        ("IoU pixel moyen", table["iou_pixel"].mean()),
        ("Dice pixel moyen", table["dice_pixel"].mean()),
        ("Précision moyenne (IoU>0,5)", table["precision"].mean()),
        ("Rappel moyen (IoU>0,5)", table["rappel"].mean()),
        ("F1 moyen (IoU>0,5)", table["F1"].mean()),
        ("Précision globale (IoU>0,5, tous noyaux)", p_glob),
        ("Rappel global (IoU>0,5, tous noyaux)", r_glob),
        ("F1 global (IoU>0,5, tous noyaux)", f1_glob),
        ("IoU moyen des noyaux réels", table["iou_moyen"].mean()),
        ("Score DSB à IoU 0,50", table["score_dsb_50"].mean()),
        ("Score DSB à IoU 0,75", table["score_dsb_75"].mean()),
        ("Score DSB / mAP (IoU 0,50 à 0,95)", table["score_dsb"].mean()),
        ("Noyaux sur-segmentés (total)", int(table["sur_segmentes"].sum())),
        ("Objets sous-segmentés (total)", int(table["sous_segmentes"].sum())),
    ]
    return pd.DataFrame([(m, v if isinstance(v, int) else round(float(v), 3)) for m, v in lignes],
                        columns=["metrique", "valeur"], dtype=object)


def resumer_par_type(table):
    """Moyennes par image pour chaque type d'image."""
    colonnes = ["erreur_comptage", "precision", "rappel", "F1", "score_dsb"]
    groupes = table.groupby("type")
    resume = groupes[colonnes].mean().round(3)
    resume.insert(0, "images", groupes.size())
    return resume.sort_values("images", ascending=False).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=RACINE / "dataset" / "bbbc038_samples", type=Path)
    parser.add_argument("--limite", type=int, default=None, help="nombre max d'images")
    parser.add_argument("--sortie", default=RACINE / "results", type=Path)
    parser.add_argument("--sans-apercus", action="store_true")
    args = parser.parse_args()

    echantillons = lister_echantillons(args.dataset)[: args.limite]
    dossier_apercus = args.sortie / "apercus"
    dossier_apercus.mkdir(parents=True, exist_ok=True)

    lignes = []
    for i, echantillon in enumerate(echantillons, 1):
        image = charger_image(chemin_image(echantillon))
        res = detecter_noyaux(image)
        verite = charger_verite_terrain(echantillon)
        m = evaluer(verite, res["etiquettes"])
        lignes.append({"image": echantillon.name, "type": type_image(image), "hauteur": image.shape[0],
                       "largeur": image.shape[1], "inversee": res["inversee"], **m})
        if not args.sans_apercus:
            cv2.imwrite(str(dossier_apercus / f"{echantillon.name[:16]}.png"), apercu(res, verite))
        print(f"[{i}/{len(echantillons)}] {echantillon.name[:12]}  réels={m['noyaux_reels']:4d}"
              f"  prédits={m['noyaux_predits']:4d}  F1={m['F1']:.2f}  score DSB={m['score_dsb']:.2f}")

    table = pd.DataFrame(lignes)
    table.to_csv(args.sortie / "metriques.csv", index=False)
    resume = resumer(table)
    resume.to_csv(args.sortie / "resume_metriques.csv", index=False)
    print(f"\nRésumé sur {len(table)} images :")
    for _, ligne in resume.iterrows():
        print(f"  {ligne['metrique']:<42} : {ligne['valeur']}")
    par_type = resumer_par_type(table)
    par_type.to_csv(args.sortie / "resume_par_type.csv", index=False)
    print("\nPar type d'image :")
    print(par_type.to_string(index=False))
    print("Métriques enregistrées dans", args.sortie,
          ": metriques.csv, resume_metriques.csv, resume_par_type.csv")

if __name__ == "__main__":
    main()
