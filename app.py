"""Interface Streamlit : détection et comptage des noyaux cellulaires (BBBC038).

Lancer depuis la racine du projet :  streamlit run app.py
Les couleurs et la police sont dans .streamlit/config.toml.
"""
import base64
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection import dessiner_resultat, detecter_noyaux, mesurer

ASSETS = ROOT / "assets"
CELLULE = ASSETS / "cellule.png"


# ---------------------------------------------------------------- traitement
def pipeline(image, distance_min, surface_min, taille_noyau=None):
    t0 = time.perf_counter()
    res = detecter_noyaux(image, distance_min=distance_min, surface_min=surface_min,
                          taille_noyau=taille_noyau)
    etiquettes = res["etiquettes"]
    # Contours verts + numéro de chaque noyau + total
    out = dessiner_resultat(image, etiquettes)
    rows = [{"N°": m["id"], "Surface (px²)": m["surface_px"], "Diamètre (px)": m["diametre_px"],
             "Circularité": m["circularite"], "x": m["x"], "y": m["y"]} for m in mesurer(etiquettes)]
    return {"gray": res["contraste"], "tophat": res["binaire"], "binary": res["masque"],
            "rehausse": res["rehausse"], "inversee": res["inversee"],
            "cleaned": (res["distance"] / max(res["distance"].max(), 1) * 255).astype(np.uint8),
            "etiquettes": etiquettes, "resultat": out, "table": pd.DataFrame(rows),
            "ms": (time.perf_counter() - t0) * 1000}


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def en_jpeg(img, cote_max=1100):
    """Image encodée pour une balise <img>, réduite pour garder une page légère."""
    f = min(1, cote_max / max(img.shape[:2]))
    if f < 1:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()


def asset(nom):
    """Fichier du dossier assets/ encodé pour une balise <img>."""
    return f"data:image/{Path(nom).suffix[1:]};base64," + base64.b64encode((ASSETS / nom).read_bytes()).decode()


def lire_import(contenu):
    """Décode un fichier importé en BGR 8 bits (None si le fichier est illisible)."""
    img = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img[:, :, :3] if img.ndim == 3 else img


# ---------------------------------------------------------------- style
st.set_page_config(page_title="VisionCount", page_icon=str(CELLULE) if CELLULE.exists() else None,
                   layout="wide")
st.markdown("""
<style>
:root {--encre:#0B222C; --gris:#4F666E; --trait:#C9DEDC; --fond:#EEF6F5; --cellule:#127C86; --noyau:#D6246E;}
.block-container {max-width:1180px; padding-top:2.2rem; padding-bottom:3rem;}
header[data-testid="stHeader"] {background:transparent;}

/* En-tête */
.entete {display:grid; grid-template-columns:1.08fr 1fr; gap:1.2rem; align-items:center; margin-bottom:.8rem;
         background:linear-gradient(110deg, #F4FAF9 0%, #DDF0EE 100%); border-radius:16px; padding:0 0 0 2.4rem; overflow:hidden;}
.entete .texte {padding:1.8rem 0;}
.entete h1 {font-size:2.4rem; font-weight:700; letter-spacing:-.025em; line-height:1.1; padding:0; margin:0;}
.entete p {color:var(--gris); margin:.8rem 0 0; font-size:1.02rem;}
.chiffres {display:flex; gap:1.7rem; margin-top:1.3rem;}
.chiffres b {display:block; font-size:1.45rem; letter-spacing:-.02em; line-height:1.2;}
.chiffres span {white-space:nowrap; color:var(--gris); font-size:.86rem;}

/* Cellules animées : seules les propriétés transform et opacity bougent, donc rien n'est recalculé */
.cel {position:relative; aspect-ratio:1;}
.cel img {position:absolute; margin:0; max-width:none; border-radius:0;}
.cel .corps {inset:0; width:100%; height:100%; animation:tourner var(--tour,60s) linear infinite;}
.cel .noyau {left:27%; top:27%; width:46%; height:46%; animation:deriver 7s ease-in-out infinite alternate;}
@keyframes tourner {to {transform:rotate(360deg);}}
@keyframes deriver {from {transform:translate(-5%,4%) rotate(-10deg);} to {transform:translate(6%,-5%) rotate(12deg);}}
@keyframes flotter {from {transform:translate(0,0);} to {transform:translate(var(--dx),var(--dy));}}
.scene {position:relative; height:310px;}
.scene .cel {position:absolute; animation:flotter var(--duree) ease-in-out infinite alternate;}
.scene .cercle {position:absolute; inset:21%; border:2px dashed var(--noyau); border-radius:50%;}
.scene .num {position:absolute; left:64%; top:17%; width:28px; height:28px; border-radius:50%; background:#fff;
             color:var(--encre); display:grid; place-items:center; font-size:.85rem; font-weight:700;}
.scene .total {position:absolute; right:22px; bottom:18px; background:#fff; border-radius:99px; padding:.35rem 1.1rem;
               font-size:.9rem; color:var(--encre);}
.scene .total b {color:var(--noyau); font-size:1.25rem; margin-right:.35rem;}
.scene .total b::after {content:counter(vu); counter-reset:vu var(--vu); --vu:5; animation:compter 14s infinite;}

/* Deux images superposées : celle du dessus est coupée à la position de la ligne */
.duo {position:relative; border-radius:10px; overflow:hidden; line-height:0;}
.duo img {display:block; width:100%; margin:0; border-radius:0;}
.duo img.dessus {position:absolute; top:0; left:0; height:100%; max-width:none; object-fit:fill;}
.duo .ligne {position:absolute; top:0; bottom:0; width:3px; margin-left:-1.5px; background:var(--noyau);}

/* Chaîne de progression, comme dans la présentation */
.chaine {display:flex; align-items:center; gap:.8rem; margin:.4rem 0 .6rem; height:44px;}
.chaine .pas {display:flex; align-items:center; gap:.55rem; color:var(--gris); font-size:.92rem; white-space:nowrap;}
.chaine .pas i {width:10px; height:10px; border-radius:50%; background:#8D989E;}
.chaine .pas.fait i {background:var(--cellule);}
.chaine .pas.ici {color:var(--encre); font-weight:700;}
.chaine .pas.ici i {background:var(--cellule); width:16px; height:16px;}
.chaine .cel {width:42px;}
.chaine .lien {flex:1; height:2px; background:var(--trait);}
.chaine .lien.fait {background:var(--cellule);}

/* Panneau de choix */
.st-key-panneau {background:var(--fond); border-radius:8px; padding:1.3rem 1.5rem 1.5rem;}
.st-key-panneau [data-testid="stFileUploaderDropzone"] {background:#fff; border:1px dashed #8DB5B3; min-height:96px; align-items:center; align-content:center;}
.titre {font-weight:700; font-size:1.02rem; margin-bottom:.1rem;}
.aide {color:var(--gris); font-size:.88rem; margin-bottom:.4rem;}

/* Indicateurs */
.kpis {display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin:.4rem 0 .6rem;}
.kpi {background:var(--fond); border-radius:8px; padding:.9rem 1.2rem;}
.kpi b {display:block; font-size:1.9rem; line-height:1.2; letter-spacing:-.02em;}
.kpi b small {font-size:.95rem; font-weight:400; color:var(--gris);}
.kpi span {color:var(--gris); font-size:.88rem;}
.kpi.total {background:var(--noyau);}
.kpi.total b, .kpi.total span {color:#fff;}

/* Étapes numérotées */
.etape {display:flex; align-items:center; gap:.6rem; margin-bottom:.2rem;}
.etape b {flex:none; width:28px; height:28px; border-radius:50%; background:var(--cellule); color:#fff;
          display:grid; place-items:center; font-size:.88rem;}
.etape i {flex:1; height:2px; background:var(--trait);}

/* Mouvement */
.stButton button, .stDownloadButton button {transition:background .15s, border-color .15s, transform .15s;}
.stButton button:hover:enabled, .stDownloadButton button:hover {transform:translateY(-1px);}
/* Le résultat se dévoile de gauche à droite après chaque analyse */
[class*="st-key-resultat_"] [data-testid="stImage"] img {animation:devoiler 1.4s ease-out;}
@keyframes devoiler {from {clip-path:inset(0 100% 0 0);} to {clip-path:inset(0 0 0 0);}}
@property --vu {syntax:"<integer>"; inherits:false; initial-value:0;}
@property --n {syntax:"<integer>"; inherits:false; initial-value:0;}
@media (prefers-reduced-motion:reduce) {
  .cel, .cel img, .scene .cercle, .scene .num, .scene .total b::after, .kpi.total b::after,
  [class*="st-key-resultat_"] img {animation:none !important;}
}
@media (max-width:700px) {
  .kpis {grid-template-columns:repeat(2,1fr);}
  .entete {grid-template-columns:1fr; gap:0; padding:0 0 0 1.2rem;}
  .chiffres {gap:1.1rem;} .chiffres span {white-space:normal;}
  .entete .texte {padding:1.4rem 1.2rem 0 0;}
  .entete h1 {font-size:1.7rem;}
  .chaine {gap:.4rem;} .chaine .pas {font-size:.8rem; gap:.3rem;} .chaine .cel {width:32px;}
}
</style>
""", unsafe_allow_html=True)


def cellule(modele, repere="", style=""):
    """Cellule illustrée : le corps tourne, le noyau dérive. modele = 1, 2 ou 3."""
    return (f'<div class="cel" style="{style}"><img class="corps" alt="" src="{asset(f"corps_{modele}.webp")}">'
            f'<img class="noyau" alt="" src="{asset(f"noyau_{modele}.webp")}">{repere}</div>')


@st.cache_data(show_spinner=False)
def scene_cellules():
    """Cinq cellules qui flottent ; leurs noyaux sont repérés et numérotés un par un, en boucle."""
    # modèle, gauche %, haut (px), taille (px), déplacement x / y (px), durée (s), rotation (s)
    cellules = [(1, 28, 26, 240, -10, 12, 8, 90), (2, 75, 12, 112, 12, 14, 6, 55), (3, 5, 26, 104, 14, 12, 7, 65),
                (2, 4, 186, 112, 12, -16, 6.5, 70), (3, 78, 148, 96, -6, -10, 7.5, 60)]
    images_cles, compte, html = "", "0%{--vu:0;}", ""
    for i, (modele, x, y, taille, dx, dy, duree, tour) in enumerate(cellules, start=1):
        debut = 6 + 9 * (i - 1)
        images_cles += (f"@keyframes reperer{i} {{0%,{debut}% {{opacity:0; transform:scale(1.5);}}"
                        f"{debut + 4}%,90% {{opacity:1; transform:scale(1);}} 95%,100% {{opacity:0; transform:scale(1);}}}}")
        compte += f"{debut + 1.99}%{{--vu:{i - 1};}}{debut + 2}%{{--vu:{i};}}"
        anim = f"animation:reperer{i} 14s infinite"
        html += cellule(modele, f'<div class="cercle" style="{anim}"></div><div class="num" style="{anim}">{i}</div>',
                        f"left:{x}%;top:{y}px;width:{taille}px;--dx:{dx}px;--dy:{dy}px;--duree:{duree}s;--tour:{tour}s")
    images_cles += f"@keyframes compter {{{compte}93%{{--vu:5;}}95%,100%{{--vu:0;}}}}"
    return (f'<style>{images_cles}</style><div class="scene" role="img" aria-label="Cellules dont les noyaux '
            f'sont repérés et comptés">{html}<div class="total"><b></b>noyaux comptés</div></div>')


st.markdown(f"""
<div class="entete">
  <div class="texte">
    <h1>Détection et comptage de noyaux cellulaires</h1>
    <p>Chaque noyau est repéré, séparé de ses voisins, numéroté et mesuré, sans apprentissage profond.</p>
    <div class="chiffres">
      <div><b>670</b><span>images annotées</span></div>
      <div><b>29 461</b><span>noyaux annotés</span></div>
      <div><b>BBBC038</b><span>Data Science Bowl 2018</span></div>
    </div>
  </div>
  {scene_cellules()}
</div>""", unsafe_allow_html=True)
zone_chaine = st.empty()


def afficher_chaine(position):
    """Image > Détection > Résultats, avec la cellule sur l'étape en cours."""
    repere = cellule(1, style="--tour:12s")
    html = ""
    for i, nom_etape in enumerate(["Image", "Détection", "Résultats"]):
        if i:
            html += f'<div class="lien {"fait" if i <= position else ""}"></div>'
        etat = "ici" if i == position else "fait" if i < position else ""
        html += f'<div class="pas {etat}">{repere if i == position else "<i></i>"}{nom_etape}</div>'
    zone_chaine.markdown(f'<div class="chaine">{html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- choix de l'image
image, nom, cle_image = None, None, None

with st.container(key="panneau"):
    gauche, droite = st.columns([3, 1], gap="large")
    with gauche:
        st.markdown('<div class="titre">Image à analyser</div>', unsafe_allow_html=True)
        st.markdown('<div class="aide">Déposez une image de microscopie (PNG, JPG, BMP ou TIFF).</div>',
                    unsafe_allow_html=True)
        fichier = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                                   label_visibility="collapsed")
        if fichier is not None:
            image, nom, cle_image = lire_import(fichier.getvalue()), fichier.name, fichier.file_id
            if image is None:
                st.error("Ce fichier n'a pas pu être lu. Essayez une image PNG, JPG ou TIFF.")
    with droite:
        st.markdown('<div class="titre">Analyse</div>'
                    '<div class="aide">Les réglages par défaut suffisent pour commencer.</div>',
                    unsafe_allow_html=True)
        lancer = st.button("Lancer la détection", type="primary", width="stretch", disabled=image is None)
        with st.popover("Réglages avancés", width="stretch"):
            distance_min = st.slider("Distance min. entre centres (px)", 2, 20, 6,
                                     help="À peu près le rayon du plus petit noyau")
            surface_min = st.slider("Surface minimale (px²)", 5, 300, 15, step=5,
                                    help="Les objets plus petits sont ignorés")
            taille_noyau = st.slider("Taille d'un noyau, fond clair (px, 0 = auto)", 0, 80, 0,
                                     help="Un peu plus que le diamètre d'un noyau. Utilisé seulement "
                                          "quand le fond est clair (noyaux sombres dans des cellules grises).")

if image is None:
    afficher_chaine(0)
    st.stop()

# ---------------------------------------------------------------- détection
if image.ndim == 2:
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
reglages = (distance_min, surface_min, taille_noyau)
if lancer:
    with st.spinner("Analyse en cours…"):
        numero = st.session_state.get("analyse", {}).get("numero", 0) + 1
        st.session_state["analyse"] = {"image": cle_image, "reglages": reglages, "numero": numero,
                                       "res": pipeline(image, distance_min, surface_min, taille_noyau or None)}
analyse = st.session_state.get("analyse")

if analyse is None or analyse["image"] != cle_image:
    afficher_chaine(1)
    _, milieu, _ = st.columns([1, 2, 1])
    milieu.image(to_rgb(image), caption=f"{nom}, prête à être analysée", width="stretch")
    st.stop()

# ---------------------------------------------------------------- résultats
afficher_chaine(2)
res = analyse["res"]
t = res["table"]
diametre = f'{t["Diamètre (px)"].mean():.0f} <small>px</small>' if len(t) else "–"
circularite = f'{t["Circularité"].mean():.2f}'.replace(".", ",") if len(t) else "–"
if analyse["reglages"] != reglages:
    st.info("Les réglages ont changé. Relancez la détection pour mettre à jour le résultat.")
# Le total défile de 0 à sa valeur ; le nom de l'animation change à chaque analyse pour la relancer
defile = f"defile{analyse['numero']}"
st.markdown(f"""
<style>
@keyframes {defile} {{from {{--n:0;}} to {{--n:{len(t)};}}}}
.kpi.total b::after {{content:counter(n); counter-reset:n var(--n); --n:{len(t)}; animation:{defile} .9s ease-out;}}
</style>
<div class="kpis">
  <div class="kpi total" role="img" aria-label="{len(t)} noyaux détectés"><b></b><span>noyaux détectés</span></div>
  <div class="kpi"><b>{diametre}</b><span>diamètre moyen</span></div>
  <div class="kpi"><b>{circularite}</b><span>circularité moyenne (1 = rond)</span></div>
  <div class="kpi"><b>{res["ms"]:.0f} <small>ms</small></b><span>temps de traitement</span></div>
</div>""", unsafe_allow_html=True)

t1, t2, t3 = st.tabs(["Résultat", "Avant / Après", "Étapes du traitement"])
with t1:
    g, d = st.columns(2, gap="small")
    g.image(to_rgb(image), caption="Image originale", width="stretch")
    with d.container(key=f"resultat_{analyse['numero']}"):
        st.image(to_rgb(res["resultat"]), caption="Noyaux détectés et numérotés", width="stretch")
    d.download_button("Télécharger l'image annotée", cv2.imencode(".png", res["resultat"])[1].tobytes(),
                      f"{Path(nom).stem}_resultat.png", "image/png", width="stretch")
with t2:
    _, milieu, _ = st.columns([1, 4, 1])
    with milieu:
        pos = st.slider("Part de l'image originale visible (%)", 1, 100, 50)
        st.markdown(f"""<div class="duo"><img alt="Détection" src="{en_jpeg(res['resultat'])}">
        <img class="dessus" alt="Image originale" style="clip-path:inset(0 {100 - pos}% 0 0)" src="{en_jpeg(image)}">
        <div class="ligne" style="left:{pos}%"></div></div>""", unsafe_allow_html=True)
with t3:
    etapes = [(res["gray"], "Contraste", "Niveaux de gris étirés")]
    if res["inversee"]:
        etapes.append((res["rehausse"], "Rehaussement", "Noyaux renforcés, fond clair"))
    etapes += [(res["tophat"], "Seuillage Otsu", "Noyaux en blanc, fond en noir"),
               (res["binary"], "Morphologie", "Masque nettoyé, trous remplis"),
               (res["cleaned"], "Distance", "Centres pour séparer les noyaux")]
    for i, (col, (img, titre, detail)) in enumerate(zip(st.columns(len(etapes)), etapes), start=1):
        col.image(img, width="stretch")
        col.markdown(f'<div class="etape"><b>{i}</b>{"<i></i>" if i < len(etapes) else ""}</div>'
                     f'<div class="titre">{titre}</div><div class="aide">{detail}</div>',
                     unsafe_allow_html=True)
