"""Paramètres du projet ActiFlow : dossiers, dataset, flux optique, clips, améliorations, modèles.

Tous les réglages sont regroupés ici. Les autres modules lisent ces valeurs **au moment de l'appel**
(``config.CLIP_LEN`` et non une copie), ce qui permet de modifier un paramètre depuis un notebook,
par exemple ``config.USE_REGION_ENERGY = False``, sans recharger le package.
"""
import os
from pathlib import Path

# --- Dossiers du projet --------------------------------------------------------
# Racine du projet : dossier qui contient src/ (indépendant du dossier courant du notebook).
# On peut la forcer avec la variable d'environnement ACTIFLOW_ROOT.
PROJECT_DIR = Path(os.environ.get("ACTIFLOW_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR    = PROJECT_DIR / "data"
ZIP_DIR     = DATA_DIR / "zips"       # archives téléchargées
RAW_DIR     = DATA_DIR / "raw"        # vidéos organisées : raw/<action>/*.avi
FEAT_DIR    = DATA_DIR / "features"   # descripteurs mis en cache + clips
MODEL_DIR   = PROJECT_DIR / "models"
OUT_DIR     = PROJECT_DIR / "outputs"
METADATA_CSV = DATA_DIR / "metadata.csv"


def rel(path):
    """Chemin relatif à la racine du projet, pour l'affichage (pas de chemin absolu dans les sorties)."""
    try:
        return os.path.relpath(path, PROJECT_DIR)
    except ValueError:            # autre lecteur sous Windows
        return str(path)


def ensure_dirs():
    for d in (ZIP_DIR, RAW_DIR, FEAT_DIR, MODEL_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --- Dataset -------------------------------------------------------------------
CLASSES = ["walking", "jogging", "running", "boxing", "handwaving", "handclapping"]
CLASSES_FR = {"walking": "marcher", "jogging": "jogger", "running": "courir",
              "boxing": "boxer", "handwaving": "faire coucou", "handclapping": "applaudir"}
KTH_URL = "https://www.csc.kth.se/cvap/actions/{}.zip"
SCENARIOS = {1: "extérieur", 2: "extérieur + zoom", 3: "vêtements différents", 4: "intérieur"}

# Découpage officiel de KTH (par personne : aucune personne n'apparaît dans deux ensembles)
TRAIN_PERSONS = [11, 12, 13, 14, 15, 16, 17, 18]
VAL_PERSONS   = [19, 20, 21, 23, 24, 25, 1, 4]
TEST_PERSONS  = [22, 2, 3, 5, 6, 7, 8, 9, 10]

# --- Phase 1 : prétraitement ---------------------------------------------------
FRAME_SIZE = (160, 120)   # (largeur, hauteur) : taille native de KTH
FRAME_STEP = 2            # on garde 1 frame sur 2 (25 fps -> 12,5 fps)

# --- Phase 2 : flux optique ----------------------------------------------------
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                 poly_n=5, poly_sigma=1.2, flags=0)
MAG_THRESH = 0.8          # seuil (pixels) pour considérer un pixel « en mouvement »
MIN_MOVING_PIXELS = 20    # en dessous : frame considérée sans mouvement
N_BINS = 8                # nombre d'orientations dans les histogrammes HOF

# --- Phase 3 : fenêtres temporelles (clips) ------------------------------------
CLIP_LEN    = 20          # nb de flux par clip (20 x 2 frames = 1,6 s)
CLIP_STRIDE = 10          # décalage entre deux clips (chevauchement de 50 %)
MIN_VALID_RATIO = 0.5     # un clip doit contenir >= 50 % de frames avec mouvement

# --- Améliorations (activables séparément pour l'étude d'ablation, notebook 06) ---
USE_SPEED_CADENCE = True  # amélioration 1 : vitesse normalisée par la taille + cadence des pas (FFT)
USE_REGION_ENERGY = True  # amélioration 2 : répartition de la magnitude par quadrant + bande haute

# --- Prétraitement d'intensité appliqué après le passage en gris 160x120 (notebook 06b) ---
# "none" (comportement d'origine), "clahe", "gaussian3", "median3", "clahe+gaussian3".
# Chaque variante a son propre cache de descripteurs (data/features/frame_descriptors_<variante>.npz).
PREPROC = "none"

# --- Amélioration 3 : configurations de clips comparées par validation croisée ---
CLIP_CONFIGS = {
    "référence (20 flux, ≥ 50 %)":    dict(CLIP_LEN=20, CLIP_STRIDE=10, MIN_VALID_RATIO=0.5),
    "clips courts (12 flux, ≥ 50 %)": dict(CLIP_LEN=12, CLIP_STRIDE=6,  MIN_VALID_RATIO=0.5),
    "seuil bas (20 flux, ≥ 30 %)":    dict(CLIP_LEN=20, CLIP_STRIDE=10, MIN_VALID_RATIO=0.3),
}
REF_CLIP_CFG = CLIP_CONFIGS["référence (20 flux, ≥ 50 %)"]

# --- Phase 3 : grilles d'hyperparamètres ----------------------------------------
SVM_GRID = {"clf__estimator__C": [1, 10, 100], "clf__estimator__gamma": ["scale", 0.005]}
RF_GRID = {"clf__n_estimators": [300], "clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]}

N_JOBS = max(1, (os.cpu_count() or 2) - 1)   # cœurs utilisés pour l'extraction

# Paramètres enregistrés avec le modèle (nécessaires pour recalculer les mêmes caractéristiques)
SAVED_PARAMS = ["FRAME_SIZE", "FRAME_STEP", "FARNEBACK", "MAG_THRESH", "MIN_MOVING_PIXELS", "N_BINS",
                "CLIP_LEN", "CLIP_STRIDE", "MIN_VALID_RATIO", "USE_SPEED_CADENCE", "USE_REGION_ENERGY",
                "PREPROC"]


def current_params():
    """Valeurs actuelles des paramètres à enregistrer avec le modèle."""
    return {k: globals()[k] for k in SAVED_PARAMS}


def apply(params):
    """Applique un dictionnaire de paramètres (par exemple ceux enregistrés avec le modèle)."""
    unknown = set(params) - set(SAVED_PARAMS)
    if unknown:
        raise KeyError(f"paramètres inconnus : {sorted(unknown)}")
    params = dict(params)
    if "FRAME_SIZE" in params:                     # une liste après un passage par JSON
        params["FRAME_SIZE"] = tuple(params["FRAME_SIZE"])
    globals().update(params)
