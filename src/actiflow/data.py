"""Dataset KTH : téléchargement, organisation, métadonnées, lecture et prétraitement des vidéos (phase 1)."""
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm

from . import config as C
from .preprocessing import apply_preproc


# --- Téléchargement et organisation -------------------------------------------------

def download(url, dest):
    # Télécharge un fichier avec barre de progression (essaie https puis http)
    for u in (url, url.replace("https://", "http://")):
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0))
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                                desc=dest.name) as bar:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            tmp.replace(dest)
            return True
        except Exception as e:
            print(f"  échec avec {u} : {e}")
    return False


def prepare_dataset():
    # Télécharge (si besoin) et extrait les vidéos dans raw/<action>/ ; idempotent
    C.ensure_dirs()
    for action in C.CLASSES:
        out = C.RAW_DIR / action
        if out.exists() and any(out.glob("*.avi")):
            print(f"[ok] {action:13s} déjà prêt ({len(list(out.glob('*.avi')))} vidéos)")
            continue
        zpath = C.ZIP_DIR / f"{action}.zip"
        if not zpath.exists():
            print(f"[..] téléchargement de {action}.zip")
            if not download(C.KTH_URL.format(action), zpath):
                print(f"[!!] impossible de télécharger {action}.zip : voir l'encadré ci-dessus")
                continue
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():
                if m.lower().endswith(".avi"):
                    (out / Path(m).name).write_bytes(z.read(m))   # aplatit l'arborescence
        print(f"[ok] {action:13s} extrait ({len(list(out.glob('*.avi')))} vidéos)")


# --- Métadonnées ---------------------------------------------------------------------

PATTERN = re.compile(r"person(\d+)_(\w+?)_d(\d)", re.IGNORECASE)


def split_of(person):
    if person in C.TRAIN_PERSONS: return "train"
    if person in C.VAL_PERSONS:   return "val"
    return "test"


def build_metadata():
    # Une ligne par vidéo : action, personne, scénario, split (déduits du nom de fichier)
    rows = []
    for action in C.CLASSES:
        for p in sorted((C.RAW_DIR / action).glob("*.avi")):
            m = PATTERN.search(p.stem)
            if not m:
                continue
            person, scen = int(m.group(1)), int(m.group(3))
            rows.append(dict(video_id=p.stem, path=str(p), action=action, person=person,
                             scenario=scen, scenario_name=C.SCENARIOS.get(scen, "?"),
                             split=split_of(person)))
    return pd.DataFrame(rows)


def save_metadata(meta):
    meta.to_csv(C.METADATA_CSV, index=False)


def load_metadata():
    if not C.METADATA_CSV.exists():
        raise FileNotFoundError(f"{C.METADATA_CSV} introuvable : exécute d'abord notebooks/01_dataset.ipynb")
    return pd.read_csv(C.METADATA_CSV)


# --- Lecture des vidéos ----------------------------------------------------------------

def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=cap.get(cv2.CAP_PROP_FPS),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def read_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


# --- Phase 1 : prétraitement ---------------------------------------------------------

def preprocess(frame):
    # Phase 1 : BGR -> niveaux de gris -> taille fixe -> prétraitement d'intensité optionnel (config.PREPROC)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if (gray.shape[1], gray.shape[0]) != C.FRAME_SIZE:
        gray = cv2.resize(gray, C.FRAME_SIZE, interpolation=cv2.INTER_AREA)
    if C.PREPROC != "none":
        gray = apply_preproc(gray, C.PREPROC)
    return gray


def read_video(path, step=None):
    # Lit une vidéo et renvoie la liste des frames prétraitées (1 sur `step`)
    step = step or C.FRAME_STEP
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(preprocess(frame))
        i += 1
    cap.release()
    return frames
