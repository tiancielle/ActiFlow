"""Phases 3 et 4 : modèles (Random Forest, SVM), évaluation par clip et par vidéo, reconnaissance en flux continu."""
from collections import deque

import cv2
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from .data import preprocess
from .features import clip_feat_names, clip_features, compute_flow, frame_descriptor

MODEL_PATH = C.MODEL_DIR / "action_model.joblib"         # modèle retenu (utilisé par la démo)
SEARCHES_PATH = C.MODEL_DIR / "searches.joblib"          # les deux modèles + scores de validation croisée


# --- Phase 3 : modèles -------------------------------------------------------------------

def make_svm():
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"), ensemble=False))])


def make_rf():
    return Pipeline([("clf", RandomForestClassifier(n_jobs=-1, random_state=42, class_weight="balanced"))])


def candidates():
    # Les deux modèles comparés et leurs grilles d'hyperparamètres
    return {"RandomForest": (make_rf(), C.RF_GRID), "SVM": (make_svm(), C.SVM_GRID)}


def group_cv(groups):
    return GroupKFold(n_splits=min(5, len(np.unique(groups))))


def svm_search(X, y, groups):
    # Recherche des hyperparamètres du SVM par validation croisée groupée par personne
    gs = GridSearchCV(make_svm(), C.SVM_GRID, cv=group_cv(groups), scoring="accuracy", n_jobs=-1)
    return gs.fit(X, y, groups=groups)


def train_split(clips):
    # Masque des clips d'apprentissage (personnes train + val) ; le reste est le test
    return clips.split.isin(["train", "val"]).to_numpy()


# --- Phase 4 : évaluation ------------------------------------------------------------------

def evaluate(model, X_te, te):
    # Précision par clip et par vidéo (moyenne des probabilités des clips de chaque vidéo).
    # te : table des clips de test (video_id, action), dans le même ordre que X_te.
    te = te.reset_index(drop=True)
    proba = model.predict_proba(X_te)
    cls = model.classes_
    clip_pred = cls[proba.argmax(1)]
    pv = pd.DataFrame(proba, columns=cls).assign(video_id=te.video_id).groupby("video_id").mean()
    vid_true = te.groupby("video_id").action.first().loc[pv.index]
    vid_pred = pv.idxmax(axis=1)
    acc_c, acc_v = accuracy_score(te.action, clip_pred), accuracy_score(vid_true, vid_pred)
    return clip_pred, vid_true, vid_pred, acc_c, acc_v


# --- Sauvegarde / chargement ---------------------------------------------------------------

def save_model(model, name, path=MODEL_PATH):
    dump(dict(model=model, name=name, classes=C.CLASSES, clip_feat_names=clip_feat_names(),
              params=C.current_params()), path)


def load_model(path=MODEL_PATH, apply_params=True):
    # Charge le modèle retenu ; par défaut, réapplique les paramètres avec lesquels il a été entraîné
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : exécute d'abord notebooks/04_apprentissage.ipynb")
    bundle = load(path)
    if apply_params:
        C.apply(bundle["params"])
    return bundle


# --- Phase 4 : reconnaissance en flux continu ----------------------------------------------

class OnlineRecognizer:
    # Reconnaissance en flux continu : une frame BGR en entrée, (action, confiance) en sortie

    def __init__(self, model, smooth=5):
        self.model, self.prev, self.i = model, None, 0
        self.buf = deque(maxlen=C.CLIP_LEN)        # (descripteur, valide, cx)
        self.probas = deque(maxlen=smooth)         # lissage temporel des prédictions
        self.label, self.conf = "...", 0.0

    def update(self, frame_bgr):
        self.i += 1
        if (self.i - 1) % C.FRAME_STEP:
            return self.label, self.conf
        g = preprocess(frame_bgr)
        if self.prev is not None:
            self.buf.append(frame_descriptor(compute_flow(self.prev, g)))
        self.prev = g
        if len(self.buf) == C.CLIP_LEN:
            D = np.array([b[0] for b in self.buf]); V = np.array([b[1] for b in self.buf])
            CX = np.array([b[2] for b in self.buf], np.float32)
            if V.mean() >= C.MIN_VALID_RATIO and V.sum() >= 2:
                self.probas.append(self.model.predict_proba(clip_features(D, V, CX)[None])[0])
                p = np.mean(self.probas, axis=0)
                self.label, self.conf = self.model.classes_[p.argmax()], float(p.max())
            else:
                self.label, self.conf = "aucun mouvement", 0.0
        return self.label, self.conf


def draw_label(frame, label, conf, truth=None):
    out = frame.copy()
    txt = f"{label} ({conf:.0%})" if conf else label
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, txt, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    if truth:
        cv2.putText(out, f"reel: {truth}", (4, out.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def annotate_video(row, model, out_path):
    # Applique OnlineRecognizer à une vidéo, écrit la vidéo annotée et renvoie quelques images
    cap = cv2.VideoCapture(row.path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    rec, writer, snaps, k = OnlineRecognizer(model), None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        label, conf = rec.update(frame)
        big = cv2.resize(frame, (frame.shape[1] * 3, frame.shape[0] * 3))
        vis = draw_label(big, label, conf, truth=row.action)
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        if k % 60 == 30:
            snaps.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        k += 1
    cap.release()
    if writer:
        writer.release()
    return snaps
