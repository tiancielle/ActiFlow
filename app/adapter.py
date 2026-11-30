"""Adaptateur entre ActiFlow Live et le package ``src/actiflow``.

Le modèle est appelé exactement comme dans ``notebooks/07_demo.ipynb`` :

- ``recognizer.load_model()`` charge le modèle et réapplique les paramètres d'apprentissage ;
- ``recognizer.OnlineRecognizer(model, smooth=8)`` gère le prétraitement (``data.preprocess``), le flux de
  Farnebäck, les descripteurs, la fenêtre de ``CLIP_LEN`` flux et le lissage des prédictions.

L'adaptateur ne recalcule rien pour le modèle : il lit l'état interne du ``OnlineRecognizer`` pour exposer les
probabilités, et ajoute :

- des grandeurs d'affichage (flux coloré, HOF sur 8 directions, boîte englobante) ;
- le **rejet** (notebook 08) : si la confiance est sous le seuil ou si le clip est hors de la distribution de KTH
  (distance de Mahalanobis), le statut devient ``unknown`` (« geste non reconnu »). Les probabilités et l'action
  brute du modèle restent inchangées et disponibles.

Le modèle reçoit toujours la frame **non retournée** ; l'effet miroir est appliqué par l'interface.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:          # au cas où le package n'est pas installé en mode éditable
    sys.path.insert(0, str(ROOT / "src"))

from actiflow import config as C, recognizer                                     # noqa: E402
from actiflow.features import FRAME_FEAT_NAMES, clip_features, compute_flow      # noqa: E402

SMOOTH = 8                                     # même lissage que la cellule webcam de 07_demo
NO_MOTION = "aucun mouvement"                  # étiquette renvoyée par OnlineRecognizer
REFERENCE_PATH = recognizer.MODEL_PATH                         # modèle de référence (notebook 04), jamais modifié
PERSO_PATH = C.MODEL_DIR / "action_model_perso.joblib"         # modèle réentraîné avec les exemples perso
DETECTOR_PATH = C.MODEL_DIR / "ood_detector.joblib"            # seuils de rejet (notebook 08)
I = {n: FRAME_FEAT_NAMES.index(n) for n in
     ["frac_moving", "mag_mean", "vx_mean", "vy_mean", "box_w", "box_h", "box_cx", "box_cy"]}
DIRECTIONS = ["E", "SE", "S", "SO", "O", "NO", "N", "NE"]   # 8 directions, sens horaire à l'écran (y vers le bas)
FLOW_VIS_MAX = 4.0                             # magnitude (pixels) affichée en pleine intensité


class DemoModel:
    """Remplaçant du modèle quand le fichier ne se charge pas : probabilités simulées."""

    def __init__(self, seed=0):
        self.classes_ = np.array(C.CLASSES)
        self.rng = np.random.default_rng(seed)
        self.logits = np.zeros(len(C.CLASSES))

    def predict_proba(self, X):
        self.logits = 0.92 * self.logits + self.rng.normal(0, 0.6, len(self.logits))
        e = np.exp(self.logits - self.logits.max())
        return np.tile(e / e.sum(), (len(X), 1))


class Detector:
    """Rejet (notebook 08) : seuil de confiance + distance de Mahalanobis aux clips d'apprentissage de KTH."""

    def __init__(self, d):
        self.d = d
        self.mean, self.scale = np.asarray(d["scaler_mean"]), np.asarray(d["scaler_scale"])
        self.loc, self.prec = np.asarray(d["loc"]), np.asarray(d["precision"])
        self.dist_thr, self.conf_thr = float(d["dist_threshold"]), float(d["conf_threshold"])

    def distance(self, x):
        z = (np.asarray(x, np.float64) - self.mean) / self.scale - self.loc
        return float(np.sqrt(max(z @ self.prec @ z, 0.0)))


def load_detector(path=DETECTOR_PATH):
    if not Path(path).exists():
        return None
    try:
        return Detector(load(path))
    except Exception:
        return None


def display_hof(flow):
    """HOF d'affichage : 8 directions centrées sur E, SE, S, ... (pixels en mouvement, pondéré par la magnitude).

    Les classes du modèle utilisent ``features.hof`` (secteurs [0°, 45°[, ...) ; ici les secteurs sont décalés de
    22,5° pour que chaque branche du radar corresponde à une direction lisible.
    """
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mask = mag > C.MAG_THRESH
    if mask.sum() < C.MIN_MOVING_PIXELS:
        return np.zeros(8, np.float32)
    a = (ang[mask] + np.pi / 8) % (2 * np.pi)
    h, _ = np.histogram(a, bins=8, range=(0, 2 * np.pi), weights=mag[mask])
    return (h / h.sum() if h.sum() > 0 else h).astype(np.float32)


def flow_image(flow):
    """Flux coloré : teinte = direction (même convention que features.flow_to_rgb), luminosité = magnitude."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)            # 0..180 (OpenCV)
    hsv[..., 1] = 200
    hsv[..., 2] = (np.clip(mag / FLOW_VIS_MAX, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class ActionAdapter:
    """``step(frame_bgr)`` : une frame de la caméra en entrée, l'état du modèle et du mouvement en sortie.

    ``model_path`` : modèle à charger (référence par défaut). ``reject`` : active le rejet si
    ``models/ood_detector.joblib`` existe (désactivé dans le test de parité).
    """

    def __init__(self, model_path=None, smooth=SMOOTH, reject=True):
        self.smooth = smooth
        self.error = None
        self.model_path = Path(model_path) if model_path else REFERENCE_PATH
        self.model_kind = "perso" if self.model_path.resolve() == PERSO_PATH.resolve() else "référence"
        try:
            bundle = recognizer.load_model(self.model_path)
            self.model, self.model_name, self.mode = bundle["model"], bundle["name"], "MODEL"
        except Exception as e:                                    # modèle absent, version incompatible, ...
            self.model, self.model_name, self.mode = DemoModel(), "simulation", "DEMO"
            self.error = f"{type(e).__name__}: {e}"
        self.detector = load_detector() if (reject and self.mode == "MODEL") else None
        # ordre des colonnes de predict_proba -> ordre de config.CLASSES
        cls = list(self.model.classes_)
        self.order = [cls.index(c) for c in C.CLASSES]
        self.reset()

    def reset(self):
        self.rec = recognizer.OnlineRecognizer(self.model, smooth=self.smooth)
        self.energy = []                                          # mag_mean de chaque flux traité
        self._last_dist = None                                    # distance de Mahalanobis du dernier clip

    @property
    def clip_len(self):
        return C.CLIP_LEN

    def probabilities(self):
        """Probabilités lissées, exactement celles dont OnlineRecognizer tire son étiquette et sa confiance."""
        if not self.rec.probas:
            return np.zeros(len(C.CLASSES))
        return np.mean(self.rec.probas, axis=0)[self.order]

    def current_clip(self):
        """Caractéristiques du clip que le modèle vient de classer (None si la fenêtre n'est pas exploitable)."""
        buf = self.rec.buf
        if len(buf) < C.CLIP_LEN:
            return None
        D = np.array([b[0] for b in buf]); V = np.array([b[1] for b in buf])
        if not (V.mean() >= C.MIN_VALID_RATIO and V.sum() >= 2):
            return None
        CX = np.array([b[2] for b in buf], np.float32)
        return clip_features(D, V, CX)                            # même calcul que OnlineRecognizer.update

    def step_timed(self, frame_bgr):
        """Pour une source sélectionnée par horodatage à 12,5 img/s : chaque image est traitée.

        OnlineRecognizer ne traite qu'une image sur FRAME_STEP = 2 ; l'appel supplémentaire tombe sur l'image
        ignorée (aucun calcul), de sorte que chaque image sélectionnée produit un flux, comme en apprentissage.
        """
        r = self.step(frame_bgr)
        for _ in range(C.FRAME_STEP - 1):
            self.rec.update(frame_bgr)
        return r

    def step(self, frame_bgr):
        t0 = time.perf_counter()
        prev = self.rec.prev
        label, conf = self.rec.update(frame_bgr)                  # même appel que 07_demo
        processed = (self.rec.i - 1) % C.FRAME_STEP == 0
        buf = self.rec.buf

        flow, motion, desc = None, None, None
        if processed and prev is not None:
            # flux recalculé pour l'affichage avec la même fonction et les mêmes images que le modèle
            flow = compute_flow(prev, self.rec.prev)
            d, valid, cx = buf[-1]                                # descripteur que le modèle vient de recevoir
            desc = (d, bool(valid), float(cx))
            self.energy.append(float(d[I["mag_mean"]]))
            self.energy = self.energy[-120:]
            bbox = None
            if valid:
                bcx, bcy, bw, bh = (float(d[I[k]]) for k in ("box_cx", "box_cy", "box_w", "box_h"))
                bbox = [bcx - bw / 2, bcy - bh / 2, bcx + bw / 2, bcy + bh / 2]   # fractions de l'image
            motion = dict(valid=bool(valid), frac_moving=float(d[I["frac_moving"]]),
                          mag_mean=float(d[I["mag_mean"]]), vx=float(d[I["vx_mean"]]),
                          vy=float(d[I["vy_mean"]]), bbox=bbox, hof=display_hof(flow).tolist())

        if len(buf) < C.CLIP_LEN:
            status = "warming"
        elif label == NO_MOTION:
            status = "no_motion"
        else:
            status = "ok"

        # nouveau clip classé à cette image : OnlineRecognizer vient d'ajouter une prédiction exactement quand
        # l'image est traitée, la fenêtre pleine et le clip valide (current_clip renvoie alors ses caractéristiques)
        clip_x = self.current_clip() if (processed and status == "ok") else None
        if clip_x is not None and self.detector is not None:
            self._last_dist = self.detector.distance(clip_x)

        reject, dist = None, None
        if status == "ok" and self.detector is not None:
            dist = self._last_dist
            if conf < self.detector.conf_thr:
                reject = "confidence"
            elif dist is not None and dist > self.detector.dist_thr:
                reject = "ood"
        if reject:
            status = "unknown"

        p = self.probabilities() if status in ("ok", "unknown") else np.zeros(len(C.CLASSES))
        return dict(
            probabilities=dict(zip(C.CLASSES, map(float, p))),
            action=label if status in ("ok", "unknown") else None,   # action brute du modèle
            confidence=float(conf) if status in ("ok", "unknown") else 0.0,
            reject=reject, ood_distance=dist,
            fill=len(buf) / C.CLIP_LEN,
            window=[bool(b[1]) for b in buf],
            status=status, processed=processed, flow=flow, motion=motion,
            desc=desc, clip_x=clip_x,
            energy=list(self.energy), latency_ms=(time.perf_counter() - t0) * 1000,
        )
