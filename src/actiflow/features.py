"""Phase 2 : flux optique de Farneback, descripteurs par frame, agrégation en clips, cache sur disque.

Contient les améliorations 1 (vitesse normalisée + cadence) et 2 (énergie par zone), activées par
``config.USE_SPEED_CADENCE`` et ``config.USE_REGION_ENERGY``.
"""
import json
import time

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from . import config as C
from .data import read_video


# --- 4.1 Flux optique ------------------------------------------------------------------

def compute_flow(prev, nxt):
    return cv2.calcOpticalFlowFarneback(prev, nxt, None, **C.FARNEBACK)


def flow_to_rgb(flow):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# --- 4.2 Descripteur par frame -----------------------------------------------------------

N_BASE_FRAME_FEATS = 5 * C.N_BINS + 12                     # descripteur de base : 52 valeurs
REGION_FEAT_NAMES = ["e_tl", "e_tr", "e_bl", "e_br", "e_top", "vert_top"]   # amélioration 2
N_FRAME_FEATS = N_BASE_FRAME_FEATS + len(REGION_FEAT_NAMES)  # 58 valeurs calculées et mises en cache
FRAME_FEAT_NAMES = (
    [f"hof_{r}_{b}" for r in ["all", "tl", "tr", "bl", "br"] for b in range(C.N_BINS)]
    + ["frac_moving", "mag_mean", "mag_p95", "vx_mean", "vy_mean", "abs_vx", "abs_vy",
       "box_w", "box_h", "box_aspect", "box_cy", "box_cx"]
    + REGION_FEAT_NAMES
)


def hof(mag, ang, mask):
    # Histogramme d'orientations pondéré par la magnitude, normalisé (somme = 1)
    if mask.sum() == 0:
        return np.zeros(C.N_BINS, np.float32)
    h, _ = np.histogram(ang[mask], bins=C.N_BINS, range=(0, 2 * np.pi), weights=mag[mask])
    s = h.sum()
    return (h / s if s > 0 else h).astype(np.float32)


def frame_descriptor(flow):
    # Résume un champ de flux en un vecteur de N_FRAME_FEATS valeurs.
    # Renvoie (descripteur, frame_valide, centre_x)
    H, W = flow.shape[:2]
    vx, vy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(vx, vy)
    mask = mag > C.MAG_THRESH
    n = int(mask.sum())
    if n < C.MIN_MOVING_PIXELS:
        return np.zeros(N_FRAME_FEATS, np.float32), False, np.nan

    ys, xs = np.nonzero(mask)
    x0, x1 = np.percentile(xs, [5, 95]).astype(int)
    y0, y1 = np.percentile(ys, [5, 95]).astype(int)
    x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
    xm, ym = (x0 + x1) // 2, (y0 + y1) // 2

    m_box = np.zeros_like(mask); m_box[y0:y1, x0:x1] = True
    m_box &= mask
    regions = [m_box]
    for (ya, yb, xa, xb) in [(y0, ym, x0, xm), (y0, ym, xm, x1), (ym, y1, x0, xm), (ym, y1, xm, x1)]:
        r = np.zeros_like(mask); r[ya:yb, xa:xb] = True
        regions.append(r & mask)
    hofs = np.concatenate([hof(mag, ang, r) for r in regions])

    bw, bh = (x1 - x0) / W, (y1 - y0) / H
    stats = np.array([
        n / mask.size, mag[mask].mean(), np.percentile(mag[mask], 95),
        vx[mask].mean(), vy[mask].mean(), np.abs(vx[mask]).mean(), np.abs(vy[mask]).mean(),
        bw, bh, bh / max(bw, 1e-3), ((y0 + y1) / 2) / H, ((x0 + x1) / 2) / W,
    ], np.float32)

    # Amélioration 2 : où se situe l'énergie du mouvement dans la boîte ?
    e_box = mag[m_box].sum() + 1e-6
    e_quads = [mag[r].sum() / e_box for r in regions[1:]]      # part de magnitude par quadrant
    top = m_box.copy(); top[y0 + max(1, (y1 - y0) // 4):, :] = False   # quart supérieur de la boîte
    e_top = mag[top].sum() / e_box
    ax_, ay_ = np.abs(vx[top]).sum(), np.abs(vy[top]).sum()
    vert_top = ay_ / (ax_ + ay_) if ax_ + ay_ > 0 else 0.0     # part de mouvement vertical en haut
    region = np.array([*e_quads, e_top, vert_top], np.float32)

    return np.concatenate([hofs, stats, region]), True, ((x0 + x1) / 2) / W


def video_descriptors(frames):
    # Descripteurs frame par frame d'une liste de frames prétraitées
    cv2.setNumThreads(1)
    D, V, CX = [], [], []
    for prev, nxt in zip(frames[:-1], frames[1:]):
        d, v, cx = frame_descriptor(compute_flow(prev, nxt))
        D.append(d); V.append(v); CX.append(cx)
    return np.array(D, np.float32).reshape(-1, N_FRAME_FEATS), np.array(V), np.array(CX, np.float32)


# --- 4.3 Agrégation temporelle (clips) + amélioration 1 -----------------------------------

I_VY, I_BOX_W, I_BOX_H = (FRAME_FEAT_NAMES.index(n) for n in ["vy_mean", "box_w", "box_h"])
FPS_EFF = 25 / C.FRAME_STEP                    # cadence des flux (12,5 Hz)
ASPECT = C.FRAME_SIZE[0] / C.FRAME_SIZE[1]     # largeur / hauteur de l'image


def n_active_frame_feats():
    # Amélioration 2 : les 6 dernières valeurs du descripteur de frame ne sont utilisées que si elle est activée
    return N_FRAME_FEATS if C.USE_REGION_ENERGY else N_BASE_FRAME_FEATS


def clip_feat_names():
    # Noms des caractéristiques de clip, selon les améliorations activées
    fnames = FRAME_FEAT_NAMES[:n_active_frame_feats()]
    names = ([f"mean_{n}" for n in fnames] + [f"std_{n}" for n in fnames]
             + ["dx_mean", "dx_std", "valid_ratio"])
    if C.USE_SPEED_CADENCE:   # amélioration 1
        names += ["speed_h_mean", "speed_h_std", "cad_vy_freq", "cad_vy_power", "cad_bw_freq", "cad_bw_power"]
    return names


def dominant_frequency(sig, valid):
    # Amélioration 1 : fréquence dominante (Hz) d'un signal et part de l'énergie spectrale au pic
    if valid.sum() < 4:
        return 0.0, 0.0
    s = sig.astype(np.float64).copy()
    s[~valid] = s[valid].mean()                       # bouche les frames sans mouvement
    s = (s - s.mean()) * np.hanning(len(s))           # retire la composante continue + fenêtre de Hann
    power = np.abs(np.fft.rfft(s))[1:] ** 2           # [1:] : on ignore la fréquence nulle
    if power.sum() <= 0:
        return 0.0, 0.0
    freqs = np.fft.rfftfreq(len(s), d=1 / FPS_EFF)[1:]
    k = power.argmax()
    return float(freqs[k]), float(power[k] / power.sum())


def clip_features(D, V, CX):
    # Agrège les descripteurs d'un clip (T, 58) en un vecteur de len(clip_feat_names()) valeurs
    Dv = D[V][:, :n_active_frame_feats()]
    cx = CX[V]
    dx = np.abs(np.diff(cx)) if len(cx) > 1 else np.zeros(1)
    parts = [Dv.mean(0), Dv.std(0), [dx.mean(), dx.std(), V.mean()]]
    if C.USE_SPEED_CADENCE:
        # vitesse en hauteurs de corps par seconde : |dx| (fraction de largeur) -> pixels -> / hauteur de la boîte
        h = Dv[:, I_BOX_H]
        speed = (dx * ASPECT / np.maximum((h[1:] + h[:-1]) / 2, 0.05) * FPS_EFF) if len(cx) > 1 else np.zeros(1)
        parts.append([speed.mean(), speed.std(),
                      *dominant_frequency(D[:, I_VY], V), *dominant_frequency(D[:, I_BOX_W], V)])
    return np.concatenate(parts).astype(np.float32)


def make_clips(D, V, CX, clip_len=None, stride=None, min_valid=None):
    # Découpe une vidéo en clips et renvoie la matrice (n_clips, n_caractéristiques).
    # Les paramètres par défaut sont lus au moment de l'appel (utile pour l'amélioration 3).
    clip_len = clip_len or C.CLIP_LEN
    stride = stride or C.CLIP_STRIDE
    min_valid = C.MIN_VALID_RATIO if min_valid is None else min_valid
    feats = []
    T = len(D)
    starts = range(0, max(T - clip_len, 0) + 1, stride) if T >= clip_len else [0]
    for s in starts:
        v = V[s:s + clip_len]
        if v.mean() >= min_valid and v.sum() >= 2:
            feats.append(clip_features(D[s:s + clip_len], v, CX[s:s + clip_len]))
    return np.array(feats, np.float32).reshape(-1, len(clip_feat_names()))


# --- 4.4 Extraction sur tout le dataset (avec cache) ---------------------------------------

CACHE = C.FEAT_DIR / "frame_descriptors.npz"     # cache de la variante PREPROC = "none"


def cache_path():
    # Un fichier de cache par variante de prétraitement ; "none" garde le nom d'origine
    if C.PREPROC == "none":
        return CACHE
    return C.FEAT_DIR / f"frame_descriptors_{C.PREPROC.replace('+', '_')}.npz"


def cache_key():
    # "desc" identifie la version du descripteur de frame (v2 = 58 valeurs, amélioration 2) : si on le modifie,
    # le cache est invalidé et le flux optique est recalculé automatiquement.
    # La variante de prétraitement n'est ajoutée que si elle diffère de "none", pour que le cache d'origine reste valide.
    key = dict(size=C.FRAME_SIZE, step=C.FRAME_STEP, fb=C.FARNEBACK, thr=C.MAG_THRESH,
               minpix=C.MIN_MOVING_PIXELS, bins=C.N_BINS, desc="v2_region_energy")
    if C.PREPROC != "none":
        key["preproc"] = C.PREPROC
    return json.dumps(key, sort_keys=True)


def extract_one(path, preproc="none"):
    # Exécuté dans un processus parallèle : la variante est passée explicitement, car les processus
    # de joblib ne voient pas les modifications de config faites dans le notebook
    C.PREPROC = preproc
    return video_descriptors(read_video(path))


def load_or_extract(meta):
    # Descripteurs frame par frame de toutes les vidéos : relus depuis le cache ou calculés en parallèle
    key, cache = cache_key(), cache_path()
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["key"]) == key and set(meta.video_id) <= set(z["ids"]):
            print("descripteurs rechargés depuis le cache")
            idx = {v: i for i, v in enumerate(z["ids"])}
            return {v: (z["D"][idx[v]], z["V"][idx[v]], z["CX"][idx[v]]) for v in meta.video_id}
    C.ensure_dirs()
    t0 = time.time()
    res = Parallel(n_jobs=C.N_JOBS, backend="loky")(
        delayed(extract_one)(p, C.PREPROC) for p in tqdm(meta.path, desc=f"flux optique ({C.PREPROC})"))
    print(f"extraction terminée en {time.time() - t0:.0f} s")
    ids = meta.video_id.to_numpy()
    obj = lambda k: np.array([r[k] for r in res] + [None], dtype=object)[:-1]
    np.savez(cache, key=key, ids=ids, D=obj(0), V=obj(1), CX=obj(2))
    return {v: r for v, r in zip(ids, res)}


def load_frame_descriptors(meta):
    # Lecture seule du cache (notebooks 04 et suivants) : erreur explicite s'il manque
    key, cache = cache_key(), cache_path()
    if not cache.exists() or str(np.load(cache, allow_pickle=True)["key"]) != key:
        raise FileNotFoundError(f"cache {C.rel(cache)} absent ou obsolète : exécute d'abord "
                                "notebooks/03_pretraitement_features.ipynb")
    return load_or_extract(meta)


# --- Jeu de clips ------------------------------------------------------------------------

def build_clip_dataset(meta, frame_desc):
    X, y, groups, vids = [], [], [], []
    for row in meta.itertuples():
        Cm = make_clips(*frame_desc[row.video_id])
        X.append(Cm)
        y += [row.action] * len(Cm); groups += [row.person] * len(Cm); vids += [row.video_id] * len(Cm)
    clips = pd.DataFrame(dict(video_id=vids, action=y, person=groups))
    clips = clips.merge(meta[["video_id", "split", "scenario"]], on="video_id", how="left")
    return np.vstack(X), clips


def clip_dataset_for(cfg, meta, frame_desc):
    # Applique une configuration de clips (config.CLIP_LEN, ...) et reconstruit le jeu de clips
    C.apply(cfg)
    return build_clip_dataset(meta, frame_desc)


def save_clips(X, clips, tag):
    # Écrit la matrice de caractéristiques (.npy, float32 exact) et la table des clips (.csv)
    C.ensure_dirs()
    np.save(C.FEAT_DIR / f"clips_{tag}.npy", X)
    clips.to_csv(C.FEAT_DIR / f"clips_{tag}.csv", index=False)
    (C.FEAT_DIR / f"clips_{tag}.json").write_text(
        json.dumps(dict(params=C.current_params(), feature_names=clip_feat_names()),
                   ensure_ascii=False, indent=1), encoding="utf-8")


def load_clips(tag):
    # Relit un jeu de clips enregistré par save_clips : (X, clips, infos)
    npy = C.FEAT_DIR / f"clips_{tag}.npy"
    if not npy.exists():
        raise FileNotFoundError(f"{npy} introuvable : exécute d'abord le notebook qui le produit")
    info = json.loads((C.FEAT_DIR / f"clips_{tag}.json").read_text(encoding="utf-8"))
    return np.load(npy), pd.read_csv(C.FEAT_DIR / f"clips_{tag}.csv"), info
