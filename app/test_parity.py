"""Test de parité : l'adaptateur d'ActiFlow Live donne exactement les mêmes résultats que 07_demo.

Pour 3 vidéos de test (personnes de test, actions différentes), on compare frame par frame :

1. **avec la boucle de 07_demo** : ``OnlineRecognizer(model, smooth=8)`` et ``rec.update(frame)`` donnent
   l'action et la confiance, qui doivent être identiques à celles de l'adaptateur ;
2. **avec un calcul indépendant hors ligne** : ``data.read_video`` → ``features.video_descriptors`` →
   ``features.clip_features`` → ``predict_proba`` sur chaque fenêtre de ``CLIP_LEN`` flux, puis moyenne des
   ``smooth`` dernières prédictions. Les probabilités des 6 classes doivent être égales bit à bit.

Lancement : ``.venv\\Scripts\\python app\\test_parity.py`` (code de sortie 0 si tout est identique).
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import SMOOTH, ActionAdapter, C, recognizer           # noqa: E402
from actiflow import data, features                                 # noqa: E402

VIDEOS = ["person02_boxing_d1_uncomp", "person22_walking_d2_uncomp", "person05_handwaving_d4_uncomp"]


def frames_of(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def offline_probabilities(path, model, order, smooth=SMOOTH):
    """Probabilités attendues après chaque frame brute, calculées en bloc sur la vidéo entière."""
    D, V, CX = features.video_descriptors(data.read_video(path))
    n_raw = sum(1 for _ in frames_of(path))
    probas, out, cur = deque(maxlen=smooth), [], np.zeros(len(C.CLASSES))
    for i in range(n_raw):
        if i % C.FRAME_STEP == 0:
            k = i // C.FRAME_STEP                      # k flux disponibles après cette frame
            if k >= C.CLIP_LEN:
                s = slice(k - C.CLIP_LEN, k)
                v = V[s]
                if v.mean() >= C.MIN_VALID_RATIO and v.sum() >= 2:
                    probas.append(model.predict_proba(features.clip_features(D[s], v, CX[s])[None])[0])
                    cur = np.mean(probas, axis=0)[order]
                else:
                    cur = np.zeros(len(C.CLASSES))
        out.append(cur)
    return np.array(out)


def main():
    meta = data.load_metadata().set_index("video_id")
    ok_all = True
    for vid in VIDEOS:
        row = meta.loc[vid]
        assert row.split == "test", vid
        path = C.RAW_DIR / row.action / f"{vid}.avi"

        ad = ActionAdapter(reject=False)                # parité du modèle seul (le rejet est testé dans 08)
        assert ad.mode == "MODEL", ad.error
        ref = recognizer.OnlineRecognizer(ad.model, smooth=SMOOTH)     # boucle de 07_demo
        P, same_label, n = [], True, 0
        for frame in frames_of(path):
            label, conf = ref.update(frame)
            r = ad.step(frame)
            if r["status"] == "ok":
                same_label &= (r["action"], r["confidence"]) == (label, conf)
            else:
                same_label &= label in ("...", "aucun mouvement")
            P.append([r["probabilities"][c] for c in C.CLASSES])
            n += 1
        P = np.array(P)
        Q = offline_probabilities(path, ad.model, ad.order)
        same_p = P.shape == Q.shape and np.array_equal(P, Q)
        n_pred = int((P.sum(1) > 0).sum())
        pred = [C.CLASSES[int(p.argmax())] for p in P if p.sum() > 0]
        major = max(set(pred), key=pred.count) if pred else "-"
        print(f"{vid:34s} {n:4d} frames, {n_pred:4d} avec prédiction | "
              f"probabilités identiques : {same_p} (écart max {np.abs(P - Q).max() if P.shape == Q.shape else 'n/a'}) | "
              f"action/confiance identiques à 07_demo : {same_label} | vrai : {row.action}, "
              f"action majoritaire : {major} ({pred.count(major) / max(len(pred), 1):.0%} des frames)")
        ok_all &= same_p and same_label
    print("PARITÉ OK" if ok_all else "PARITÉ ÉCHOUÉE")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
