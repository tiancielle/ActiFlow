"""Réentraîne le modèle avec KTH + les exemples enregistrés depuis ActiFlow Live.

Les exemples sont dans ``data/custom/<action>/*.avi`` (enregistrés à 25 img/s par le bouton « rec » de l'interface).
Le script :

1. calcule les clips des exemples avec exactement le même pipeline que KTH (``data.read_video`` →
   ``features.video_descriptors`` → ``features.make_clips``) ;
2. mesure la précision de l'ancien modèle sur ces exemples ;
3. estime celle du nouveau modèle par validation croisée **groupée par vidéo** (un exemple n'est jamais à la fois en
   apprentissage et en évaluation) ;
4. entraîne le nouveau modèle sur KTH (train + val) + tous les exemples, avec les mêmes hyperparamètres, et
   vérifie qu'il ne dégrade pas KTH : précision sur les 9 personnes de test, par vidéo ;
5. remplace ``models/action_model.joblib`` seulement si les exemples sont mieux reconnus et que KTH ne perd pas plus
   de ``--max-drop`` point. Le modèle d'origine est sauvegardé une fois dans ``models/action_model_kth.joblib``.

Usage :
    .venv\\Scripts\\python app\\retrain.py              évalue et remplace si c'est mieux
    .venv\\Scripts\\python app\\retrain.py --dry-run    évalue sans rien remplacer
    .venv\\Scripts\\python app\\retrain.py --restore    remet le modèle KTH d'origine

Code de sortie : 0 modèle remplacé (ou restauré), 2 modèle conservé, 1 erreur.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import C, recognizer                     # noqa: E402
from actiflow import data, features                   # noqa: E402

CUSTOM_DIR = C.DATA_DIR / "custom"
BACKUP = C.MODEL_DIR / "action_model_kth.joblib"
REPORT = C.OUT_DIR / "retrain_report.json"


def say(msg):
    print(msg, flush=True)


def custom_videos():
    return [(p, a) for a in C.CLASSES for p in sorted((CUSTOM_DIR / a).glob("*.avi"))]


def custom_clips(videos):
    X, y, g = [], [], []
    for i, (p, a) in enumerate(videos):
        D, V, CX = features.video_descriptors(data.read_video(p))
        Cm = features.make_clips(D, V, CX)
        X.append(Cm)
        y += [a] * len(Cm)
        g += [i] * len(Cm)
    n_feat = len(features.clip_feat_names())
    return (np.vstack(X) if X else np.zeros((0, n_feat), np.float32)), np.array(y), np.array(g)


def fit(base, X, y, w):
    return clone(base).fit(X, y, clf__sample_weight=w)


def per_class(y_true, y_pred):
    return {c: (float((y_pred[y_true == c] == c).mean()) if (y_true == c).any() else None) for c in C.CLASSES}


def main():
    ap = argparse.ArgumentParser(description="réentraîne le modèle avec les exemples de data/custom")
    ap.add_argument("--dry-run", action="store_true", help="évaluer sans remplacer le modèle")
    ap.add_argument("--force", action="store_true", help="remplacer même si les critères ne sont pas remplis")
    ap.add_argument("--restore", action="store_true", help="remettre le modèle KTH d'origine")
    ap.add_argument("--weight", type=float, default=10.0, help="poids d'un clip perso par rapport à un clip KTH")
    ap.add_argument("--max-drop", type=float, default=2.0, help="perte maximale tolérée sur KTH test (points, par vidéo)")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    if args.restore:
        if not BACKUP.exists():
            say("aucune sauvegarde du modèle KTH : rien à restaurer")
            return 2
        shutil.copy2(BACKUP, recognizer.MODEL_PATH)
        say(f"modèle KTH d'origine restauré ({C.rel(recognizer.MODEL_PATH)})")
        return 0

    t0 = time.time()
    current = recognizer.load_model()                   # réapplique aussi les paramètres d'apprentissage
    # le modèle KTH d'origine sert toujours de base et de référence (pas le modèle déjà réentraîné)
    ref_bundle = recognizer.load_model(BACKUP) if BACKUP.exists() else current
    base = ref_bundle["model"]

    videos = custom_videos()
    counts = {a: sum(1 for _, b in videos if b == a) for a in C.CLASSES}
    say("exemples perso : " + ", ".join(f"{a} {n}" for a, n in counts.items() if n) if videos else "exemples perso : aucun")
    if len(videos) < 2:
        say("il faut au moins 2 exemples enregistrés pour réentraîner")
        return 1
    Xc, yc, gc = custom_clips(videos)
    say(f"{len(Xc)} clips extraits de {len(videos)} vidéos perso")
    if len(Xc) == 0:
        say("aucun clip exploitable (pas assez de mouvement dans les exemples ?)")
        return 1

    X, clips, _ = features.load_clips("final")
    tr = clips.split.isin(["train", "val"]).to_numpy()
    Xk, yk = X[tr], clips.action.to_numpy()[tr]
    te = clips[~tr]

    # 1. ancien modèle : KTH test et exemples perso
    _, _, _, k_clip_old, k_vid_old = recognizer.evaluate(base, X[~tr], te)
    pred_old = base.predict(Xc)
    c_old = float((pred_old == yc).mean())
    say(f"ancien modèle : KTH test {k_clip_old:.3f} par clip, {k_vid_old:.3f} par vidéo | exemples perso {c_old:.1%}")

    # 2. nouveau modèle, estimé par validation croisée groupée par vidéo perso
    n_split = min(3, len(np.unique(gc)))
    pred_cv = np.empty(len(yc), dtype=object)
    for k, (a, b) in enumerate(GroupKFold(n_splits=n_split).split(Xc, yc, gc), 1):
        m = fit(base, np.vstack([Xk, Xc[a]]), np.concatenate([yk, yc[a]]),
                np.concatenate([np.ones(len(yk)), np.full(len(a), args.weight)]))
        pred_cv[b] = m.predict(Xc[b])
        say(f"validation croisée sur les exemples perso : pli {k}/{n_split} terminé")
    c_new = float((pred_cv == yc).mean())

    # 3. modèle final : KTH train+val + tous les exemples
    final = fit(base, np.vstack([Xk, Xc]), np.concatenate([yk, yc]),
                np.concatenate([np.ones(len(yk)), np.full(len(yc), args.weight)]))
    _, _, _, k_clip_new, k_vid_new = recognizer.evaluate(final, X[~tr], te)
    say(f"nouveau modèle : KTH test {k_clip_new:.3f} par clip, {k_vid_new:.3f} par vidéo | "
        f"exemples perso {c_new:.1%} (validation croisée)")

    pc_old, pc_new = per_class(yc, pred_old), per_class(yc, pred_cv)
    for c in C.CLASSES:
        if pc_old[c] is not None:
            say(f"   {c:13s} ancien {pc_old[c]:6.1%}  ->  nouveau {pc_new[c]:6.1%}")

    drop = (k_vid_old - k_vid_new) * 100
    better = c_new > c_old
    ok = better and drop <= args.max_drop
    reason = ("exemples mieux reconnus et KTH préservé" if ok else
              "les exemples ne sont pas mieux reconnus" if not better else
              f"KTH test perd {drop:.1f} points par vidéo (max {args.max_drop})")
    replace = (ok or args.force) and not args.dry_run
    if replace:
        if not BACKUP.exists():
            shutil.copy2(recognizer.MODEL_PATH, BACKUP)
            say(f"modèle KTH d'origine sauvegardé dans {C.rel(BACKUP)}")
        recognizer.save_model(final, f"{ref_bundle['name']} + exemples perso")
        say(f"modèle remplacé ({reason})")
    else:
        say(f"modèle conservé ({'simulation --dry-run' if args.dry_run and ok else reason})")

    C.ensure_dirs()
    REPORT.write_text(json.dumps(dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"), videos=len(videos), clips=int(len(Xc)), counts=counts,
        weight=args.weight, kth_test_old=dict(clip=k_clip_old, video=k_vid_old),
        kth_test_new=dict(clip=k_clip_new, video=k_vid_new), custom_old=c_old, custom_new_cv=c_new,
        per_class_old=pc_old, per_class_new_cv=pc_new, replaced=replace, reason=reason,
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"rapport : {C.rel(REPORT)} ({time.time() - t0:.0f} s)")
    return 0 if replace else 2


if __name__ == "__main__":
    sys.exit(main())
