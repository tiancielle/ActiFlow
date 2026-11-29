"""ActiFlow Live : démo de reconnaissance d'actions en temps réel dans le navigateur.

Lancement (depuis la racine du projet) :
    .venv\\Scripts\\python app\\actiflow_live.py                 webcam 0, ouvre le navigateur
    .venv\\Scripts\\python app\\actiflow_live.py --cam 1         autre caméra
    .venv\\Scripts\\python app\\actiflow_live.py --video data\\raw\\boxing\\person02_boxing_d1_uncomp.avi
    ... --no-browser                                         sans ouvrir le navigateur

Un thread de capture lit la caméra (ou la vidéo, en boucle), appelle le modèle via ``adapter.ActionAdapter`` et
publie l'état. Le serveur Flask sert l'interface (``app/static``), deux flux MJPEG (image et flux optique), un flux
SSE d'état (~15 fois par seconde) et une route de contrôle (pause, reprise, reset).
"""
import argparse
import itertools
import json
import logging
import traceback
import os
import subprocess
import re
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:                                                    # avertissements internes d'OpenCV (caméra absente...) : on
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)   # les remplace par nos propres messages
except AttributeError:
    pass
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from adapter import DIRECTIONS, ActionAdapter, C, flow_image    # noqa: E402

HOST, PORT = "127.0.0.1", 8765
SSE_HZ = 15
CUSTOM_DIR = C.DATA_DIR / "custom"                          # exemples perso : data/custom/<action>/*.avi
REC_SECONDS, REC_COUNTDOWN = 5, 3                           # durée d'un exemple et compte à rebours (s)
STABLE_S = 1.0                                             # durée minimale d'une action pour être journalisée
API_VERSION = 3                                            # comparée par app.js : détecte un serveur pas relancé
LOG_FILE = C.OUT_DIR / "logs" / "actiflow_live.log"         # journal sur disque (non versionné)
UPLOAD_DIR = C.OUT_DIR / "uploads"                         # vidéos importées depuis l'interface (non versionné)
VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
SCORES = dict(cv=0.872, test_video=0.889, test_clip=0.814)   # notebooks 04 et 05 (SVM retenu)


file_log = logging.getLogger("actiflow_live")
MODEL_FPS = 25                                              # cadence des vidéos KTH d'apprentissage


def rate(times):
    """Cadence (images/s) mesurée sur une liste d'instants."""
    t = list(times)
    return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0


def setup_file_log():
    """Journal sur disque : événements de l'application, requêtes HTTP en erreur et exceptions."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(LOG_FILE, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    ansi = re.compile(r"\x1b\[[0-9;]*m")                # couleurs de la console werkzeug, inutiles dans un fichier
    h.addFilter(lambda r: setattr(r, "msg", ansi.sub("", str(r.msg))) or True)
    file_log.addHandler(h)
    file_log.setLevel(logging.INFO)
    file_log.propagate = False
    wz = logging.getLogger("werkzeug")                 # requêtes HTTP (dont les 404 et 500)
    wz.addHandler(h)
    file_log.info("=" * 60 + f" démarrage (pid {os.getpid()}, API {API_VERSION})")


class Live:
    """Source vidéo + modèle + état partagé entre le thread de capture et les requêtes HTTP."""

    def __init__(self, cam=0, video=None):
        self.cam, self.video = cam, (Path(video) if video else None)
        self.kind = "video" if self.video else "camera"
        self.source_name = self.video.name if self.video else f"webcam {cam}"
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.logs, self._log_id = deque(maxlen=300), itertools.count(1)
        self.jpeg = {"video": (0, None), "flow": (0, None)}
        self.paused, self.stop_flag, self._reset_req = False, False, False
        self.cap, self.source_ok, self.fps_video = None, False, 25.0
        self.frames, self.t_read = 0, deque(maxlen=30)
        self.latency = deque(maxlen=30)
        self.last_key, self.started = None, time.time()
        self.result = None
        self._switch = None                              # changement de source demandé par l'interface
        self._pending = None                             # changement d'action en attente de confirmation (journal)
        self.t_fed, self._acc, self._fps_checked = deque(maxlen=30), 0.0, False
        self.rec = None                                  # enregistrement d'un exemple en cours
        self.last_recorded = None
        self.retraining, self._reload_req = False, False
        self.load_adapter()

    def load_adapter(self):
        self.log("info", "chargement du modèle…")
        self.adapter = ActionAdapter()
        if self.adapter.mode == "MODEL":
            self.log("ok", f"modèle chargé : {self.adapter.model_name} (CLIP_LEN = {C.CLIP_LEN}, "
                           f"lissage = {self.adapter.smooth})")
        else:
            self.log("error", f"modèle indisponible ({self.adapter.error})")
            self.log("warn", "mode DEMO : prédictions simulées, le flux optique reste réel")

    # --- exemples personnels : enregistrement et réentraînement ---------------------------
    @staticmethod
    def custom_counts():
        return {a: len(list((CUSTOM_DIR / a).glob("*.avi"))) for a in C.CLASSES}

    def start_record(self, action, seconds=REC_SECONDS, countdown=REC_COUNTDOWN):
        if action not in C.CLASSES:
            return "action inconnue"
        if self.rec is not None:
            return "un enregistrement est déjà en cours"
        if not self.source_ok:
            return "aucune source vidéo ouverte"
        t = time.time()
        self.rec = dict(action=action, phase="countdown", t_rec=t + countdown, t_end=t + countdown + seconds,
                        seconds=seconds, writer=None, path=None, n=0)
        self.log("info", f"enregistrement d'un exemple « {action} » dans {countdown} s : mets-toi en position")
        return None

    def _record_frame(self, frame):
        # appelé avec chaque image transmise au modèle (donc à 25 img/s), non retournée
        rec = self.rec
        if rec is None:
            return
        now = time.time()
        if rec["phase"] == "countdown":
            if now < rec["t_rec"]:
                return
            rec["phase"] = "recording"
            d = CUSTOM_DIR / rec["action"]
            d.mkdir(parents=True, exist_ok=True)
            rec["path"] = d / f"custom_{time.strftime('%Y%m%d_%H%M%S')}.avi"
            h, w = frame.shape[:2]
            rec["writer"] = cv2.VideoWriter(str(rec["path"]), cv2.VideoWriter_fourcc(*"MJPG"), MODEL_FPS, (w, h))
            self.log("info", f"● enregistrement en cours ({rec['seconds']} s)…")
        if now < rec["t_end"]:
            rec["writer"].write(frame)
            rec["n"] += 1
            return
        self._finish_record()

    def _finish_record(self, cancel=False):
        rec, self.rec = self.rec, None
        if rec is None:
            return
        if rec["writer"] is not None:
            rec["writer"].release()
        min_frames = (C.CLIP_LEN + 2) * C.FRAME_STEP
        if cancel or rec["n"] < min_frames:
            if rec["path"] is not None:
                Path(rec["path"]).unlink(missing_ok=True)
            if not cancel:
                self.log("warn", f"exemple trop court ({rec['n']} images, minimum {min_frames}) : supprimé")
            else:
                self.log("info", "enregistrement annulé")
            return
        self.last_recorded = rec["path"]
        n = self.custom_counts()[rec["action"]]
        self.log("ok", f"exemple enregistré : {rec['action']} ({rec['n']} images) · {n} exemple(s) pour cette action")

    def undo_record(self):
        p = self.last_recorded
        if p is None or not Path(p).exists():
            return "aucun exemple récent à supprimer"
        Path(p).unlink()
        self.last_recorded = None
        self.log("info", f"dernier exemple supprimé ({Path(p).parent.name})")
        return None

    def start_retrain(self):
        if self.retraining:
            return "réentraînement déjà en cours"
        if sum(self.custom_counts().values()) < 2:
            return "enregistre au moins 2 exemples avant de réentraîner"
        self.retraining = True
        threading.Thread(target=self._retrain, name="retrain", daemon=True).start()
        return None

    def _retrain(self):
        self.log("info", "réentraînement : KTH + exemples perso (environ 1 min)…")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        try:
            p = subprocess.Popen([sys.executable, str(APP_DIR / "retrain.py")], cwd=str(C.PROJECT_DIR), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace")
            for line in p.stdout:
                if line.strip():
                    self.log("info", "retrain │ " + line.rstrip())
            rc = p.wait()
            if rc == 0:
                self.log("ok", "réentraînement terminé : nouveau modèle adopté, rechargement…")
                self._reload_req = True
            elif rc == 2:
                self.log("warn", "réentraînement terminé : l'ancien modèle est conservé (voir les scores ci-dessus)")
            else:
                self.log("error", f"réentraînement en échec (code {rc})")
        except Exception as e:
            self.log("error", f"réentraînement impossible : {type(e).__name__}: {e}")
        finally:
            self.retraining = False

    # --- journal ------------------------------------------------------------------------
    def log(self, level, msg):
        entry = dict(id=next(self._log_id), t=time.time(), level=level, msg=msg)
        self.logs.append(entry)
        print(f"[{time.strftime('%H:%M:%S')}] {level:5s} {msg}", flush=True)
        file_log.log(logging.ERROR if level == "error" else logging.WARNING if level == "warn" else logging.INFO,
                     "%-6s %s", level, msg)

    def logs_since(self, last_id):
        return [e for e in list(self.logs) if e["id"] > last_id]

    # --- source -------------------------------------------------------------------------
    def open_source(self):
        if self.video:
            cap = cv2.VideoCapture(str(self.video))
        else:
            # DirectShow sous Windows (ouverture rapide) ; si échec, Media Foundation puis le backend par défaut
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
            for backend in backends:
                cap = cv2.VideoCapture(self.cam, backend)
                if cap.isOpened() and cap.read()[0]:
                    break
                file_log.info("webcam %s : échec avec le backend %s", self.cam, backend)
                cap.release()
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            return False
        self.cap = cap
        self.fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1 <= self.fps_video <= 120:
            self.fps_video = 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.log("ok", f"{'vidéo' if self.video else 'caméra'} ouverte : {self.source_name} ({w}×{h}, "
                       f"{self.fps_video:.0f} fps)")
        return True

    def close_source(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None

    def switch(self, kind, cam=0, video=None):
        """Demande un changement de source ; appliqué par le thread de capture (seul à toucher la caméra)."""
        self._switch = (kind, int(cam), Path(video) if video else None)

    def _apply_switch(self):
        kind, cam, video = self._switch
        self._switch = None
        self._finish_record(cancel=True)
        self.close_source()
        self.kind, self.cam, self.video = kind, cam, (video if kind == "video" else None)
        self.source_name = video.name if self.video else f"webcam {cam}"
        self.source_ok, self.paused = False, False
        self.adapter.reset()
        self.last_key = None
        self.t_read.clear(); self.t_fed.clear()
        self._acc, self._fps_checked = 0.0, False
        with self.cond:                                  # plus d'image de l'ancienne source
            self.jpeg = {k: (fid + 1, None) for k, (fid, _) in self.jpeg.items()}
            self.result = None
        self.log("info", f"changement de source : {self.source_name}")

    # --- boucle de capture --------------------------------------------------------------
    def run(self):
        fail_logged = False
        while not self.stop_flag:
            if self._switch is not None:
                self._apply_switch()
                fail_logged = False
            if self._reload_req:                         # nouveau modèle après réentraînement
                self._reload_req = False
                self.load_adapter()
                self.last_key = None
            if self.cap is None:
                if self.open_source():
                    self.source_ok, fail_logged = True, False
                else:
                    self.source_ok = False
                    if not fail_logged:
                        hint = ""
                        if self.kind == "camera":
                            hint = (" : cette caméra n'existe peut-être pas (essaie la webcam 0)" if self.cam > 0 else
                                    " : caméra utilisée par une autre application ou non autorisée dans Windows ?")
                        self.log("error", f"impossible d'ouvrir {self.source_name}{hint} — nouvel essai toutes les 5 s")
                        fail_logged = True
                    for _ in range(50):                  # attente interrompue par un changement de source
                        if self._switch is not None or self.stop_flag:
                            break
                        time.sleep(0.1)
                    continue
            if self._reset_req:
                self._reset_req = False
                self.adapter.reset()
                self.last_key = None
                self.log("info", "fenêtre temporelle et lissage réinitialisés")
            if self.paused:
                time.sleep(0.05)
                continue

            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                if self.video:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.adapter.reset()
                    self.last_key = None
                    self.log("info", "fin de la vidéo : lecture en boucle")
                else:
                    self.log("error", "caméra perdue : reconnexion…")
                    self.close_source()
                    self.source_ok = False
                continue

            self.frames += 1
            self.t_read.append(time.perf_counter())
            self.check_source_fps()
            if self.feed_model():
                self._record_frame(frame)                # exemple perso : mêmes images que le modèle (25 img/s)
                r = self.adapter.step(frame)             # le modèle reçoit la frame NON retournée
                self.t_fed.append(time.perf_counter())
                self.latency.append(r["latency_ms"])
                self.publish(frame, r)
                self.log_changes(r)
            else:
                self.publish(frame, None)                # image affichée, mais pas transmise au modèle

            if self.video:                               # rythme réel de la vidéo
                dt = 1 / self.fps_video - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
        self.close_source()

    # --- cadence : le modèle a appris sur des vidéos à 25 img/s (FRAME_STEP = 2 → un flux toutes les 80 ms) ---
    def source_fps(self):
        if self.video:
            return self.fps_video
        return rate(self.t_read)                         # webcam : cadence mesurée (la valeur annoncée est peu fiable)

    def feed_model(self):
        # Rééchantillonnage à MODEL_FPS : une source à 30 img/s transmet 5 images sur 6 au modèle.
        # À 25 img/s ou moins, toutes les images sont transmises (cas des vidéos KTH : rien ne change).
        fps = self.source_fps()
        if fps <= MODEL_FPS * 1.04:
            return True
        self._acc += MODEL_FPS / fps
        if self._acc >= 1:
            self._acc -= 1
            return True
        return False

    def check_source_fps(self):
        if self._fps_checked or len(self.t_read) < self.t_read.maxlen:
            return
        self._fps_checked = True
        fps = self.source_fps()
        if fps < MODEL_FPS * 0.8:
            self.log("warn", f"la source ne fournit que {fps:.0f} img/s (le modèle attend {MODEL_FPS}) : les mouvements "
                             "paraîtront plus rapides. Éclaire davantage la scène (les webcams ralentissent dans le noir).")
        elif fps > MODEL_FPS * 1.04:
            self.log("info", f"source à {fps:.0f} img/s : rééchantillonnée à {MODEL_FPS} img/s pour le modèle")

    def publish(self, frame, r):
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if r is None:
            with self.cond:
                if ok:
                    self.jpeg["video"] = (self.jpeg["video"][0] + 1, jpg.tobytes())
                self.cond.notify_all()
            return
        flow_jpg = None
        if r["flow"] is not None:
            vis = cv2.resize(flow_image(r["flow"]), (320, 240), interpolation=cv2.INTER_LINEAR)
            flow_jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        with self.cond:
            if ok:
                self.jpeg["video"] = (self.jpeg["video"][0] + 1, jpg.tobytes())
            if flow_jpg is not None:
                self.jpeg["flow"] = (self.jpeg["flow"][0] + 1, flow_jpg)
            r = {k: v for k, v in r.items() if k != "flow"}
            if r["motion"] is None and self.result is not None:   # frame sautée : on garde le dernier mouvement
                r["motion"] = self.result.get("motion")
            self.result = r
            self.cond.notify_all()

    def log_changes(self, r):
        # un changement n'est journalisé que s'il dure au moins STABLE_S secondes (évite le défilement quand la
        # prédiction hésite entre deux actions)
        key, now = (r["status"], r["action"]), time.time()
        if key == self.last_key:
            self._pending = None
            return
        if self._pending is None or self._pending[0] != key:
            self._pending = (key, now)
            return
        if now - self._pending[1] < STABLE_S:
            return
        self._pending = None
        self.last_key = key
        if r["status"] == "warming":
            self.log("info", f"fenêtre temporelle : remplissage ({C.CLIP_LEN} flux)")
        elif r["status"] == "no_motion":
            self.log("warn", "aucun mouvement détecté")
        else:
            fr = C.CLASSES_FR.get(r["action"], r["action"])
            self.log("action", f"action : {r['action']} ({fr}) · {r['confidence']:.0%}")

    # --- accès depuis HTTP ----------------------------------------------------------------
    def wait_jpeg(self, kind, last, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg[kind][0] != last or self.stop_flag, timeout=timeout)
            return self.jpeg[kind]

    def snapshot(self):
        with self.lock:
            r = dict(self.result) if self.result else None
        fps, fps_model = rate(self.t_read), rate(self.t_fed)
        if r is None:
            r = dict(probabilities={c: 0.0 for c in C.CLASSES}, action=None, confidence=0.0, fill=0.0,
                     window=[], status="warming", processed=False, motion=None, energy=[], latency_ms=0.0)
        m = r.get("motion")
        dominant = None
        if m and m["valid"] and sum(m["hof"]) > 0:
            dominant = DIRECTIONS[int(np.argmax(m["hof"]))]
        return dict(
            record=self.record_state(), custom=self.custom_counts(), retraining=self.retraining,
            api=API_VERSION, mode=self.adapter.mode, model=self.adapter.model_name, model_error=self.adapter.error,
            source=dict(kind=self.kind, name=self.source_name, ok=self.source_ok, cam=self.cam),
            paused=self.paused, fps=round(fps, 1), fps_model=round(fps_model, 1), model_fps_target=MODEL_FPS,
            latency_ms=round(float(np.mean(self.latency)) if self.latency else 0.0, 1),
            frames=self.frames, clip_len=C.CLIP_LEN, classes=C.CLASSES, classes_fr=C.CLASSES_FR,
            directions=DIRECTIONS, dominant=dominant, scores=SCORES, uptime=round(time.time() - self.started, 1),
            status=r["status"], action=r["action"], confidence=r["confidence"],
            action_fr=C.CLASSES_FR.get(r["action"]) if r["action"] else None,
            probabilities=r["probabilities"], fill=r["fill"], window=r["window"], motion=m,
            energy=r["energy"], step_latency_ms=r["latency_ms"],
        )

    def record_state(self):
        rec = self.rec
        if rec is None:
            return None
        now = time.time()
        remaining = rec["t_rec"] - now if rec["phase"] == "countdown" else rec["t_end"] - now
        return dict(action=rec["action"], phase=rec["phase"], remaining=max(0.0, round(remaining, 1)),
                    seconds=rec["seconds"])

    def control(self, action):
        if action == "pause" and not self.paused:
            self.paused = True
            self.log("info", "pause")
        elif action == "resume" and self.paused:
            self.paused = False
            if self.kind == "camera":                    # les images d'avant la pause ne sont plus contiguës
                self._reset_req = True
            self.log("info", "reprise")
        elif action == "reset":
            self._reset_req = True
        elif action not in ("pause", "resume"):
            return False
        return True


def create_app(live):
    app = Flask(__name__, static_folder=str(APP_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024        # vidéos jusqu'à 1 Go

    @app.after_request
    def log_errors(resp):
        # toute requête en erreur apparaît dans la console de l'interface et dans le fichier journal
        if resp.status_code >= 400 and request.path != "/favicon.ico":
            live.log("error", f"HTTP {resp.status_code} sur {request.method} {request.path}")
        return resp

    @app.errorhandler(Exception)
    def on_exception(e):
        if hasattr(e, "code") and hasattr(e, "get_response"):     # erreur HTTP normale (404, 413...)
            return e
        file_log.error("exception sur %s %s\n%s", request.method, request.path, traceback.format_exc())
        live.log("error", f"erreur serveur sur {request.path} : {type(e).__name__}: {e}")
        return jsonify(ok=False, error=f"{type(e).__name__}: {e}"), 500

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    def mjpeg(kind):
        def gen():
            last = 0
            while not live.stop_flag:
                fid, jpg = live.wait_jpeg(kind, last)
                if fid == last:
                    continue
                last = fid
                if jpg is None:                          # source changée : pas encore de nouvelle image
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                       + b"\r\n\r\n" + jpg + b"\r\n")
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/video.mjpg")
    def video():
        return mjpeg("video")

    @app.get("/flow.mjpg")
    def flow():
        return mjpeg("flow")

    @app.get("/state")
    def state():
        return jsonify(live.snapshot())

    @app.get("/events")
    def events():
        def gen():
            last = 0
            yield "retry: 1000\n\n"
            while not live.stop_flag:
                for e in live.logs_since(last):
                    last = e["id"]
                    yield f"event: log\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps(live.snapshot(), ensure_ascii=False)}\n\n"
                time.sleep(1 / SSE_HZ)
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/control")
    def control():
        body = request.get_json(silent=True) or {}
        action = body.get("action") or request.args.get("action", "")
        if not live.control(action):
            return jsonify(ok=False, error=f"action inconnue : {action}"), 400
        return jsonify(ok=True, paused=live.paused)

    @app.post("/record")
    def record():
        # {"action": "handwaving"} : compte à rebours puis enregistrement d'un exemple de REC_SECONDS s
        body = request.get_json(silent=True) or {}
        if body.get("cancel"):
            live._finish_record(cancel=True)
            return jsonify(ok=True)
        err = live.start_record(body.get("action", ""))
        return (jsonify(ok=False, error=err), 400) if err else jsonify(ok=True)

    @app.post("/record/undo")
    def record_undo():
        err = live.undo_record()
        return (jsonify(ok=False, error=err), 400) if err else jsonify(ok=True)

    @app.post("/retrain")
    def retrain():
        err = live.start_retrain()
        return (jsonify(ok=False, error=err), 400) if err else jsonify(ok=True)

    @app.post("/source")
    def source():
        # {"kind": "camera", "cam": 0} : passe sur une webcam
        body = request.get_json(silent=True) or {}
        if body.get("kind") != "camera":
            return jsonify(ok=False, error="kind doit valoir 'camera' (pour une vidéo : POST /upload)"), 400
        live.switch("camera", cam=body.get("cam", 0))
        return jsonify(ok=True)

    @app.post("/upload")
    def upload():
        # vidéo envoyée depuis le navigateur (bouton ou glisser-déposer) : enregistrée puis lue en boucle
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify(ok=False, error="aucun fichier reçu"), 400
        name = secure_filename(f.filename) or "video"
        if Path(name).suffix.lower() not in VIDEO_EXT:
            return jsonify(ok=False, error=f"format non pris en charge ({', '.join(sorted(VIDEO_EXT))})"), 400
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / name
        f.save(dest)
        cap = cv2.VideoCapture(str(dest))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            dest.unlink(missing_ok=True)
            return jsonify(ok=False, error="OpenCV ne sait pas lire cette vidéo"), 400
        live.log("ok", f"vidéo importée : {name} ({dest.stat().st_size / 1e6:.1f} Mo)")
        live.switch("video", video=dest)
        return jsonify(ok=True, name=name)

    return app


def main():
    ap = argparse.ArgumentParser(description="ActiFlow Live : reconnaissance d'actions en temps réel")
    ap.add_argument("--cam", type=int, default=0, help="index de la webcam (défaut : 0)")
    ap.add_argument("--video", help="vidéo lue en boucle à la place de la webcam")
    ap.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    ap.add_argument("--port", type=int, default=PORT, help=f"port HTTP (défaut : {PORT})")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):              # console Windows en cp1252 : évite les erreurs d'encodage
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    if args.video and not Path(args.video).exists():
        sys.exit(f"vidéo introuvable : {args.video}")
    setup_file_log()
    live = Live(cam=args.cam, video=args.video)
    live.log("info", f"journal enregistré dans {C.rel(LOG_FILE)}")
    threading.excepthook = lambda a: live.log(          # une exception du thread de capture ne passe plus inaperçue
        "error", f"thread {a.thread.name} arrêté : {a.exc_type.__name__}: {a.exc_value}") or file_log.error(
        "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))
    threading.Thread(target=live.run, name="capture", daemon=True).start()

    url = f"http://{HOST}:{args.port}"
    print(f"ActiFlow Live : {url}  (Ctrl+C pour quitter)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        create_app(live).run(host=HOST, port=args.port, threaded=True, debug=False, use_reloader=False)
    except OSError as e:
        print(f"impossible de démarrer le serveur sur le port {args.port} : {e}", file=sys.stderr)
        return 1
    finally:
        live.stop_flag = True
        with live.cond:
            live.cond.notify_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
