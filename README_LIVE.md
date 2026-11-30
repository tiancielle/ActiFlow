# ActiFlow Live — démo temps réel

Interface web qui affiche en direct la caméra, l'action reconnue par le modèle ActiFlow, les probabilités des 6
classes, le flux optique et la fenêtre temporelle utilisée par le modèle.

## Lancement

Prérequis : l'environnement `.venv` (`setup_env.ps1`) et le modèle `models/action_model.joblib` (notebook `04`).

- **Double-clic sur `start_live.bat`** : ouvre la webcam 0 et le navigateur sur http://127.0.0.1:8765.
- En ligne de commande :

```powershell
.venv\Scripts\python app\actiflow_live.py                      # webcam 0
.venv\Scripts\python app\actiflow_live.py --cam 1              # autre webcam
.venv\Scripts\python app\actiflow_live.py --video data\raw\boxing\person02_boxing_d1_uncomp.avi   # vidéo en boucle
.venv\Scripts\python app\actiflow_live.py --no-browser         # sans ouvrir le navigateur
.venv\Scripts\python app\actiflow_live.py --model perso        # modèle réentraîné avec tes exemples
.venv\Scripts\python app\actiflow_live.py --record-features    # enregistre les descripteurs (notebook 08)
```

Les options sont aussi acceptées par `start_live.bat` (par exemple `start_live.bat --cam 1`). Ctrl+C pour quitter.

**Changer de source sans relancer** : dans la barre de `~/actiflow/camera`,
- **◉ webcam** ouvre la webcam choisie dans la liste (0 à 3) ;
- **⇪ vidéo** importe une vidéo (avi, mp4, mov, mkv, webm…), qui est ensuite lue en boucle ;
- on peut aussi **glisser-déposer** une vidéo n'importe où sur la page.

Les vidéos importées sont copiées dans `outputs/uploads/`, qui n'est pas versionné.

**Journal** : tout est écrit dans `outputs/logs/actiflow_live.log` : événements, requêtes HTTP en erreur et
exceptions avec leur trace. Les erreurs s'affichent aussi dans la console `~/actiflow/logs` de l'interface.

Après une mise à jour du code, **relance le serveur** (Ctrl+C puis `start_live.bat`) : rafraîchir la page ne suffit
pas. Si le serveur n'est pas à jour, l'interface le signale dans sa console.

**Modèle chargé** : par défaut, le modèle de référence `models/action_model.joblib` (notebook `04`), affiché
`MODÈLE KTH` dans la barre d'état. Avec `--model perso`, ou après un réentraînement adopté, le modèle
`models/action_model_perso.joblib` est chargé et affiché `MODÈLE PERSO`. La référence n'est jamais modifiée.

**« Geste non reconnu »** : si `models/ood_detector.joblib` existe (produit par `notebooks/08_diagnostic`), la démo
refuse de répondre quand la confiance est sous le seuil choisi en validation, ou quand le clip est hors de la
distribution de KTH (distance de Mahalanobis). Le modèle a appris 6 actions seulement : sans ce rejet, n'importe
quel geste, par exemple lever la main, était forcément classé dans l'une d'elles.

**Cadence** : le modèle a appris sur un flux toutes les 80 ms (25 img/s, une image sur 2). Pour la webcam et les
vidéos qui ne sont pas à 25 img/s, les images sont choisies **par horodatage** pour viser 12,5 images/s
effectives. L'indicateur « modèle » de la barre d'état affiche les flux calculés par seconde : environ 12,5.

**`--record-features`** : enregistre les descripteurs de tous les clips classés pendant la session dans
`outputs/webcam_session_<date>.npz` (ou `video_session_…` pour une vidéo), toutes les 30 s et en quittant. Les
prédictions ne changent pas. Le notebook `08_diagnostic` compare ces clips à ceux de KTH.

Si le modèle ne se charge pas, l'application démarre quand même en **mode DEMO** : les prédictions sont simulées,
c'est clairement indiqué, mais le flux optique et les mesures de mouvement restent réels.

## Apprendre tes propres gestes

Le modèle ne connaît que les gestes de KTH : par exemple, « faire coucou » y signifie **les deux bras au-dessus de
la tête**, en grands arcs. Pour qu'il reconnaisse tes gestes à toi, comme un coucou d'une main, la barre
« ❯ apprendre » sous la caméra permet de lui en montrer :

1. Choisis l'action dans la liste, puis clique sur **● rec 5 s**. Après un compte à rebours de 3 s, 5 s sont
   enregistrées sans miroir, avec exactement les images que voit le modèle. **↶** supprime le dernier
   exemple.
2. Enregistre **5 à 10 exemples par action** à corriger, en variant un peu la position et la vitesse.
3. Clique sur **⟳ réentraîner**, ou lance `.venv\Scripts\python app\retrain.py`. Le script :
   - entraîne un modèle sur KTH plus tes exemples, avec les mêmes hyperparamètres ;
   - évalue tes exemples par validation croisée groupée par vidéo, et les 9 personnes de test de KTH ;
   - **n'écrit `models/action_model_perso.joblib` que si** tes exemples sont mieux reconnus et que KTH ne perd pas
     plus de 2 points. La démo charge alors ce modèle perso sans redémarrer. Le modèle de référence
     `models/action_model.joblib` n'est jamais modifié.

Le détail des scores apparaît dans la console et dans `outputs/retrain_report.json`. Les exemples sont dans
`data/custom/<action>/`. Pour revenir à la référence : relance la démo sans `--model perso`, ou supprime le modèle
perso avec `.venv\Scripts\python app\retrain.py --restore`.

## Raccourcis

| Touche | Action |
|---|---|
| **W** | ouvrir la webcam |
| **V** | importer une vidéo |
| **M** | miroir de l'affichage (activé par défaut pour la webcam) |
| **P** | pause / reprise |
| **R** | réinitialise la fenêtre temporelle et le lissage |
| **F** | plein écran |

Conseils : caméra fixe, fond simple et bien éclairé, tout le corps visible, action maintenue au moins 2 secondes
(le modèle a besoin d'une fenêtre de 20 flux ≈ 1,6 s).

## Architecture

```
app/
├── actiflow_live.py    serveur Flask + thread de capture
├── adapter.py          appelle le modèle exactement comme 07_demo
├── test_parity.py      test de parité avec 07_demo
├── retrain.py          réentraînement avec tes exemples (data/custom/)
└── static/             interface : index.html, style.css, app.js (sans framework)
start_live.bat          lanceur Windows
```

- **Thread de capture** (`actiflow_live.py`) : lit la webcam (`cv2.CAP_DSHOW` sous Windows) ou la vidéo, appelle
  `ActionAdapter.step(frame)`, encode l'image et le flux optique en JPEG, et met à jour l'état partagé.
- **Adaptateur** (`adapter.py`) : `recognizer.load_model()` puis `recognizer.OnlineRecognizer(model, smooth=8)`,
  comme la cellule webcam de `07_demo`. Il ne réimplémente rien. Il renvoie les probabilités des 6 classes, l'action,
  la confiance, le remplissage de la fenêtre et le statut (`warming`, `no_motion`, `ok` ou `unknown` en cas de
  rejet). La boîte englobante, la
  part de pixels en mouvement et vx/vy viennent du descripteur que le modèle vient de recevoir. Seuls le flux coloré
  et le HOF du radar (8 directions centrées sur E, SE, S…) sont calculés en plus pour l'affichage.
- **Miroir** : le modèle reçoit toujours la frame **non retournée** ; le miroir est appliqué par le navigateur
  (CSS), et la boîte, le radar et vx sont retournés en conséquence.

| Route | Rôle |
|---|---|
| `/` | interface |
| `/video.mjpg`, `/flow.mjpg` | flux MJPEG de l'image et du flux optique |
| `/events` | SSE, ~15 fois par seconde : état complet en JSON + événements `log` |
| `/state` | état courant en JSON (une seule fois) |
| `/control` | `POST {"action": "pause" \| "resume" \| "reset"}` |
| `/record` | `POST {"action": "handwaving"}` : enregistre un exemple (`{"cancel": true}` pour annuler) ; `/record/undo` supprime le dernier |
| `/retrain` | `POST` : lance `retrain.py` en arrière-plan, puis recharge le modèle s'il est adopté |
| `/source` | `POST {"kind": "camera", "cam": 0}` : passe sur une webcam |
| `/upload` | `POST` multipart (`file`) : importe une vidéo et la lit en boucle |

## Test de parité

```powershell
.venv\Scripts\python app\test_parity.py
```

Sur 3 vidéos de test, le test compare l'adaptateur, frame par frame, à la boucle de `07_demo` (action et confiance)
et à un calcul hors ligne indépendant (`read_video` → `video_descriptors` → `clip_features` → `predict_proba`).
Résultat : probabilités identiques bit à bit (écart max 0,0), action et confiance identiques. Le test désactive le
rejet (`ActionAdapter(reject=False)`), qui est évalué dans le notebook `08`.
