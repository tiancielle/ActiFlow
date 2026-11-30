# ActiFlow : reconnaissance d'actions humaines par flux optique

> Reconnaître automatiquement l'action d'une personne dans une vidéo (marcher, jogger, courir, boxer,
> faire coucou, applaudir) avec des méthodes classiques de vision par ordinateur, exécutables sur CPU.

Projet académique de computer vision (EMSI Rabat, 5ᵉ année Ingénierie Informatique et Réseaux).
Sujet 22 : *Introduction to Human Action Recognition*.

---

## Résultats

Évaluation sur **9 personnes jamais vues pendant l'apprentissage** (découpage officiel KTH, par personne).

| Modèle | Validation croisée | Test par clip (1,6 s) | Test par vidéo |
|---|---|---|---|
| Random Forest (baseline) | 0,845 | 0,800 | 0,866 |
| SVM RBF (baseline) | 0,863 | 0,808 | 0,880 |
| **SVM RBF + améliorations 1 et 2 (final)** | **0,872** | **0,814** | **0,889** |

- Les actions de **déplacement** (marcher, jogger, courir) ne sont presque jamais confondues avec les actions **sur place** (boxer, coucou, applaudir).
- Les confusions restantes sont **jogging ↔ running** et **handwaving ↔ boxing / handclapping**.
- Pour comparaison, les méthodes classiques à base de descripteurs HOG/HOF locaux atteignent environ 92 % sur KTH, et l'article d'origine du dataset (Schüldt et al., 2004) environ 72 %.

![Étude d'ablation](docs/images/ablation.png)
![Matrice de confusion](docs/images/confusion_matrix.png)

---

## Pipeline

| Phase | Traitement | Outils |
|---|---|---|
| **1. Prétraitement** | Niveaux de gris, redimensionnement 160×120, sous-échantillonnage temporel (1 frame sur 2, soit 12,5 fps) | OpenCV |
| **2. Extraction de caractéristiques** | Flux optique dense de **Farneback** → masque de mouvement → boîte englobante → histogrammes d'orientation du flux (**HOF**) sur la boîte et ses 4 quadrants + statistiques de vitesse, de forme et de répartition de l'énergie | OpenCV, NumPy |
| **3. Apprentissage** | Découpage en clips de 20 flux (1,6 s, 50 % de chevauchement), agrégation moyenne/écart-type → **Random Forest** et **SVM RBF**, hyperparamètres par `GridSearchCV` + `GroupKFold` par personne | Scikit-Learn |
| **4. Reconnaissance** | Prédiction par clip, vote par vidéo (moyenne des probabilités), reconnaissance en temps réel (vidéo et webcam) avec lissage temporel | Scikit-Learn, OpenCV |

```
vidéo ──► gris + 160×120 + 12,5 fps ──► flux optique Farneback ──► descripteur par frame (58 valeurs)
      ──► clips de 1,6 s ──► agrégation (125 valeurs) ──► SVM ──► action
```

---

## Dataset : KTH Human Actions

- 6 actions × 25 personnes × 4 scénarios (extérieur, extérieur avec zoom, vêtements différents, intérieur), soit **599 vidéos** (une vidéo manque dans le dataset d'origine).
- Caméra fixe, 160×120 pixels, 25 fps.
- Source : https://www.csc.kth.se/cvap/actions/. Usage non commercial, citer Schüldt, Laptev & Caputo (ICPR 2004).

| Ensemble | Personnes |
|---|---|
| Apprentissage + validation | 1, 4, 11–21, 23–25 |
| Test | 2, 3, 5–10, 22 |

Le dataset **n'est pas inclus dans le dépôt** (≈ 1 Go). Il est téléchargé et organisé automatiquement par le notebook `01_dataset.ipynb`.

> Si le navigateur bloque le téléchargement (« ne peut pas être téléchargé de manière sécurisée »), utilise PowerShell :
> ```powershell
> mkdir data\zips -Force
> foreach ($a in "walking","jogging","running","boxing","handwaving","handclapping") {
>     curl.exe -L -o "data\zips\$a.zip" "https://www.csc.kth.se/cvap/actions/$a.zip"
> }
> ```

---

## Structure du projet

```
actiflow/
├── src/actiflow/                 code commun (importé par les notebooks)
│   ├── config.py                 chemins et paramètres
│   ├── data.py                   téléchargement, organisation, métadonnées, lecture et prétraitement des vidéos
│   ├── features.py               flux optique, descripteurs, clips, cache
│   ├── preprocessing.py          variantes de prétraitement avant le flux optique (config.PREPROC)
│   └── recognizer.py             modèles (RF / SVM), évaluation, reconnaissance en flux continu + affichage
├── notebooks/
│   ├── 01_dataset.ipynb                  téléchargement et organisation → data/metadata.csv
│   ├── 02_exploration.ipynb              statistiques et visualisation du dataset
│   ├── 02b_acquisition_representation.ipynb   acquisition, compression, quantification, Nyquist, projection
│   ├── 03_pretraitement_features.ipynb   phases 1 et 2 → cache des descripteurs
│   ├── 03a_contraste_histogrammes.ipynb  histogrammes, égalisation, gamma, CLAHE, interpolation, géométrie
│   ├── 03b_debruitage_filtrage.ipynb     bruit de KTH, filtres, MSE/PSNR/SSIM, Wiener, Sobel
│   ├── 04_apprentissage.ipynb            phase 3 : Random Forest vs SVM → models/
│   ├── 05_evaluation.ipynb               phase 4 : scores, matrices de confusion
│   ├── 06_ablation.ipynb                 apport de chaque amélioration
│   ├── 06b_ablation_pretraitement.ipynb  prétraitement CLAHE / gaussien / médian, choisi par CV
│   ├── 07_demo.ipynb                     vidéo annotée + démo webcam
│   └── 08_diagnostic.ipynb               intégrité, overfitting, calibration, écart de domaine, rejet
├── app/                          démo temps réel ActiFlow Live (Flask + interface web, voir README_LIVE.md)
├── archive/                      notebook unique d'origine et version baseline
├── docs/images/                  figures du README
├── data/                         (non versionné) zips, vidéos, cache des features
├── models/                       (non versionné) modèle entraîné
├── outputs/                      (non versionné) figures et vidéos générées
├── requirements.txt
├── pyproject.toml
├── setup_env.ps1                 création de l'environnement sous Windows
└── start_live.bat                lance la démo temps réel (double-clic)
```
.\start_live.bat 
---

## Installation (Windows)

Prérequis : **Python 3.10 à 3.12**, installé depuis https://www.python.org en cochant « Add python.exe to PATH ».

```powershell
git clone https://github.com/<ton-compte>/actiflow.git
cd actiflow
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # une seule fois
.\setup_env.ps1                                        # crée l'environnement « actiflow » + kernel Jupyter
.\.venv\Scripts\activate
pip install -e .                                       # installe le package src/actiflow
jupyter lab
```

Dans Jupyter ou VS Code, sélectionne le kernel **Python (actiflow)**.

<details>
<summary>Installation sous macOS / Linux</summary>

```bash
python3 -m venv .venv --prompt actiflow
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m ipykernel install --user --name actiflow --display-name "Python (actiflow)"
jupyter lab
```
</details>

---

## Utilisation

Exécute les notebooks **dans l'ordre**. Chacun lit sur disque ce que le précédent a produit, donc un notebook déjà exécuté n'a pas besoin d'être relancé. Les notebooks `02b`, `03a` et `03b` illustrent les notions de traitement d'image utilisées par le pipeline ; ils ne produisent que des figures et peuvent être sautés sans casser le pipeline.

| Notebook | Durée indicative | Produit |
|---|---|---|
| `01_dataset` | téléchargement ≈ 1 Go | `data/raw/<action>/*.avi`, `data/metadata.csv` |
| `02_exploration` | < 1 min | figures |
| `02b_acquisition_representation` | ≈ 1–3 min | figures (calcule le cache de `03` s'il manque) |
| `03_pretraitement_features` | ≈ 2–15 min la 1ʳᵉ fois (cache ensuite) | `data/features/` |
| `03a_contraste_histogrammes` | ≈ 1–2 min | figures (utilise le modèle de `04` pour le test du miroir) |
| `03b_debruitage_filtrage` | ≈ 1–2 min | figures |
| `04_apprentissage` | ≈ 6–15 min (3 fenêtres comparées par CV) | `models/action_model.joblib` |
| `05_evaluation` | < 1 min | `outputs/confusion_matrix.png` |
| `06_ablation` | quelques minutes | `outputs/ablation.png` |
| `06b_ablation_pretraitement` | ≈ 30 min la 1ʳᵉ fois (flux recalculé pour 4 variantes) | `data/features/frame_descriptors_<variante>.npz`, `outputs/ablation_pretraitement.*` |
| `07_demo` | — | `outputs/demo_*.mp4`, fenêtre webcam |
| `08_diagnostic` | ≈ 5–10 min | `models/ood_detector.joblib` (seuils de rejet de la démo), `outputs/diagnostic_*.png` |

`03a` utilise le modèle entraîné : à la toute première exécution, lance-le après `04`.

**Démo webcam** : dans `07_demo.ipynb`, mets `RUN_WEBCAM = True` (touche **q** pour quitter). Pour de bons résultats, place la caméra fixe devant un fond simple, avec tout le corps visible. L'image affichée est retournée (effet miroir), mais le modèle reçoit la frame non retournée.

---

## Démo temps réel

**ActiFlow Live** est une interface web, sous forme de terminal sur fond pastel, qui affiche en direct :
- la caméra, avec la boîte de suivi ;
- l'action reconnue et sa confiance ;
- les probabilités des 6 classes ;
- le flux optique ;
- le radar HOF ;
- la fenêtre temporelle ;
- une frise des 60 dernières secondes et un journal.

Double-clic sur `start_live.bat`, ou :

```powershell
.venv\Scripts\python app\actiflow_live.py                 # webcam, ouvre http://127.0.0.1:8765
.venv\Scripts\python app\actiflow_live.py --video data\raw\boxing\person02_boxing_d1_uncomp.avi
```

Dans l'interface, les boutons **webcam** et **vidéo** changent de source sans relancer, et on peut aussi glisser-déposer
une vidéo sur la page.

Raccourcis : **W** webcam, **V** vidéo, **M** miroir, **P** pause, **R** reset, **F** plein écran.

Le modèle est appelé exactement comme dans `07_demo` (`app/adapter.py`). `app/test_parity.py` vérifie sur 3 vidéos
de test que les probabilités sont identiques frame par frame.

La barre **« ❯ apprendre »** permet d'enregistrer tes propres exemples depuis la webcam, puis de réentraîner le modèle
(`app/retrain.py`). Le modèle réentraîné est écrit à part (`models/action_model_perso.joblib`) et n'est adopté que
s'il reconnaît mieux tes exemples sans dégrader KTH ; le modèle de référence n'est jamais modifié.

Avec les seuils du notebook `08`, la démo affiche **« geste non reconnu »** quand la confiance est trop faible ou
que le geste sort de la distribution de KTH, au lieu de forcer l'une des 6 actions.

Détails dans [README_LIVE.md](README_LIVE.md).

---

## Étude d'ablation

| Étape | CV | Test clip | Test vidéo |
|---|---|---|---|
| Baseline | 0,863 | 0,808 | 0,880 |
| + Amélioration 1 : vitesse normalisée par la taille de la personne + cadence des pas | 0,868 | 0,811 | 0,884 |
| + Amélioration 2 : énergie du mouvement par zone + bande au-dessus de la tête | 0,872 | 0,814 | 0,889 |
| + Amélioration 3 : réglage de la fenêtre des clips (choix par CV) | 0,872 | 0,814 | 0,889 |

- **Amélioration 1** : la vitesse exprimée en « tailles de corps par seconde » sépare bien marcher (1,3), jogger (1,8) et courir (2,9). Sur des clips de 1,6 s, la cadence reste en revanche trop grossière pour distinguer jogging et running.
- **Amélioration 2** : c'est le plus gros gain en validation croisée. La confusion coucou/boxe persiste, car la boîte englobante suit les bras levés : sans repère fixe sur le corps, « au-dessus de la tête » n'est pas mesurable.
- **Amélioration 3** : la validation croisée a conservé la configuration d'origine (20 flux, ≥ 50 % de frames en mouvement). Les clips plus courts doublent les exemples de running, mais chacun porte moins d'information.

Toutes les configurations ont été choisies **par validation croisée uniquement**. L'ensemble de test n'a servi qu'à l'évaluation finale.

### Prétraitement d'intensité (`06b_ablation_pretraitement`)

Même SVM, mêmes hyperparamètres et même fenêtre de clips ; seule change la transformation appliquée à chaque frame avant le flux optique (`config.PREPROC`). Règle fixée à l'avance : adopter une variante seulement si elle gagne au moins 0,5 point en validation croisée.

| Variante | CV | Écart | Plis gagnés |
|---|---|---|---|
| `none` (retenue) | 0,872 | — | — |
| `gaussian3` (noyau gaussien 3×3) | 0,877 | +0,499 point | 3 / 5 |
| `median3` | 0,841 | −3,1 points | 1 / 5 |
| `clahe+gaussian3` | 0,843 | −2,9 points | 1 / 5 |
| `clahe` | 0,835 | −3,7 points | 1 / 5 |

Aucune variante n'atteint le seuil : `PREPROC = "none"` est conservé et les résultats ci-dessus sont inchangés. CLAHE, recalculée à chaque frame, double les faux mouvements sur le fond (notebook `03b`) et fait perdre 3,7 points ; le gain du gaussien n'est pas régulier d'un pli à l'autre.

---

## Notions de traitement d'image appliquées

Les notebooks `02b`, `03a` et `03b` présentent chaque notion dans sa propre section : définition, implémentation écrite dans le notebook, exemple de vérification sur de petites valeurs, comparaison avec la fonction OpenCV ou scikit-image équivalente, puis application aux vidéos KTH. Seules les variantes de prétraitement réellement utilisées par le pipeline sont dans `src/actiflow/preprocessing.py`.

| Notion | Application dans ActiFlow |
|---|---|
| Chaîne d'acquisition (`02b`) | KTH : MPEG-4 (FMP4) 160×120, 25 images/s, compressé malgré le nom `_uncomp` ; webcam : capteur Bayer, 640×480 |
| Taille mémoire et compression (`02b`) | frame KTH 18,8 Kio, webcam 900 Kio ; taux de compression réel 4,8 : 1 sur les 599 vidéos → passage en gris et réduction à 160×120 |
| Conversion RGB → gris (`02b`) | R = G = B sur 99,5 % des pixels KTH : la conversion en gris de `data.preprocess` ne perd rien |
| Capteur Bayer et dématriçage (`02b`) | fausses couleurs jusqu'à 105 niveaux sur les contours : écart de domaine entre la webcam et KTH |
| Quantification (`02b`) | 4 bits : 33,7 dB, 2 bits : 18,1 dB → 8 bits nécessaires au flux optique |
| Échantillonnage et théorème de Nyquist-Shannon (`02b`) | rythmes des gestes de 0,6 à 3,6 Hz < 6,25 Hz → `FRAME_STEP = 2` sûr, `FRAME_STEP = 4` replierait la marche |
| Aliasing et filtrage passe-bas (`02b`) | moiré mesuré : `INTER_NEAREST` 90,2 vs `INTER_AREA` 11,9 → `INTER_AREA` pour réduire la webcam |
| Modèle sténopé et projection perspective (`02b`) | hauteur apparente selon le scénario (zoom d2) ; normalisation de la vitesse (amélioration 1) et ses limites ; pas de calibration nécessaire |
| Histogramme et histogramme cumulé (`03a`) | histogrammes par scénario : l'intérieur est plus sombre (126 contre 180), avec une dynamique comparable |
| Égalisation d'histogramme (`03a`) | formule écrite à la main, comparée à `cv2.equalizeHist` (qui envoie le niveau le plus sombre sur 0) |
| Étirement de dynamique (`03a`) | identique à `cv2.normalize` ; conserve la forme de l'histogramme |
| Correction gamma (`03a`) | identique à `skimage.exposure.adjust_gamma` ; éclaircit les frames d'intérieur |
| CLAHE (`03a`, `03b`, `06b`) | variante `clahe` du pipeline : contraste local, mais double les faux mouvements → −3,7 points en validation croisée, non retenue |
| Interpolation : plus proche voisin, bilinéaire, bicubique (`03a`) | bilinéaire identique à `cv2.remap` ; choix de la méthode de redimensionnement |
| Transformations géométriques en coordonnées homogènes (`03a`) | miroir de la webcam : flux exactement transformé (vx → −vx), modèle invariant à 89 % → `07_demo` ne retourne que l'image affichée |
| Rééchantillonnage inverse (`03a`) | identique à `cv2.warpAffine` ; 75 % de trous en sens direct |
| Bruit gaussien, impulsionnel et de Poisson (`03b`) | bruit réel de KTH σ ≈ 0,8 à 2,2 niveaux, compression douce, flou de mouvement non mesurable |
| Filtre moyenneur (`03b`) | identique à `cv2.blur` ; étale les valeurs aberrantes |
| Filtre médian (`03b`, `06b`) | identique à `cv2.medianBlur` ; meilleur contre le bruit impulsionnel ; variante `median3` : −3,1 points, non retenue |
| Filtre gaussien (`03b`, `06b`) | identique à `cv2.filter2D` ; −38 % de faux mouvements ; variante `gaussian3` : +0,499 point, sous le seuil d'adoption |
| Filtre bilatéral (`03b`) | meilleur contre le bruit gaussien, inefficace contre le bruit impulsionnel |
| Gestion des bords (`03b`) | 4 conventions identiques à OpenCV ; `BORDER_REFLECT` pour la variante `gaussian3` |
| MSE, PSNR et SSIM (`03b`) | identiques à scikit-image et `cv2.PSNR` ; évaluation des filtres de débruitage |
| Filtre de Wiener (`03b`) | efficace avec la bonne PSF, néfaste avec une PSF fausse → pas de déconvolution dans le pipeline |
| Gradient et filtre de Sobel (`03b`) | le HOF du pipeline est un HOG calculé sur le flux au lieu du gradient ; problème d'ouverture : le flux n'est mesurable que là où l'image est texturée (λ_min du tenseur de structure > 0) |

---

## Limites

- **Caméra fixe obligatoire** : un mouvement de caméra est confondu avec celui de la personne.
- **Une seule personne par scène** : la boîte englobante du mouvement suppose un seul acteur.
- **Running** reste la classe la plus difficile (≈ 57 % par clip), car le coureur sort rapidement du champ.
- **Écart de domaine avec la webcam** : la distance, l'éclairage et le cadrage diffèrent de KTH.

## Perspectives

- Une boîte « personne » stable sur tout le clip (soustraction de fond), pour servir de repère corporel.
- Des fenêtres plus longues pour mesurer la cadence des pas.
- Une compensation du mouvement de caméra (homographie), pour passer à UCF101.
- Des caractéristiques de squelette (MediaPipe Pose) ou des *Dense Trajectories*.

---

## Technologies

Python 3.12 · OpenCV · NumPy · pandas · scikit-learn · scikit-image · Matplotlib · Seaborn · joblib · Jupyter

## Références

- C. Schüldt, I. Laptev, B. Caputo. *Recognizing Human Actions: A Local SVM Approach*. ICPR 2004.
- G. Farnebäck. *Two-Frame Motion Estimation Based on Polynomial Expansion*. SCIA 2003.
- I. Laptev, M. Marszałek, C. Schmid, B. Rozenfeld. *Learning Realistic Human Actions from Movies*. CVPR 2008.
- H. Wang, A. Kläser, C. Schmid, C.-L. Liu. *Action Recognition by Dense Trajectories*. CVPR 2011.

## Auteur

**NASRI Hiba & SABIR Malak**, EMSI Rabat.
