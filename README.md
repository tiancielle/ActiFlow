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
│   └── recognizer.py             modèles (RF / SVM), évaluation, reconnaissance en flux continu + affichage
├── notebooks/
│   ├── 01_dataset.ipynb                  téléchargement et organisation → data/metadata.csv
│   ├── 02_exploration.ipynb              statistiques et visualisation du dataset
│   ├── 03_pretraitement_features.ipynb   phases 1 et 2 → cache des descripteurs
│   ├── 04_apprentissage.ipynb            phase 3 : Random Forest vs SVM → models/
│   ├── 05_evaluation.ipynb               phase 4 : scores, matrices de confusion
│   ├── 06_ablation.ipynb                 apport de chaque amélioration
│   └── 07_demo.ipynb                     vidéo annotée + démo webcam
├── archive/                      notebook unique d'origine et version baseline
├── docs/images/                  figures du README
├── data/                         (non versionné) zips, vidéos, cache des features
├── models/                       (non versionné) modèle entraîné
├── outputs/                      (non versionné) figures et vidéos générées
├── requirements.txt
├── pyproject.toml
└── setup_env.ps1                 création de l'environnement sous Windows
```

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

Exécute les notebooks **dans l'ordre**. Chacun lit sur disque ce que le précédent a produit, donc un notebook déjà exécuté n'a pas besoin d'être relancé.

| Notebook | Durée indicative | Produit |
|---|---|---|
| `01_dataset` | téléchargement ≈ 1 Go | `data/raw/<action>/*.avi`, `data/metadata.csv` |
| `02_exploration` | < 1 min | figures |
| `03_pretraitement_features` | ≈ 2–15 min la 1ʳᵉ fois (cache ensuite) | `data/features/` |
| `04_apprentissage` | ≈ 6–15 min (3 fenêtres comparées par CV) | `models/action_model.joblib` |
| `05_evaluation` | < 1 min | `outputs/confusion_matrix.png` |
| `06_ablation` | quelques minutes | `outputs/ablation.png` |
| `07_demo` | — | `outputs/demo_*.mp4`, fenêtre webcam |

**Démo webcam** : dans `07_demo.ipynb`, mets `RUN_WEBCAM = True` (touche **q** pour quitter). Pour de bons résultats, place la caméra fixe devant un fond simple, avec tout le corps visible.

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

Python 3.12 · OpenCV · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · joblib · Jupyter

## Références

- C. Schüldt, I. Laptev, B. Caputo. *Recognizing Human Actions: A Local SVM Approach*. ICPR 2004.
- G. Farnebäck. *Two-Frame Motion Estimation Based on Polynomial Expansion*. SCIA 2003.
- I. Laptev, M. Marszałek, C. Schmid, B. Rozenfeld. *Learning Realistic Human Actions from Movies*. CVPR 2008.
- H. Wang, A. Kläser, C. Schmid, C.-L. Liu. *Action Recognition by Dense Trajectories*. CVPR 2011.

## Auteur

**Mohamed Lemine Ould Cheikh El Moustaphe**, EMSI Rabat.
