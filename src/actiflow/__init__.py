"""ActiFlow : reconnaissance d'actions humaines (KTH) par flux optique + Random Forest / SVM.

Modules :
- ``config``     : paramètres (dossiers, flux optique, clips, améliorations, grilles) ;
- ``data``       : téléchargement du dataset, métadonnées, lecture et prétraitement des vidéos ;
- ``features``   : flux optique, descripteurs par frame, clips, cache sur disque ;
- ``recognizer`` : modèles, évaluation, reconnaissance en flux continu (démo vidéo / webcam).

Les paramètres modifiables se changent via le module : ``config.USE_REGION_ENERGY = False``.
"""
from . import config, data, features, recognizer

__all__ = ["config", "data", "features", "recognizer"]
__version__ = "1.0.0"
