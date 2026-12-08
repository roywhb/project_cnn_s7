Projet S7 Neural Networks
Jason ZOH - Roy WEHBE - Yohan ALLOUCHE

# Classification de fruits : CNN et transfer learning

Lien du dataset : https://www.kaggle.com/datasets/moltean/fruits (Fruits-360, version 100x100)

## Contenu

| Fichier | Rôle |
|---|---|
| `project.ipynb` | **Le projet complet** : CNN de base, data augmentation, transfer learning (MobileNetV2 gelé puis fine-tuné, VGG16), test sur des fruits jamais vus, matrices de confusion, Grad-CAM |
| `main.ipynb` | Première version : le CNN de base seul |
| `download_data.py` | Télécharge uniquement les dossiers Training et Test du dataset dans `data/fruits-360/` |
| `GUIDE_ORAL.md` | Préparation de l'oral : répartition, résultats, questions probables et réponses |

## Lancer le projet

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py            # ~830 Mo
jupyter notebook project.ipynb     # ou l'ouvrir dans VS Code
```

Le notebook tourne entièrement sur CPU (environ 1h15 sur 2 cœurs, beaucoup moins avec un GPU).
Les poids ImageNet de MobileNetV2 et VGG16 sont téléchargés automatiquement par Keras au premier lancement.

## Résultats (exécution complète sur CPU)

| Expérience | Précision | Paramètres entraînés |
|---|---|---|
| A. CNN de base | 94,7 % | 2,45 M |
| B. CNN + data augmentation | 85,3 % | 2,45 M |
| C. MobileNetV2 gelé | 94,8 % | 13 k |
| D. MobileNetV2 fine-tuné | **98,2 %** | 1,85 M |
| E. VGG16 gelé | 97,5 % | 5 k |
| F. CNN + augmentation, fruits jamais vus | **81,0 %** | 2,45 M |
| F. MobileNetV2 gelé, fruits jamais vus | 68,1 % | 13 k |
| F. VGG16 gelé, fruits jamais vus | 75,2 % | 5 k |

Lignes A à E : jeu de test officiel. Lignes F : un dossier entier (un fruit physique) par type retiré de l'entraînement.

