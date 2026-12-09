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

## Lancer le projet

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py            # ~830 Mo (la 2e cellule du notebook fait la même chose)
jupyter notebook project.ipynb     # ou l'ouvrir dans VS Code
```

Les résultats ci-dessous viennent d'une exécution sur un GPU T4 (Google Colab) : environ 10 min d'entraînement au total.
Le notebook tourne aussi sur CPU, mais beaucoup plus lentement.
Les poids ImageNet de MobileNetV2 et VGG16 sont téléchargés automatiquement par Keras au premier lancement.

## Résultats (exécution complète sur GPU T4)

| Expérience | Précision | Paramètres entraînés |
|---|---|---|
| A. CNN de base | 97,4 % | 2,45 M |
| B. CNN + data augmentation | 93,3 % | 2,45 M |
| C. MobileNetV2 gelé | 93,9 % | 13 k |
| D. MobileNetV2 fine-tuné | **98,9 %** | 1,85 M |
| E. VGG16 gelé | 97,4 % | 5 k |
| F. CNN + augmentation, fruits jamais vus | 63,0 % | 2,45 M |
| F. MobileNetV2 gelé, fruits jamais vus | 68,0 % | 13 k |
| F. VGG16 gelé, fruits jamais vus | **76,0 %** | 5 k |

Lignes A à E : jeu de test officiel. Lignes F : un dossier entier (un fruit physique) par type retiré de l'entraînement.

