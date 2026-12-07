Projet S7 Neural Networks
Jason ZOH - Roy WEHBE - Yohan ALLOUCHE

Détection de fruits & Frais vs Pourris 

## Fichiers
- `cnn_fruits_jason.ipynb` : CNN from scratch sur Fruits-360 (10 classes), régularisation, évaluation (version de Jason)
- `TRANSFER_LEARNING.md` : plan du transfer learning à implémenter en groupe

## Installation (Windows)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Le notebook télécharge lui-même les images utiles (~270 Mo) dans `data/` par un clone Git partiel du dépôt officiel `fruits-360/fruits-360-100x100`. Le dataset Kaggle complet fait 9,6 Go.