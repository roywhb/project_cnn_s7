# Transfer Learning — plan à implémenter (en groupe)

> Étape prévue **après** le CNN from scratch de `cnn_fruits_jason.ipynb`.
> Elle réutilise les mêmes objets : `train_ds`, `val_ds`, `test_ds`, `CLASS_NAMES`, `NUM_CLASSES`, `IMG_SIZE`.
> L'objectif est de comparer, sur **le même split de données**, le meilleur CNN maison et un réseau pré-entraîné sur ImageNet.

---

## 1. L'idée en deux phrases

Un CNN entraîné sur ImageNet (1,2 M d'images, 1000 classes) a déjà appris, dans ses premières couches, des détecteurs génériques : bords, textures, couleurs, formes.
On **réutilise ces couches (la « base » ou *backbone*)** et on n'entraîne qu'une **nouvelle tête de classification** adaptée à nos classes de fruits.

```
Image ─► [ Backbone pré-entraîné (gelé) ] ─► GlobalAveragePooling ─► Dropout ─► Dense(NUM_CLASSES, softmax)
              features génériques                      nouvelle "tête" entraînée sur nos fruits
```

Pourquoi c'est utile :
- convergence beaucoup plus rapide (peu d'epochs) ;
- de bonnes performances avec peu de données ;
- moins de risque d'overfitting que d'entraîner des millions de poids à partir de zéro.

---

## 2. Les deux stratégies à implémenter (et comparer)

| | **A. Feature extraction** | **B. Fine-tuning** |
|---|---|---|
| Backbone | entièrement **gelé** (`trainable = False`) | on **dégèle les N dernières couches** |
| Ce qui s'entraîne | la tête uniquement | la tête + le haut du backbone |
| Learning rate | normal (`1e-3`, Adam) | **très faible** (`1e-5`) pour ne pas détruire les poids pré-entraînés |
| Quand | toujours en premier | **après** A, une fois la tête convergée |
| Coût | faible (seule la tête apprend) | plus élevé |

> ⚠️ L'ordre A → B est important. Si on fine-tune avec une tête initialisée au hasard, les gros gradients de cette tête se propagent dans le backbone et « cassent » les features pré-entraînées.

---

## 3. Choix du backbone

| Modèle | Params | Remarque |
|---|---|---|
| **MobileNetV2** (recommandé) | ~2,3 M (sans tête) | léger, raisonnable **sur CPU Windows** |
| EfficientNetB0 | ~4 M | très bon compromis précision / taille |
| ResNet50 | ~23,5 M | le classique vu en cours (skip connections), mais lent sur CPU |
| VGG16 | ~14,7 M | simple à expliquer, lourd |

Taille d'entrée : nos images font 100×100. Avec MobileNetV2, on peut :
- garder `IMG_SIZE = (96, 96)`, une taille pour laquelle des poids ImageNet existent (96, 128, 160, 192, 224) ;
- ou redimensionner en `(128, 128)`.

---

## 4. Squelette de code (Keras)

```python
from tensorflow import keras
from tensorflow.keras import layers

IMG_SHAPE = IMG_SIZE + (3,)

# ---------- A. Feature extraction ----------
base = keras.applications.MobileNetV2(
    input_shape=IMG_SHAPE, include_top=False, weights="imagenet"
)
base.trainable = False                     # on gèle TOUT le backbone

inputs = keras.Input(shape=IMG_SHAPE)
x = data_augmentation(inputs)              # même augmentation que le CNN maison
# ATTENTION : chaque backbone a SON preprocessing (MobileNetV2 attend des pixels dans [-1, 1]).
# Nos datasets sont en [0, 255] (la normalisation du CNN maison est une couche Rescaling DANS le modèle),
# donc on remplace simplement Rescaling(1/255) par le preprocess_input du backbone.
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)                # training=False : BatchNorm du backbone en mode inférence
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
tl_model = keras.Model(inputs, outputs)

tl_model.compile(optimizer=keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])
tl_model.summary()          # vérifier : "Non-trainable params" ≈ taille du backbone
history_fe = tl_model.fit(train_ds, validation_data=val_ds, epochs=5,
                          callbacks=[early_stopping])

# ---------- B. Fine-tuning ----------
base.trainable = True
fine_tune_at = len(base.layers) - 30       # on ne dégèle que les ~30 dernières couches
for layer in base.layers[:fine_tune_at]:
    layer.trainable = False

# OBLIGATOIRE : recompiler après avoir changé .trainable, avec un LR très faible
tl_model.compile(optimizer=keras.optimizers.Adam(1e-5),
                 loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])
history_ft = tl_model.fit(train_ds, validation_data=val_ds,
                          epochs=10,
                          initial_epoch=history_fe.epoch[-1] + 1,
                          callbacks=[early_stopping])

tl_model.evaluate(test_ds)
```

---

## 5. Pièges classiques (ils tombent souvent à l'oral)

1. **Mauvais preprocessing.** Chaque modèle a sa fonction `preprocess_input` (MobileNetV2 : [-1, 1] ; ResNet50 : soustraction de la moyenne BGR de chaque canal). Avec la mauvaise échelle, les features n'ont plus de sens.
2. **Oublier de recompiler** après `trainable = True/False`. La modification n'est alors pas prise en compte.
3. **BatchNormalization pendant le fine-tuning.** Il faut appeler `base(x, training=False)`, sinon les statistiques (moyenne/variance) apprises sur ImageNet sont écrasées par celles de petits batches.
4. **LR trop grand en fine-tuning.** Les poids pré-entraînés sont détruits et l'accuracy s'effondre.
5. **Comparer sur des splits différents.** Il faut le même `test_ds` que le CNN maison pour une comparaison honnête.

---

## 6. Ce qu'on doit montrer dans la présentation

- [ ] Courbes loss/accuracy (train vs val) pour A et B, avec la frontière A→B marquée.
- [ ] Tableau comparatif final :

| Modèle | Params entraînables | Params totaux | Test accuracy | Temps / epoch |
|---|---|---|---|---|
| CNN baseline (scratch) | | | | |
| CNN régularisé (scratch) | | | | |
| MobileNetV2 — feature extraction | | | | |
| MobileNetV2 — fine-tuning | | | | |

- [ ] Matrice de confusion du meilleur modèle.
- [ ] Test sur quelques **vraies photos** (prises au téléphone, sur un fond qui n'est pas blanc). C'est là que le transfer learning devrait faire une vraie différence, parce que Fruits-360 = fond blanc uniforme.

---

## 7. Questions d'oral à préparer

- Pourquoi geler le backbone au début ?
- Pourquoi un learning rate plus faible pour le fine-tuning ?
- Que fait `GlobalAveragePooling2D` et pourquoi pas `Flatten` ? (beaucoup moins de paramètres, moins d'overfitting)
- Combien de paramètres a la tête ? `(1280 + 1) × NUM_CLASSES` pour MobileNetV2 (1280 = nombre de canaux en sortie du backbone).
- Pourquoi les premières couches sont-elles plus « génériques » que les dernières ?
- Feature extraction vs fine-tuning : dans quel cas choisir l'un ou l'autre ? (peu de données et domaine proche d'ImageNet → feature extraction ; plus de données ou domaine différent → fine-tuning)
