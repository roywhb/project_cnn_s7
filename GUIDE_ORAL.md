# Guide de préparation à l'oral

Chaque membre est interrogé seul sur le code, les choix d'implémentation et les concepts.
**Chacun doit donc pouvoir expliquer tout le notebook**, et pas seulement sa partie.

## Répartition proposée pour la présentation

| Membre | Partie présentée | Sections du notebook |
|---|---|---|
| Membre 1 | Dataset, chargement, CNN de base, data augmentation | 1 à 5 (expériences A, B) |
| Membre 2 | Transfer learning : MobileNetV2 gelé, fine-tuning, VGG16 | 6 à 8 (expériences C, D, E) |
| Membre 3 | Test sur fruits jamais vus, résultats, Grad-CAM, conclusion | 9 à 12 (expérience F) |

Le choix de qui présente quoi vous appartient. Gardez seulement l'ordre : il suit le fil logique du projet.

## Le fil du projet en 4 phrases

1. Un petit CNN entraîné de zéro reconnaît déjà très bien les 10 fruits sur le jeu de test officiel.
2. Le transfer learning (MobileNetV2 pré-entraîné sur ImageNet) fait encore mieux, avec beaucoup moins de paramètres entraînés.
3. Mais le jeu de test de Fruits-360 contient d'autres images **des mêmes fruits physiques** que l'entraînement : il est trop facile.
4. Sur des fruits jamais vus (dossiers entiers retirés de l'entraînement), le score baisse, et c'est là qu'on voit quel modèle généralise vraiment.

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

### Les messages à retenir

1. **Le transfer learning gagne sur le test officiel** : MobileNetV2 fine-tuné atteint 98,2 % (126 erreurs contre 366 pour le CNN de base). Même gelé, avec seulement 12 810 poids entraînés, il égale le CNN de base qui en entraîne 2,45 millions.
2. **Le fine-tuning apporte les derniers points** : de 94,8 % (gelé) à 98,2 %.
3. **La data augmentation fait baisser le score officiel** (94,7 % → 85,3 %) : la tâche d'entraînement est plus difficile et 10 époques ne suffisent pas (la précision d'entraînement monte encore à la fin). En plus, le test officiel récompense la mémorisation.
4. **Mais c'est le meilleur modèle sur des fruits jamais vus (81 %)**. Tous les modèles perdent 15 à 30 points sur ce test honnête : le test officiel mesure « reconnaître ce fruit à nouveau », pas « reconnaître une nouvelle pomme ».
5. **Certains échecs viennent du dataset** : la mangue retirée est la verte (`Mango 1`), il ne reste que la rouge pour l'entraînement, d'où 0 % pour tous les modèles. Le citron retiré (`Lemon Meyer 1`) est de couleur orange. Avec 2 à 5 fruits physiques par type pour la plupart des classes, un modèle ne peut pas apprendre toutes les couleurs possibles d'un fruit.
6. **Une erreur corrigée en cours de route** (bon exemple à raconter) : par défaut, les rotations et zooms de Keras remplissent les coins par *reflet* de l'image, ce qui créait de faux morceaux de fruit. On a mis `fill_mode="constant", fill_value=255` pour remplir en blanc comme le vrai fond.


## Questions probables et réponses

### Données

**Pourquoi limiter à 1000 images par classe (`MAX_PER_CLASS`) ?**
Pour équilibrer les classes. Il y a 30 dossiers de pommes et 2 de mangues. Sans limite, le modèle verrait surtout des pommes et pourrait avoir un bon score en répondant souvent « Apple ».

**Pourquoi mélanger (`np.random.permutation`) avant l'entraînement ?**
Les images sont chargées fruit par fruit. `validation_split=0.2` prend les 20 % *derniers* : sans mélange, la validation ne contiendrait que des ananas.

**Pourquoi 96x96 ?**
MobileNetV2 a des poids ImageNet publiés pour 96x96 (parmi d'autres tailles). Les images d'origine font 100x100, on ne perd presque rien. Tous les modèles utilisent la même taille pour que la comparaison soit juste.

**Quelle est la différence entre entraînement, validation et test ?**
Entraînement : les poids apprennent dessus. Validation : on la regarde à chaque époque pour régler les choix (early stopping, hyperparamètres) ; le modèle ne s'entraîne pas dessus mais nos choix en dépendent. Test : utilisé une seule fois à la fin, c'est le score qu'on rapporte.

### CNN

**Que fait une convolution ?**
Un filtre (ici 3x3 sur 3 canaux, donc 27 poids + 1 biais) glisse sur l'image et calcule à chaque position une somme pondérée. Le résultat est une *feature map* qui est forte là où le motif du filtre est présent. Les poids des filtres sont appris.

**Pourquoi un CNN plutôt qu'un réseau dense ?**
Partage des poids (le même filtre partout : beaucoup moins de paramètres), connexions locales (un pixel est lié à ses voisins), et une certaine invariance à la position grâce au pooling.

**Nombre de paramètres d'une couche Conv2D ?**
`(taille_noyau x taille_noyau x canaux_entrée + 1) x nombre_filtres`. Exemple : première couche `(3x3x3 + 1) x 32 = 896`. Deuxième : `(3x3x32 + 1) x 64 = 18 496`.

**Pourquoi la couche Dense a autant de paramètres ?**
`Flatten` donne 12 x 12 x 128 = 18 432 valeurs, chacune reliée aux 128 neurones : 18 432 x 128 + 128 = 2 359 424 paramètres, soit l'essentiel du modèle. C'est pour ça que MobileNetV2 utilise un `GlobalAveragePooling2D` à la place.

**Rôle de `padding="same"` ?**
Ajoute des zéros autour de l'image pour que la sortie ait la même taille que l'entrée. Sans lui, chaque convolution 3x3 enlève 2 pixels.

**Rôle du MaxPooling ?**
Garde le maximum de chaque bloc 2x2 : divise la taille par 2, réduit les calculs, et rend le modèle moins sensible à la position exacte d'un motif.

**Pourquoi ReLU ?**
Sans fonction d'activation non linéaire, empiler des couches revient à une seule fonction linéaire. ReLU (max(0, x)) est simple à calculer et évite l'écrasement des gradients qu'on a avec sigmoid ou tanh.

**Softmax et sparse categorical crossentropy ?**
Softmax transforme les 10 sorties en probabilités qui somment à 1. La crossentropy vaut `-log(probabilité donnée à la bonne classe)` : elle punit fortement une mauvaise réponse sûre d'elle. « Sparse » : les labels sont des entiers (0 à 9) et non des vecteurs one-hot.

**Adam ?**
Une descente de gradient qui adapte le pas de chaque poids, à partir de la moyenne des gradients récents (momentum) et de leur variance. Bon choix par défaut, learning rate 1e-3.

**Dropout ?**
Pendant l'entraînement, met à zéro au hasard une partie des neurones (50 % ici). Le réseau ne peut pas dépendre de quelques neurones, ce qui limite le surapprentissage. Désactivé en prédiction.

**Early stopping ?**
Arrête l'entraînement quand la perte de validation ne s'améliore plus depuis 3 époques, et remet les meilleurs poids (`restore_best_weights=True`).

**Comment voit-on le surapprentissage ?**
La précision d'entraînement monte mais celle de validation stagne ou baisse ; la perte de validation remonte.

### Data augmentation

**Principe ?**
À chaque époque, chaque image est légèrement modifiée (retournement, rotation, zoom, décalage, luminosité, contraste). Le modèle ne peut pas mémoriser les pixels exacts et apprend ce qui reste constant : forme, couleur, texture.

**Pourquoi la précision d'entraînement est plus basse avec augmentation ?**
Les images d'entraînement sont plus difficiles (modifiées), alors que la validation et le test ne sont pas augmentés. Ce n'est pas un problème.

**L'augmentation est-elle appliquée au test ?**
Non. Les couches `Random...` de Keras ne sont actives qu'à l'entraînement.

**Pourquoi `RandomBrightness` avant `Rescaling` ?**
Par défaut, elle suppose des pixels entre 0 et 255.

### Transfer learning

**Principe ?**
Réutiliser un réseau entraîné sur un grand jeu de données (ImageNet : 1,2 million d'images, 1000 classes). Ses premières couches détectent des motifs généraux (bords, couleurs, textures) utiles pour presque toutes les images. On remplace seulement le classifieur final.

**Feature extraction vs fine-tuning ?**
Feature extraction : le backbone est gelé (`trainable = False`), on n'entraîne que la nouvelle tête. Fine-tuning : ensuite, on dégèle les dernières couches du backbone et on les ajuste avec un learning rate très faible.

**Pourquoi d'abord geler, puis fine-tuner ?**
Au début, la tête est aléatoire : ses grosses erreurs enverraient de gros gradients dans le backbone et détruiraient ce qu'il a appris. On entraîne donc la tête d'abord.

**Pourquoi un learning rate 100 fois plus petit (1e-5) en fine-tuning ?**
Les poids pré-entraînés sont déjà bons. On veut les ajuster légèrement, pas les remplacer.

**Pourquoi ne dégeler que les dernières couches (à partir de la couche 100) ?**
Les premières couches détectent des motifs très généraux, déjà utiles. Les dernières sont plus spécifiques aux classes d'ImageNet : ce sont elles qu'il faut adapter. Moins de poids à entraîner limite aussi le surapprentissage.

**Pourquoi garder la BatchNormalization gelée (`training=False`) ?**
La BatchNorm garde une moyenne et une variance calculées sur ImageNet. Si on la met en mode entraînement, ces statistiques sont remplacées par celles de nos petits batches, ce qui perturbe tout le réseau.

**Pourquoi `Rescaling(1/127.5, offset=-1)` pour MobileNetV2 ?**
MobileNetV2 a été entraîné avec des pixels entre -1 et 1. Il faut lui donner la même échelle, sinon ses filtres ne reconnaissent plus rien. VGG16 a un autre prétraitement (`vgg16.preprocess_input` : passage en BGR et soustraction du pixel moyen d'ImageNet).

**Pourquoi MobileNetV2 ?**
Il est léger (2,2 millions de paramètres) grâce aux *depthwise separable convolutions* : une convolution par canal, puis une convolution 1x1 pour mélanger les canaux, ce qui coûte environ 8 à 9 fois moins de calcul qu'une convolution classique 3x3. Il s'entraîne vite même sur CPU.

**Qu'est-ce qu'un bloc « inverted residual » ?**
Le bloc de base de MobileNetV2 : il élargit d'abord le nombre de canaux (1x1), applique une convolution depthwise 3x3, puis réduit à nouveau (1x1, sans ReLU : « linear bottleneck »). Une connexion résiduelle relie l'entrée et la sortie quand leurs tailles sont identiques.

**GlobalAveragePooling2D ?**
Fait la moyenne de chaque feature map : (3, 3, 1280) devient 1280 valeurs. Beaucoup moins de paramètres qu'un `Flatten` suivi d'un `Dense`.

**Pourquoi calculer les features de VGG16 une seule fois ?**
VGG16 est gelé, donc sa sortie pour une image ne change jamais. Le faire tourner à chaque époque serait du calcul inutile, et VGG16 demande environ 50 fois plus d'opérations que MobileNetV2. Contrepartie : pas d'augmentation possible, puisque les images doivent rester identiques.

### Évaluation

**Pourquoi le test officiel de Fruits-360 est-il trop optimiste ?**
Chaque dossier est une vidéo d'un seul fruit qui tourne. Le dossier `Test` contient d'autres images des mêmes fruits physiques. Le modèle doit seulement reconnaître à nouveau un fruit qu'il a déjà vu sous un autre angle. Même chose pour le `validation_split` aléatoire.

**Comment avez-vous construit un test honnête (expérience F) ?**
Pour chaque type de fruit, un dossier entier (un fruit physique) est retiré de l'entraînement. Les modèles sont entraînés sans lui, puis testés sur toutes ses images. Le score mesure la capacité à reconnaître un fruit jamais vu.

**Qu'est-ce qu'une matrice de confusion ?**
Ligne = vraie classe, colonne = classe prédite. La diagonale contient les bonnes réponses ; les autres cases montrent quelles classes sont confondues.

**Comment fonctionne Grad-CAM ?**
On calcule le gradient du score de la classe prédite par rapport aux feature maps de la dernière convolution. La moyenne de ce gradient donne un poids par feature map. La somme pondérée des maps, après ReLU, donne une carte de chaleur des zones qui ont fait pencher la décision.

**Pourquoi la carte Grad-CAM de MobileNetV2 est-elle grossière ?**
Sa dernière feature map ne fait que 3x3 pour une image 96x96 (division par 32). Celle du CNN de base fait 24x24.

### Limites et améliorations possibles

- Fond blanc uniforme : le modèle n'est pas testé sur de vraies photos (fruits sur une table, dans un panier, plusieurs fruits). Prendre une dizaine de photos au téléphone serait un bon test supplémentaire.
- Un seul dossier retiré par fruit dans l'expérience F : le résultat dépend du dossier choisi. Une validation croisée par dossier (retirer chaque dossier tour à tour) serait plus robuste.
- Entraîné sur CPU avec peu d'époques : plus d'époques, une taille d'image plus grande ou un backbone plus récent (EfficientNet) pourraient améliorer les scores.
