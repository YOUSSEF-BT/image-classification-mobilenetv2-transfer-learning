# Image Classification with MobileNetV2 (Transfer Learning)

Mini-projet de fin de module **Machine Learning Avancés** : classification d’images avec **MobileNetV2** (TensorFlow/Keras) sur Google Colab.

## 🎯 Objectif
Classer automatiquement des images du quotidien en réutilisant un modèle pré-entraîné (Transfer Learning) pour obtenir de bonnes performances rapidement.

## 📦 Dataset
- Dataset : **Natural Images (Kaggle)** (~6900 images, **8 classes**)
- Les classes sont détectées automatiquement depuis les sous-dossiers (`natural_images/`).

## 🧠 Méthode
- Prétraitement :
  - Redimensionnement **160×160**
  - Normalisation `mobilenet_v2.preprocess_input` (valeurs dans [-1, 1])
  - Augmentation (train uniquement) : flip / rotation / zoom
  - Pipeline `tf.data` (batch + prefetch)
- Modèle :
  - Backbone : **MobileNetV2** (ImageNet, `include_top=False`)
  - Tête : GlobalAveragePooling2D → Dropout(0.2) → Dense(softmax)
- Entraînement :
  - Phase 1 : Feature Extraction (base gelée, Adam LR≈1e-3)
  - Phase 2 : Fine-tuning (débloquer les 30 dernières couches, LR≈1e-5)

## ✅ Résultats
- Validation Accuracy : **(à remplir)**
- Test Accuracy : **(à remplir)**

## ▶️ Exécution (Google Colab)
1. Ouvrir le notebook `.ipynb` sur Colab
2. Uploader `archive.zip` (dataset) quand la cellule le demande
3. Exécuter les cellules dans l’ordre (Runtime → Run all)
4. Utiliser la cellule **Test image** pour prédire une photo (Top-3)

## 🧪 Tester une image
Le notebook contient une cellule qui permet d’uploader une image (JPG/PNG/WEBP) et d’afficher :
- la classe prédite
- les probabilités Top-3

## 📁 Contenu du dépôt
- `mobilenetv2_image_classification.ipynb` : notebook principal
- `Presentation - Classification d’images.pdf` : slides de présentation

## 👤 Auteur
Youssef Bouzit
