# Multilabel Image Classification — AIMonk Assignment

This project implements a **deep learning–based multilabel image classification system** using a pretrained ResNet18 architecture. Each image can contain multiple attributes, and the model predicts the presence or absence of 4 attributes per image.

---

## 🚀 Features

* Transfer learning using **ResNet18 pretrained on ImageNet**
* Handles **missing labels (NA)** using masking loss
* Handles **class imbalance** using `pos_weight`
* Training loss visualization
* Inference script for predicting attributes on new images
* Clean and modular implementation

---

## 📂 Project Structure

```
project/
│── images/                # Dataset images
│── labels.txt             # Annotation file
│── train.py               # Training script
│── infer.py               # Inference script
│── model.pth              # Saved model (generated after training)
│── loss_curve.png         # Training plot (generated after training)
│── requirements.txt       # Dependencies
│── README.md              # Documentation
```

---

## ⚙️ Installation

Create environment (optional):

```bash
python -m venv venv
```

Activate:

**Windows**

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training

Run:

```bash
python train.py
```

Outputs generated:

* `model.pth` → trained weights
* `loss_curve.png` → training loss vs iteration plot

---

## 🔮 Inference

Edit image path inside `infer.py`:

```python
predict("images/image_0.jpg")
```

Run:

```bash
python infer.py
```

Output example:

```
Attributes present: [0, 1, 3]
```

---

## 🧠 Architecture

* Backbone: **ResNet18 (ImageNet pretrained)**
* Final layer modified for **4-label multilabel classification**
* Loss: **BCEWithLogitsLoss with masking**
* Optimizer: **Adam**

---

## ❗ Handling Missing Labels (NA)

Some attributes contain `NA` values. These are handled using a **masking strategy**, where loss is computed only for available labels and ignored for missing ones. This allows the model to utilize all images without incorrect supervision.

---

## ⚖️ Handling Class Imbalance

Class imbalance is addressed using **pos_weight** in the loss function, calculated from the ratio of negative to positive samples per attribute.

---

## 🖼️ Data Augmentation

* Resize to 224 × 224
* Random horizontal flip
* Tensor conversion

These augmentations improve generalization.

---

## 📈 Results

Training loss decreases steadily, indicating successful learning.

Example training curve:

![Loss Curve](loss_curve.png)

---

## 🔮 Future Improvements

* Add evaluation metrics (F1-score, mAP, precision-recall)
* Validation split and early stopping
* Hyperparameter tuning
* MobileNet / EfficientNet backbone for faster inference
* Advanced augmentations (ColorJitter, MixUp, CutMix)
* Model deployment as API

---

## ✅ Requirements

```
torch
torchvision
matplotlib
pillow
numpy
```

