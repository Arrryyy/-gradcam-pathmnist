# GradCAM + ResNet-18 for Chest X-Ray Classification

### A visual explanation tool for image classification models

Built with PyTorch, MedMNIST, and GradCAM.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

This project trains a convolutional neural network (ResNet-18) to classify chest
X-ray scans and pairs it with GradCAM to visualize which regions of an input image
drove each prediction.

Chest diseases like infiltration, pneumonia, and nodules often coexist in medical
scans, requiring a **multi-label classification approach** rather than simple
binary or multiclass prediction. This is addressed using the **ChestMNIST**
dataset, part of the MedMNIST v2 collection, which consists of grayscale chest
X-ray images labeled with up to 14 diagnostic tags per image.

Beyond classification accuracy, the goal of this project is to make the model's
decisions inspectable. GradCAM (Gradient-weighted Class Activation Mapping)
generates heatmaps over the input image showing which regions influenced the
model's prediction.

## Key Features

- Trains a ResNet-18 model on ChestMNIST with multi-label binary cross-entropy loss
- Evaluates on a held-out test set with accuracy, AUROC, precision/recall/F1
- Visualizes GradCAM overlays to show which regions the model attended to
- Generates animated GIFs of raw vs. heatmapped predictions
- Modular Jupyter notebooks for training and visualization

## Tech Stack

- **Languages & Libraries**: Python, PyTorch, torchvision, matplotlib
- **Data Source**: ChestMNIST via the `medmnist` loader
- **Model**: Pretrained ResNet-18, adapted for 1-channel grayscale inputs
- **Visualization**: GradCAM (from [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)), image overlays, and animations
- **Environment**: Local (CPU/GPU) or Colab

## GradCAM in Action

<p align="center">
  <img src="assets/images/gradcam_demo.gif" width="45%" />
  <img src="assets/images/image.png" width="45%" />
</p>

These examples show GradCAM overlays on top of chest X-rays, giving a transparent
look into which regions the model relied on for each prediction.

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/Arrryyy/-gradcam-pathmnist.git
cd -gradcam-pathmnist
```

2. (Optional) Create a virtual environment:
```bash
conda create -n gradcam-env python=3.9
conda activate gradcam-env
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Launch the Jupyter notebook:
```bash
jupyter notebook notebooks/01_train_model.ipynb
```

## Project Structure

```
├── notebooks/01_train_model.ipynb   # Training + GradCAM pipeline
├── assets/                          # Static images, GIFs, heatmaps
├── models/                          # Saved checkpoints
├── README.md                        # This file
└── requirements.txt                 # Dependencies
```

## Model Results

After training for several epochs on a GPU-backed runtime:
- Loss converges with multi-label BCE loss
- AUROC scores are strong across common diagnoses
- Heatmaps from GradCAM correlate visually with visible anomalies in some test cases

This is intended as a prototype and educational demo, not a clinical-grade system.

## Evaluation Metrics

To assess the multi-label ResNet classifier on ChestMNIST, the notebook computes:

**Per-Class AUROC** — Area under the ROC curve for each of the 14 disease classes,
giving insight into the model's ability to distinguish positive from negative
cases per condition.

**Macro & Micro Averaged AUROC** — Macro AUROC treats each class equally by
averaging their AUROCs; micro AUROC aggregates across all classes and instances
into a single global score.

**Precision, Recall, and F1-Score** — Predicted probabilities are thresholded at
0.5 to compute precision, recall, and F1 per class.

## Real-World Use Case

Explainable deep learning is increasingly relevant in radiology, where a model
that performs well but is a black box is difficult to trust in a clinical setting.
This workflow mimics one path toward that: input X-ray → classifier → prediction +
justification (via GradCAM) → human-in-the-loop validation.

## Author

**Aryan Jain**
B.Sc. Artificial Intelligence @ Deggendorf Institute of Technology
[LinkedIn](https://www.linkedin.com/in/aryan-jain-5b2634136/)

## License

MIT License. Free to fork, adapt, and build on top of this work — attribution appreciated.
