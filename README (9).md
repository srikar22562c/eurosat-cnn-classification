# EuroSAT Satellite Image Classification using Fully Convolutional CNN with Residual Connections

This project implements a fully convolutional neural network (FCNN) with residual (skip) connections to classify satellite imagery from the **EuroSAT** dataset into 10 land-use categories. It also includes a from-scratch implementation of the **DeepFool** adversarial attack, benchmarked against the `torchattack` library implementation.

## 📌 Project Overview

- **Dataset**: [EuroSAT](https://docs.pytorch.org/vision/0.20/generated/torchvision.datasets.EuroSAT.html) (via `torchvision.datasets`) — 27,000 RGB satellite images across 10 classes
- **Task**: Multi-class image classification
- **Architecture**: Custom CNN with Global Average Pooling (GAP), 1×1 convolutions, and residual blocks
- **Adversarial Robustness**: DeepFool attack implemented from scratch and compared against `torchattack`'s implementation

## 🗂️ Dataset

EuroSAT contains Sentinel-2 satellite images labeled into 10 classes:

| Class | # Samples |
|---|---|
| AnnualCrop | 3000 |
| Forest | 3000 |
| HerbaceousVegetation | 3000 |
| Highway | 2500 |
| Industrial | 2500 |
| Pasture | 2000 |
| PermanentCrop | 2500 |
| Residential | 3000 |
| River | 2500 |
| SeaLake | 3000 |

**Split**: 70% train / 15% validation / 15% test (18,900 / 4,050 / 4,050 images)

## 🧠 Model Architecture

- Initial convolution + BatchNorm + ReLU
- Multiple **residual blocks** (SkipBlock) with two 3×3 convolutions and skip connections
- **Global Average Pooling (GAP)** to collapse spatial dimensions
- **1×1 convolution** as the final classification layer (fully convolutional — no dense/FC layers)
- Softmax probabilities obtained implicitly via `nn.CrossEntropyLoss` during training

## 🔄 Data Augmentation

Applied to the training set to improve generalization:
- Random horizontal flip
- Random rotation (±20°)
- Random resized crop
- Normalization (ImageNet mean/std)

## ⚙️ Training Setup

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 5e-4 (with StepLR scheduler) |
| Loss function | Cross-Entropy Loss (label smoothing = 0.1) |
| Epochs | 8 |
| Weight decay | 1e-4 |

## 📊 Results

**Test Set Performance:**

| Metric | Score |
|---|---|
| Accuracy | 90.3% |
| Precision | 90.6% |
| Recall | 89.9% |

Confusion matrix and training/validation loss curves are available in the notebook.

## ⚔️ Adversarial Attack — DeepFool

Implemented the **DeepFool** algorithm (Moosavi-Dezfooli et al., CVPR 2016) from scratch to generate minimal perturbations that cause misclassification, and compared results with the `torchattack` library implementation.

| Implementation | Success Rate |
|---|---|
| Custom DeepFool (from scratch) | **98.3%** |
| torchattack DeepFool | 90.7% |

*Success rate = fraction of correctly classified test samples that were successfully misclassified after perturbation.*

## 🛠️ Tech Stack

- Python
- PyTorch / torchvision
- torchattack
- scikit-learn (metrics, confusion matrix)
- Matplotlib / Seaborn (visualizations)

## 📁 Repository Structure

```
├── eurosat_cnn_classification.ipynb   # Full notebook with code, outputs & explanations
├── eurosat_cnn_classification.py      # Script version of the notebook
└── README.md                          # Project documentation
```

## 🚀 How to Run

```bash
pip install torch torchvision torchattack scikit-learn seaborn matplotlib
```

Run the notebook `eurosat_cnn_classification.ipynb` cell by cell. The EuroSAT dataset will auto-download via `torchvision.datasets.EuroSAT`.

## 📚 References

- [EuroSAT Dataset (torchvision)](https://docs.pytorch.org/vision/0.20/generated/torchvision.datasets.EuroSAT.html)
- [DeepFool Paper (CVPR 2016)](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Moosavi-Dezfooli_DeepFool_A_Simple_CVPR_2016_paper.pdf)
- [torchattack library](https://pypi.org/project/torchattack/)
