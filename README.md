# OCTMNIST CNN Classifier

A convolutional neural network built in PyTorch to classify retinal OCT (Optical Coherence Tomography) scans into four diagnostic categories, using the **OCTMNIST** dataset from the [MedMNIST](https://medmnist.com/) collection.

## Problem

Given a grayscale OCT scan (28×28), classify it into one of four classes:

| Label | Class |
|---|---|
| 0 | Choroidal neovascularization |
| 1 | Diabetic macular edema |
| 2 | Drusen |
| 3 | Normal |

## Dataset

- Source: `medmnist` package, `OCTMNIST` (auto-downloaded)
- Train: 97,477 images | Validation: 10,832 images | Test: 1,000 images
- Test set is class-balanced (250 samples per class); the **training set is imbalanced**, skewed heavily toward "normal" and "choroidal neovascularization."

## Approach

**Preprocessing**
- Train transforms: random horizontal flip, random rotation (±10°), normalization
- Test/val transforms: normalization only (no augmentation)

**Model** — a 4-block CNN:
- Each block: `Conv2d → ReLU → BatchNorm2d → Dropout2d(0.2) → MaxPool2d`
- Channel progression: 1 → 32 → 64 → 128 → 256
- Classifier head: `Linear(256, 512) → ReLU → Dropout(0.5) → Linear(512, 4)`

**Training**
- Loss: `CrossEntropyLoss` with manual class weights `[1.0, 1.0, 3.0, 1.0]` to counter class imbalance (drusen upweighted)
- Optimizer: Adam, lr=1e-4, weight_decay=1e-4
- 25 epochs, best model (by validation accuracy) checkpointed to `best_model.pth`

**Evaluation**
- Test accuracy, per-class precision/recall/F1 (`classification_report`), and confusion matrix

## Results

| Metric | Value |
|---|---|
| Best validation accuracy | ~88.8% |
| Final test accuracy | **77.7%** |

Per-class test performance:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Choroidal neovascularization | 0.67 | 0.97 | 0.79 |
| Diabetic macular edema | 0.97 | 0.82 | 0.89 |
| Drusen | 0.84 | 0.38 | 0.53 |
| Normal | 0.74 | 0.93 | 0.83 |

**Observation:** despite upweighting its loss contribution, "drusen" is still the weakest class (recall 0.38) — the model most often confuses it with choroidal neovascularization or normal. This is a natural next thing to dig into (e.g. stronger class weighting, more targeted augmentation, or examining misclassified drusen samples directly).

There's also a noticeable gap between validation accuracy (~88.8%) and test accuracy (77.7%), which is worth investigating further.

## Model Comparison

This project started with a custom CNN baseline and was extended with ViT and EfficientNet to explore whether transformer-based and more modern CNN architectures improve classification performance on OCTMNIST.

| Model              | Val Accuracy | Test Accuracy | Params | Notes                                      |
|--------------------|:------------:|:-------------:|:------:|---------------------------------------------|
| Custom CNN (baseline) | 88.8%     | 77.7%          | —      | 4-block CNN, weighted cross-entropy + augmentation for class imbalance; drusen was the weakest class (0.38 recall) |
| ViT-Base/16 (pretrained) | 80.7%  | 81.0%          | ~86M*  | `google/vit-base-patch16-224`, fine-tuned (not frozen) via HuggingFace `transformers`; best checkpoint from epoch 2 (later epochs overfit — val_loss rises while train_loss keeps falling); drusen again weakest class (0.50 recall, up from 0.38 with CNN) |
| EfficientNet-B0 (pretrained) | 92.14% | ~81.3%      | 4.0M   | `timm`, ImageNet-pretrained, 4,012,672 total/trainable params, dropout 0.3 + stochastic depth 0.2; highest val accuracy of the three, but test accuracy close to ViT's — suggests some overfit to validation; drusen still weakest class (0.48 recall) |

\* ViT-Base/16 standard param count — confirm with `sum(p.numel() for p in model.parameters())` on your own model to replace this estimate with your exact figure.

### Folder structure
```
Retinal_Disease_Prediction/
├── <existing CNN files>
├── vit_model/
│   └── <your ViT notebook>
└── efficient-net/
    └── <your EfficientNet notebook>
```

### Key takeaway
All three architectures land in a similar ~77–81% test accuracy range despite quite different validation accuracies (CNN 88.8%, ViT 80.7%, EfficientNet-B0 92.14%) — the gap between validation and test performance suggests overfitting to the validation split across architectures, not just one. Both ViT-Base/16 and EfficientNet-B0 were fine-tuned from ImageNet-pretrained weights, yet the much smaller EfficientNet-B0 (~4M params) matched or slightly exceeded the much larger ViT-Base/16 (~86M params) on test accuracy — suggesting that for small, low-resolution grayscale medical scans, extra model capacity and transformer-style pretraining don't translate into a clear advantage over a well-regularized CNN-based architecture. Drusen is the consistently weakest class regardless of architecture (CNN: 0.38 recall, ViT: 0.50, EfficientNet-B0: 0.48), pointing to a dataset-level challenge (likely visual similarity to other classes, or insufficient distinguishing features) rather than something a single architecture change can fix.

## Requirements

```
torch
torchvision
medmnist
numpy
scikit-learn
matplotlib
```

## Usage

Run the notebook top to bottom:

1. Installs `medmnist` and downloads OCTMNIST (train/val/test) automatically
2. Builds `DataLoader`s and trains the CNN for 25 epochs
3. Loads the best checkpoint (`best_model.pth`) and evaluates on the test set
4. Prints classification report and plots the confusion matrix

```bash
jupyter notebook 01_OCTMNIST_CNN.ipynb
```

## Files

- `01_OCTMNIST_CNN.ipynb` — full pipeline: data loading, model, training loop, evaluation
- `best_model.pth` — checkpoint with the highest validation accuracy (generated on run)


