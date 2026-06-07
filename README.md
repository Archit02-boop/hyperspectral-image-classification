# Hyperspectral Image Classification using Spectral-Spatial Deep Learning

This project implements a hyperspectral land-cover classification pipeline on the Pavia University hyperspectral dataset. The goal is to classify each labeled pixel into one of 9 land-cover classes using classical machine learning and deep learning models.

The project compares spectral-only models with spatial-spectral CNN models and studies the effect of spatial leakage in hyperspectral image classification.

---

## Project Motivation

Hyperspectral images contain many spectral bands for each pixel, unlike RGB images which contain only three channels. This makes hyperspectral imagery useful for identifying land-cover and material differences that may not be visible in normal RGB images.

This project was built to explore AI methods relevant to remote sensing, geospatial intelligence, Earth observation, and hyperspectral image analysis.

---

## Dataset

Dataset used: Pavia University Hyperspectral Scene

| Property | Value |
|---|---:|
| Image cube shape | 610 x 340 x 103 |
| Ground-truth shape | 610 x 340 |
| Total pixels | 207400 |
| Labeled pixels | 42776 |
| Unlabeled/background pixels | 164624 |
| Number of classes | 9 |

### Classes

| Label | Class |
|---:|---|
| 1 | Asphalt |
| 2 | Meadows |
| 3 | Gravel |
| 4 | Trees |
| 5 | Painted metal sheets |
| 6 | Bare Soil |
| 7 | Bitumen |
| 8 | Self-Blocking Bricks |
| 9 | Shadows |

Label `0` represents unlabeled/background pixels and is ignored during supervised training.

---

## Methods Implemented

### 1. Dataset Loading and Visualization

The hyperspectral cube was loaded from MATLAB `.mat` files using Python. Initial visualizations included:

- individual spectral band visualization
- false-color RGB composite
- ground-truth class map
- class distribution plot

These visualizations helped inspect the dataset before model training.

---

### 2. PCA + SVM Baseline

Each labeled pixel was treated as a 103-dimensional spectral vector.

Pipeline:

103 spectral bands → StandardScaler → PCA → RBF-SVM → class prediction

PCA reduced the feature dimension from 103 bands to 30 components while retaining 99.97% variance.

---

### 3. 1D CNN Spectral Classifier

A 1D CNN was trained on the spectral signature of each pixel.

Input:

1 x 103 spectral vector

This model learns spectral patterns across bands but does not use neighboring spatial context.

---

### 4. Patch-based 2D CNN

A patch-based CNN was trained using spatial neighborhoods around each labeled pixel.

Pipeline:

103 bands → PCA to 15 components → 11 x 11 x 15 patch → 2D CNN

This model uses both spectral and spatial context.

---
### 5. Patch-based 3D CNN

A 3D CNN was also implemented using PCA-reduced hyperspectral patches.

Input format:

1 x 15 x 11 x 11

Here, the model performs 3D convolution across spectral depth, height, and width. This allows the model to learn spectral-spatial features jointly.

However, under the buffered block spatial split, the 3D CNN underperformed the simpler 2D CNN. This suggests that a more complex architecture does not automatically generalize better when labeled data is limited and spatial distribution shift is present.
### 6. Spatial Leakage Analysis

Patch-based hyperspectral classification can produce overly optimistic results when train and test pixels are spatially close.

To study this, multiple evaluation strategies were compared:

- random pixel split
- random patch split
- column-based spatial split
- block-based spatial split
- buffered block spatial split

The buffered block split removes boundary pixels between train, validation, and test regions to reduce patch overlap.

---

## Results

| Model / Evaluation Setup | Accuracy | Cohen Kappa | Notes |
|---|---:|---:|---|
| PCA + SVM, random pixel split | 94.62% | 0.9285 | Classical spectral baseline using 30 PCA components |
| 1D CNN, clean train/validation/test split | 92.57% | 0.9006 | Spectral-only neural model |
| 2D CNN, random patch split | 99.97% | 0.9996 | Likely optimistic due to overlapping train/test patches |
| 2D CNN, block spatial split | 99.62% | 0.9950 | All classes present, but train/test blocks are interleaved |
| 2D CNN, buffered block spatial split | 87.08% | 0.8410 | Strongest reliable CNN result under stricter spatial evaluation |
| 3D CNN, buffered block spatial split | 65.20% | 0.5937 | More complex spectral-spatial model, but underperformed under strict split |

## Key Findings

The PCA + SVM baseline performed strongly, achieving 94.62% accuracy and 0.9285 Cohen's kappa.

The 1D CNN achieved 92.57% accuracy, showing that a spectral-only neural model did not outperform the classical PCA + SVM baseline on this dataset.

The patch-based 2D CNN achieved near-perfect accuracy under random and normal block splits. However, these results are likely inflated because neighboring train and test patches can overlap or share very similar spatial context.

The buffered block split gave a more conservative estimate of generalization. Under this stricter setting, the 2D CNN achieved 87.08% accuracy and 0.8410 Cohen's kappa.

A 3D CNN was also evaluated under the same buffered block split but achieved 65.20% accuracy and 0.5937 Cohen's kappa. The 3D CNN struggled particularly with Bare Soil classification, suggesting that higher model complexity did not improve generalization under strict spatial separation.

This shows that evaluation strategy and model complexity are both critical in hyperspectral image classification.

## Buffered Block Split Details

| Property | Value |
|---|---:|
| Block size | 40 x 40 |
| Patch size | 11 x 11 |
| Buffer radius | 5 pixels |
| Train samples | 24143 |
| Validation samples | 3653 |
| Test samples | 5811 |
| Ignored labeled pixels due to buffer | 9169 |
| Test accuracy | 87.08% |
| Cohen Kappa | 0.8410 |

---

## Project Structure

    hyperspectral-image-classification/
    |
    |-- data/
    |   |-- raw/
    |   |   |-- PaviaU/
    |   |   |   |-- PaviaU.mat
    |   |   |   |-- PaviaU_gt.mat
    |   |-- processed/
    |
    |-- notebooks/
    |
    |-- src/
    |   |-- load_paviau.py
    |   |-- visualize_paviau.py
    |   |-- pca_svm_baseline.py
    |   |-- pca_svm_prediction_map.py
    |   |-- train_1d_cnn.py
    |   |-- train_1d_cnn_clean_split.py
    |   |-- train_2d_cnn_patches.py
    |   |-- train_2d_cnn_spatial_split.py
    |   |-- train_2d_cnn_block_split.py
    |   |-- train_2d_cnn_buffered_block_split.py
    |   |-- train_3d_cnn_buffered_block_split.py
    |-- results/
    |   |-- figures/
    |   |-- metrics/
    |   |-- saved_models/
    |
    |-- requirements.txt
    |-- README.md
     
---

## How to Run

### 1. Create virtual environment

    python -m venv venv
    .\venv\Scripts\activate

### 2. Install dependencies

    pip install -r requirements.txt

### 3. Place dataset files

Download the Pavia University dataset files:

    PaviaU.mat
    PaviaU_gt.mat

Place them inside:

    data/raw/PaviaU/

### 4. Inspect dataset

    python src\load_paviau.py

### 5. Generate visualizations

    python src\visualize_paviau.py

### 6. Train PCA + SVM baseline

    python src\pca_svm_baseline.py

### 7. Generate PCA + SVM prediction map

    python src\pca_svm_prediction_map.py

### 8. Train 1D CNN with clean split

    python src\train_1d_cnn_clean_split.py

### 9. Train 2D CNN with random patch split

    python src\train_2d_cnn_patches.py

### 10. Train 2D CNN with buffered block split

    python src\train_2d_cnn_buffered_block_split.py

### 11. Train 3D CNN with buffered block split

    python src\train_3d_cnn_buffered_block_split.py
---

## Outputs

Generated outputs are stored in:

    results/figures/
    results/metrics/
    results/saved_models/

Important outputs include:

- false-color RGB image
- ground-truth map
- class distribution plot
- PCA + SVM confusion matrix
- PCA + SVM prediction map
- 1D CNN confusion matrix
- 2D CNN confusion matrices
- spatial split maps
- training curves
- classification reports
- trained PyTorch model weights

---

## Technical Conclusion

Patch-based CNN models can achieve very high performance on hyperspectral land-cover classification by using spatial-spectral context. However, random pixel or patch splits can strongly overestimate performance because hyperspectral scenes have spatial autocorrelation.

The buffered block spatial split provided a more conservative and realistic evaluation by reducing train-test patch overlap. Under this setup, the 2D CNN generalized better than the 3D CNN, showing that more complex architectures do not always perform better when spatial distribution shift and limited labeled data are present.

This project demonstrates hyperspectral data handling, spectral preprocessing, classical ML baselines, deep learning models, and careful evaluation design for remote sensing classification.

## Resume Summary

Built a hyperspectral land-cover classification pipeline on the Pavia University dataset using PCA + SVM, 1D CNN, patch-based 2D CNN, and 3D CNN models. Evaluated models under random pixel, block spatial, and buffered block spatial splits to analyze spatial leakage. Achieved 87.08% accuracy and 0.8410 Cohen's kappa with the 2D CNN under buffered block evaluation, while demonstrating that random patch splits can inflate performance above 99%.