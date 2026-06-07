# Hyperspectral Image Classification - Experiment Summary

## Dataset

Dataset: Pavia University Hyperspectral Scene

Image cube shape: `610 x 340 x 103`

Ground-truth shape: `610 x 340`

Total pixels: `207400`

Labeled pixels: `42776`

Unlabeled/background pixels: `164624`

Number of classes: `9`

Class labels:

| Label | Class |
|---|---|
| 1 | Asphalt |
| 2 | Meadows |
| 3 | Gravel |
| 4 | Trees |
| 5 | Painted metal sheets |
| 6 | Bare Soil |
| 7 | Bitumen |
| 8 | Self-Blocking Bricks |
| 9 | Shadows |

---

## Experiment Results

| Model / Evaluation Setup | Accuracy | Cohen Kappa | Notes |
|---|---:|---:|---|
| PCA + SVM, random pixel split | 94.62% | 0.9285 | Classical spectral baseline using 30 PCA components |
| 1D CNN, clean train/validation/test split | 92.57% | 0.9006 | Spectral-only neural model using 103-band pixel signatures |
| 2D CNN, random patch split | 99.97% | 0.9996 | Very high but likely optimistic due to overlapping train/test patches |
| 2D CNN, block spatial split | 99.62% | 0.9950 | All classes present, but train/test blocks are interleaved and may still be optimistic |
| 2D CNN, buffered block spatial split | 87.08% | 0.8410 | Strictest evaluation; removes boundary pixels to reduce patch leakage |

---

## Key Observations

1. The PCA + SVM baseline performed strongly with 94.62% accuracy and 0.9285 Cohen's kappa.
2. The 1D CNN achieved 92.57% accuracy, showing that spectral-only deep learning did not outperform the classical PCA + SVM baseline.
3. The 2D patch CNN achieved near-perfect accuracy under random pixel splitting, but this result is likely inflated because neighboring patches from train and test sets can overlap.
4. The normal block spatial split reduced pixel-level leakage and included all 9 classes in the test set, but adjacent train/test blocks may still share spatial context.
5. The buffered block spatial split gave the most realistic evaluation by removing boundary pixels between train, validation, and test regions. Accuracy dropped to 87.08%, confirming the effect of spatial leakage in patch-based hyperspectral classification.

---

## Most Reliable Result

The buffered block spatial split is the most conservative evaluation:

- Block size: `40 x 40`
- Patch size: `11 x 11`
- Buffer radius: `5 pixels`
- Train samples: `24143`
- Validation samples: `3653`
- Test samples: `5811`
- Ignored labeled pixels due to buffer: `9169`
- Accuracy: `87.08%`
- Cohen Kappa: `0.8410`

This result is more realistic than the 99%+ patch-based results because it reduces spatial overlap between training and testing regions.

---

## Final Technical Conclusion

Patch-based CNNs can exploit spatial-spectral context and achieve very high performance on hyperspectral land-cover classification. However, evaluation strategy strongly affects reported accuracy. Random pixel splits and even interleaved block splits can overestimate performance due to spatial leakage. Buffered spatial splitting provides a stricter and more reliable estimate of model generalization.

---

## Resume-Ready Summary

Built a hyperspectral land-cover classification pipeline on the Pavia University dataset using PCA + SVM, 1D CNN, and patch-based 2D CNN models. Evaluated models under random pixel, block spatial, and buffered block spatial splits to analyze spatial leakage. Achieved 87.08% accuracy and 0.8410 Cohen's kappa under buffered block evaluation, while demonstrating that random patch splits can inflate performance above 99%.