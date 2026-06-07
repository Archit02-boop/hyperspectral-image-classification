from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
)


DATA_DIR = Path("data/raw/PaviaU")
RESULTS_FIGURES_DIR = Path("results/figures")
RESULTS_METRICS_DIR = Path("results/metrics")

IMAGE_PATH = DATA_DIR / "PaviaU.mat"
GT_PATH = DATA_DIR / "PaviaU_gt.mat"

RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)


CLASS_NAMES = {
    1: "Asphalt",
    2: "Meadows",
    3: "Gravel",
    4: "Trees",
    5: "Painted metal sheets",
    6: "Bare Soil",
    7: "Bitumen",
    8: "Self-Blocking Bricks",
    9: "Shadows",
}


def load_paviau():
    image_mat = loadmat(IMAGE_PATH)
    gt_mat = loadmat(GT_PATH)

    image_cube = image_mat["paviaU"]
    ground_truth = gt_mat["paviaU_gt"]

    return image_cube, ground_truth


def prepare_pixel_dataset(image_cube, ground_truth):
    """
    Convert hyperspectral cube into pixel-wise dataset.

    image_cube: H x W x B
    ground_truth: H x W

    Output:
    X: N x B
    y: N
    where N is number of labeled pixels.
    """
    h, w, bands = image_cube.shape

    # Flatten image cube from H x W x B to (H*W) x B
    X_all = image_cube.reshape(-1, bands)

    # Flatten ground truth from H x W to (H*W)
    y_all = ground_truth.reshape(-1)

    # Keep only labeled pixels: labels 1 to 9
    labeled_mask = y_all > 0

    X = X_all[labeled_mask]
    y = y_all[labeled_mask]

    return X, y


def plot_confusion_matrix(cm, class_labels, save_path):
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("PCA + SVM Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels, rotation=45, ha="right")
    plt.yticks(tick_marks, class_labels)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # Write values inside cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("Loading Pavia University dataset...")
    image_cube, ground_truth = load_paviau()

    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")

    print("\nPreparing pixel-wise dataset...")
    X, y = prepare_pixel_dataset(image_cube, ground_truth)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Classes: {np.unique(y)}")

    # Train-test split
    # stratify=y ensures each class is represented proportionally in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    print(f"\nTrain samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")

    # Standardize features
    # Important because SVM is sensitive to feature scales
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # PCA dimensionality reduction
    n_components = 30
    pca = PCA(n_components=n_components, random_state=42)

    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    explained_variance = np.sum(pca.explained_variance_ratio_)

    print(f"\nPCA components: {n_components}")
    print(f"Explained variance retained: {explained_variance:.4f}")

    # SVM classifier
    print("\nTraining SVM classifier...")
    svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm.fit(X_train_pca, y_train)

    print("Evaluating model...")
    y_pred = svm.predict(X_test_pca)

    overall_accuracy = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)

    print("\nResults")
    print("-" * 40)
    print(f"Overall Accuracy: {overall_accuracy:.4f}")
    print(f"Cohen Kappa Score: {kappa:.4f}")

    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())]

    report = classification_report(
        y_test,
        y_pred,
        labels=list(CLASS_NAMES.keys()),
        target_names=target_names,
        digits=4,
    )

    print("\nClassification Report:")
    print(report)

    # Save metrics
    metrics_path = RESULTS_METRICS_DIR / "pca_svm_classification_report.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("PCA + SVM Baseline Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"PCA components: {n_components}\n")
        f.write(f"Explained variance retained: {explained_variance:.4f}\n")
        f.write(f"Overall Accuracy: {overall_accuracy:.4f}\n")
        f.write(f"Cohen Kappa Score: {kappa:.4f}\n\n")
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=list(CLASS_NAMES.keys()))

    cm_path = RESULTS_FIGURES_DIR / "pca_svm_confusion_matrix.png"
    plot_confusion_matrix(cm, target_names, cm_path)

    print(f"\nSaved classification report to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()