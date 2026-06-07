from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, cohen_kappa_score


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
    image_cube = loadmat(IMAGE_PATH)["paviaU"]
    ground_truth = loadmat(GT_PATH)["paviaU_gt"]
    return image_cube, ground_truth


def prepare_labeled_dataset(image_cube, ground_truth):
    h, w, bands = image_cube.shape

    X_all = image_cube.reshape(-1, bands)
    y_all = ground_truth.reshape(-1)

    labeled_mask = y_all > 0

    X = X_all[labeled_mask]
    y = y_all[labeled_mask]

    return X, y, labeled_mask


def plot_prediction_map(prediction_map, save_path):
    plt.figure(figsize=(7, 7))
    plt.imshow(prediction_map, cmap="tab20", vmin=0, vmax=9)
    plt.title("PaviaU - PCA + SVM Prediction Map")
    plt.axis("off")
    plt.colorbar()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_gt_vs_prediction(ground_truth, prediction_map, save_path):
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(ground_truth, cmap="tab20", vmin=0, vmax=9)
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(prediction_map, cmap="tab20", vmin=0, vmax=9)
    plt.title("PCA + SVM Prediction")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("Loading Pavia University dataset...")
    image_cube, ground_truth = load_paviau()

    h, w, bands = image_cube.shape
    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")

    print("\nPreparing labeled dataset...")
    X, y, labeled_mask = prepare_labeled_dataset(image_cube, ground_truth)

    print(f"Labeled X shape: {X.shape}")
    print(f"Labeled y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    print("\nTraining PCA + SVM model...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=30, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
    svm.fit(X_train_pca, y_train)

    y_pred_test = svm.predict(X_test_pca)

    accuracy = accuracy_score(y_test, y_pred_test)
    kappa = cohen_kappa_score(y_test, y_pred_test)

    print("\nTest Results")
    print("-" * 40)
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"Cohen Kappa Score: {kappa:.4f}")

    print("\nGenerating full-scene prediction map...")

    X_all = image_cube.reshape(-1, bands)
    y_all = ground_truth.reshape(-1)

    # We will predict only labeled pixels to make comparison with ground truth cleaner.
    # Unlabeled/background pixels remain 0.
    X_labeled_all = X_all[labeled_mask]

    X_labeled_all_scaled = scaler.transform(X_labeled_all)
    X_labeled_all_pca = pca.transform(X_labeled_all_scaled)
    y_labeled_all_pred = svm.predict(X_labeled_all_pca)

    prediction_flat = np.zeros_like(y_all)
    prediction_flat[labeled_mask] = y_labeled_all_pred

    prediction_map = prediction_flat.reshape(h, w)

    prediction_map_path = RESULTS_FIGURES_DIR / "pca_svm_prediction_map.png"
    comparison_path = RESULTS_FIGURES_DIR / "pca_svm_gt_vs_prediction.png"

    plot_prediction_map(prediction_map, prediction_map_path)
    plot_gt_vs_prediction(ground_truth, prediction_map, comparison_path)

    print(f"Saved prediction map to: {prediction_map_path}")
    print(f"Saved comparison figure to: {comparison_path}")


if __name__ == "__main__":
    main()