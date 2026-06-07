from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat


DATA_DIR = Path("data/raw/PaviaU")
RESULTS_DIR = Path("results/figures")

IMAGE_PATH = DATA_DIR / "PaviaU.mat"
GT_PATH = DATA_DIR / "PaviaU_gt.mat"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_band(band):
    """
    Normalize a single band to the range [0, 1]
    so that it can be displayed as an image.
    """
    band = band.astype(np.float32)
    min_val = band.min()
    max_val = band.max()

    if max_val - min_val == 0:
        return band

    return (band - min_val) / (max_val - min_val)


def create_false_color_image(image_cube, bands=(60, 30, 10)):
    """
    Create a false-color RGB image using 3 selected bands.

    image_cube shape: height x width x spectral_bands
    bands: selected band indices for R, G, B
    """
    r = normalize_band(image_cube[:, :, bands[0]])
    g = normalize_band(image_cube[:, :, bands[1]])
    b = normalize_band(image_cube[:, :, bands[2]])

    false_rgb = np.stack([r, g, b], axis=-1)
    return false_rgb


def main():
    print("Loading Pavia University dataset...")

    image_mat = loadmat(IMAGE_PATH)
    gt_mat = loadmat(GT_PATH)

    image_cube = image_mat["paviaU"]
    ground_truth = gt_mat["paviaU_gt"]

    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")

    # 1. Visualize one spectral band
    band_index = 50
    single_band = image_cube[:, :, band_index]

    plt.figure(figsize=(6, 6))
    plt.imshow(single_band, cmap="gray")
    plt.title(f"PaviaU - Spectral Band {band_index}")
    plt.axis("off")
    plt.colorbar()
    plt.savefig(RESULTS_DIR / "single_band_50.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. False-color RGB image
    false_rgb = create_false_color_image(image_cube, bands=(60, 30, 10))

    plt.figure(figsize=(6, 6))
    plt.imshow(false_rgb)
    plt.title("PaviaU - False Color RGB Image (Bands 60, 30, 10)")
    plt.axis("off")
    plt.savefig(RESULTS_DIR / "false_color_rgb.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Ground truth label map
    plt.figure(figsize=(6, 6))
    plt.imshow(ground_truth, cmap="tab20")
    plt.title("PaviaU - Ground Truth Class Map")
    plt.axis("off")
    plt.colorbar()
    plt.savefig(RESULTS_DIR / "ground_truth_map.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Class distribution
    labels, counts = np.unique(ground_truth, return_counts=True)

    # Remove label 0 because it means unlabeled/background
    labels_without_zero = labels[labels != 0]
    counts_without_zero = counts[labels != 0]

    plt.figure(figsize=(8, 5))
    plt.bar(labels_without_zero, counts_without_zero)
    plt.xlabel("Class Label")
    plt.ylabel("Number of Pixels")
    plt.title("PaviaU - Class Distribution")
    plt.xticks(labels_without_zero)
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved figures to results/figures/")


if __name__ == "__main__":
    main()