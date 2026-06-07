from scipy.io import loadmat
import numpy as np
from pathlib import Path

# Paths to dataset files
DATA_DIR = Path("data/raw/PaviaU")

IMAGE_PATH = DATA_DIR / "PaviaU.mat"
GT_PATH = DATA_DIR / "PaviaU_gt.mat"


def inspect_mat_file(file_path):
    """
    MATLAB .mat files store data using variable names.
    This function prints all keys inside the file so we can identify
    the actual variable name containing the image/ground truth.
    """
    mat_data = loadmat(file_path)

    print(f"\nFile: {file_path}")
    print("Keys inside this .mat file:")

    for key in mat_data.keys():
        if not key.startswith("__"):
            value = mat_data[key]
            print(f"  {key}: shape = {value.shape}, dtype = {value.dtype}")

    return mat_data


def main():
    print("Loading Pavia University dataset...")

    image_mat = inspect_mat_file(IMAGE_PATH)
    gt_mat = inspect_mat_file(GT_PATH)

    # For Pavia University, common variable names are:
    # PaviaU.mat      -> "paviaU"
    # PaviaU_gt.mat   -> "paviaU_gt"

    image_cube = image_mat["paviaU"]
    ground_truth = gt_mat["paviaU_gt"]

    print("\nDataset Summary")
    print("-" * 40)
    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")
    print(f"Number of spectral bands: {image_cube.shape[2]}")

    unique_labels = np.unique(ground_truth)
    print(f"Unique labels: {unique_labels}")

    labeled_pixels = np.sum(ground_truth > 0)
    total_pixels = ground_truth.shape[0] * ground_truth.shape[1]

    print(f"Total pixels: {total_pixels}")
    print(f"Labeled pixels: {labeled_pixels}")
    print(f"Unlabeled pixels: {total_pixels - labeled_pixels}")


if __name__ == "__main__":
    main()