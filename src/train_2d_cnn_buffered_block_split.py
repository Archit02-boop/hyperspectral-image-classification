from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
)


DATA_DIR = Path("data/raw/PaviaU")
RESULTS_FIGURES_DIR = Path("results/figures")
RESULTS_METRICS_DIR = Path("results/metrics")
RESULTS_MODELS_DIR = Path("results/saved_models")

IMAGE_PATH = DATA_DIR / "PaviaU.mat"
GT_PATH = DATA_DIR / "PaviaU_gt.mat"

RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)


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


class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, pca_cube, coords, labels, patch_size=11):
        self.coords = coords
        self.labels = labels
        self.patch_size = patch_size
        self.margin = patch_size // 2

        self.padded_cube = np.pad(
            pca_cube,
            (
                (self.margin, self.margin),
                (self.margin, self.margin),
                (0, 0),
            ),
            mode="reflect",
        )

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        row, col = self.coords[index]

        row_p = row + self.margin
        col_p = col + self.margin

        patch = self.padded_cube[
            row_p - self.margin : row_p + self.margin + 1,
            col_p - self.margin : col_p + self.margin + 1,
            :,
        ]

        # H x W x C -> C x H x W
        patch = np.transpose(patch, (2, 0, 1))

        patch = torch.tensor(patch, dtype=torch.float32)
        label = torch.tensor(self.labels[index] - 1, dtype=torch.long)

        return patch, label


class Patch2DCNN(nn.Module):
    def __init__(self, in_channels=15, num_classes=9):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_paviau():
    image_cube = loadmat(IMAGE_PATH)["paviaU"]
    ground_truth = loadmat(GT_PATH)["paviaU_gt"]
    return image_cube, ground_truth


def get_labeled_coords_and_labels(ground_truth):
    rows, cols = np.where(ground_truth > 0)
    coords = np.column_stack((rows, cols))
    labels = ground_truth[rows, cols]
    return coords, labels


def class_coverage_ok(y_train, y_val, y_test):
    required = set(range(1, 10))
    return (
        set(np.unique(y_train)) == required
        and set(np.unique(y_val)) == required
        and set(np.unique(y_test)) == required
    )


def build_block_assignment_map(image_shape, block_size, seed=42):
    """
    Creates a block-level split map.

    Pixel values:
    0 = unassigned/background initially
    1 = train
    2 = validation
    3 = test
    """
    h, w = image_shape
    rng = np.random.default_rng(seed)

    n_block_rows = int(np.ceil(h / block_size))
    n_block_cols = int(np.ceil(w / block_size))

    block_indices = []

    for br in range(n_block_rows):
        for bc in range(n_block_cols):
            block_indices.append((br, bc))

    block_indices = np.array(block_indices)
    rng.shuffle(block_indices)

    n_blocks = len(block_indices)
    n_train = int(0.70 * n_blocks)
    n_val = int(0.15 * n_blocks)

    train_blocks = block_indices[:n_train]
    val_blocks = block_indices[n_train : n_train + n_val]
    test_blocks = block_indices[n_train + n_val :]

    split_map = np.zeros((h, w), dtype=np.int32)

    def assign_blocks(blocks, split_value):
        for br, bc in blocks:
            r_start = br * block_size
            r_end = min((br + 1) * block_size, h)

            c_start = bc * block_size
            c_end = min((bc + 1) * block_size, w)

            split_map[r_start:r_end, c_start:c_end] = split_value

    assign_blocks(train_blocks, 1)
    assign_blocks(val_blocks, 2)
    assign_blocks(test_blocks, 3)

    return split_map


def apply_buffer_to_split_map(split_map, buffer_radius):
    """
    Remove pixels near boundaries between different split regions.

    If a pixel's local neighborhood contains more than one split value
    among train/val/test, mark it as 0 = ignored.

    This prevents an 11x11 patch from crossing directly into another split.
    """
    h, w = split_map.shape
    padded = np.pad(
        split_map,
        ((buffer_radius, buffer_radius), (buffer_radius, buffer_radius)),
        mode="edge",
    )

    buffered_map = split_map.copy()

    for r in range(h):
        for c in range(w):
            current = split_map[r, c]

            if current == 0:
                continue

            r_p = r + buffer_radius
            c_p = c + buffer_radius

            neighborhood = padded[
                r_p - buffer_radius : r_p + buffer_radius + 1,
                c_p - buffer_radius : c_p + buffer_radius + 1,
            ]

            split_values = set(np.unique(neighborhood))
            split_values.discard(0)

            if len(split_values) > 1:
                buffered_map[r, c] = 0

    return buffered_map


def buffered_block_split(coords, labels, image_shape, block_size=40, buffer_radius=5, seed=42):
    """
    Try multiple block-random splits.
    Apply boundary buffer.
    Accept only a split where train/val/test all contain all 9 classes.
    """
    best_split = None

    for attempt in range(500):
        split_map = build_block_assignment_map(
            image_shape=image_shape,
            block_size=block_size,
            seed=seed + attempt,
        )

        buffered_map = apply_buffer_to_split_map(
            split_map,
            buffer_radius=buffer_radius,
        )

        split_values = buffered_map[coords[:, 0], coords[:, 1]]

        train_mask = split_values == 1
        val_mask = split_values == 2
        test_mask = split_values == 3

        coords_train = coords[train_mask]
        y_train = labels[train_mask]

        coords_val = coords[val_mask]
        y_val = labels[val_mask]

        coords_test = coords[test_mask]
        y_test = labels[test_mask]

        best_split = (
            coords_train,
            y_train,
            coords_val,
            y_val,
            coords_test,
            y_test,
            buffered_map,
            train_mask,
            val_mask,
            test_mask,
        )

        if len(y_train) == 0 or len(y_val) == 0 or len(y_test) == 0:
            continue

        if class_coverage_ok(y_train, y_val, y_test):
            print(f"Found valid buffered block split on attempt {attempt + 1}")
            return best_split

    print("Warning: Could not find perfect class coverage after 500 attempts.")
    print("Using the last generated buffered split.")
    return best_split


def print_class_distribution(name, y):
    print(f"\n{name} class distribution:")
    unique, counts = np.unique(y, return_counts=True)

    for label, count in zip(unique, counts):
        print(f"  Class {label} ({CLASS_NAMES[int(label)]}): {count}")


def create_pca_cube(image_cube, coords_train, n_components=15):
    h, w, bands = image_cube.shape

    X_train_pixels = image_cube[coords_train[:, 0], coords_train[:, 1], :]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_pixels)

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_train_scaled)

    X_all = image_cube.reshape(-1, bands)
    X_all_scaled = scaler.transform(X_all)
    X_all_pca = pca.transform(X_all_scaled)

    pca_cube = X_all_pca.reshape(h, w, n_components)

    explained_variance = np.sum(pca.explained_variance_ratio_)

    return pca_cube, explained_variance


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for patches, labels in dataloader:
        patches = patches.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(patches)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * patches.size(0)

    return running_loss / len(dataloader.dataset)


def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for patches, labels in dataloader:
            patches = patches.to(device)
            labels = labels.to(device)

            outputs = model(patches)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_preds)

    return accuracy, all_labels, all_preds


def plot_confusion_matrix(cm, class_labels, save_path):
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("2D CNN Buffered Block Split Test Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels, rotation=45, ha="right")
    plt.yticks(tick_marks, class_labels)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_training_curves(train_losses, val_accuracies, save_path):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.title("2D CNN Buffered Block Split Training Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_buffered_split_map(ground_truth, buffered_map, save_path):
    """
    Shows only labeled pixels with their split.
    0 also includes background and ignored buffer pixels.
    """
    display_map = np.zeros_like(ground_truth, dtype=np.int32)
    labeled_mask = ground_truth > 0

    display_map[labeled_mask] = buffered_map[labeled_mask]

    plt.figure(figsize=(7, 7))
    plt.imshow(display_map, cmap="viridis", vmin=0, vmax=3)
    plt.title("Buffered Block Split Map\n0=Background/Buffer, 1=Train, 2=Val, 3=Test")
    plt.axis("off")
    plt.colorbar()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    random_seed = 42
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading Pavia University dataset...")
    image_cube, ground_truth = load_paviau()

    h, w, bands = image_cube.shape

    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")

    coords, labels = get_labeled_coords_and_labels(ground_truth)

    block_size = 40
    patch_size = 11
    buffer_radius = patch_size // 2

    (
        coords_train,
        y_train,
        coords_val,
        y_val,
        coords_test,
        y_test,
        buffered_map,
        train_mask,
        val_mask,
        test_mask,
    ) = buffered_block_split(
        coords,
        labels,
        image_shape=ground_truth.shape,
        block_size=block_size,
        buffer_radius=buffer_radius,
        seed=random_seed,
    )

    ignored_pixels = len(labels) - (len(y_train) + len(y_val) + len(y_test))

    print("\nBuffered block split:")
    print(f"Block size: {block_size}x{block_size}")
    print(f"Patch size: {patch_size}x{patch_size}")
    print(f"Buffer radius: {buffer_radius} pixels")
    print(f"Train samples: {len(y_train)}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Test samples: {len(y_test)}")
    print(f"Ignored labeled pixels due to buffer: {ignored_pixels}")

    print_class_distribution("Train", y_train)
    print_class_distribution("Validation", y_val)
    print_class_distribution("Test", y_test)

    split_map_path = RESULTS_FIGURES_DIR / "buffered_block_split_map.png"
    plot_buffered_split_map(ground_truth, buffered_map, split_map_path)

    print("\nCreating PCA-reduced cube...")
    n_components = 15
    pca_cube, explained_variance = create_pca_cube(
        image_cube,
        coords_train,
        n_components=n_components,
    )

    print(f"PCA components: {n_components}")
    print(f"Explained variance retained: {explained_variance:.4f}")
    print(f"PCA cube shape: {pca_cube.shape}")

    train_dataset = PatchDataset(pca_cube, coords_train, y_train, patch_size)
    val_dataset = PatchDataset(pca_cube, coords_val, y_val, patch_size)
    test_dataset = PatchDataset(pca_cube, coords_test, y_test, patch_size)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = Patch2DCNN(in_channels=n_components, num_classes=9).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 30

    best_val_accuracy = 0.0
    best_model_path = RESULTS_MODELS_DIR / "cnn_2d_buffered_block_split_best_model.pth"

    train_losses = []
    val_accuracies = []

    print("\nTraining 2D CNN with buffered block split...")

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_accuracy, _, _ = evaluate(model, val_loader, device)

        train_losses.append(train_loss)
        val_accuracies.append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), best_model_path)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {train_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.4f} "
            f"Best Val Accuracy: {best_val_accuracy:.4f}"
        )

    print("\nLoading best validation model for final test evaluation...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    test_accuracy, y_true_zero_based, y_pred_zero_based = evaluate(
        model,
        test_loader,
        device,
    )

    y_true = y_true_zero_based + 1
    y_pred = y_pred_zero_based + 1

    kappa = cohen_kappa_score(y_true, y_pred)

    print("\nFinal Buffered Block Spatial Test Results")
    print("-" * 40)
    print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    print(f"Buffered Block Spatial Test Accuracy: {test_accuracy:.4f}")
    print(f"Cohen Kappa Score: {kappa:.4f}")

    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())]

    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_NAMES.keys()),
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    print("\nBuffered Block Spatial Test Classification Report:")
    print(report)

    metrics_path = RESULTS_METRICS_DIR / "cnn_2d_buffered_block_split_classification_report.txt"

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("2D CNN Buffered Block Spatial Split Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Block size: {block_size}x{block_size}\n")
        f.write(f"Patch size: {patch_size}x{patch_size}\n")
        f.write(f"Buffer radius: {buffer_radius} pixels\n")
        f.write(f"Train samples: {len(y_train)}\n")
        f.write(f"Validation samples: {len(y_val)}\n")
        f.write(f"Test samples: {len(y_test)}\n")
        f.write(f"Ignored labeled pixels due to buffer: {ignored_pixels}\n")
        f.write(f"PCA components: {n_components}\n")
        f.write(f"Explained variance retained: {explained_variance:.4f}\n")
        f.write(f"Best Validation Accuracy: {best_val_accuracy:.4f}\n")
        f.write(f"Buffered Block Spatial Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Cohen Kappa Score: {kappa:.4f}\n\n")
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_NAMES.keys()))

    cm_path = RESULTS_FIGURES_DIR / "cnn_2d_buffered_block_split_confusion_matrix.png"
    curve_path = RESULTS_FIGURES_DIR / "cnn_2d_buffered_block_split_training_curve.png"

    plot_confusion_matrix(cm, target_names, cm_path)
    plot_training_curves(train_losses, val_accuracies, curve_path)

    print(f"\nSaved split map to: {split_map_path}")
    print(f"Saved report to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved training curve to: {curve_path}")
    print(f"Saved best model to: {best_model_path}")


if __name__ == "__main__":
    main()