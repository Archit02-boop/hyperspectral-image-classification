from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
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


class SpectralPixelDataset(Dataset):
    def __init__(self, X, y):
        """
        X shape: N x 103
        Original labels: 1 to 9

        PyTorch CrossEntropyLoss expects labels from 0 to 8,
        so we convert y -> y - 1.
        """
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y - 1, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


class Spectral1DCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(Spectral1DCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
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


def prepare_pixel_dataset(image_cube, ground_truth):
    h, w, bands = image_cube.shape

    X_all = image_cube.reshape(-1, bands)
    y_all = ground_truth.reshape(-1)

    labeled_mask = y_all > 0

    X = X_all[labeled_mask]
    y = y_all[labeled_mask]

    return X, y


def plot_training_curves(train_losses, val_accuracies, save_path):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.title("1D CNN Training Curve - Clean Split")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm, class_labels, save_path):
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("1D CNN Test Confusion Matrix - Clean Split")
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


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    return running_loss / len(dataloader.dataset)


def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_preds)

    return accuracy, all_labels, all_preds


def main():
    random_seed = 42
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image_cube, ground_truth = load_paviau()

    print(f"Image cube shape: {image_cube.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")

    X, y = prepare_pixel_dataset(image_cube, ground_truth)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    # First split:
    # 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_seed,
        stratify=y,
    )

    # Second split:
    # temporary 30% becomes 15% validation and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_seed,
        stratify=y_temp,
    )

    print("\nDataset split:")
    print(f"Train samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")

    # Fit scaler only on training data.
    # Then apply the same scaler to validation and test.
    # This avoids data leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    train_dataset = SpectralPixelDataset(X_train, y_train)
    val_dataset = SpectralPixelDataset(X_val, y_val)
    test_dataset = SpectralPixelDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = Spectral1DCNN(num_classes=9).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 30

    best_val_accuracy = 0.0
    best_model_path = RESULTS_MODELS_DIR / "cnn_1d_clean_split_best_model.pth"

    train_losses = []
    val_accuracies = []

    print("\nTraining 1D CNN with train/validation/test split...")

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

    # Convert labels from 0-8 back to 1-9
    y_true = y_true_zero_based + 1
    y_pred = y_pred_zero_based + 1

    kappa = cohen_kappa_score(y_true, y_pred)

    print("\nFinal Test Results")
    print("-" * 40)
    print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Cohen Kappa Score: {kappa:.4f}")

    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())]

    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_NAMES.keys()),
        target_names=target_names,
        digits=4,
    )

    print("\nTest Classification Report:")
    print(report)

    metrics_path = RESULTS_METRICS_DIR / "cnn_1d_clean_split_classification_report.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("1D CNN Clean Split Results\n")
        f.write("=" * 40 + "\n")
        f.write("Split: 70% train, 15% validation, 15% test\n")
        f.write(f"Best Validation Accuracy: {best_val_accuracy:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Cohen Kappa Score: {kappa:.4f}\n\n")
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_NAMES.keys()))

    cm_path = RESULTS_FIGURES_DIR / "cnn_1d_clean_split_confusion_matrix.png"
    curve_path = RESULTS_FIGURES_DIR / "cnn_1d_clean_split_training_curve.png"

    plot_confusion_matrix(cm, target_names, cm_path)
    plot_training_curves(train_losses, val_accuracies, curve_path)

    print(f"\nSaved report to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved training curve to: {curve_path}")
    print(f"Saved best model to: {best_model_path}")


if __name__ == "__main__":
    main()