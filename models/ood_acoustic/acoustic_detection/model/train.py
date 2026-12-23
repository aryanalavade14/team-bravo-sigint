import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.dataset import create_dataloaders
from model.audio_cnn import AcousticCNN
from model.loss import create_class_weighted_loss


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7

CLASS_NAMES = ["BACKGROUND", "ROTOR_LIKE"]

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed" / "log_mel"
MODEL_DIR = ROOT_DIR / "saved_models"
REPORT_DIR = ROOT_DIR / "reports"

CHECKPOINT_PATH = MODEL_DIR / "best_acoustic_cnn.pt"


# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.inference_mode():
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(features)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())

    labels_array = np.asarray(all_labels)
    predictions_array = np.asarray(all_predictions)
    probabilities_array = np.asarray(all_probabilities)

    metrics = {
        "val_loss": total_loss / total_samples,
        "accuracy": accuracy_score(labels_array, predictions_array),
        "precision": precision_score(
            labels_array, predictions_array, zero_division=0
        ),
        "recall": recall_score(
            labels_array, predictions_array, zero_division=0
        ),
        "f1": f1_score(
            labels_array, predictions_array, zero_division=0
        ),
        "roc_auc": roc_auc_score(labels_array, probabilities_array),
        "pr_auc": average_precision_score(
            labels_array, probabilities_array
        ),
    }

    return metrics, labels_array, predictions_array


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    set_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print("=" * 60)
    print("ACOUSTIC CNN TRAINING")
    print("=" * 60)
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    # Load data
    train_loader, val_loader, _test_loader = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print("Test loader created but will NOT be used during training.")

    # Calculate weights from training labels only
    labels = np.load(DATA_DIR / "labels.npy")
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")

    train_mask = metadata["split"].to_numpy() == "train"
    train_labels = labels[train_mask]

    criterion, class_weights = create_class_weighted_loss(train_labels)
    criterion = criterion.to(device)

    print("\nClass weights:")
    print(f"BACKGROUND: {class_weights[0].item():.4f}")
    print(f"ROTOR_LIKE: {class_weights[1].item():.4f}")

    # Model
    model = AcousticCNN(num_classes=2).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    # Training loop
    for epoch in range(1, MAX_EPOCHS + 1):
        start_time = time.perf_counter()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_metrics, _, _ = validate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_metrics["val_loss"])

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = time.perf_counter() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
            "learning_rate": current_lr,
            "epoch_seconds": epoch_time,
        }

        history.append(record)

        print(
            f"\nEpoch [{epoch}/{MAX_EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_metrics['val_loss']:.4f}"
        )

        print(
            f"Val F1: {val_metrics['f1']:.4f} "
            f"| ROC-AUC: {val_metrics['roc_auc']:.4f} "
            f"| PR-AUC: {val_metrics['pr_auc']:.4f} "
            f"| LR: {current_lr:.6f} "
            f"| Time: {epoch_time:.2f}s"
        )

        # Save best checkpoint
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "class_mapping": {
                        0: "BACKGROUND",
                        1: "ROTOR_LIKE",
                    },
                    "seed": SEED,
                },
                CHECKPOINT_PATH,
            )

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1
            print(
                f"No validation-loss improvement: "
                f"{epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # Save training history
    history_path = REPORT_DIR / "training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    # Load best checkpoint and evaluate on validation only
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    best_metrics, val_labels, val_predictions = validate(
        model, val_loader, criterion, device
    )

    matrix = confusion_matrix(
        val_labels,
        val_predictions,
        labels=[0, 1],
    )

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(REPORT_DIR / "validation_confusion_matrix.csv")

    summary = {
        "best_epoch": checkpoint["epoch"],
        "best_validation_loss": checkpoint["val_loss"],
        "validation_metrics": best_metrics,
        "class_mapping": {
            "0": "BACKGROUND",
            "1": "ROTOR_LIKE",
        },
        "training_config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "optimizer": "Adam",
            "loss": "ClassWeightedCrossEntropyLoss",
            "scheduler": "ReduceLROnPlateau",
            "device": str(device),
        },
    }

    with open(REPORT_DIR / "training_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print(f"Best epoch: {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")
    print(f"Validation F1: {best_metrics['f1']:.4f}")
    print(f"Validation ROC-AUC: {best_metrics['roc_auc']:.4f}")
    print(f"Validation PR-AUC: {best_metrics['pr_auc']:.4f}")

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak GPU memory allocated: {peak_memory:.2f} GB")

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()