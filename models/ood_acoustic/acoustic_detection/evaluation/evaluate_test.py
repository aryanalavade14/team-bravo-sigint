
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

from data.dataset import create_dataloaders
from model.audio_cnn import AcousticCNN


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = ROOT / "saved_models" / "best_acoustic_cnn.pt"
THRESHOLD_PATH = ROOT / "reports" / "selected_threshold.json"
REPORT_DIR = ROOT / "reports"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen validation-selected threshold
    with open(THRESHOLD_PATH, "r") as f:
        threshold_data = json.load(f)

    threshold = threshold_data["selected_threshold"]

    # Load test split. Do not use train or validation for evaluation.
    _, _, test_loader = create_dataloaders(batch_size=32)

    model = AcousticCNN(num_classes=2).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    actual = []
    probabilities = []

    with torch.inference_mode():
        for features, labels in test_loader:
            features = features.to(DEVICE)

            logits = model(features)
            rotor_probs = torch.softmax(logits, dim=1)[:, 1]

            actual.extend(labels.numpy())
            probabilities.extend(rotor_probs.cpu().numpy())

    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities)

    # Apply the frozen validation threshold
    predicted = (probabilities >= threshold).astype(int)

    # Metrics
    metrics = {
        "test_samples": len(actual),
        "threshold": threshold,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(actual, probabilities),
        "pr_auc": average_precision_score(actual, probabilities),
    }

    matrix = confusion_matrix(
        actual, predicted, labels=[0, 1]
    )

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["BACKGROUND", "ROTOR_LIKE"],
        zero_division=0,
        output_dict=True,
    )

    # Save confusion matrix
    pd.DataFrame(
        matrix,
        index=["ACTUAL_BACKGROUND", "ACTUAL_ROTOR_LIKE"],
        columns=["PREDICTED_BACKGROUND", "PREDICTED_ROTOR_LIKE"],
    ).to_csv(REPORT_DIR / "test_confusion_matrix.csv")

    # Save per-class metrics
    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "test_classification_report.csv"
    )

    # Save individual predictions for error analysis
    predictions_df = pd.DataFrame({
        "actual_label": actual,
        "rotor_probability": probabilities,
        "predicted_label": predicted,
        "correct": actual == predicted,
    })
    predictions_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False,
    )

    # Save overall summary
    summary = {
        "evaluation_split": "test",
        "threshold": threshold,
        "threshold_source": "validation",
        "checkpoint_epoch": checkpoint["epoch"],
        "metrics": metrics,
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "class_mapping": {
            "0": "BACKGROUND",
            "1": "ROTOR_LIKE",
        },
    }

    with open(REPORT_DIR / "test_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Display results
    print("=" * 55)
    print("FINAL ACOUSTIC CNN TEST EVALUATION")
    print("=" * 55)
    print(f"Device: {DEVICE}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Frozen threshold: {threshold:.2f}")
    print(f"Test samples: {len(actual)}")

    print("\nMETRICS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["BACKGROUND", "ROTOR_LIKE"],
        zero_division=0,
    ))

    print("\nReports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
