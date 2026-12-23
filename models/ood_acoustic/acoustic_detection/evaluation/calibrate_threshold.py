
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from data.dataset import create_dataloaders
from model.audio_cnn import AcousticCNN

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "saved_models" / "best_acoustic_cnn.pt"
REPORT_DIR = ROOT / "reports"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    _, val_loader, _ = create_dataloaders(batch_size=32)

    model = AcousticCNN(num_classes=2).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    actual = []
    probabilities = []

    with torch.inference_mode():
        for features, labels in val_loader:
            features = features.to(DEVICE)
            logits = model(features)
            probs = torch.softmax(logits, dim=1)[:, 1]

            actual.extend(labels.numpy())
            probabilities.extend(probs.cpu().numpy())

    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities)

    results = []

    for threshold in np.arange(0.05, 1.00, 0.01):
        predicted = (probabilities >= threshold).astype(int)

        precision = precision_score(
            actual, predicted, zero_division=0
        )
        recall = recall_score(
            actual, predicted, zero_division=0
        )
        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": round(float(threshold), 2),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    df = pd.DataFrame(results)
    df.to_csv(REPORT_DIR / "threshold_results.csv", index=False)

    best = df.sort_values(
        ["f1", "recall", "precision"],
        ascending=False,
    ).iloc[0]

    summary = {
        "selected_threshold": float(best["threshold"]),
        "selection_metric": "F1",
        "validation_only": True,
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "tn": int(best["tn"]),
        "fp": int(best["fp"]),
        "fn": int(best["fn"]),
        "tp": int(best["tp"]),
    }

    with open(REPORT_DIR / "selected_threshold.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("=" * 50)
    print("VALIDATION THRESHOLD CALIBRATION")
    print("=" * 50)
    print(f"Selected threshold: {best['threshold']:.2f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"F1: {best['f1']:.4f}")
    print(f"TN: {int(best['tn'])}")
    print(f"FP: {int(best['fp'])}")
    print(f"FN: {int(best['fn'])}")
    print(f"TP: {int(best['tp'])}")
    print("\nSaved threshold_results.csv")
    print("Saved selected_threshold.json")

if __name__ == "__main__":
    main()