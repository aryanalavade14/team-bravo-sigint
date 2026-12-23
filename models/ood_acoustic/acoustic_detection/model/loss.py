import torch
import torch.nn as nn


def create_class_weighted_loss(labels):
    """
    Create CrossEntropyLoss using inverse-frequency
    weights calculated from training labels only.
    """

    labels = torch.as_tensor(labels, dtype=torch.long)

    classes, counts = torch.unique(
        labels,
        sorted=True,
        return_counts=True
    )

    if not torch.equal(classes, torch.tensor([0, 1])):
        raise ValueError(
            "Expected training labels containing classes 0 and 1."
        )

    total_samples = len(labels)
    num_classes = len(classes)

    weights = total_samples / (num_classes * counts.float())

    criterion = nn.CrossEntropyLoss(weight=weights)

    return criterion, weights


if __name__ == "__main__":
    import numpy as np
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed" / "log_mel"

    labels = np.load(data_dir / "labels.npy")
    metadata_path = data_dir / "metadata.csv"

    import pandas as pd

    metadata = pd.read_csv(metadata_path)
    train_labels = labels[metadata["split"].to_numpy() == "train"]

    criterion, weights = create_class_weighted_loss(train_labels)

    print("Training class counts:")
    print("BACKGROUND:", (train_labels == 0).sum())
    print("ROTOR_LIKE:", (train_labels == 1).sum())

    print("\nClass weights:")
    print("BACKGROUND:", weights[0].item())
    print("ROTOR_LIKE:", weights[1].item())

    print("\nLoss function:")
    print(criterion)