
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class AcousticDataset(Dataset):
    """
    PyTorch dataset for ITU ARIS acoustic Log-Mel features.

    Labels:
        0 = BACKGROUND
        1 = ROTOR_LIKE
    """

    VALID_SPLITS = {"train", "val", "test"}

    def __init__(self, split: str):
        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split: {split}. "
                f"Choose from {self.VALID_SPLITS}."
            )

        root = Path(__file__).resolve().parents[1]
        data_dir = root / "data" / "processed" / "log_mel"

        feature_path = data_dir / "features.npy"
        label_path = data_dir / "labels.npy"
        metadata_path = data_dir / "metadata.csv"

        if not all(p.exists() for p in [
            feature_path, label_path, metadata_path
        ]):
            raise FileNotFoundError(
                "Processed feature files are missing."
            )

        # Memory-map features to avoid loading the entire
        # 245 MB feature array into RAM.
        self.features = np.load(
            feature_path,
            mmap_mode="r"
        )

        self.labels = np.load(label_path)

        self.metadata = pd.read_csv(metadata_path)

        if len(self.features) != len(self.labels):
            raise ValueError("Feature and label counts do not match.")

        if len(self.metadata) != len(self.labels):
            raise ValueError("Metadata and label counts do not match.")

        # Verify metadata-label alignment.
        if not np.array_equal(
            self.metadata["label_id"].to_numpy(),
            self.labels
        ):
            raise ValueError("Metadata labels are not aligned.")

        # Select indices belonging to the requested split.
        self.indices = np.flatnonzero(
            self.metadata["split"].to_numpy() == split
        )

        if len(self.indices) == 0:
            raise ValueError(f"No samples found for split: {split}")

        self.split = split

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.indices)} samples"
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        actual_index = self.indices[index]

        # Copy the read-only memory-mapped feature.
        feature = np.array(
            self.features[actual_index],
            dtype=np.float32,
            copy=True
        )

        label = int(self.labels[actual_index])

        # Add channel dimension:
        # (128, 87) -> (1, 128, 87)
        feature = torch.from_numpy(feature).unsqueeze(0)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return feature, label


def create_dataloaders(batch_size=32, num_workers=0):
    """
    Create train, validation and test DataLoaders.
    """

    train_dataset = AcousticDataset("train")
    val_dataset = AcousticDataset("val")
    test_dataset = AcousticDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = (
        create_dataloaders(batch_size=32)
    )

    print("\n--- DATALOADER VERIFICATION ---")

    for name, loader in [
        ("TRAIN", train_loader),
        ("VALIDATION", val_loader),
        ("TEST", test_loader)
    ]:
        features, labels = next(iter(loader))

        print(f"\n{name}")
        print("Batch feature shape:", features.shape)
        print("Batch label shape:", labels.shape)
        print("Feature dtype:", features.dtype)
        print("Label dtype:", labels.dtype)
        print("Labels in batch:", torch.unique(labels).tolist())

    print("\nTotal batches:")
    print("Train:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Test:", len(test_loader))
