
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed" / "log_mel"

features = np.load(DATA_DIR / "features.npy", mmap_mode="r")
labels = np.load(DATA_DIR / "labels.npy")
metadata = pd.read_csv(DATA_DIR / "metadata.csv")

with open(DATA_DIR / "extraction_config.json", encoding="utf-8") as f:
    config = json.load(f)

print("\n--- ARRAY VALIDATION ---")
print("Features shape:", features.shape)
print("Features dtype:", features.dtype)
print("Labels shape:", labels.shape)
print("Labels dtype:", labels.dtype)
print("Feature NaN:", np.isnan(features).any())
print("Feature Inf:", np.isinf(features).any())

print("\n--- LABEL DISTRIBUTION ---")
print("Background (0):", np.sum(labels == 0))
print("Rotor-like (1):", np.sum(labels == 1))
print("Unexpected labels:", np.sum(~np.isin(labels, [0, 1])))

print("\n--- METADATA VALIDATION ---")
print("Metadata rows:", len(metadata))
print("Unique filenames:", metadata["filename"].nunique())
print("Feature indices valid:",
      np.array_equal(metadata["feature_index"].to_numpy(),
                     np.arange(len(metadata))))
print("Labels aligned:",
      np.array_equal(metadata["label_id"].to_numpy(), labels))

print("\n--- SPLIT DISTRIBUTION ---")
print(metadata["split"].value_counts())

print("\n--- CLASS BY SPLIT ---")
print(pd.crosstab(metadata["split"], metadata["class_label"]))

print("\n--- CONFIGURATION ---")
print(json.dumps(config, indent=2))

print("\n--- FEATURE STORAGE ---")
print("Feature file size (MB):",
      round((DATA_DIR / "features.npy").stat().st_size / 1e6, 2))
