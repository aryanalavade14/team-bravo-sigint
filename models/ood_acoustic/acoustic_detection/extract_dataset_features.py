
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

from features.mel_spectrogram import MelConfig, extract_log_mel

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = ROOT / "data" / "acoustic" / "raw" / "itu_aris"

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "processed"
    / "log_mel"
)

GROUPS_FILE = DATASET_ROOT / "groups.json"

SPLIT_FILE = (
    DATASET_ROOT
    / "splits"
    / "split_interval_disjoint.json"
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CONFIG = MelConfig()

LABEL_MAP = {
    "background": 0,
    "drone": 1,
}

CLASS_MAP = {
    0: "BACKGROUND",
    1: "ROTOR_LIKE",
}

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def normalize_path(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./")

def load_manifests():
    with open(GROUPS_FILE, "r", encoding="utf-8") as f:
        groups_data = json.load(f)

    with open(SPLIT_FILE, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    segments = groups_data["segments"]
    assignments = split_data["assignment"]

    return segments, assignments

def validate_manifests(segments, assignments):
    filenames = [
        normalize_path(item["file"])
        for item in segments
    ]

    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames found in groups.json.")

    if len(filenames) != len(assignments):
        raise ValueError(
            "Segment count and split assignment count do not match."
        )

    missing = set(filenames) - {
        normalize_path(path) for path in assignments
    }

    if missing:
        raise ValueError(
            f"{len(missing)} files have no split assignment."
        )

    for item in segments:
        if item["label"] not in LABEL_MAP:
            raise ValueError(
                f"Unknown label: {item['label']}"
            )

    return filenames

# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ITU ARIS - LOG-MEL BATCH FEATURE EXTRACTION")
    print("=" * 60)

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(DATASET_ROOT)

    segments, assignments = load_manifests()

    filenames = validate_manifests(segments, assignments)

    total_files = len(segments)

    print(f"Total recordings: {total_files}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Temporary output files prevent incomplete extraction
    # from being mistaken for a completed dataset.
    feature_tmp = OUTPUT_DIR / "features.tmp.npy"
    label_tmp = OUTPUT_DIR / "labels.tmp.npy"

    feature_path = OUTPUT_DIR / "features.npy"
    label_path = OUTPUT_DIR / "labels.npy"

    metadata_tmp = OUTPUT_DIR / "metadata.tmp.csv"
    metadata_path = OUTPUT_DIR / "metadata.csv"

    config_tmp = OUTPUT_DIR / "extraction_config.tmp.json"
    config_path = OUTPUT_DIR / "extraction_config.json"

    if any(
        path.exists()
        for path in (
            feature_tmp,
            label_tmp,
            metadata_tmp,
            config_tmp,
        )
    ):
        raise FileExistsError(
            "Temporary extraction files already exist. "
            "Inspect them before retrying."
        )

    # Expected feature shape: (128, 87)
    expected_shape = (CONFIG.n_mels, 87)

    features = None
    labels = np.empty(total_files, dtype=np.int64)

    metadata_rows = []

    class_counts = {
        "drone": 0,
        "background": 0,
    }

    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    try:
        # Memory-mapped array: writes features directly to disk
        features = np.lib.format.open_memmap(
            feature_tmp,
            mode="w+",
            dtype=np.float32,
            shape=(total_files, *expected_shape),
        )

        for index, item in enumerate(
            tqdm(segments, desc="Extracting Log-Mel features")
        ):

            relative_path = normalize_path(item["file"])
            audio_path = DATASET_ROOT / relative_path

            original_label = item["label"]
            group_id = item["group"]

            label_id = LABEL_MAP[original_label]

            split = assignments.get(relative_path)

            if split not in split_counts:
                raise ValueError(
                    f"Invalid split assignment for {relative_path}: {split}"
                )

            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)

            # Load original WAV
            waveform, sample_rate = sf.read(
                audio_path,
                dtype="float32",
            )

            if waveform.ndim != 1:
                raise ValueError(
                    f"Expected mono audio: {relative_path}"
                )

            # Extract Log-Mel
            log_mel = extract_log_mel(
                waveform=waveform,
                sample_rate=sample_rate,
                config=CONFIG,
            )

            if log_mel.shape != expected_shape:
                raise ValueError(
                    f"Unexpected shape for {relative_path}: "
                    f"{log_mel.shape}"
                )

            if not np.isfinite(log_mel).all():
                raise ValueError(
                    f"Non-finite features found: {relative_path}"
                )

            # Store feature and corresponding numeric label
            features[index] = log_mel
            labels[index] = label_id

            class_counts[original_label] += 1
            split_counts[split] += 1

            metadata_rows.append({
                "feature_index": index,
                "filename": relative_path,
                "original_label": original_label,
                "class_label": CLASS_MAP[label_id],
                "label_id": label_id,
                "group": group_id,
                "split": split,
            })

        # Flush memory-mapped features to disk
        features.flush()
        del features
        features = None

        # Save numeric labels
        with open(label_tmp, "wb") as f:
            np.save(f, labels)

        # Save metadata
        with open(
            metadata_tmp,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "feature_index",
                    "filename",
                    "original_label",
                    "class_label",
                    "label_id",
                    "group",
                    "split",
                ],
            )

            writer.writeheader()
            writer.writerows(metadata_rows)

        # Save extraction configuration
        extraction_config = {
            "feature_type": "log_mel_spectrogram",
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "sample_count": total_files,
            "feature_shape_per_sample": list(expected_shape),
            "feature_array_shape": [
                total_files,
                *expected_shape,
            ],
            "feature_dtype": "float32",
            "label_dtype": "int64",
            "sample_rate": CONFIG.sample_rate,
            "n_fft": CONFIG.n_fft,
            "hop_length": CONFIG.hop_length,
            "n_mels": CONFIG.n_mels,
            "fmin": CONFIG.fmin,
            "fmax": CONFIG.fmax,
            "power": CONFIG.power,
            "top_db": CONFIG.top_db,
            "reference": 1.0,
            "label_mapping": {
                "0": "BACKGROUND",
                "1": "ROTOR_LIKE",
            },
            "split_protocol": "interval_disjoint",
            "class_counts": class_counts,
            "split_counts": split_counts,
        }

        with open(
            config_tmp,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                extraction_config,
                f,
                indent=4,
            )

        # Publish completed files only after extraction succeeds
        feature_tmp.replace(feature_path)
        label_tmp.replace(label_path)
        metadata_tmp.replace(metadata_path)
        config_tmp.replace(config_path)

    except Exception:
        if features is not None:
            del features

        # Remove incomplete temporary files.
        for path in (
            feature_tmp,
            label_tmp,
            metadata_tmp,
            config_tmp,
        ):
            if path.exists():
                path.unlink()

        raise

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETED")
    print("=" * 60)

    print(f"Total recordings: {total_files}")
    print(f"Feature array shape: {(total_files, *expected_shape)}")
    print(f"Label array shape: {labels.shape}")

    print("\nClass distribution:")
    for label, count in class_counts.items():
        print(f"  {label}: {count}")

    print("\nSplit distribution:")
    for split, count in split_counts.items():
        print(f"  {split}: {count}")

    print("\nSaved files:")
    print(f"  {feature_path}")
    print(f"  {label_path}")
    print(f"  {metadata_path}")
    print(f"  {config_path}")

if __name__ == "__main__":
    main()