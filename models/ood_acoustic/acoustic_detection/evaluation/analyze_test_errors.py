
from pathlib import Path
import json

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


# Project paths
ROOT = Path(__file__).resolve().parents[1]

REPO_ROOT = ROOT.parents[2]

AUDIO_ROOT = (
    REPO_ROOT / "data" / "acoustic" / "raw" / "itu_aris" / "audio"
)

PROCESSED_DIR = ROOT / "data" / "processed" / "log_mel"
REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = REPORT_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load test metadata and predictions
metadata = pd.read_csv(PROCESSED_DIR / "metadata.csv")
predictions = pd.read_csv(REPORT_DIR / "test_predictions.csv")

labels = np.load(PROCESSED_DIR / "labels.npy")

with open(REPORT_DIR / "selected_threshold.json", "r") as f:
    threshold_data = json.load(f)

THRESHOLD = float(threshold_data["selected_threshold"])

# Preserve test loader ordering
test_metadata = metadata[metadata["split"] == "test"].copy()

test_metadata = test_metadata.reset_index(drop=True)

if len(test_metadata) != len(predictions):
    raise ValueError(
        f"Metadata/prediction mismatch: "
        f"{len(test_metadata)} vs {len(predictions)}"
    )

if "feature_index" not in test_metadata.columns:
    raise ValueError("metadata.csv must contain feature_index.")

if "filename" not in test_metadata.columns:
    raise ValueError("metadata.csv must contain filename.")

if "group" not in test_metadata.columns:
    raise ValueError("metadata.csv must contain group.")

if "rotor_probability" not in predictions.columns:
    raise ValueError("test_predictions.csv must contain rotor_probability.")

# Verify actual labels using the original labels array
actual_labels = labels[
    test_metadata["feature_index"].to_numpy(dtype=int)
]

# Verify prediction file's actual labels when available
if "actual_label" in predictions.columns:
    saved_actual = predictions["actual_label"].to_numpy()

    if not np.array_equal(saved_actual, actual_labels):
        raise ValueError(
            "Prediction actual labels do not match metadata labels."
        )

probabilities = predictions["rotor_probability"].to_numpy(dtype=float)

if not np.isfinite(probabilities).all():
    raise ValueError("Invalid rotor probabilities detected.")

if np.any((probabilities < 0) | (probabilities > 1)):
    raise ValueError("Rotor probabilities must be between 0 and 1.")

predicted_labels = (probabilities >= THRESHOLD).astype(int)

# Build test sample table
results = test_metadata[
    ["filename", "group", "feature_index"]
].copy()

results = results.rename(columns={"filename": "file"})

results["actual_label"] = actual_labels
results["rotor_probability"] = probabilities
results["predicted_label"] = predicted_labels
results["correct"] = (
    results["actual_label"] == results["predicted_label"]
)

results["error_type"] = np.where(
    results["correct"],
    "CORRECT",
    np.where(
        results["actual_label"] == 0,
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
    ),
)


def extract_audio_features(relative_path):
    """Extract descriptive acoustic statistics from one WAV file."""

    relative_path = Path(relative_path)

    if relative_path.parts[0] == "audio":
        relative_path = Path(*relative_path.parts[1:])

    audio_path = AUDIO_ROOT / relative_path

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    waveform, sample_rate = sf.read(
        audio_path,
        dtype="float32",
    )

    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio: {audio_path}")

    if not np.isfinite(waveform).all():
        raise ValueError(f"Invalid waveform values: {audio_path}")

    if waveform.size == 0:
        raise ValueError(f"Empty waveform: {audio_path}")

    # Basic waveform statistics
    rms = float(np.sqrt(np.mean(waveform ** 2)))
    peak = float(np.max(np.abs(waveform)))

    crest_factor = peak / (rms + 1e-12)

    # Spectral features
    centroid = librosa.feature.spectral_centroid(
        y=waveform,
        sr=sample_rate,
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=waveform,
        sr=sample_rate,
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=waveform,
        sr=sample_rate,
        roll_percent=0.85,
    )

    flatness = librosa.feature.spectral_flatness(
        y=waveform,
    )

    zero_crossing = librosa.feature.zero_crossing_rate(
        waveform,
    )

    # Low-frequency energy ratio (below 500 Hz)
    spectrum = np.abs(np.fft.rfft(waveform)) ** 2
    frequencies = np.fft.rfftfreq(
        len(waveform),
        d=1.0 / sample_rate,
    )

    total_energy = np.sum(spectrum) + 1e-12

    low_frequency_energy = np.sum(
        spectrum[frequencies < 500]
    )

    low_frequency_ratio = (
        low_frequency_energy / total_energy
    )

    return {
        "rms": rms,
        "peak_amplitude": peak,
        "crest_factor": crest_factor,
        "zero_crossing_rate": float(np.mean(zero_crossing)),
        "spectral_centroid_hz": float(np.mean(centroid)),
        "spectral_bandwidth_hz": float(np.mean(bandwidth)),
        "spectral_rolloff_hz": float(np.mean(rolloff)),
        "spectral_flatness": float(np.mean(flatness)),
        "low_frequency_energy_ratio": float(low_frequency_ratio),
    }


def main():
    print("=" * 65)
    print("ACOUSTIC CNN - TEST ERROR ANALYSIS")
    print("=" * 65)

    print(f"Test samples: {len(results)}")
    print(f"Frozen threshold: {THRESHOLD:.4f}")
    print("Extracting acoustic features...")

    feature_records = []

    for index, row in results.iterrows():
        features = extract_audio_features(row["file"])
        features["feature_index"] = row["feature_index"]

        feature_records.append(features)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(results)}")

    feature_df = pd.DataFrame(feature_records)

    # Join using original feature index
    final_df = results.merge(
        feature_df,
        on="feature_index",
        validate="one_to_one",
    )

    # Put misclassified clips first
    final_df["error_sort"] = final_df["correct"].astype(int)

    final_df = final_df.sort_values(
        ["error_sort", "rotor_probability"],
        ascending=[True, False],
    ).drop(columns=["error_sort"])

    final_df.to_csv(
        OUTPUT_DIR / "test_acoustic_features.csv",
        index=False,
    )

    # Summary by prediction correctness
    feature_columns = [
        "rms",
        "peak_amplitude",
        "crest_factor",
        "zero_crossing_rate",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_rolloff_hz",
        "spectral_flatness",
        "low_frequency_energy_ratio",
    ]

    summary = final_df.groupby("error_type")[
        feature_columns
    ].agg(["mean", "median", "std"])

    summary.to_csv(
        OUTPUT_DIR / "feature_comparison_summary.csv"
    )

    # Error group distribution
    errors = final_df[final_df["correct"] == False]

    group_summary = (
        errors.groupby(["error_type", "group"])
        .size()
        .reset_index(name="error_count")
    )

    group_summary.to_csv(
        OUTPUT_DIR / "error_group_summary.csv",
        index=False,
    )

    # Human-readable report
    report_path = OUTPUT_DIR / "analysis_summary.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Acoustic CNN Test Error Analysis\n\n")
        f.write(f"- Test samples: {len(final_df)}\n")
        f.write(f"- Frozen threshold: {THRESHOLD:.4f}\n")
        f.write(f"- Misclassifications: {len(errors)}\n\n")

        f.write("## Misclassified clips\n\n")

        f.write(
            errors[
                [
                    "file",
                    "group",
                    "actual_label",
                    "predicted_label",
                    "rotor_probability",
                    "error_type",
                ]
            ].to_markdown(index=False)
        )

        f.write("\n\n## Feature comparison\n\n")
        f.write(summary.to_markdown())

        f.write("\n\n## Error distribution by group\n\n")
        f.write(group_summary.to_markdown(index=False))

        f.write(
            "\n\nNote: Acoustic features are descriptive statistics. "
            "They do not establish the physical source of a sound. "
            "Differences between correctly classified and "
            "misclassified samples are observational, not causal."
        )

    print("\nAnalysis completed.")
    print(f"Misclassified samples: {len(errors)}")
    print(f"Correct samples: {len(final_df) - len(errors)}")
    print(f"Reports saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
