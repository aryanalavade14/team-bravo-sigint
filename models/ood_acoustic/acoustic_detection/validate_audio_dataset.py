
import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

from preprocessing.audio_loader import load_audio
from preprocessing.audio_validator import validate_audio


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = PROJECT_ROOT / "data" / "acoustic" / "raw" / "itu_aris"

GROUPS_FILE = DATASET_ROOT / "groups.json"
SPLIT_FILE = DATASET_ROOT / "splits" / "split_interval_disjoint.json"

REPORT_DIR = Path(__file__).resolve().parent / "reports"

CSV_REPORT = REPORT_DIR / "audio_validation_details.csv"
MD_REPORT = REPORT_DIR / "audio_validation_report.md"


# --------------------------------------------------
# LOAD MANIFESTS
# --------------------------------------------------

def normalize_path(path):
    return str(path).replace("\\", "/").lstrip("./")


def load_manifests():

    with open(GROUPS_FILE, "r", encoding="utf-8") as f:
        groups_data = json.load(f)

    with open(SPLIT_FILE, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    segments = groups_data["segments"]
    assignments = split_data["assignment"]

    split_map = {
        normalize_path(path): split
        for path, split in assignments.items()
    }

    return segments, split_map


# --------------------------------------------------
# VALIDATE ONE FILE
# --------------------------------------------------

def process_file(segment, split_map):

    relative_path = normalize_path(segment["file"])
    file_path = DATASET_ROOT / relative_path

    label = segment["label"]
    group = segment["group"]

    split = split_map.get(relative_path)

    result = {
        "file": relative_path,
        "label": label,
        "group": group,
        "split": split,
        "status": "INVALID",
        "sample_rate": None,
        "channels": None,
        "duration": None,
        "peak_amplitude": None,
        "rms_amplitude": None,
        "exact_silence": None,
        "near_silence": None,
        "clipping_samples": None,
        "possible_clipping": None,
        "errors": [],
        "warnings": []
    }

    try:
        if split is None:
            raise ValueError("MISSING_SPLIT_ASSIGNMENT")

        audio = load_audio(file_path)

        validation = validate_audio(audio)

        result.update(validation)

    except Exception as exc:
        error_name = type(exc).__name__
        error_message = str(exc)

        if isinstance(exc, FileNotFoundError):
            error_code = "FILE_NOT_FOUND"
        elif isinstance(exc, ValueError) and str(exc) == "MISSING_SPLIT_ASSIGNMENT":
            error_code = "MISSING_SPLIT_ASSIGNMENT"
        else:
            error_code = f"READ_ERROR: {error_name}: {error_message}"

        result["status"] = "INVALID"
        result["errors"].append(error_code)

    result["errors"] = "; ".join(result["errors"])
    result["warnings"] = "; ".join(result["warnings"])

    return result


# --------------------------------------------------
# CSV REPORT
# --------------------------------------------------

def save_csv(results):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results[0].keys())

    with open(CSV_REPORT, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(results)


# --------------------------------------------------
# MARKDOWN REPORT
# --------------------------------------------------

def generate_report(results):

    total = len(results)

    status_counts = Counter(row["status"] for row in results)

    split_stats = defaultdict(Counter)
    class_stats = defaultdict(Counter)

    for row in results:

        split = row["split"] or "UNASSIGNED"
        label = row["label"]

        split_stats[split][row["status"]] += 1
        class_stats[label][row["status"]] += 1

    exact_silence = sum(
        row["exact_silence"] is True for row in results
    )

    near_silence = sum(
        row["near_silence"] is True for row in results
    )

    possible_clipping = sum(
        row["possible_clipping"] is True for row in results
    )

    unreadable = sum(
        "READ_ERROR" in row["errors"]
        or "FILE_NOT_FOUND" in row["errors"]
        for row in results
    )

    lines = [
        "# Audio Dataset Validation Report",
        "",
        "## Overall Summary",
        "",
        f"- Total files: {total}",
        f"- Valid: {status_counts['VALID']}",
        f"- Warning: {status_counts['WARNING']}",
        f"- Invalid: {status_counts['INVALID']}",
        f"- Unreadable/missing: {unreadable}",
        f"- Exact silence: {exact_silence}",
        f"- Near silence: {near_silence}",
        f"- Possible clipping: {possible_clipping}",
        "",
        "## Split-wise Results",
        "",
        "| Split | Valid | Warning | Invalid | Total |",
        "|---|---:|---:|---:|---:|"
    ]

    for split, counts in sorted(split_stats.items()):

        split_total = sum(counts.values())

        lines.append(
            f"| {split} | {counts['VALID']} | "
            f"{counts['WARNING']} | {counts['INVALID']} | "
            f"{split_total} |"
        )

    lines.extend([
        "",
        "## Class-wise Results",
        "",
        "| Class | Valid | Warning | Invalid | Total |",
        "|---|---:|---:|---:|---:|"
    ])

    for label, counts in sorted(class_stats.items()):

        class_total = sum(counts.values())

        lines.append(
            f"| {label} | {counts['VALID']} | "
            f"{counts['WARNING']} | {counts['INVALID']} | "
            f"{class_total} |"
        )

    lines.extend([
        "",
        "## Validation Rules",
        "",
        "- Expected sample rate: 22050 Hz",
        "- Expected channels: 1",
        "- Expected duration: 1 second",
        "- Duration tolerance: 0.001 seconds",
        "- Near-silence threshold: RMS below 0.0001",
        "- Possible clipping threshold: absolute amplitude >= 0.999",
        "- Exact silence: peak amplitude equals zero",
        "",
        "## Interpretation",
        "",
        "- VALID: No validation errors or warnings.",
        "- WARNING: Audio passed structural checks but has a signal-quality warning.",
        "- INVALID: One or more validation errors were detected.",
        "- Possible clipping is an indicator, not proof of audible distortion.",
        "",
        "Original audio files were not modified.",
        ""
    ])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    MD_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Starting M3.1 Audio Validation...")
    print(f"Dataset: {DATASET_ROOT}")

    segments, split_map = load_manifests()

    results = []

    for index, segment in enumerate(segments, start=1):

        result = process_file(segment, split_map)
        results.append(result)

        if index % 500 == 0:
            print(f"Processed {index}/{len(segments)} files")

    if results:
        save_csv(results)
        generate_report(results)

    print("\nValidation completed.")
    print(f"Total files: {len(results)}")

    counts = Counter(row["status"] for row in results)

    print(f"VALID: {counts['VALID']}")
    print(f"WARNING: {counts['WARNING']}")
    print(f"INVALID: {counts['INVALID']}")

    print(f"\nCSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()
