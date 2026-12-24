
import json
import csv
from pathlib import Path
from collections import defaultdict, Counter

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "acoustic" / "raw" / "itu_aris"
GROUPS_FILE = DATA_DIR / "groups.json"
SPLIT_FILE = DATA_DIR / "splits" / "split_interval_disjoint.json"

OUTPUT_DIR = (
    ROOT / "models" / "ood_acoustic" /
    "acoustic_detection" / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------
# Main analysis
# --------------------------------------------------

def main():

    print("=" * 65)
    print("GROUP DISTRIBUTION ANALYSIS")
    print("=" * 65)

    groups_data = load_json(GROUPS_FILE)
    split_data = load_json(SPLIT_FILE)

    segments = groups_data["segments"]
    intervals = groups_data["intervals"]
    assignments = split_data["assignment"]

    # Map interval group IDs to their time information
    interval_lookup = {
        f"drone_interval_{item['group_id']:02d}": item
        for item in intervals
    }

    # Group metadata
    group_info = defaultdict(
        lambda: {
            "segments": 0,
            "drone": 0,
            "background": 0,
            "files": [],
            "split_counts": Counter()
        }
    )

    missing_assignments = []
    invalid_labels = []
    duplicate_files = set()
    seen_files = set()

    # --------------------------------------------------
    # Associate each segment with its official split
    # --------------------------------------------------

    for segment in segments:

        filename = segment["file"]
        label = segment["label"]
        group_id = segment["group"]

        if filename in seen_files:
            duplicate_files.add(filename)

        seen_files.add(filename)

        split = assignments.get(filename)

        if split is None:
            missing_assignments.append(filename)
            continue

        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Unexpected split '{split}' for {filename}"
            )

        if label not in {"drone", "background"}:
            invalid_labels.append((filename, label))
            continue

        info = group_info[group_id]

        info["segments"] += 1
        info[label] += 1
        info["files"].append(filename)
        info["split_counts"][split] += 1

    # --------------------------------------------------
    # Build group-level report
    # --------------------------------------------------

    rows = []

    for group_id, info in sorted(group_info.items()):

        split_counts = info["split_counts"]
        assigned_splits = list(split_counts.keys())

        if len(assigned_splits) == 1:
            assigned_split = assigned_splits[0]
        elif len(assigned_splits) == 0:
            assigned_split = "UNASSIGNED"
        else:
            assigned_split = "LEAKAGE"

        if group_id.startswith("drone_interval_"):
            group_type = "drone"

            interval = interval_lookup.get(group_id, {})

            start = interval.get("start_s")
            end = interval.get("end_s")
            duration = interval.get("duration_s")

        else:
            group_type = "background"

            start = None
            end = None
            duration = None

        rows.append({
            "group_id": group_id,
            "group_type": group_type,
            "start_s": start,
            "end_s": end,
            "duration_s": duration,
            "segments": info["segments"],
            "drone_segments": info["drone"],
            "background_segments": info["background"],
            "train": split_counts.get("train", 0),
            "val": split_counts.get("val", 0),
            "test": split_counts.get("test", 0),
            "assigned_split": assigned_split
        })

    # --------------------------------------------------
    # Print group distribution
    # --------------------------------------------------

    print("\nGROUP-LEVEL DISTRIBUTION\n")

    header = (
        f"{'Group ID':<25}"
        f"{'Type':<12}"
        f"{'Segments':<10}"
        f"{'Train':<8}"
        f"{'Val':<8}"
        f"{'Test':<8}"
        f"{'Split':<12}"
    )

    print(header)
    print("-" * len(header))

    for row in rows:
        print(
            f"{row['group_id']:<25}"
            f"{row['group_type']:<12}"
            f"{row['segments']:<10}"
            f"{row['train']:<8}"
            f"{row['val']:<8}"
            f"{row['test']:<8}"
            f"{row['assigned_split']:<12}"
        )

    # --------------------------------------------------
    # Split-level summary
    # --------------------------------------------------

    print("\nSPLIT SUMMARY\n")

    summary = defaultdict(Counter)

    for row in rows:
        split = row["assigned_split"]

        if split in {"train", "val", "test"}:
            summary[split]["groups"] += 1
            summary[split]["segments"] += row["segments"]
            summary[split]["drone"] += row["drone_segments"]
            summary[split]["background"] += row["background_segments"]

    for split in ["train", "val", "test"]:

        stats = summary[split]

        print(f"\n{split.upper()}")
        print("Groups:", stats["groups"])
        print("Total segments:", stats["segments"])
        print("Drone:", stats["drone"])
        print("Background:", stats["background"])

    # --------------------------------------------------
    # Temporal ordering
    # --------------------------------------------------

    print("\nTEMPORAL DISTRIBUTION OF DRONE GROUPS\n")

    drone_rows = [
        row for row in rows
        if row["group_type"] == "drone"
    ]

    drone_rows.sort(
        key=lambda row: (
            row["start_s"]
            if row["start_s"] is not None
            else float("inf")
        )
    )

    for row in drone_rows:
        print(
            f"{row['group_id']:<25}"
            f"{str(row['start_s']):<12}"
            f"{str(row['end_s']):<12}"
            f"{row['assigned_split']}"
        )

    # --------------------------------------------------
    # Integrity checks
    # --------------------------------------------------

    leakage_groups = [
        row["group_id"]
        for row in rows
        if row["assigned_split"] == "LEAKAGE"
    ]

    unassigned_groups = [
        row["group_id"]
        for row in rows
        if row["assigned_split"] == "UNASSIGNED"
    ]

    assigned_file_count = sum(
        info["segments"] for info in group_info.values()
    )

    print("\nINTEGRITY CHECKS\n")

    checks = {
        "Total metadata segments": len(segments),
        "Unique segment files": len(seen_files),
        "Segments with valid assignments": assigned_file_count,
        "Missing assignments": len(missing_assignments),
        "Duplicate filenames": len(duplicate_files),
        "Invalid labels": len(invalid_labels),
        "Groups spanning multiple splits": len(leakage_groups),
        "Unassigned groups": len(unassigned_groups),
    }

    for name, value in checks.items():
        print(f"{name}: {value}")

    # --------------------------------------------------
    # Export CSV
    # --------------------------------------------------

    csv_path = OUTPUT_DIR / "group_distribution.csv"

    fieldnames = list(rows[0].keys()) if rows else []

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------
    # Export summary
    # --------------------------------------------------

    report_path = OUTPUT_DIR / "group_distribution_summary.md"

    with report_path.open("w", encoding="utf-8") as f:

        f.write("# Group Distribution Analysis\n\n")

        f.write("## Split summary\n\n")
        f.write(
            "| Split | Groups | Segments | Drone | Background |\n"
        )
        f.write(
            "|---|---:|---:|---:|---:|\n"
        )

        for split in ["train", "val", "test"]:
            stats = summary[split]

            f.write(
                f"| {split} | {stats['groups']} "
                f"| {stats['segments']} "
                f"| {stats['drone']} "
                f"| {stats['background']} |\n"
            )

        f.write("\n## Integrity checks\n\n")

        for name, value in checks.items():
            f.write(f"- {name}: {value}\n")

        f.write("\n## Group-level distribution\n\n")
        f.write("| Group | Type | Start (s) | End (s) | Segments | Split |\n")
        f.write("|---|---|---:|---:|---:|---|\n")

        for row in rows:
            f.write(
                f"| {row['group_id']} "
                f"| {row['group_type']} "
                f"| {row['start_s']} "
                f"| {row['end_s']} "
                f"| {row['segments']} "
                f"| {row['assigned_split']} |\n"
            )

    print("\nOUTPUT FILES")
    print("CSV:", csv_path)
    print("Markdown:", report_path)

    if missing_assignments or duplicate_files or invalid_labels:
        print("\nWARNING: Data integrity issues detected.")

    if leakage_groups:
        print("\nWARNING: Group leakage detected.")

    if not missing_assignments and not leakage_groups:
        print("\nNo missing assignments or group leakage detected.")

    print("\nAnalysis complete. Dataset was not modified.")


if __name__ == "__main__":
    main()
