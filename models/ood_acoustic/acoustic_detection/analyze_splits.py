
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

def load_json(path: Path) -> Any:
    """Load a JSON file safely."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def print_structure(data: Any, name: str, depth: int = 2) -> None:
    """Print a compact representation of JSON structure."""

    print(f"\n--- {name} ---")

    def inspect(value: Any, level: int = 0) -> None:
        indent = "  " * level

        if isinstance(value, dict):
            print(f"{indent}Object: {len(value)} keys")

            for key, child in list(value.items())[:10]:
                print(f"{indent}  Key: {key!r}")

                if level < depth:
                    inspect(child, level + 1)

        elif isinstance(value, list):
            print(f"{indent}Array: {len(value)} items")

            if value and level < depth:
                inspect(value[0], level + 1)

        else:
            print(f"{indent}Value: {repr(value)[:150]}")

    inspect(data)

def normalize_path(value: str) -> str:
    """Normalize dataset paths for matching."""
    return value.replace("\\", "/").lstrip("./")

def extract_assignments(
    split_data: Any
) -> dict[str, str]:
    """
    Extract file -> split assignments.

    Supports the documented format:
    {
        "assignment": {
            "audio/drone/drone_0001.wav": "train"
        }
    }

    Also supports a list of assignment records.
    """

    if not isinstance(split_data, dict):
        raise ValueError("Split JSON root must be an object.")

    assignment = split_data.get("assignment")

    if assignment is None:
        raise ValueError(
            "No 'assignment' key found in split JSON. "
            "Inspect the printed structure before changing the parser."
        )

    result = {}

    if isinstance(assignment, dict):
        for file_path, split_name in assignment.items():
            if isinstance(split_name, str):
                result[normalize_path(str(file_path))] = split_name

            elif isinstance(split_name, dict):
                label = (
                    split_name.get("split")
                    or split_name.get("partition")
                    or split_name.get("set")
                )

                if label:
                    result[normalize_path(str(file_path))] = str(label)

    elif isinstance(assignment, list):
        for item in assignment:
            if not isinstance(item, dict):
                continue

            file_path = (
                item.get("path")
                or item.get("file")
                or item.get("filename")
            )

            split_name = (
                item.get("split")
                or item.get("partition")
                or item.get("set")
            )

            if file_path and split_name:
                result[normalize_path(str(file_path))] = str(split_name)

    else:
        raise ValueError(
            f"Unsupported assignment format: {type(assignment).__name__}"
        )

    if not result:
        raise ValueError(
            "No assignments could be extracted. "
            "Check the actual JSON structure."
        )

    return result

def extract_group_mapping(
    groups_data: Any
) -> dict[str, str]:
    """
    Attempt to extract file -> group mappings.

    Supports common mapping formats and nested dictionaries.
    Returns an empty mapping if the structure cannot be interpreted.
    """

    mapping = {}

    if not isinstance(groups_data, dict):
        return mapping

    # Common possibility: {"groups": {"file.wav": "group_1"}}
    containers = [
        groups_data.get("groups"),
        groups_data.get("assignment"),
        groups_data.get("segments"),
        groups_data.get("mapping"),
    ]

    for container in containers:
        if isinstance(container, dict):
            for key, value in container.items():

                if isinstance(value, str):
                    mapping[normalize_path(str(key))] = value

                elif isinstance(value, dict):
                    group = (
                        value.get("group")
                        or value.get("group_id")
                        or value.get("interval_id")
                        or value.get("source_interval")
                    )

                    if group is not None:
                        mapping[normalize_path(str(key))] = str(group)

    # Another possible format: list of segment records.
    for container in containers:
        if isinstance(container, list):
            for item in container:
                if not isinstance(item, dict):
                    continue

                file_path = (
                    item.get("path")
                    or item.get("file")
                    or item.get("filename")
                )

                group = (
                    item.get("group")
                    or item.get("group_id")
                    or item.get("interval_id")
                    or item.get("source_interval")
                )

                if file_path and group is not None:
                    mapping[normalize_path(str(file_path))] = str(group)

    return mapping

def resolve_dataset_file(
    reference: str,
    audio_root: Path
) -> Path | None:
    """Resolve an assignment reference to an actual audio file."""

    normalized = normalize_path(reference)

    candidates = [
        audio_root.parent / normalized,
        audio_root / normalized,
    ]

    # Handle references containing only filenames.
    candidates.append(audio_root / Path(normalized).name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None

def get_class_from_path(path: Path) -> str:
    """Infer class from the dataset directory."""
    parts = [part.lower() for part in path.parts]

    if "drone" in parts:
        return "drone"

    if "background" in parts:
        return "background"

    return "unknown"

def analyze_protocol(
    protocol_name: str,
    split_data: Any,
    audio_root: Path,
    group_mapping: dict[str, str],
) -> dict[str, Any]:

    assignments = extract_assignments(split_data)

    split_counts = Counter()
    class_counts = defaultdict(Counter)
    group_splits = defaultdict(set)

    resolved = set()
    missing = []
    duplicate_references = []

    seen_references = set()

    for reference, split_name in assignments.items():

        if reference in seen_references:
            duplicate_references.append(reference)

        seen_references.add(reference)

        actual_file = resolve_dataset_file(reference, audio_root)

        if actual_file is None:
            missing.append(reference)
            continue

        resolved.add(actual_file)

        label = get_class_from_path(actual_file)

        split_counts[split_name] += 1
        class_counts[split_name][label] += 1

        normalized_reference = normalize_path(reference)

        group = group_mapping.get(normalized_reference)

        if group is None:
            group = group_mapping.get(Path(normalized_reference).name)

        if group is not None:
            group_splits[group].add(split_name)

    overlapping_groups = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) > 1
    }

    dataset_files = {
        path.resolve()
        for folder in ("drone", "background")
        for path in (audio_root / folder).glob("*.wav")
    }

    unassigned = dataset_files - resolved

    return {
        "name": protocol_name,
        "assignments": assignments,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "missing": missing,
        "duplicates": duplicate_references,
        "resolved": len(resolved),
        "unassigned": len(unassigned),
        "unassigned_files": sorted(
            str(path) for path in unassigned
        ),
        "group_count": len(group_splits),
        "overlapping_groups": overlapping_groups,
        "group_mapping_available": bool(group_mapping),
        "groups_checked": len(group_splits),
    }

def format_protocol_report(result: dict[str, Any]) -> str:

    lines = [
        f"## {result['name']}",
        "",
        f"- Assignment entries: {len(result['assignments'])}",
        f"- Resolved audio files: {result['resolved']}",
        f"- Unassigned audio files: {result['unassigned']}",
        f"- Missing references: {len(result['missing'])}",
        f"- Duplicate references: {len(result['duplicates'])}",
        f"- Group mapping available: {result['group_mapping_available']}",
        f"- Groups checked: {result['groups_checked']}",
        "",
        "### Class distribution",
        "",
        "| Split | Drone | Background | Unknown | Total |",
        "|---|---:|---:|---:|---:|",
    ]

    for split_name in sorted(result["split_counts"]):
        counts = result["class_counts"][split_name]

        drone = counts["drone"]
        background = counts["background"]
        unknown = counts["unknown"]
        total = result["split_counts"][split_name]

        lines.append(
            f"| {split_name} | {drone} | {background} "
            f"| {unknown} | {total} |"
        )

    lines.extend([
        "",
        "### Group leakage analysis",
        "",
        f"- Distinct groups found: {result['group_count']}",
        f"- Groups shared across splits: "
        f"{len(result['overlapping_groups'])}",
    ])

    if result["overlapping_groups"]:
        lines.append("")
        lines.append("| Group | Splits |")
        lines.append("|---|---|")

        for group, splits in result["overlapping_groups"].items():
            lines.append(f"| {group} | {', '.join(splits)} |")

    if not result["group_mapping_available"]:
        lines.append(
            "\nWARNING: Group mapping could not be interpreted. "
            "Group leakage could not be verified."
        )

    if result["missing"]:
        lines.extend([
            "",
            "### Missing references",
            "",
            *[f"- `{item}`" for item in result["missing"][:50]],
        ])

    if result["duplicates"]:
        lines.extend([
            "",
            "### Duplicate references",
            "",
            *[f"- `{item}`" for item in result["duplicates"][:50]],
        ])

    return "\n".join(lines)

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Analyze official ITU ARIS dataset splits."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Repository root directory."
    )

    args = parser.parse_args()
    root = args.root.resolve()

    dataset_root = root / "data/acoustic/raw/itu_aris"
    audio_root = dataset_root / "audio"
    splits_root = dataset_root / "splits"
    reports_root = (
        root
        / "models/ood_acoustic/acoustic_detection/reports"
    )

    if not audio_root.is_dir():
        raise FileNotFoundError(f"Audio directory missing: {audio_root}")

    groups_data = load_json(dataset_root / "groups.json")
    metadata_data = load_json(dataset_root / "metadata.json")

    interval_data = load_json(
        splits_root / "split_interval_disjoint.json"
    )

    temporal_data = load_json(
        splits_root / "split_temporal.json"
    )

    # Display actual JSON structures for debugging.
    print_structure(interval_data, "INTERVAL DISJOINT SPLIT")
    print_structure(temporal_data, "TEMPORAL SPLIT")
    print_structure(groups_data, "GROUPS")
    print_structure(metadata_data, "METADATA")

    group_mapping = extract_group_mapping(groups_data)

    logger.info(
        "Extracted %d file-to-group mappings.",
        len(group_mapping)
    )

    protocols = [
        analyze_protocol(
            "Interval-disjoint protocol",
            interval_data,
            audio_root,
            group_mapping,
        ),
        analyze_protocol(
            "Temporal protocol",
            temporal_data,
            audio_root,
            group_mapping,
        ),
    ]

    reports = [
        "# ITU ARIS Official Split Analysis",
        "",
        "Generated automatically by analyze_splits.py.",
        "",
        "## Dataset",
        "",
        f"- Dataset path: `{dataset_root}`",
        f"- Metadata version: {metadata_data.get('version', 'Unknown')}",
        "",
        "## Protocol comparison",
        "",
        "| Protocol | Resolved | Unassigned | Missing | Groups shared |",
        "|---|---:|---:|---:|---:|",
    ]

    for result in protocols:
        reports.append(
            f"| {result['name']} | {result['resolved']} "
            f"| {result['unassigned']} "
            f"| {len(result['missing'])} "
            f"| {len(result['overlapping_groups'])} |"
        )

    reports.append("")

    for result in protocols:
        reports.append(format_protocol_report(result))
        reports.append("")

    reports.extend([
        "## Interpretation and limitations",
        "",
        "- A group-overlap check is meaningful only if the group "
        "mapping was successfully extracted.",
        "- Zero shared groups does not prove independence between "
        "all acoustic observations.",
        "- Both protocols originate from the same continuous "
        "recording session.",
        "- The preferred protocol must be selected after reviewing "
        "the official assignment and group semantics.",
        "- This script does not create or modify dataset splits.",
        "",
    ])

    reports_root.mkdir(parents=True, exist_ok=True)

    report_path = reports_root / "split_analysis.md"
    report_path.write_text(
        "\n".join(reports),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("SPLIT ANALYSIS SUMMARY")
    print("=" * 55)

    for result in protocols:
        print(f"\n{result['name']}")
        print(f"Resolved: {result['resolved']}")
        print(f"Unassigned: {result['unassigned']}")
        print(f"Missing: {len(result['missing'])}")
        print(
            "Shared groups:",
            len(result["overlapping_groups"])
        )

    print(f"\nReport saved to:\n{report_path}")

if __name__ == "__main__":
    main()