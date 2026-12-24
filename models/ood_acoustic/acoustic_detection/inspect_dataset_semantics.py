
import json
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "acoustic" / "raw" / "itu_aris"
SPLIT_DIR = DATA_DIR / "splits"

FILES = {
    "metadata": DATA_DIR / "metadata.json",
    "groups": DATA_DIR / "groups.json",
    "interval_split": SPLIT_DIR / "split_interval_disjoint.json",
    "temporal_split": SPLIT_DIR / "split_temporal.json",
    "readme": DATA_DIR / "README.md",
}


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        print(f"[MISSING] {path}")
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def describe_structure(obj, depth=0, max_depth=4):
    """Print JSON structure without dumping the entire dataset."""

    indent = "  " * depth

    if isinstance(obj, dict):
        print(f"{indent}Object: {len(obj)} keys")

        for key, value in list(obj.items())[:15]:
            print(f"{indent}- {key}: ", end="")

            if isinstance(value, dict):
                print(f"Object ({len(value)} keys)")
            elif isinstance(value, list):
                print(f"List ({len(value)} items)")
            else:
                print(repr(value)[:180])

            if depth < max_depth and isinstance(value, (dict, list)):
                describe_structure(value, depth + 1, max_depth)

    elif isinstance(obj, list):
        print(f"{indent}List: {len(obj)} items")

        if obj:
            print(f"{indent}First item:")
            describe_structure(obj[0], depth + 1, max_depth)

    else:
        print(f"{indent}{repr(obj)[:180]}")


def find_keywords(text, keywords, context=2):
    """Print README lines containing relevant terms."""

    lines = text.splitlines()
    matched = set()

    for i, line in enumerate(lines):
        if any(word in line.lower() for word in keywords):
            for j in range(max(0, i - context),
                           min(len(lines), i + context + 1)):
                matched.add(j)

    for i in sorted(matched):
        print(f"{i + 1}: {lines[i]}")


def inspect_group_values(groups):
    """Summarize group IDs and their associated values."""

    print("\nGROUP SUMMARY")

    if isinstance(groups, dict):
        print("Top-level keys:", list(groups.keys())[:30])

        for key, value in groups.items():
            if isinstance(value, list):
                print(f"\n{key}: {len(value)} entries")
                print("Sample:", value[:3])
            elif isinstance(value, dict):
                print(f"\n{key}: {len(value)} entries")
                print("Sample:", list(value.items())[:3])
            else:
                print(f"\n{key}: {repr(value)[:200]}")

    elif isinstance(groups, list):
        print("Total group records:", len(groups))
        print("Sample records:")
        for item in groups[:5]:
            print(item)

    else:
        print("Unexpected group structure:", type(groups))


# --------------------------------------------------
# Main inspection
# --------------------------------------------------

def main():

    print("=" * 65)
    print("ITU ARIS DATASET SEMANTICS INSPECTION")
    print("=" * 65)

    print("\nDataset directory:", DATA_DIR)

    # 1. Metadata
    print("\n\n[1] DATASET METADATA")
    metadata = load_json(FILES["metadata"])

    if metadata is not None:
        describe_structure(metadata)

    # 2. Groups
    print("\n\n[2] GROUP STRUCTURE")
    groups = load_json(FILES["groups"])

    if groups is not None:
        describe_structure(groups)
        inspect_group_values(groups)

    # 3. Official split structures
    split_data = {}

    for name in ["interval_split", "temporal_split"]:
        print(f"\n\n[3] {name.upper()}")

        data = load_json(FILES[name])

        if data is not None:
            split_data[name] = data
            describe_structure(data)

    # 4. README documentation
    print("\n\n[4] README: SPLIT AND GROUP DOCUMENTATION")

    readme_path = FILES["readme"]

    if readme_path.exists():
        readme = readme_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        keywords = [
            "split",
            "interval",
            "temporal",
            "group",
            "recording",
            "session",
            "leakage",
            "protocol",
            "train",
            "validation",
            "test",
        ]

        find_keywords(readme, keywords, context=2)

    else:
        print("README not found.")

    # 5. Save complete inspection output
    print("\n\nInspection completed.")
    print("No dataset files were modified.")


if __name__ == "__main__":
    main()
