"""M1: read-only audit of the ITU ARIS acoustic drone dataset (Python 3.11)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import soundfile as sf

DATASET_REL = Path("data/acoustic/raw/itu_aris")
REPORT_REL = Path("models/ood_acoustic/acoustic_detection/reports/dataset_audit.md")
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}
BIT_DEPTH = {"PCM_S8": "8", "PCM_U8": "8", "PCM_16": "16", "PCM_24": "24",
             "PCM_32": "32", "FLOAT": "32 (float)", "DOUBLE": "64 (float)"}
GROUP_KEYS = ("group", "session", "block", "flight", "recording", "source",
              "part", "chunk")
LABEL_KEYS = ("label", "class", "category", "target")

issues: list[str] = []


def log_issue(message: str) -> None:
    issues.append(message)
    print(f"WARNING: {message}", file=sys.stderr)


# ---------- helpers ----------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        log_issue(f"Cannot read {path.name}: {exc}")
        return ""


def load_json(path: Path) -> Any:
    if not path.is_file():
        log_issue(f"Missing file: {path.name}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        log_issue(f"Invalid JSON in {path.name}: {exc}")
        return None


def describe_json(obj: Any, depth: int = 0) -> str:
    """Compact description of an unknown JSON structure."""
    pad = "  " * depth
    if depth >= 3:
        return f"{pad}..."
    if isinstance(obj, dict):
        lines = [f"{pad}object with {len(obj)} keys"]
        for key, value in list(obj.items())[:5]:
            lines.append(f"{pad}  key {key!r}:")
            lines.append(describe_json(value, depth + 2))
        return "\n".join(lines)
    if isinstance(obj, list):
        head = f"{pad}array with {len(obj)} items"
        return f"{head}\n{describe_json(obj[0], depth + 1)}" if obj else head
    return f"{pad}{type(obj).__name__}: {str(obj)[:80]!r}"


def md_table(frame: pd.DataFrame, limit: int = 50) -> str:
    if frame.empty:
        return "_None._"
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")
    head = "| " + " | ".join(map(cell, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    rows = ["| " + " | ".join(map(cell, r)) + " |"
            for r in frame.head(limit).itertuples(index=False)]
    note = f"\n\n_Showing {limit} of {len(frame)} rows._" if len(frame) > limit else ""
    return "\n".join([head, rule, *rows]) + note


def fenced(text: str) -> str:
    return f"~~~~text\n{text}\n~~~~"


# ---------- audio inspection ----------

def label_from_text(text: str) -> str | None:
    norm = re.sub(r"[^a-z]+", "_", text.lower())
    if re.search(r"background|(no|non|not)_?(drone|uav)|noise", norm):
        return "background"
    if re.search(r"drone|uav", norm):
        return "drone"
    return None


def label_from_path(rel: Path) -> str:
    """Infer class from folders (deepest first), then the file name."""
    for part in [*reversed(rel.parts[:-1]), rel.stem]:
        if label := label_from_text(part):
            return label
    return "unknown"


def inspect_audio(path: Path, root: Path) -> dict[str, Any]:
    rel = path.relative_to(root)
    row: dict[str, Any] = {
        "path": rel.as_posix(), "path_label": label_from_path(rel),
        "status": "ok", "error": "", "sha256": None, "pcm_sha256": None,
        "sample_rate": None, "channels": None, "subtype": None,
        "bit_depth": None, "format": None, "duration": np.nan,
        "silent": False, "full_scale": False,
    }
    try:
        row["sha256"] = sha256_file(path)
        if path.stat().st_size == 0:
            row.update(status="empty", error="zero bytes")
            return row
        with sf.SoundFile(path) as audio:
            row.update(sample_rate=audio.samplerate, channels=audio.channels,
                       subtype=audio.subtype, format=audio.format,
                       bit_depth=BIT_DEPTH.get(audio.subtype, "n/a"))
            digest = hashlib.sha256(f"{audio.samplerate}:{audio.channels}".encode())
            frames, peak, finite = 0, 0.0, True
            for block in audio.blocks(blocksize=65536, dtype="float64", always_2d=True):
                frames += len(block)
                digest.update(block.tobytes())
                finite = finite and bool(np.isfinite(block).all())
                peak = max(peak, float(np.abs(block).max(initial=0.0)))
            declared = audio.frames
        row["duration"] = frames / row["sample_rate"]
        if frames == 0:
            row.update(status="empty", error="no audio frames")
        elif frames != declared:
            row.update(status="corrupted", error=f"decoded {frames} of {declared} frames")
        elif not finite:
            row.update(status="corrupted", error="NaN or Inf samples")
        else:
            row.update(pcm_sha256=digest.hexdigest(), silent=peak == 0.0,
                       full_scale=peak >= 0.9999)
    except Exception as exc:  # any decoder failure is a finding, not a crash
        row.update(status="unreadable", error=f"{type(exc).__name__}: {exc}")
        log_issue(f"{row['path']}: {row['error']}")
    return row


# ---------- file reference resolution ----------

class AudioIndex:
    def __init__(self, rel_paths: list[str]) -> None:
        self.by_name: dict[str, list[str]] = defaultdict(list)
        self.by_stem: dict[str, list[str]] = defaultdict(list)
        for rel in rel_paths:
            self.by_name[Path(rel).name.lower()].append(rel)
            self.by_stem[Path(rel).stem.lower()].append(rel)

    def resolve(self, ref: str) -> str | None:
        parts = [p for p in ref.strip().replace("\\", "/").lower().split("/")
                 if p not in ("", ".", "..")]
        if not parts:
            return None
        name = parts[-1]
        if Path(name).suffix not in AUDIO_EXTS:
            matches = self.by_stem.get(name, [])
            return matches[0] if len(matches) == 1 else None
        candidates = self.by_name.get(name, [])
        for start in range(len(parts)):
            suffix = "/" + "/".join(parts[start:])
            matches = [c for c in candidates if f"/{c.lower()}".endswith(suffix)]
            if matches:
                return matches[0] if len(matches) == 1 else None
        return None


def is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


def walk_json(obj: Any, index: AudioIndex, context: tuple[str, ...],
              missing: set[str]) -> Iterator[tuple[str, tuple[str, ...], dict]]:
    """Yield (audio path, parent keys, sibling fields) from any JSON layout."""
    if isinstance(obj, str):
        if rel := index.resolve(obj):
            yield rel, context, {}
        elif Path(obj).suffix.lower() in AUDIO_EXTS:
            missing.add(obj)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk_json(item, index, context, missing)
    elif isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, str) and (rel := index.resolve(value)):
                yield rel, context, {k: v for k, v in obj.items() if is_scalar(v)}
                return
        for key, value in obj.items():
            if rel := index.resolve(key):
                fields = value if isinstance(value, dict) else {"_value": value}
                yield rel, context, fields
            else:
                if Path(key).suffix.lower() in AUDIO_EXTS:
                    missing.add(key)
                yield from walk_json(value, index, (*context, str(key)), missing)


def pick_field(fields: dict, keys: tuple[str, ...]) -> str | None:
    for wanted in keys:
        for key, value in fields.items():
            if wanted in str(key).lower() and is_scalar(value):
                return str(value)
    return None


def parse_groups(obj: Any, index: AudioIndex) -> tuple[dict[str, str], set[str]]:
    groups: dict[str, str] = {}
    missing: set[str] = set()
    for rel, context, fields in walk_json(obj, index, (), missing):
        group = pick_field(fields, GROUP_KEYS)
        if group is None and is_scalar(fields.get("_value")):
            group = str(fields["_value"])
        if group is None and context:
            group = "/".join(context)
        if group is None:
            continue
        if groups.get(rel, group) != group:
            log_issue(f"Conflicting groups for {rel}: {groups[rel]} vs {group}")
        groups[rel] = group
    return groups, missing


# ---------- split parsing ----------

def split_name(token: str) -> str | None:
    token = token.lower()
    if token.startswith("train"):
        return "train"
    if token in {"val", "valid", "validation", "dev"}:
        return "validation"
    if token.startswith("test"):
        return "test"
    return None


def classify_split(path: Path, splits_dir: Path, context: tuple[str, ...],
                   fields: dict) -> tuple[str, str]:
    """Return (protocol, split). A protocol is one set of train/val/test."""
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", path.stem) if t]
    split = next((s for t in tokens if (s := split_name(t))), None)
    rest = [t for t in tokens if not split_name(t)]
    prefix: list[str] = []
    for key in context:
        if found := split_name(key):
            split = found
            break
        prefix.append(key)
    if column := pick_field(fields, ("split", "subset")):
        split = split_name(column) or split
    parent = path.parent.relative_to(splits_dir).parts
    protocol = "/".join([*parent, *rest, *prefix]) or "default"
    return protocol, split or "unrecognised"


def read_split_table(path: Path, index: AudioIndex,
                     missing: set[str]) -> Iterator[tuple[str, tuple, dict]]:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    frame = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    if any(index.resolve(str(c)) for c in frame.columns):  # no header row
        frame = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, header=None)
    for record in frame.to_dict("records"):
        found = list(walk_json(record, index, (), missing))
        if found:
            yield found[0][0], (), {str(k): v for k, v in record.items()}


def read_split_lines(path: Path, index: AudioIndex,
                     missing: set[str]) -> Iterator[tuple[str, tuple, dict]]:
    for line in filter(None, map(str.strip, read_text(path).splitlines())):
        tokens = [line, *re.split(r"[,\t; ]+", line)]
        rel = next((r for t in tokens if (r := index.resolve(t))), None)
        if rel:
            extra = tokens[2:]
            label = next((t for t in extra if label_from_text(t) or t.isdigit()), None)
            yield rel, (), {"label": label} if label else {}
        elif any(Path(t).suffix.lower() in AUDIO_EXTS for t in tokens):
            missing.add(line)


def parse_splits(splits_dir: Path, index: AudioIndex,
                 groups: dict[str, str]) -> tuple[pd.DataFrame, set[str]]:
    rows: list[dict[str, str | None]] = []
    missing: set[str] = set()
    members: dict[str, list[str]] = defaultdict(list)
    for rel, group in groups.items():
        members[group.split("/")[-1]].append(rel)
    if not splits_dir.is_dir():
        log_issue("splits/ directory not found")
    for path in sorted(p for p in splits_dir.rglob("*") if p.is_file()):
        try:
            suffix = path.suffix.lower()
            if suffix == ".json":
                records = list(walk_json(load_json(path), index, (), missing))
            elif suffix in {".csv", ".tsv"}:
                records = list(read_split_table(path, index, missing))
            elif suffix in {".txt", ".lst", ".list", ""}:
                records = list(read_split_lines(path, index, missing))
            else:
                log_issue(f"Unsupported split file type: {path.name}")
                continue
            if not records and suffix != ".json":  # splits may list group IDs
                for line in read_text(path).splitlines():
                    records += [(r, (), {}) for r in members.get(line.strip(), [])]
                if records:
                    log_issue(f"{path.name}: interpreted entries as group IDs")
            if not records:
                log_issue(f"No file references recognised in split file {path.name}")
            for rel, context, fields in records:
                protocol, split = classify_split(path, splits_dir, context, fields)
                rows.append({"protocol": protocol, "split": split, "path": rel,
                             "split_label": pick_field(fields, LABEL_KEYS),
                             "source": path.relative_to(splits_dir).as_posix()})
        except Exception as exc:
            log_issue(f"Failed to parse split file {path.name}: {exc}")
    columns = ["protocol", "split", "path", "split_label", "source"]
    return pd.DataFrame(rows, columns=columns), missing


# ---------- checks ----------

def verify_checksums(root: Path) -> tuple[pd.DataFrame, list[str]]:
    results, checked = [], []
    for manifest in (p for p in root.iterdir() if p.is_file() and "sha256" in p.name.lower()):
        checked.append(manifest.name)
        for line in filter(None, map(str.strip, read_text(manifest).splitlines())):
            match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
            if not match:
                log_issue(f"Unparsed checksum line in {manifest.name}: {line[:80]}")
                continue
            expected, name = match.group(1).lower(), match.group(2).strip()
            target = root / name
            try:
                status = ("missing" if not target.is_file() else
                          "ok" if sha256_file(target) == expected else "MISMATCH")
            except OSError as exc:
                status = f"error: {exc}"
            results.append({"file": name, "status": status})
    if not checked:
        log_issue("No SHA-256 checksum file found")
    return pd.DataFrame(results, columns=["file", "status"]), checked


def duplicate_table(files: pd.DataFrame, column: str) -> pd.DataFrame:
    valid = files.dropna(subset=[column])
    rows = [{"hash": digest[:12], "count": len(g),
             "labels": ", ".join(sorted(set(g["path_label"]))),
             "files": ", ".join(g["path"].head(5))}
            for digest, g in valid.groupby(column) if len(g) > 1]
    return pd.DataFrame(rows, columns=["hash", "count", "labels", "files"])


def leakage_table(assigned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol, data in assigned.groupby("protocol"):
        for first, second in combinations(sorted(data["split"].unique()), 2):
            a, b = data[data["split"] == first], data[data["split"] == second]
            row = {"protocol": protocol, "pair": f"{first} / {second}"}
            for name, column in (("files", "path"), ("groups", "group"),
                                 ("identical bytes", "sha256"),
                                 ("identical audio", "pcm_sha256")):
                left, right = set(a[column].dropna()), set(b[column].dropna())
                row[f"shared {name}"] = (len(left & right) if left and right
                                         else "not checkable")
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- report ----------

def build_report(root: Path) -> str:
    audio_dir = root / "audio"
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"audio directory not found: {audio_dir}")

    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    audio_paths, other = [], []
    for path in (p for p in all_files if p.is_relative_to(audio_dir)):
        hidden = path.name.startswith(".")
        (audio_paths if path.suffix.lower() in AUDIO_EXTS and not hidden
         else other).append(path)
    if not audio_paths:
        raise FileNotFoundError(f"no audio files under {audio_dir}")

    print(f"Inspecting {len(audio_paths)} audio files...")
    files = pd.DataFrame([inspect_audio(p, root) for p in audio_paths])
    index = AudioIndex(files["path"].tolist())

    metadata = load_json(root / "metadata.json")
    groups_raw = load_json(root / "groups.json")
    groups, group_missing = parse_groups(groups_raw, index)
    splits, split_missing = parse_splits(root / "splits", index, groups)
    checks, manifests = verify_checksums(root)

    files["group"] = files["path"].map(groups)
    assigned = splits.merge(files[["path", "path_label", "group", "sha256",
                                   "pcm_sha256", "status"]], on="path", how="left")
    stated = assigned["split_label"].map(
        lambda v: label_from_text(v) if isinstance(v, str) else None)
    conflicts = assigned[stated.notna() & (assigned["path_label"] != "unknown")
                         & (stated != assigned["path_label"])]
    assigned["label"] = assigned["path_label"].where(
        assigned["path_label"] != "unknown", stated.fillna("unknown"))

    tree = pd.DataFrame(
        [(p.parent.relative_to(root).as_posix(), p.suffix.lower() or "(none)")
         for p in all_files], columns=["directory", "extension"])
    tree = tree.value_counts().reset_index(name="files").sort_values("directory")

    out = ["# ITU ARIS Dataset Audit (M1)",
           f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC  ",
           f"Dataset: `{DATASET_REL.as_posix()}`"]

    def section(title: str, *body: str) -> None:
        out.extend([f"## {title}", *body])

    section("1. Directory structure (verified)", md_table(tree, 200))
    readme = read_text(root / "README.md")
    section("2. Documentation (as stated by the publisher, not verified)",
            "### README.md", fenced(readme[:6000]),
            *(["_README truncated at 6000 characters._"] if len(readme) > 6000 else []),
            "### metadata.json structure", fenced(describe_json(metadata)),
            "### metadata.json content (first 3000 characters)",
            fenced(json.dumps(metadata, indent=2)[:3000]),
            "### groups.json structure", fenced(describe_json(groups_raw)))

    labels = files["path_label"].value_counts().rename_axis("class").reset_index(name="files")
    section("3. File counts",
            f"Total audio files: **{len(files)}**. Class is inferred from paths (assumption).",
            md_table(labels), f"Non-audio or hidden files under audio/: {len(other)}")

    props = []
    for column in ("sample_rate", "channels", "bit_depth", "subtype", "format"):
        for value, count in files[column].value_counts(dropna=False).items():
            props.append({"property": column, "value": value, "files": count})
    section("4. Audio properties (verified)", md_table(pd.DataFrame(props), 100))

    durations = files.loc[files["status"] == "ok", "duration"].to_numpy(dtype=float)
    if durations.size:
        stats = {"min": durations.min(), "max": durations.max(),
                 "mean": durations.mean(), "median": np.median(durations),
                 "total": durations.sum()}
        duration_text = "\n".join(f"- {k}: {v:.4f} s" for k, v in stats.items())
    else:
        duration_text = "_No readable files._"
    section("5. Duration (readable files only)", duration_text)

    bad = files[files["status"] != "ok"][["path", "status", "error"]]
    section("6. Integrity",
            f"Corrupted, empty or unreadable: **{len(bad)}**", md_table(bad),
            f"All-zero files: {int(files['silent'].sum())}. "
            f"Files reaching full scale: {int(files['full_scale'].sum())}.",
            f"Checksum manifests: {', '.join(manifests) or 'none'}",
            md_table(checks["status"].value_counts().reset_index()),
            "### Checksum failures", md_table(checks[checks["status"] != "ok"]))

    section("7. Duplicates",
            "### Identical bytes", md_table(duplicate_table(files, "sha256")),
            "### Identical decoded audio", md_table(duplicate_table(files, "pcm_sha256")))

    counts = assigned.groupby(["protocol", "split", "source"]).size().reset_index(name="entries")
    repeated = assigned[assigned.duplicated(["protocol", "split", "path"])]
    unassigned = [
        {"protocol": name, "files not in any split": len(set(files["path"]) - set(g["path"]))}
        for name, g in assigned.groupby("protocol")]
    section("8. Official splits", md_table(counts, 100),
            f"Repeated entries within a split: {len(repeated)}",
            md_table(pd.DataFrame(unassigned)),
            f"Unresolved references in splits: {len(split_missing)}",
            fenced("\n".join(sorted(split_missing)[:30]) or "none"),
            f"Unresolved references in groups.json: {len(group_missing)}",
            fenced("\n".join(sorted(group_missing)[:30]) or "none"),
            f"Path label vs split label conflicts: {len(conflicts)}",
            md_table(conflicts[["protocol", "split", "path", "path_label", "split_label"]]))

    leaks = leakage_table(assigned)
    section("9. Leakage analysis",
            f"Group coverage: {files['group'].notna().sum()} of {len(files)} files "
            f"({files['group'].nunique()} distinct groups).",
            md_table(leaks, 100),
            "Zero shared groups does not prove independence: segments from nearby "
            "times in one session can still share weather, noise and drone.")

    if assigned.empty:
        distribution = "_No split assignments could be parsed._"
    else:
        table = pd.crosstab([assigned["protocol"], assigned["split"]], assigned["label"])
        table["total"] = table.sum(axis=1)
        distribution = md_table(table.reset_index(), 100)
    section("10. Class distribution per split", distribution)

    section("Limitations and assumptions",
            "- Assumption: classes come from folder or file names, else textual split labels. "
            "Numeric labels are not mapped.",
            "- Assumption: split and group meaning is inferred from file names and JSON keys. "
            "Check sections 2 and 8 against the README.",
            "- Duplicate detection is exact only; it misses near-duplicates, gain changes "
            "and resampled copies.",
            "- Some truncated files decode without error; the checksum check is the stronger test.",
            "- Labels were not checked by listening.")

    section("Preprocessing recommendations (proposals, not applied)",
            f"- Sample rates found: {sorted(files['sample_rate'].dropna().unique().tolist())}. "
            "If more than one, resample to a single rate at load time.",
            f"- Channel counts found: {sorted(files['channels'].dropna().unique().tolist())}. "
            "Downmix to mono unless using spatial cues.",
            "- Fix the input length from the duration figures; pad or crop at load time.",
            "- Exclude failed files through a manifest, leaving the originals in place.",
            "- Compute normalisation statistics on the training split only.",
            "- Apply augmentation to training data only.",
            "- If section 9 shows shared groups or audio, resolve it with the team before "
            "trusting test metrics.",
            "- Report precision, recall and F1 per class, not accuracy alone.")

    section("Errors and warnings", "\n".join(f"- {i}" for i in issues) or "_None._")
    return "\n\n".join(out) + "\n"


def find_repo_root() -> Path:
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if (candidate / DATASET_REL).is_dir():
                return candidate
    return Path.cwd()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the ITU ARIS dataset.")
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()
    repo = (args.repo_root or find_repo_root()).expanduser().resolve()
    try:
        report = build_report(repo / DATASET_REL)
        target = repo / REPORT_REL
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report, encoding="utf-8")
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Report written to {target} ({len(issues)} warnings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())