# ITU ARIS Official Split Analysis

Generated automatically by analyze_splits.py.

## Dataset

- Dataset path: `C:\Users\Gandharva Khedekar\OneDrive\Desktop\Pro\team-bravo-sigint\data\acoustic\raw\itu_aris`
- Metadata version: 1.0.0

## Protocol comparison

| Protocol | Resolved | Unassigned | Missing | Groups shared |
|---|---:|---:|---:|---:|
| Interval-disjoint protocol | 5491 | 0 | 0 | 0 |
| Temporal protocol | 5491 | 0 | 0 | 0 |

## Interval-disjoint protocol

- Assignment entries: 5491
- Resolved audio files: 5491
- Unassigned audio files: 0
- Missing references: 0
- Duplicate references: 0
- Group mapping available: True
- Groups checked: 55

### Class distribution

| Split | Drone | Background | Unknown | Total |
|---|---:|---:|---:|---:|
| test | 674 | 150 | 0 | 824 |
| train | 3144 | 700 | 0 | 3844 |
| val | 673 | 150 | 0 | 823 |

### Group leakage analysis

- Distinct groups found: 55
- Groups shared across splits: 0

## Temporal protocol

- Assignment entries: 5491
- Resolved audio files: 5491
- Unassigned audio files: 0
- Missing references: 0
- Duplicate references: 0
- Group mapping available: True
- Groups checked: 55

### Class distribution

| Split | Drone | Background | Unknown | Total |
|---|---:|---:|---:|---:|
| test | 898 | 200 | 0 | 1098 |
| train | 2927 | 650 | 0 | 3577 |
| val | 666 | 150 | 0 | 816 |

### Group leakage analysis

- Distinct groups found: 55
- Groups shared across splits: 0

## Interpretation and limitations

- A group-overlap check is meaningful only if the group mapping was successfully extracted.
- Zero shared groups does not prove independence between all acoustic observations.
- Both protocols originate from the same continuous recording session.
- The preferred protocol must be selected after reviewing the official assignment and group semantics.
- This script does not create or modify dataset splits.
