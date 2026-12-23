# ITU ARIS Dataset Audit (M1)

Generated: 2026-12-22 13:03 UTC  

Dataset: `data/acoustic/raw/itu_aris`

## 1. Directory structure (verified)

| directory | extension | files |
|---|---|---|
| . | (none) | 3 |
| . | .json | 2 |
| . | .md | 1 |
| . | .py | 1 |
| .cache/huggingface | (none) | 1 |
| .cache/huggingface | .tag | 1 |
| .cache/huggingface/download | .metadata | 7 |
| .cache/huggingface/download/audio/background | .metadata | 1000 |
| .cache/huggingface/download/audio/drone | .metadata | 4491 |
| .cache/huggingface/download/splits | .metadata | 2 |
| .cache/huggingface/trees | .json | 1 |
| audio/background | .wav | 1000 |
| audio/drone | .wav | 4491 |
| splits | .json | 2 |

## 2. Documentation (as stated by the publisher, not verified)

### README.md

~~~~text
---
license: cc-by-4.0
task_categories:
  - audio-classification
language:
  - en
tags:
  - drone
  - uav
  - acoustic-detection
  - audio
  - surveillance
  - domain-shift
pretty_name: ITU ARIS Lab. Acoustic Drone Dataset
size_categories:
  - 1K<n<10K
---

# ITU ARIS Lab. Acoustic Drone Dataset

Two-class acoustic dataset for drone detection, recorded outdoors with multiple
drone models at ranges from a few metres to roughly two kilometres, annotated by
hand from a single continuous 3.12 h session.

| | |
|---|---|
| Classes | `drone` (4 491), `background` (1 000) |
| Segment length | 1.0 s |
| Sampling rate | 22 050 Hz, mono, 16-bit PCM |
| Licence | CC-BY-4.0 |

## Read this before you split the data

**Segments overlap by 50 %.** `drone_0004.wav` shares half a second of audio with
both `drone_0003.wav` and `drone_0005.wav`. A random split therefore evaluates
the model on audio it has already seen, and inflates the result.

`groups.json` maps every segment to the source interval it was cut from — 35
annotated drone intervals plus contiguous background blocks. **Split at group
boundaries.** Two ready-made protocols are in `splits/`.

## Files

```
audio/drone/          4 491 one-second segments
audio/background/     1 000 one-second segments
groups.json           segment -> source interval, with interval times
splits/split_interval_disjoint.json
splits/split_temporal.json
metadata.json
build_acolab_groups.py
```

## Quick start

```python
from huggingface_hub import snapshot_download
import json, soundfile as sf
from pathlib import Path

root = Path(snapshot_download("imm61/itu-aris-lab-acoustic-drone-dataset", repo_type="dataset"))
split = json.loads((root / "splits/split_interval_disjoint.json").read_text())

train = [p for p, s in split["assignment"].items() if s == "train"]
audio, sr = sf.read(root / train[0])
```

## Baselines

Four CNN architectures on 128-band log-Mel spectrograms, mean ± sd over 7 seeds,
using `split_interval_disjoint.json`:

| Training data | Balanced accuracy |
|---|---|
| Public drone datasets only | 61.4 ± 5.8 % |
| Public datasets + this set | **99.2 ± 0.8 %** |

Models trained on the public acoustic drone corpora do not transfer to these
recording conditions. That gap is why the set exists.


## Citation


İ. M. Muhacıroğlu and T. Akgül, "Deep Learning Based Acoustic Drone Detection," 2026 34th Signal Processing and Communications Applications Conference (SIU), İstanbul, Turkiye, 2026, pp. 1-4, 
doi: 10.1109/SIU71813.2026.11636719.


The canonical record is on Zenodo: https://zenodo.org/records/22682339

That link is version 1.0.0. The concept DOI `10.5281/zenodo.22682338` always
resolves to the latest version.

```bibtex
@dataset{muhaciroglu_itu_aris_lab_drone,
  author    = {Muhac{\i}ro{\u{g}}lu, {\.I}hsan Mert and Akg{\"u}l, Tayfun},
  title     = {{ITU ARIS Lab. Acoustic Drone Dataset}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.22682339}
}
```

Contact: İhsan Mert Muhacıroğlu — muhaciroglu19@itu.edu.tr
Electronics and Communication Engineering, Istanbul Technical University

~~~~

### metadata.json structure

~~~~text
object with 14 keys
  key 'name':
    str: 'itu-aris-lab-acoustic-drone-dataset'
  key 'version':
    str: '1.0.0'
  key 'doi':
    str: '10.5281/zenodo.22682339'
  key 'url':
    str: 'https://zenodo.org/records/22682339'
  key 'classes':
    array with 2 items
      ...
~~~~

### metadata.json content (first 3000 characters)

~~~~text
{
  "name": "itu-aris-lab-acoustic-drone-dataset",
  "version": "1.0.0",
  "doi": "10.5281/zenodo.22682339",
  "url": "https://zenodo.org/records/22682339",
  "classes": [
    "drone",
    "background"
  ],
  "counts": {
    "drone": 4491,
    "background": 1000
  },
  "segment_duration_s": 1.0,
  "sample_rate_hz": 22050,
  "channels": 1,
  "format": "wav, 16-bit PCM",
  "source_recording": {
    "duration_h": 3.12,
    "sample_rate_hz": 44100,
    "channels": 1,
    "environment": "outdoor",
    "note": "A single continuous session. Drone segments were cut from 35 manually annotated intervals; background segments from unlabelled stretches of the same recording."
  },
  "annotation": {
    "method": "manual interval annotation of the continuous recording",
    "annotators": 2,
    "inter_annotator_cohen_kappa": 0.5868742262175021
  },
  "license": "CC-BY-4.0",
  "citation": "Muhaciroglu, I. M. and Akgul, T. (2026). ITU ARIS Lab. Acoustic Drone Dataset (v1.0.0). Zenodo. 10.5281/zenodo.22682339"
}
~~~~

### groups.json structure

~~~~text
object with 7 keys
  key 'description':
    str: 'Maps every segment to the source it was cut from. Segments overlap by 50 %, so a'
  key 'segment_duration_s':
    float: '1.0'
  key 'overlap':
    float: '0.5'
  key 'n_drone_intervals':
    int: '35'
  key 'background_block_size':
    int: '50'
~~~~

## 3. File counts

Total audio files: **5491**. Class is inferred from paths (assumption).

| class | files |
|---|---|
| drone | 4491 |
| background | 1000 |

Non-audio or hidden files under audio/: 0

## 4. Audio properties (verified)

| property | value | files |
|---|---|---|
| sample_rate | 22050 | 5491 |
| channels | 1 | 5491 |
| bit_depth | 16 | 5491 |
| subtype | PCM_16 | 5491 |
| format | WAV | 5491 |

## 5. Duration (readable files only)

- min: 1.0000 s
- max: 1.0000 s
- mean: 1.0000 s
- median: 1.0000 s
- total: 5491.0000 s

## 6. Integrity

Corrupted, empty or unreadable: **0**

_None._

All-zero files: 0. Files reaching full scale: 7.

Checksum manifests: SHA256SUMS

| status | count |
|---|---|
| ok | 5497 |
| MISMATCH | 1 |

### Checksum failures

| file | status |
|---|---|
| README.md | MISMATCH |

## 7. Duplicates

### Identical bytes

_None._

### Identical decoded audio

_None._

## 8. Official splits

| protocol | split | source | entries |
|---|---|---|---|
| split/interval/disjoint/assignment | unrecognised | split_interval_disjoint.json | 5491 |
| split/temporal/assignment | unrecognised | split_temporal.json | 5491 |

Repeated entries within a split: 0

| protocol | files not in any split |
|---|---|
| split/interval/disjoint/assignment | 0 |
| split/temporal/assignment | 0 |

Unresolved references in splits: 0

~~~~text
none
~~~~

Unresolved references in groups.json: 0

~~~~text
none
~~~~

Path label vs split label conflicts: 0

_None._

## 9. Leakage analysis

Group coverage: 5491 of 5491 files (55 distinct groups).

_None._

Zero shared groups does not prove independence: segments from nearby times in one session can still share weather, noise and drone.

## 10. Class distribution per split

| protocol | split | background | drone | total |
|---|---|---|---|---|
| split/interval/disjoint/assignment | unrecognised | 1000 | 4491 | 5491 |
| split/temporal/assignment | unrecognised | 1000 | 4491 | 5491 |

## Limitations and assumptions

- Assumption: classes come from folder or file names, else textual split labels. Numeric labels are not mapped.

- Assumption: split and group meaning is inferred from file names and JSON keys. Check sections 2 and 8 against the README.

- Duplicate detection is exact only; it misses near-duplicates, gain changes and resampled copies.

- Some truncated files decode without error; the checksum check is the stronger test.

- Labels were not checked by listening.

## Preprocessing recommendations (proposals, not applied)

- Sample rates found: [22050]. If more than one, resample to a single rate at load time.

- Channel counts found: [1]. Downmix to mono unless using spatial cues.

- Fix the input length from the duration figures; pad or crop at load time.

- Exclude failed files through a manifest, leaving the originals in place.

- Compute normalisation statistics on the training split only.

- Apply augmentation to training data only.

- If section 9 shows shared groups or audio, resolve it with the team before trusting test metrics.

- Report precision, recall and F1 per class, not accuracy alone.

## Errors and warnings

_None._
