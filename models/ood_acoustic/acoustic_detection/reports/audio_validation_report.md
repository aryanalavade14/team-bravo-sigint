# Audio Dataset Validation Report

## Overall Summary

- Total files: 5491
- Valid: 5480
- Warning: 11
- Invalid: 0
- Unreadable/missing: 0
- Exact silence: 0
- Near silence: 0
- Possible clipping: 11

## Split-wise Results

| Split | Valid | Warning | Invalid | Total |
|---|---:|---:|---:|---:|
| test | 822 | 2 | 0 | 824 |
| train | 3835 | 9 | 0 | 3844 |
| val | 823 | 0 | 0 | 823 |

## Class-wise Results

| Class | Valid | Warning | Invalid | Total |
|---|---:|---:|---:|---:|
| background | 999 | 1 | 0 | 1000 |
| drone | 4481 | 10 | 0 | 4491 |

## Validation Rules

- Expected sample rate: 22050 Hz
- Expected channels: 1
- Expected duration: 1 second
- Duration tolerance: 0.001 seconds
- Near-silence threshold: RMS below 0.0001
- Possible clipping threshold: absolute amplitude >= 0.999
- Exact silence: peak amplitude equals zero

## Interpretation

- VALID: No validation errors or warnings.
- WARNING: Audio passed structural checks but has a signal-quality warning.
- INVALID: One or more validation errors were detected.
- Possible clipping is an indicator, not proof of audible distortion.

Original audio files were not modified.
