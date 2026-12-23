# Technical Design Document
## Acoustic Rotor Detection Module

**Project:** RF & Acoustic Counter-UAS Signal Intelligence Console  
**Organisation:** Qwerty Defence & Aerospace  
**Module Owner:** AI/ML Engineering  
**Version:** 1.0  
**Status:** Draft

---

## 1. Purpose

This document describes the technical architecture and implementation of the Acoustic Rotor Detection Module.

The module independently analyses audio recordings and classifies them into rotor-like acoustic signatures or background sounds.

## 2. Scope

### Included
- Audio loading and validation.
- Log-Mel spectrogram extraction.
- CNN-based binary classification.
- Probability-based detection thresholding.
- Structured inference results.
- Model evaluation and latency measurement.

### Excluded
- RF signal classification.
- Drone model identification.
- Position estimation and tracking.
- Threat scoring.
- Sensor-level audio acquisition.
- Final RF-acoustic fusion decisions.

## 3. System Architecture

The processing pipeline consists of the following stages:

1. Audio input.
2. Audio loading.
3. Audio validation.
4. Log-Mel spectrogram extraction.
5. CNN inference.
6. Probability calculation.
7. Threshold-based classification.
8. Structured prediction output.

## 4. Audio Input and Validation

Expected input configuration:

| Parameter | Expected Value |
|---|---|
| Format | WAV |
| Sample rate | 22,050 Hz |
| Channels | Mono |
| Duration | 1 second |
| Data type | Float32 after loading |

The validation stage checks:
- Sample rate compatibility.
- Channel count.
- Duration.
- Invalid numerical values.
- Near-silence.
- Possible clipping.

Invalid recordings are rejected before feature extraction. Warning-level recordings are retained for inference with their validation status reported.

## 5. Feature Extraction

Audio waveforms are converted into Log-Mel spectrograms.

Configuration:

| Parameter | Value |
|---|---:|
| FFT size | 1,024 |
| Hop length | 256 |
| Mel bands | 128 |
| Minimum frequency | 50 Hz |
| Maximum frequency | 10,000 Hz |
| Power | 2 |
| Top dB | 80 |

The resulting feature tensor has shape:

`(128, 87)`

A channel dimension is added before CNN inference, producing:

`(1, 1, 128, 87)`

## 6. CNN Architecture

The model is a lightweight 2D convolutional neural network.

| Layer | Output Channels |
|---|---:|
| Convolution Block 1 | 16 |
| Convolution Block 2 | 32 |
| Convolution Block 3 | 64 |
| Convolution Block 4 | 128 |
| Global Average Pooling | 128 features |
| Fully Connected Layer | 2 classes |

Each convolution block uses convolution, batch normalization and ReLU activation. The first three blocks include max pooling.

Dropout is applied before classification.

Total parameters: 97,650.

## 7. Classification Logic

The CNN produces two class logits:

- Class 0: `BACKGROUND`
- Class 1: `ROTOR_LIKE`

Softmax converts logits into class probabilities.

The rotor probability is compared against the validation-calibrated threshold:

`selected_threshold = 0.07`

Decision rule:

- Rotor probability ≥ 0.07: `ROTOR_LIKE`
- Rotor probability < 0.07: `BACKGROUND`

The threshold was selected using validation data only.

## 8. Inference Execution

The inference component:

1. Loads the trained checkpoint.
2. Loads threshold configuration.
3. Initializes the CNN.
4. Validates incoming audio.
5. Extracts Log-Mel features.
6. Executes inference using PyTorch.
7. Calculates probabilities.
8. Applies the detection threshold.
9. Returns structured results.

The model is loaded once when the predictor is initialized.

## 9. Runtime Environment

| Component | Configuration |
|---|---|
| Python | 3.11 |
| Framework | PyTorch 2.10.0+cu130 |
| GPU | NVIDIA RTX 4050 Laptop GPU |
| CUDA | Available |
| Inference mode | PyTorch inference mode |
| Precision | Default model precision |

## 10. Error Handling

The current implementation handles:
- Missing files through file-loading exceptions.
- Invalid sample rates.
- Unsupported channel counts.
- Invalid durations.
- Near-silent recordings as warnings.
- Invalid numerical input during feature extraction.

Invalid audio returns an `INVALID` status without a prediction.

## 11. Integration Architecture

The acoustic module is independent of the RF classification and OOD modules.

Its output is intended for consumption by a downstream integration layer.

Event association should use upstream-provided identifiers and timestamps.

The module does not independently establish that an acoustic observation and RF observation belong to the same drone.

## 12. Design Limitations

- Dataset recordings originate from a single continuous session.
- Performance across independent acoustic environments remains unverified.
- Dataset annotation agreement is moderate.
- The module detects rotor-like acoustic patterns, not definitive drone identity.
- Current inference implementation accepts one-second audio windows.

## 13. Future Engineering Work

- Validate on independent recording sessions.
- Evaluate robustness under different background noise conditions.
- Define and verify the final streaming input contract.
- Measure sustained throughput under concurrent requests.
- Integrate with the downstream event-association layer.