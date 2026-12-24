# Acoustic Rotor Detection Module

**Project:** RF & Acoustic Counter-UAS Signal Intelligence Console  
**Organisation:** Qwerty Defence & Aerospace  
**Module:** Acoustic Detection  
**Version:** 1.0  
**Status:** R&D Prototype

## 1. Overview

The Acoustic Rotor Detection Module is an independent audio-classification component designed to detect rotor-like acoustic signatures in incoming audio recordings.

It uses a lightweight Convolutional Neural Network (CNN) trained on the ITU ARIS Lab Acoustic Drone Dataset to classify audio into two categories:

- `ROTOR_LIKE`
- `BACKGROUND`

The module provides acoustic evidence that can be consumed by the wider Counter-UAS SIGINT system.

## 2. Objectives

- Detect rotor-like acoustic patterns in audio recordings.
- Distinguish rotor-like audio from environmental background sounds.
- Provide prediction probabilities and detection status.
- Operate independently of the RF classification pipeline.
- Support downstream event association and late fusion.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Deep Learning | PyTorch |
| Audio Processing | Librosa, SoundFile |
| Numerical Processing | NumPy |
| Evaluation | Scikit-learn |
| Testing | Pytest |
| Acceleration | CUDA |

## 4. Dataset

**Dataset:** ITU ARIS Lab Acoustic Drone Dataset  
**Version:** 1.0.0  
**License:** CC BY 4.0  
**DOI:** 10.5281/zenodo.22682339

Dataset composition:

| Class | Samples |
|---|---:|
| Drone | 4,491 |
| Background | 1,000 |
| Total | 5,491 |

The dataset contains one-second audio segments sampled at 22,050 Hz.

The evaluation uses an interval-disjoint split to reduce leakage from overlapping audio segments.

## 5. Model Architecture

A lightweight 2D CNN processes Log-Mel spectrogram representations.

**Input configuration:**
- Sample rate: 22,050 Hz
- FFT size: 1,024
- Hop length: 256
- Mel bands: 128
- Input shape: `(1, 128, 87)`

**CNN configuration:**
- Convolutional channels: 16 → 32 → 64 → 128
- Batch Normalization
- ReLU activation
- Max Pooling
- Global Average Pooling
- Dropout
- Fully Connected Classification Layer

Total trainable parameters: 97,650.

## 6. Model Evaluation

The following results were obtained using the held-out test split and a threshold calibrated on validation data.

| Metric | Result |
|---|---:|
| Accuracy | 99.15% |
| Precision | 99.26% |
| Recall | 99.70% |
| F1-score | 99.48% |
| ROC-AUC | 99.98% |
| Detection threshold | 0.07 |

These are experimental results on the specified dataset and split, not guaranteed field performance.

## 7. Inference Performance

Hardware: NVIDIA GeForce RTX 4050 Laptop GPU.

| Measurement | Mean Latency |
|---|---:|
| CNN inference | 0.824 ms |
| End-to-end inference | 11.767 ms |

End-to-end P95 latency: 16.883 ms.

Peak measured GPU memory allocation: 9.95 MB.

These measurements were obtained using single-sample local benchmarking.

## 8. Installation

Activate the project virtual environment and install the required dependencies.

```bash
pip install numpy scipy scikit-learn pandas matplotlib joblib
pip install librosa soundfile pytest
```

Install the PyTorch build compatible with the project's CUDA environment.

## 9. Running Inference

From the `acoustic_detection` project directory:

```bash
python -c "from inference.predict import AcousticPredictor; p=AcousticPredictor(); print(p.predict('path/to/audio.wav'))"
```

The input should be a supported WAV recording. The current trained pipeline expects mono audio at 22,050 Hz with a duration of one second.

## 10. Running Tests

```bash
python -m pytest tests/test_inference.py -v
```

Current automated test suite: 6 tests passed.

## 11. Limitations

- Training and evaluation data originate from a single continuous recording session.
- Dataset annotation agreement is moderate.
- Performance on independent recording sessions and unseen environments has not yet been established.
- Rotor-like acoustic detection is supporting evidence, not definitive drone identification.
- The module does not estimate drone position, classify drone models, or calculate threat scores.

## 12. System Integration

The module operates independently from RF classification.

Its predictions are intended for downstream event association and late fusion with RF observations.

Event identifiers and timestamps should be supplied by the upstream system or simulator.

## 13. References

Muhaciroglu, I. M., and Akgul, T. (2026). *ITU ARIS Lab. Acoustic Drone Dataset*, Version 1.0.0. Zenodo. DOI: 10.5281/zenodo.22682339.

Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0).