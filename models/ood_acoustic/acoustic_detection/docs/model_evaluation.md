# Model Evaluation Report
## Acoustic Rotor Detection Module

**Project:** RF & Acoustic Counter-UAS Signal Intelligence Console  
**Organisation:** Qwerty Defence & Aerospace  
**Module:** Acoustic Rotor Detection  
**Version:** 1.0  
**Status:** Experimental Results

---

## 1. Evaluation Objective

Evaluate the acoustic CNN's ability to distinguish rotor-like acoustic signatures from background sounds using a held-out dataset split.

The evaluation covers classification performance, threshold selection, error analysis and GPU inference latency.

## 2. Dataset Description

**Dataset:** ITU ARIS Lab Acoustic Drone Dataset  
**Version:** 1.0.0  
**DOI:** 10.5281/zenodo.22682339

| Class | Number of Samples |
|---|---:|
| Drone | 4,491 |
| Background | 1,000 |
| Total | 5,491 |

Audio characteristics:

- Sample rate: 22,050 Hz
- Channels: Mono
- Segment duration: 1 second
- Format: WAV
- Source recording: One continuous 3.12-hour outdoor session.

## 3. Data Split

The dataset was divided using an interval-disjoint protocol.

| Split | Samples |
|---|---:|
| Training | 3,844 |
| Validation | 823 |
| Testing | 824 |
| Total | 5,491 |

The split strategy accounts for overlapping segments originating from common source intervals.

The test set was reserved for final evaluation and was not used for threshold selection.

## 4. Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Early stopping patience | 7 |
| Loss | Class-weighted Cross Entropy |
| Random seed | 42 |
| Best checkpoint epoch | 18 |

The best checkpoint was selected based on validation loss.

## 5. Threshold Calibration

The detection threshold was selected using validation predictions.

| Parameter | Result |
|---|---:|
| Selected threshold | 0.07 |
| Selection metric | F1-score |
| Validation precision | 1.000 |
| Validation recall | 1.000 |
| Validation F1-score | 1.000 |
| Validation false positives | 0 |
| Validation false negatives | 0 |

The selected threshold was frozen before test evaluation.

## 6. Final Test Results

The frozen threshold was evaluated on 824 held-out test samples.

| Metric | Result |
|---|---:|
| Accuracy | 99.15% |
| Precision | 99.26% |
| Recall | 99.70% |
| F1-score | 99.48% |
| ROC-AUC | 99.98% |
| PR-AUC | 100.00% |

### Confusion Matrix

| Actual / Predicted | Background | Rotor-like |
|---|---:|---:|
| Background | 145 | 5 |
| Rotor-like | 2 | 672 |

Total correct predictions: 817 / 824.

Total incorrect predictions: 7 / 824.

## 7. Error Analysis

The seven test errors consisted of:

- 5 false positives.
- 2 false negatives.

The false negatives occurred within one drone interval.

The false positives occurred across three background blocks.

Feature comparisons suggested that some background errors had relatively high signal energy, while missed rotor samples had comparatively low signal energy.

These observations are hypotheses for further investigation, not confirmed physical explanations.

The test set was not used to tune the model or threshold.

## 8. GPU Latency Benchmark

**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU.

The benchmark used 30 warm-up iterations, 200 model-only measurements and 50 end-to-end measurements.

| Measurement | Mean | Median | P95 |
|---|---:|---:|---:|
| CNN inference | 0.824 ms | 0.741 ms | 1.523 ms |
| End-to-end inference | 11.767 ms | 11.135 ms | 16.883 ms |

Peak measured GPU memory allocation: 9.95 MB.

End-to-end measurements include audio loading, validation, feature extraction and prediction.

These are local single-request measurements, not sustained streaming throughput results.

## 9. Automated Testing

The inference pipeline was tested using Pytest.

| Test Case | Result |
|---|---|
| Valid audio prediction | PASS |
| Incorrect sample rate | PASS |
| Stereo audio | PASS |
| Incorrect duration | PASS |
| Silent audio handling | PASS |
| Missing file handling | PASS |

Total: 6 passed, 0 failed.

## 10. Evaluation Limitations

The results must be interpreted in the context of the dataset.

1. All samples originate from a single continuous recording session.
2. Interval-disjoint splitting reduces segment overlap leakage but does not establish independent-session generalization.
3. Dataset annotation agreement is moderate (Cohen's kappa approximately 0.587).
4. Performance under unseen recording devices and environmental conditions remains unverified.
5. Synthetic test inputs used for software testing do not represent real-world model evaluation.

## 11. Conclusion

The implemented acoustic CNN achieved 99.15% test accuracy on the specified interval-disjoint evaluation split.

The inference pipeline also demonstrated low local GPU latency on an NVIDIA RTX 4050.

Further validation using independent recording sessions and varied acoustic environments is required before making operational performance claims.

The module should be treated as a supporting acoustic detection component within the wider Counter-UAS SIGINT prototype.