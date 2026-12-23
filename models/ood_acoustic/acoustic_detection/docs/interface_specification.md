# Interface Specification
## Acoustic Rotor Detection Module

**Project:** RF & Acoustic Counter-UAS Signal Intelligence Console  
**Organisation:** Qwerty Defence & Aerospace  
**Module:** Acoustic Detection  
**Version:** 1.0  
**Status:** Draft – Integration Contract

---

## 1. Purpose

This document defines the input requirements and output structure of the Acoustic Rotor Detection Module.

It establishes the interface through which downstream components can consume acoustic classification results.

## 2. Module Responsibility

The module is responsible for:

- Accepting an audio recording.
- Validating audio properties.
- Extracting Log-Mel features.
- Performing CNN inference.
- Calculating rotor-like and background probabilities.
- Applying the configured detection threshold.
- Returning a structured prediction.

The module does not perform RF classification, event association, drone tracking or threat scoring.

## 3. Input Specification

### 3.1 Audio Input

| Field | Requirement |
|---|---|
| File format | WAV |
| Sample rate | 22,050 Hz |
| Channels | Mono |
| Duration | 1 second |
| Input representation | File path in current implementation |

### 3.2 Event Metadata

The upstream simulator or integration layer should provide:

| Field | Type | Description |
|---|---|---|
| event_id | String | Unique observation identifier |
| scenario_id | String | Scenario or simulation identifier |
| timestamp_utc | String | Observation timestamp in UTC |

These fields are upstream metadata. The current `AcousticPredictor.predict()` implementation does not accept or return them yet.

## 4. Output Specification

The current inference implementation returns the following structure.

### 4.1 Successful Prediction

```json
{
  "status": "SUCCESS",
  "file": "drone_0001.wav",
  "prediction": {
    "class": "ROTOR_LIKE",
    "rotor_probability": 0.9639,
    "background_probability": 0.0361,
    "threshold": 0.07,
    "is_rotor_detected": true
  },
  "validation": {
    "status": "VALID"
  },
  "model": {
    "version": "acoustic_cnn_epoch_18",
    "checkpoint_epoch": 18,
    "device": "cuda"
  }
}
```

*Illustrative probability values. Validation details may contain additional diagnostic fields.*

### 4.2 Invalid Audio

```json
{
  "status": "INVALID",
  "file": "invalid_audio.wav",
  "prediction": null,
  "validation": {
    "status": "INVALID"
  }
}
```

The actual validation object contains the relevant diagnostics and error details.

### 4.3 Output Field Definitions

| Field | Type | Description |
|---|---|---|
| status | String | SUCCESS or INVALID |
| file | String | Input filename |
| prediction.class | String | ROTOR_LIKE or BACKGROUND |
| prediction.rotor_probability | Float | Rotor-like probability |
| prediction.background_probability | Float | Background probability |
| prediction.threshold | Float | Active decision threshold |
| prediction.is_rotor_detected | Boolean | Threshold-based detection result |
| validation | Object | Audio validation diagnostics |
| model.version | String | Model version identifier |
| model.checkpoint_epoch | Integer | Selected checkpoint epoch |
| model.device | String | Inference device |

## 5. Classification Semantics

The module uses the following decision rule:

`rotor_probability >= 0.07`

When true:
- `class = ROTOR_LIKE`
- `is_rotor_detected = true`

Otherwise:
- `class = BACKGROUND`
- `is_rotor_detected = false`

The probability is a model output, not a calibrated estimate of the real-world probability that a drone is present.

## 6. Validation Semantics

| Validation Status | Behaviour |
|---|---|
| VALID | Continue inference |
| WARNING | Continue inference and retain warnings |
| INVALID | Reject audio and return no prediction |

Missing files and certain audio-loading failures currently raise exceptions rather than returning an INVALID JSON response.

## 7. Downstream Integration Expectations

The downstream integration layer is responsible for:

1. Associating acoustic observations with upstream event metadata.
2. Matching observations with RF events where appropriate.
3. Handling asynchronous or missing observations.
4. Preserving timestamps and scenario identifiers.
5. Consuming acoustic predictions as supporting evidence.

An acoustic detection must not independently be interpreted as definitive drone identification.

## 8. Integration Considerations

- RF and acoustic observations may arrive at different rates.
- Event association must not assume one-to-one correspondence.
- Invalid audio should not be interpreted as a negative drone detection.
- The downstream system should retain the validation status.
- Threshold and model version should remain traceable.
- Missing acoustic observations should be represented explicitly by the integration layer.

## 9. Current Interface Limitations

The current implementation accepts a local audio file path and returns a Python dictionary.

It does not yet implement:

- Streaming audio ingestion.
- WebSocket communication.
- Direct event metadata ingestion.
- JSON serialization or network transport.
- A formal Pydantic request/response schema.

These responsibilities require a separate integration implementation.

## 10. Interface Versioning

Current interface document version: 1.0.

Changes to prediction fields, classification labels, validation behaviour, or event metadata handling should be documented and communicated to downstream module owners before integration.