# team-bravo-sigint
# RF & Acoustic Counter-UAS Signal Intelligence Console (SIGINT)

**Team Bravo | Qwerty Defence & Aerospace**

## Project Overview

The RF & Acoustic Counter-UAS Signal Intelligence Console is a passive drone detection, identification and tracking system. It analyses Radio Frequency (RF) signals and acoustic signatures to detect drone activity, track trajectories and assess potential threats.

## Project Objectives

- Detect drone activity using RF signals.
- Analyse acoustic signatures.
- Identify unknown or out-of-distribution (OOD) drone signals.
- Track drone trajectories using a 2D Kalman Filter.
- Calculate interpretable kinematic threat scores.
- Display tracking information and alerts on a tactical dashboard.

## Team Members & Responsibilities

| Team Member | Responsibility |
|---|---|
| Arya Nalavade | Tracking & Threat Scoring |
| Sujit Kumar | RF Signal Processing |
| Gandharva Khedekar | OOD Detection & Acoustic Fusion |
| Likhita | Data Science & Evaluation |
| Gauri Khandkar | Scenario Simulation & Analytics |
| Arjun Andhale | Backend & Frontend Dashboard |

## Project Structure

```text
team-bravo-sigint/
├── README.md
├── data/
├── simulator/
├── models/
│   ├── rf_classifier/
│   └── ood_acoustic/
├── tracking/
├── eval/
├── backend/
└── frontend/
```

## Technologies

- Python
- NumPy
- Signal Processing (STFT)
- Kalman Filtering
- Machine Learning
- WebSocket
- Git & GitHub

## Development Plan

The project follows a 14-day development roadmap covering setup, module development, integration, testing and final demonstration.

## Important Note

This project focuses on passive drone detection, signal intelligence and tracking. It does not include jamming or mitigation functionality.

Datasets and confidential information must be handled according to project permissions and applicable licenses.