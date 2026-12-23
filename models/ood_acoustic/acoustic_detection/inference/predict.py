
import json
from pathlib import Path

import numpy as np
import torch

from model.audio_cnn import AcousticCNN
from preprocessing.audio_loader import load_audio
from preprocessing.audio_validator import validate_audio
from features.mel_spectrogram import extract_log_mel


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = ROOT / "saved_models" / "best_acoustic_cnn.pt"
THRESHOLD_PATH = ROOT / "reports" / "selected_threshold.json"


class AcousticPredictor:
    """Loads the trained acoustic CNN once and reuses it."""

    def __init__(self, device=None):

        self.device = torch.device(
            device if device else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(CHECKPOINT_PATH)

        if not THRESHOLD_PATH.exists():
            raise FileNotFoundError(THRESHOLD_PATH)

        # Load checkpoint
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=True
        )

        class_mapping = checkpoint["class_mapping"]

        if class_mapping.get(0) != "BACKGROUND":
            raise ValueError("Unexpected class mapping for index 0.")

        if class_mapping.get(1) != "ROTOR_LIKE":
            raise ValueError("Unexpected class mapping for index 1.")

        self.model = AcousticCNN(num_classes=2).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        # Load frozen validation threshold
        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            threshold_config = json.load(f)

        if not threshold_config.get("validation_only", False):
            raise ValueError("Threshold is not marked as validation-only.")

        self.threshold = float(
            threshold_config["selected_threshold"]
        )

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Invalid probability threshold.")

        self.epoch = int(checkpoint["epoch"])

        self.model_version = f"acoustic_cnn_epoch_{self.epoch}"

    def predict(self, file_path):
        """Predict rotor-like sound from one WAV file."""

        file_path = Path(file_path)

        # Load audio
        audio = load_audio(file_path)

        # Validate audio
        validation = validate_audio(audio)

        if validation["status"] == "INVALID":
            return {
                "status": "INVALID",
                "file": file_path.name,
                "prediction": None,
                "validation": validation
            }

        # Convert mono (samples, 1) to (samples,)
        waveform = audio.waveform[:, 0]

        # Extract the same Log-Mel features used during training
        features = extract_log_mel(
            waveform=waveform,
            sample_rate=audio.sample_rate
        )

        if features.shape != (128, 87):
            raise ValueError(
                f"Unexpected Log-Mel shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError("Extracted features contain NaN or Inf.")

        # Tensor shape: (1, 1, 128, 87)
        input_tensor = torch.from_numpy(features).unsqueeze(0).unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        # Inference
        with torch.inference_mode():
            logits = self.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        background_probability = float(probabilities[0].item())
        rotor_probability = float(probabilities[1].item())

        is_rotor_detected = rotor_probability >= self.threshold

        return {
            "status": "SUCCESS",
            "file": file_path.name,
            "prediction": {
                "class": (
                    "ROTOR_LIKE" if is_rotor_detected else "BACKGROUND"
                ),
                "rotor_probability": rotor_probability,
                "background_probability": background_probability,
                "threshold": self.threshold,
                "is_rotor_detected": is_rotor_detected
            },
            "validation": validation,
            "model": {
                "version": self.model_version,
                "checkpoint_epoch": self.epoch,
                "device": str(self.device)
            }
        }
