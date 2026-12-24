
from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class MelConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 128
    fmin: float = 50.0
    fmax: float = 10000.0
    power: float = 2.0
    top_db: float = 80.0


def extract_log_mel(
    waveform: np.ndarray,
    sample_rate: int,
    config: MelConfig | None = None,
) -> np.ndarray:
    """
    Convert a mono audio waveform into a Log-Mel spectrogram.

    Returns:
        Float32 array with shape (n_mels, time_frames).
    """

    if config is None:
        config = MelConfig()

    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.ndim != 1:
        raise ValueError("Expected a mono 1D waveform.")

    if waveform.size == 0:
        raise ValueError("Waveform is empty.")

    if not np.isfinite(waveform).all():
        raise ValueError("Waveform contains NaN or infinite values.")

    if sample_rate != config.sample_rate:
        raise ValueError(
            f"Expected {config.sample_rate} Hz, received {sample_rate} Hz."
        )

    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
        power=config.power,
    )

    # Fixed reference preserves differences in recording loudness.
    log_mel = librosa.power_to_db(
        mel_power,
        ref=1.0,
        top_db=config.top_db,
    )

    return log_mel.astype(np.float32)
