
from pathlib import Path
from dataclasses import dataclass
import soundfile as sf
import numpy as np


@dataclass
class AudioData:
    waveform: np.ndarray
    sample_rate: int
    channels: int
    duration: float


def load_audio(file_path: Path) -> AudioData:
    """
    Load one audio file as float32 without modifying the original file.

    Returns:
        AudioData containing waveform and audio metadata.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    info = sf.info(str(file_path))

    waveform, sample_rate = sf.read(
        str(file_path),
        dtype="float32",
        always_2d=True
    )

    if waveform.size == 0:
        raise ValueError("Audio file contains no samples.")

    channels = waveform.shape[1]
    duration = len(waveform) / sample_rate

    return AudioData(
        waveform=waveform,
        sample_rate=sample_rate,
        channels=channels,
        duration=duration
    )
