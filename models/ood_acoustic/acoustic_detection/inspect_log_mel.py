
from pathlib import Path

import matplotlib.pyplot as plt
import librosa.display
import numpy as np
import soundfile as sf

from features.mel_spectrogram import (
    MelConfig,
    extract_log_mel,
)

ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = ROOT / "data" / "acoustic" / "raw" / "itu_aris"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

config = MelConfig()

samples = [
    ("Drone", "audio/drone/drone_0001.wav"),
    ("Drone", "audio/drone/drone_0157.wav"),
    ("Background", "audio/background/background_0001.wav"),
    ("Background", "audio/background/background_0102.wav"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for ax, (label, relative_path) in zip(axes.flat, samples):
    audio_path = DATA_ROOT / relative_path

    waveform, sample_rate = sf.read(
        audio_path,
        dtype="float32",
    )

    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio: {audio_path}")

    log_mel = extract_log_mel(
        waveform=waveform,
        sample_rate=sample_rate,
        config=config,
    )

    print(f"\nFile: {relative_path}")
    print(f"Class: {label}")
    print(f"Feature shape: {log_mel.shape}")
    print(f"Minimum: {log_mel.min():.2f} dB")
    print(f"Maximum: {log_mel.max():.2f} dB")
    print(f"Mean: {log_mel.mean():.2f} dB")
    print(f"NaN present: {np.isnan(log_mel).any()}")

    image = librosa.display.specshow(
        log_mel,
        sr=sample_rate,
        hop_length=config.hop_length,
        x_axis="time",
        y_axis="mel",
        fmin=config.fmin,
        fmax=config.fmax,
        vmin=-80,
        vmax=30,
        ax=ax,
    )

    ax.set_title(f"{label}: {Path(relative_path).name}")

fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    format="%+2.0f dB",
)

fig.suptitle("ITU ARIS Dataset - Log-Mel Spectrogram Inspection")
fig.savefig(
    REPORT_DIR / "log_mel_sample_inspection.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close(fig)

print("\nInspection complete.")
print(f"Visualization saved to: {REPORT_DIR}")