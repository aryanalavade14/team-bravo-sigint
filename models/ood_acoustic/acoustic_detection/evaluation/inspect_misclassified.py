
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


# Resolve acoustic_detection project root
ROOT = Path(__file__).resolve().parents[1]

AUDIO_ROOT = ROOT.parents[2] / "data" / "acoustic" / "raw" / "itu_aris" / "audio"
OUTPUT_DIR = ROOT / "reports" / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Confirmed misclassified test samples
ERRORS = [
    {
        "file": "drone/drone_0259.wav",
        "actual": "ROTOR_LIKE",
        "predicted": "BACKGROUND",
        "probability": 0.0616,
        "group": "drone_interval_04",
    },
    {
        "file": "drone/drone_0261.wav",
        "actual": "ROTOR_LIKE",
        "predicted": "BACKGROUND",
        "probability": 0.0401,
        "group": "drone_interval_04",
    },
    {
        "file": "background/background_0219.wav",
        "actual": "BACKGROUND",
        "predicted": "ROTOR_LIKE",
        "probability": 0.1100,
        "group": "background_block_04",
    },
    {
        "file": "background/background_0463.wav",
        "actual": "BACKGROUND",
        "predicted": "ROTOR_LIKE",
        "probability": 0.9402,
        "group": "background_block_09",
    },
    {
        "file": "background/background_0464.wav",
        "actual": "BACKGROUND",
        "predicted": "ROTOR_LIKE",
        "probability": 0.1857,
        "group": "background_block_09",
    },
    {
        "file": "background/background_0685.wav",
        "actual": "BACKGROUND",
        "predicted": "ROTOR_LIKE",
        "probability": 0.2005,
        "group": "background_block_13",
    },
    {
        "file": "background/background_0687.wav",
        "actual": "BACKGROUND",
        "predicted": "ROTOR_LIKE",
        "probability": 0.1214,
        "group": "background_block_13",
    },
]


# Same configuration used during training
SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
FMIN = 50
FMAX = 10000


def inspect_clip(item):
    audio_path = AUDIO_ROOT / item["file"]

    if not audio_path.exists():
        print(f"WARNING: File not found: {audio_path}")
        return

    waveform, sr = sf.read(audio_path, dtype="float32")

    if waveform.ndim != 1:
        raise ValueError(f"Expected mono audio: {audio_path}")

    # Generate log-Mel spectrogram using training parameters
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )

    log_mel = librosa.power_to_db(
        mel_power,
        ref=1.0,
        top_db=80.0,
    )

    duration = len(waveform) / sr
    time_axis = np.arange(len(waveform)) / sr

    # Create two-panel diagnostic figure
    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        constrained_layout=True,
    )

    # Waveform
    axes[0].plot(time_axis, waveform, linewidth=0.5)
    axes[0].set_title("Audio Waveform")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, duration)
    axes[0].grid(alpha=0.2)

    # Log-Mel spectrogram
    image = librosa.display.specshow(
        log_mel,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmin=FMIN,
        fmax=FMAX,
        vmin=-80,
        vmax=30,
        ax=axes[1],
    )

    axes[1].set_title("Log-Mel Spectrogram")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Frequency (Hz)")

    fig.colorbar(image, ax=axes[1], format="%+2.0f dB")

    fig.suptitle(
        f"{Path(item['file']).name}\n"
        f"Actual: {item['actual']} | "
        f"Predicted: {item['predicted']} | "
        f"Rotor probability: {item['probability']:.4f}\n"
        f"Group: {item['group']}",
        fontsize=12,
    )

    output_path = OUTPUT_DIR / (
        Path(item["file"]).stem + "_analysis.png"
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    print("=" * 60)
    print("ACOUSTIC CNN - MISCLASSIFICATION INSPECTION")
    print("=" * 60)

    print(f"Project root: {ROOT}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Clips to inspect: {len(ERRORS)}")

    for item in ERRORS:
        print(f"\nInspecting {item['file']}")
        inspect_clip(item)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
