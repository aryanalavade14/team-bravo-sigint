import sys
import time
import statistics
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from inference.predict import AcousticPredictor
from features.mel_spectrogram import extract_log_mel
from preprocessing.audio_loader import load_audio


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    device = torch.device("cuda")

    print("=" * 60)
    print("ACOUSTIC CNN GPU LATENCY BENCHMARK")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    predictor = AcousticPredictor(device="cuda")
    model = predictor.model

    # Find one real test audio sample.
    audio_path = (
        ROOT / "data" / "acoustic" / "raw" /
        "itu_aris" / "audio" / "drone" / "drone_0001.wav"
    )

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio sample not found: {audio_path}")

    # Load and preprocess once for model-only benchmarking.
    audio = load_audio(audio_path)
    waveform = audio.waveform[:, 0]

    features = extract_log_mel(
        waveform=waveform,
        sample_rate=audio.sample_rate
    )

    input_tensor = (
        torch.from_numpy(features)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )

    # GPU warm-up.
    print("\nWarming up GPU...")

    with torch.inference_mode():
        for _ in range(30):
            model(input_tensor)

    synchronize()

    # Model-only latency.
    model_times = []

    with torch.inference_mode():
        for _ in range(200):
            synchronize()
            start = time.perf_counter()

            model(input_tensor)

            synchronize()
            model_times.append((time.perf_counter() - start) * 1000)

    # End-to-end latency.
    end_to_end_times = []

    for _ in range(50):
        synchronize()
        start = time.perf_counter()

        predictor.predict(audio_path)

        synchronize()
        end_to_end_times.append((time.perf_counter() - start) * 1000)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print("\nMODEL-ONLY GPU INFERENCE")
    print(f"Mean:   {statistics.mean(model_times):.3f} ms")
    print(f"Median: {statistics.median(model_times):.3f} ms")
    print(f"P95:    {np.percentile(model_times, 95):.3f} ms")

    print("\nEND-TO-END INFERENCE")
    print(f"Mean:   {statistics.mean(end_to_end_times):.3f} ms")
    print(f"Median: {statistics.median(end_to_end_times):.3f} ms")
    print(f"P95:    {np.percentile(end_to_end_times, 95):.3f} ms")

    print("\nGPU MEMORY")
    print(
        f"Peak allocated: "
        f"{torch.cuda.max_memory_allocated() / (1024 ** 2):.2f} MB"
    )

    print("=" * 60)


if __name__ == "__main__":
    benchmark()