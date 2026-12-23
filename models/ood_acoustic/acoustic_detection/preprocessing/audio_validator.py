
import numpy as np

from preprocessing.audio_loader import AudioData


EXPECTED_SAMPLE_RATE = 22050
EXPECTED_CHANNELS = 1
EXPECTED_DURATION = 1.0

DURATION_TOLERANCE = 0.001
NEAR_SILENCE_RMS = 0.0001
CLIPPING_THRESHOLD = 0.999


def validate_audio(audio: AudioData) -> dict:
    """
    Validate audio metadata and signal quality.

    Returns a dictionary containing validation results.
    """

    errors = []
    warnings = []

    waveform = audio.waveform

    # Check empty audio
    if waveform.size == 0:
        errors.append("EMPTY_AUDIO")

    # Check NaN and Inf
    if not np.all(np.isfinite(waveform)):
        errors.append("NON_FINITE_VALUES")

    # Metadata validation
    if audio.sample_rate != EXPECTED_SAMPLE_RATE:
        errors.append("SAMPLE_RATE_MISMATCH")

    if audio.channels != EXPECTED_CHANNELS:
        errors.append("CHANNEL_MISMATCH")

    if abs(audio.duration - EXPECTED_DURATION) > DURATION_TOLERANCE:
        errors.append("DURATION_MISMATCH")

    # Calculate signal statistics only if values are finite
    if waveform.size > 0 and np.all(np.isfinite(waveform)):

        peak_amplitude = float(np.max(np.abs(waveform)))
        rms_amplitude = float(np.sqrt(np.mean(np.square(waveform))))

        exact_silence = peak_amplitude == 0.0
        near_silence = rms_amplitude < NEAR_SILENCE_RMS

        clipping_samples = int(
            np.sum(np.abs(waveform) >= CLIPPING_THRESHOLD)
        )

        possible_clipping = clipping_samples > 0

        if exact_silence:
            warnings.append("EXACT_SILENCE")

        elif near_silence:
            warnings.append("NEAR_SILENCE")

        if possible_clipping:
            warnings.append("POSSIBLE_CLIPPING")

    else:
        peak_amplitude = None
        rms_amplitude = None
        exact_silence = None
        near_silence = None
        clipping_samples = None
        possible_clipping = None

    # Determine overall status
    if errors:
        status = "INVALID"
    elif warnings:
        status = "WARNING"
    else:
        status = "VALID"

    return {
        "status": status,
        "sample_rate": audio.sample_rate,
        "channels": audio.channels,
        "duration": round(audio.duration, 6),
        "peak_amplitude": peak_amplitude,
        "rms_amplitude": rms_amplitude,
        "exact_silence": exact_silence,
        "near_silence": near_silence,
        "clipping_samples": clipping_samples,
        "possible_clipping": possible_clipping,
        "errors": errors,
        "warnings": warnings
    }
