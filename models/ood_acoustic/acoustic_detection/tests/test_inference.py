import numpy as np
import pytest
import soundfile as sf

from inference.predict import AcousticPredictor

@pytest.fixture(scope="module")
def predictor():
    return AcousticPredictor(device="cpu")

def create_wav(
    path,
    sample_rate=22050,
    channels=1,
    duration=1.0,
    amplitude=0.1
):
    samples = int(sample_rate * duration)
    t = np.arange(samples, dtype=np.float32) / sample_rate

    waveform = amplitude * np.sin(2 * np.pi * 440 * t)

    if channels == 2:
        waveform = np.column_stack([waveform, waveform])

    sf.write(path, waveform.astype(np.float32), sample_rate)
    return path

def test_valid_audio_prediction(predictor, tmp_path):
    audio_path = create_wav(tmp_path / "valid.wav")

    result = predictor.predict(audio_path)

    assert result["status"] == "SUCCESS"

    prediction = result["prediction"]

    assert prediction["class"] in ["ROTOR_LIKE", "BACKGROUND"]
    assert 0 <= prediction["rotor_probability"] <= 1
    assert 0 <= prediction["background_probability"] <= 1

    assert np.isclose(
        prediction["rotor_probability"]
        + prediction["background_probability"],
        1.0,
        atol=1e-5
    )

    assert prediction["threshold"] == predictor.threshold

    assert prediction["is_rotor_detected"] == (
        prediction["rotor_probability"] >= predictor.threshold
    )

def test_wrong_sample_rate(predictor, tmp_path):
    audio_path = create_wav(
        tmp_path / "wrong_sr.wav",
        sample_rate=16000
    )

    result = predictor.predict(audio_path)

    assert result["status"] == "INVALID"
    assert result["prediction"] is None

def test_stereo_audio(predictor, tmp_path):
    audio_path = create_wav(
        tmp_path / "stereo.wav",
        channels=2
    )

    result = predictor.predict(audio_path)

    assert result["status"] == "INVALID"
    assert result["prediction"] is None

def test_wrong_duration(predictor, tmp_path):
    audio_path = create_wav(
        tmp_path / "short.wav",
        duration=0.5
    )

    result = predictor.predict(audio_path)

    assert result["status"] == "INVALID"
    assert result["prediction"] is None

def test_silent_audio(predictor, tmp_path):
    audio_path = create_wav(
        tmp_path / "silent.wav",
        amplitude=0.0
    )

    result = predictor.predict(audio_path)

    # Silence is a warning, not an invalid file.
    assert result["status"] == "SUCCESS"
    assert result["validation"]["status"] == "WARNING"
    assert result["validation"]["near_silence"] is True

def test_missing_file(predictor, tmp_path):
    missing_path = tmp_path / "does_not_exist.wav"

    with pytest.raises(FileNotFoundError):
        predictor.predict(missing_path)