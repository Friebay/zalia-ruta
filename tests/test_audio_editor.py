from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from zalia_ruta.audio_editor import generate_sine_wave, apply_bleep_intervals
from zalia_ruta.profanity import BleepInterval


def test_generate_sine_wave():
    sr = 16000
    duration_samples = 16000  # 1 second
    tone = generate_sine_wave(duration_samples, sr, freq=1000.0, volume=0.5, fade_samples=160)
    assert len(tone) == duration_samples
    # Check max volume limit
    assert np.max(np.abs(tone)) <= 0.5001
    # Check that fade-in starts near 0.0
    assert np.isclose(tone[0], 0.0, atol=1e-3)


def test_apply_bleep_intervals(tmp_path: Path):
    sr = 44100
    # Create 3 seconds of stereo white noise
    duration_s = 3.0
    total_samples = int(duration_s * sr)
    noise = np.random.uniform(-0.5, 0.5, size=(total_samples, 2)).astype(np.float32)

    in_wav = tmp_path / "test_input.wav"
    out_wav = tmp_path / "test_output.wav"
    sf.write(str(in_wav), noise, sr, subtype="PCM_16")

    # Bleep 1.0s to 2.0s
    intervals = [BleepInterval(start_sec=1.0, end_sec=2.0, matched_word="test", original_word="test")]
    apply_bleep_intervals(in_wav, out_wav, intervals, tone_freq=1000.0, fade_ms=5.0)

    # Read output and verify
    out_audio, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == sr
    assert len(out_audio) == total_samples
    assert out_audio.shape == (total_samples, 2)

    # In [1.1s, 1.9s], audio should be pure 1000 Hz sine wave on both channels
    sub_chunk = out_audio[int(1.1 * sr) : int(1.9 * sr)]
    # Left and right channels should be identical sine wave
    diff = np.abs(sub_chunk[:, 0] - sub_chunk[:, 1])
    assert np.max(diff) < 1e-4

    # Before 1.0s and after 2.0s, audio should remain original noise (not bleep tone)
    before_chunk = out_audio[: int(0.9 * sr)]
    assert np.std(before_chunk) > 0.1


@pytest.mark.parametrize("channels", [1, 2])
def test_apply_bleep_intervals_crossfade_continuity(tmp_path: Path, channels: int):
    sr = 16000
    duration_s = 1.0
    total_samples = int(duration_s * sr)
    dc_level = 0.6
    tone_freq = 1000.0
    tone_volume = 0.35
    fade_ms = 5.0

    signal = (
        np.full(total_samples, dc_level, dtype=np.float32)
        if channels == 1
        else np.full((total_samples, channels), dc_level, dtype=np.float32)
    )
    in_wav = tmp_path / f"dc_{channels}ch.wav"
    out_wav = tmp_path / f"dc_{channels}ch_out.wav"
    sf.write(str(in_wav), signal, sr, subtype="PCM_16")

    intervals = [BleepInterval(start_sec=0.3, end_sec=0.6, matched_word="test", original_word="test")]
    apply_bleep_intervals(
        in_wav,
        out_wav,
        intervals,
        tone_freq=tone_freq,
        tone_volume=tone_volume,
        fade_ms=fade_ms,
    )

    out_audio, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == sr

    start_idx = int(0.3 * sr)
    end_idx = int(0.6 * sr)
    n_samples = end_idx - start_idx
    fade_samples = max(1, int((fade_ms / 1000.0) * sr))
    curr_fade = min(fade_samples, n_samples // 2)

    tone = generate_sine_wave(n_samples, sr, freq=tone_freq, volume=tone_volume, fade_samples=curr_fade)
    expected_fade_out = dc_level * np.linspace(1.0, 0.0, curr_fade, dtype=np.float32)
    expected_fade_in = dc_level * np.linspace(0.0, 1.0, curr_fade, dtype=np.float32)

    views = [out_audio] if channels == 1 else [out_audio[:, ch] for ch in range(channels)]
    for ch_audio in views:
        # No sample jump at onset/offset (would be ~0.6 without crossfade)
        assert abs(ch_audio[start_idx] - ch_audio[start_idx - 1]) < 0.05
        assert abs(ch_audio[end_idx] - ch_audio[end_idx - 1]) < 0.05

        # Background residual inside fade edges matches linear fade-out / fade-in
        residual = ch_audio[start_idx:end_idx] - tone
        np.testing.assert_allclose(residual[:curr_fade], expected_fade_out, atol=2e-3)
        np.testing.assert_allclose(residual[-curr_fade:], expected_fade_in, atol=2e-3)

        # Interior contains pure tone with zero original DC bleed
        interior_out = ch_audio[start_idx + curr_fade : end_idx - curr_fade]
        interior_tone = tone[curr_fade : n_samples - curr_fade]
        np.testing.assert_allclose(interior_out, interior_tone, atol=2e-4)


def test_apply_bleep_intervals_short_interval_edge_case(tmp_path: Path):
    sr = 16000
    total_samples = sr // 2
    dc_level = 0.5
    signal = np.full(total_samples, dc_level, dtype=np.float32)

    in_wav = tmp_path / "short_in.wav"
    out_wav = tmp_path / "short_out.wav"
    sf.write(str(in_wav), signal, sr, subtype="PCM_16")

    # 4 ms interval with 5 ms fade_ms -> n_samples (64) <= 2 * fade_samples (160)
    intervals = [BleepInterval(start_sec=0.200, end_sec=0.204, matched_word="x", original_word="x")]
    apply_bleep_intervals(in_wav, out_wav, intervals, tone_freq=1000.0, tone_volume=0.35, fade_ms=5.0)

    out_audio, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == sr
    assert out_audio.shape == (total_samples,)
    assert np.all(np.abs(out_audio) <= 1.0)

    start_idx = int(0.200 * sr)
    end_idx = int(0.204 * sr)
    n_samples = end_idx - start_idx
    curr_fade = n_samples // 2
    assert curr_fade > 0 and 2 * curr_fade == n_samples

    tone = generate_sine_wave(n_samples, sr, freq=1000.0, volume=0.35, fade_samples=curr_fade)
    expected_fade_out = dc_level * np.linspace(1.0, 0.0, curr_fade, dtype=np.float32)
    expected_fade_in = dc_level * np.linspace(0.0, 1.0, curr_fade, dtype=np.float32)

    assert abs(out_audio[start_idx] - out_audio[start_idx - 1]) < 0.05
    assert abs(out_audio[end_idx] - out_audio[end_idx - 1]) < 0.05

    residual = out_audio[start_idx:end_idx] - tone
    np.testing.assert_allclose(residual[:curr_fade], expected_fade_out, atol=2e-3)
    np.testing.assert_allclose(residual[-curr_fade:], expected_fade_in, atol=2e-3)
