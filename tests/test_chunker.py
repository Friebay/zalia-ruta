import numpy as np
from zalia_ruta.chunker import find_pause_cuts


def test_find_pause_cuts_short():
    sr = 16000
    # 15 seconds of audio (shorter than min_chunk_s)
    audio = np.random.randn(15 * sr).astype(np.float32)
    chunks = find_pause_cuts(audio, sr=sr, min_chunk_s=20.0, max_chunk_s=29.0)
    assert len(chunks) == 1
    assert chunks[0].start_sec == 0.0
    assert chunks[0].duration_sec == 15.0


def test_find_pause_cuts_splits_at_silence():
    sr = 16000
    # 50 seconds total:
    # 0..24s: noise
    # 24..25s: near absolute silence (zeros)
    # 25..50s: noise
    audio = np.random.randn(50 * sr).astype(np.float32)
    silence_start = 24 * sr
    silence_end = 25 * sr
    audio[silence_start:silence_end] = 0.0

    chunks = find_pause_cuts(audio, sr=sr, min_chunk_s=20.0, max_chunk_s=29.0)
    assert len(chunks) == 2
    # The cut must happen inside the silence interval [24.0, 25.0]
    cut_sec = chunks[0].end_sec
    assert 24.0 <= cut_sec <= 25.0
    assert chunks[1].start_sec == cut_sec
    assert np.isclose(chunks[1].end_sec, 50.0)


def test_load_chunks_from_segments_json_valid_and_clamping(tmp_path):
    import json
    import soundfile as sf
    from zalia_ruta.chunker import load_chunks_from_segments_json

    sr = 16000
    # 5.0 seconds of deterministic synthetic audio
    audio = np.linspace(-0.5, 0.5, 5 * sr, dtype=np.float32)
    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), audio, sr)

    seg_path = tmp_path / "segments.json"
    seg_path.write_text(
        json.dumps([
            {"start": 0.0, "end": 2.0},
            {"start": 2.5, "end": 10.0},   # should clamp end to 5.0
            {"start": 6.0, "end": 8.0},    # past audio duration -> skipped
        ]),
        encoding="utf-8",
    )

    chunks, loaded_sr = load_chunks_from_segments_json(wav_path, seg_path)
    assert loaded_sr == sr
    assert len(chunks) == 2

    assert chunks[0].index == 0
    assert chunks[0].start_sec == 0.0
    assert chunks[0].end_sec == 2.0
    assert len(chunks[0].audio) == 2 * sr

    assert chunks[1].index == 1
    assert chunks[1].start_sec == 2.5
    assert chunks[1].end_sec == 5.0
    assert len(chunks[1].audio) == int(2.5 * sr)


def test_load_chunks_from_segments_json_errors(tmp_path):
    import json
    import pytest
    import soundfile as sf
    from zalia_ruta.chunker import load_chunks_from_segments_json

    sr = 16000
    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), np.zeros(sr * 2, dtype=np.float32), sr)

    bad_cases = [
        "{not valid json",
        json.dumps([]),
        json.dumps({"start": 0, "end": 1}),
        json.dumps([{"start": 0}]),
        json.dumps([{"start": "0", "end": 1}]),
        json.dumps([{"start": True, "end": 1}]),
        json.dumps([{"start": -1.0, "end": 1.0}]),
        json.dumps([{"start": 1.5, "end": 1.0}]),
        json.dumps([{"start": 5.0, "end": 6.0}]),  # all segments beyond audio duration
    ]
    for i, content in enumerate(bad_cases):
        seg_path = tmp_path / f"bad_{i}.json"
        seg_path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_chunks_from_segments_json(wav_path, seg_path)

