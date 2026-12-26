from click.testing import CliRunner
from zalia_ruta.cli import main


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Zalia-Ruta: Automated Lithuanian Video & Audio Profanity Bleeper" in result.output
    assert "--input" in result.output
    assert "--output" in result.output
    assert "--transcribe-only" in result.output
    assert "--freq" in result.output
    assert "--volume" in result.output
    assert "--backend" in result.output
    assert "--initial-prompt" in result.output
    assert "--no-prompt" in result.output
    assert "--export-json" in result.output
    assert "--segments-json" in result.output
    assert "--checkpoint" in result.output


def test_cli_missing_input():
    runner = CliRunner()
    result = runner.invoke(main, [])
    assert result.exit_code != 0
    assert "Missing option" in result.output or "Error" in result.output


def test_cli_nonexistent_file():
    runner = CliRunner()
    result = runner.invoke(main, ["-i", "non_existent_file.mp4"])
    assert result.exit_code != 0


def test_cli_transcribe_only(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from zalia_ruta.asr import WordTimestamp

    input_video = tmp_path / "test_input.mp4"
    input_video.write_bytes(b"dummy video content")
    out_srt = tmp_path / "test_input.srt"

    # Mock media probing and pipeline steps
    monkeypatch.setattr(
        "zalia_ruta.cli.probe_media",
        lambda p: {"streams": [{"codec_type": "audio"}, {"codec_type": "video"}]},
    )
    monkeypatch.setattr("zalia_ruta.cli.extract_audio_for_asr", lambda inp, out: None)
    monkeypatch.setattr("zalia_ruta.cli.chunk_audio_file", lambda p: ([(0.0, 5.0)], 16000))

    mock_asr_instance = MagicMock()
    mock_asr_instance.transcribe_chunks.return_value = [
        WordTimestamp(word="labas", start=0.5, end=1.0),
        WordTimestamp(word="kurva", start=1.2, end=1.8),
    ]
    monkeypatch.setattr("zalia_ruta.cli.LithuanianASR", lambda **kwargs: mock_asr_instance)

    mock_bleep = MagicMock()
    monkeypatch.setattr("zalia_ruta.cli.apply_bleep_intervals", mock_bleep)
    mock_remux = MagicMock()
    monkeypatch.setattr("zalia_ruta.cli.remux_video_with_audio_and_subtitles", mock_remux)
    mock_lossless = MagicMock()
    monkeypatch.setattr("zalia_ruta.cli.extract_audio_lossless", mock_lossless)

    runner = CliRunner()
    result = runner.invoke(main, ["-i", str(input_video), "-o", str(out_srt), "--transcribe-only"])
    assert result.exit_code == 0, result.output
    assert "Success! Word-level SRT subtitles saved" in result.output

    # Verbatim words preserved without [BLEEP: ...] tags
    content = out_srt.read_text(encoding="utf-8")
    assert "labas" in content
    assert "kurva" in content
    assert "[BLEEP" not in content

    # Ensure bleeping, lossless master audio extraction, and video remux were NOT invoked
    mock_bleep.assert_not_called()
    mock_lossless.assert_not_called()
    mock_remux.assert_not_called()


def test_cli_external_transcript_alignment(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    import numpy as np
    import soundfile as sf
    from zalia_ruta.asr import WordTimestamp

    input_video = tmp_path / "clip.mp4"
    input_video.write_bytes(b"dummy")
    transcript_file = tmp_path / "clip.txt"
    transcript_file.write_text("Ši Vyriausybė projektuoja.", encoding="utf-8")
    out_srt = tmp_path / "clip.srt"

    monkeypatch.setattr(
        "zalia_ruta.cli.probe_media",
        lambda p: {"streams": [{"codec_type": "audio"}, {"codec_type": "video"}]},
    )

    def _fake_extract(inp, out):
        sf.write(str(out), np.zeros(16000, dtype=np.float32), 16000)

    monkeypatch.setattr("zalia_ruta.cli.extract_audio_for_asr", _fake_extract)

    mock_asr = MagicMock()
    monkeypatch.setattr("zalia_ruta.cli.LithuanianASR", mock_asr)

    class _FakeAligner:
        def __init__(self, device=None):
            pass

        def align(self, audio, words, sr=16000, time_offset=0.0):
            return [
                WordTimestamp(word=w, start=round(0.1 + i * 0.25, 3), end=round(0.3 + i * 0.25, 3))
                for i, w in enumerate(words)
            ]

    monkeypatch.setattr("zalia_ruta.asr.MMSWordAligner", _FakeAligner)
    monkeypatch.setattr("zalia_ruta.acoustic_refiner.refine_word_boundaries", lambda audio, words, sr=16000: words)

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["-i", str(input_video), "--transcript", str(transcript_file), "-o", str(out_srt), "--transcribe-only"],
    )
    assert result.exit_code == 0, result.output
    mock_asr.assert_not_called()
    content = out_srt.read_text(encoding="utf-8")
    assert "Ši" in content
    assert "Vyriausybė" in content
    assert "projektuoja." in content


def test_cli_export_json_all_modes(tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock
    import numpy as np
    import soundfile as sf
    from zalia_ruta.asr import WordTimestamp

    input_video = tmp_path / "clip.mp4"
    input_video.write_bytes(b"dummy")

    monkeypatch.setattr(
        "zalia_ruta.cli.probe_media",
        lambda p: {"streams": [{"codec_type": "audio"}, {"codec_type": "video"}]},
    )

    def _fake_extract(inp, out):
        sf.write(str(out), np.zeros(16000, dtype=np.float32), 16000)

    monkeypatch.setattr("zalia_ruta.cli.extract_audio_for_asr", _fake_extract)
    monkeypatch.setattr("zalia_ruta.cli.extract_audio_lossless", _fake_extract)
    monkeypatch.setattr("zalia_ruta.cli.chunk_audio_file", lambda p: ([], 16000))
    monkeypatch.setattr("zalia_ruta.cli.apply_bleep_intervals", lambda **kwargs: None)
    monkeypatch.setattr("zalia_ruta.cli.remux_video_with_audio_and_subtitles", lambda **kwargs: None)

    # Deliberately unsorted with Lithuanian diacritics, floats needing 3-decimal rounding, and None score
    sample_words = [
        WordTimestamp(word="rytas", start=1.6234, end=1.9816, score=None),
        WordTimestamp(word="ąčęėįšųūž", start=1.2404, end=1.5809, score=0.9124),
    ]
    mock_asr = MagicMock()
    mock_asr.transcribe_chunks.return_value = sample_words
    monkeypatch.setattr("zalia_ruta.cli.LithuanianASR", lambda **kwargs: mock_asr)

    runner = CliRunner()

    # 1. --transcribe-only mode (also verifies nested parent dir creation)
    json_out_1 = tmp_path / "nested" / "transcribe_only.json"
    res1 = runner.invoke(
        main,
        ["-i", str(input_video), "-o", str(tmp_path / "out1.srt"), "--transcribe-only", "--export-json", str(json_out_1)],
    )
    assert res1.exit_code == 0, res1.output
    raw_text = json_out_1.read_text(encoding="utf-8")
    assert "ąčęėįšųūž" in raw_text  # ensure_ascii=False
    data1 = json.loads(raw_text)
    assert data1 == [
        {"word": "ąčęėįšųūž", "start": 1.24, "end": 1.581, "score": 0.912},
        {"word": "rytas", "start": 1.623, "end": 1.982, "score": None},
    ]

    # 2. Default bleep mode (clean audio -> no intervals early return path)
    json_out_2 = tmp_path / "bleep_clean.json"
    res2 = runner.invoke(
        main,
        ["-i", str(input_video), "-o", str(tmp_path / "out2.mp4"), "--export-json", str(json_out_2)],
    )
    assert res2.exit_code == 0, res2.output
    assert json.loads(json_out_2.read_text(encoding="utf-8")) == data1

    # 3. Default bleep mode (with profanity interval)
    mock_asr.transcribe_chunks.return_value = [
        WordTimestamp(word="kurva", start=0.5, end=0.9, score=0.88),
    ]
    json_out_3 = tmp_path / "bleep_profane.json"
    res3 = runner.invoke(
        main,
        ["-i", str(input_video), "-o", str(tmp_path / "out3.mp4"), "--export-json", str(json_out_3)],
    )
    assert res3.exit_code == 0, res3.output
    assert json.loads(json_out_3.read_text(encoding="utf-8")) == [
        {"word": "kurva", "start": 0.5, "end": 0.9, "score": 0.88},
    ]

    # 4. --transcript external alignment mode
    transcript_file = tmp_path / "ext.txt"
    transcript_file.write_text("šūdas labas", encoding="utf-8")

    class _FakeAligner:
        def __init__(self, device=None):
            pass

        def align(self, audio, words, sr=16000, time_offset=0.0):
            return [
                WordTimestamp(word=w, start=round(0.2 + i * 0.5, 3), end=round(0.6 + i * 0.5, 3), score=0.95)
                for i, w in enumerate(words)
            ]

    monkeypatch.setattr("zalia_ruta.asr.MMSWordAligner", _FakeAligner)
    monkeypatch.setattr("zalia_ruta.acoustic_refiner.refine_word_boundaries", lambda audio, words, sr=16000: words)

    json_out_4 = tmp_path / "ext_align.json"
    res4 = runner.invoke(
        main,
        [
            "-i", str(input_video),
            "--transcript", str(transcript_file),
            "-o", str(tmp_path / "out4.srt"),
            "--transcribe-only",
            "--export-json", str(json_out_4),
        ],
    )
    assert res4.exit_code == 0, res4.output
    data4 = json.loads(json_out_4.read_text(encoding="utf-8"))
    assert data4 == [
        {"word": "šūdas", "start": 0.2, "end": 0.6, "score": 0.95},
        {"word": "labas", "start": 0.7, "end": 1.1, "score": 0.95},
    ]


def test_cli_segments_json_and_checkpoint_wiring(tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock
    import numpy as np
    import soundfile as sf
    from zalia_ruta.asr import WordTimestamp

    input_video = tmp_path / "vod.mp4"
    input_video.write_bytes(b"dummy")
    seg_json = tmp_path / "segments.json"
    seg_json.write_text(json.dumps([{"start": 0.0, "end": 1.0}]), encoding="utf-8")
    ckpt_path = tmp_path / "vod.checkpoint.jsonl"

    monkeypatch.setattr(
        "zalia_ruta.cli.probe_media",
        lambda p: {"streams": [{"codec_type": "audio"}]},
    )

    def _fake_extract(inp, out):
        sf.write(str(out), np.zeros(16000 * 2, dtype=np.float32), 16000)

    monkeypatch.setattr("zalia_ruta.cli.extract_audio_for_asr", _fake_extract)

    mock_default_chunker = MagicMock()
    monkeypatch.setattr("zalia_ruta.cli.chunk_audio_file", mock_default_chunker)

    captured = {}

    class _FakeASR:
        def __init__(self, **kwargs):
            pass

        def transcribe_chunks(self, chunks, sr=16000, checkpoint_path=None):
            captured["num_chunks"] = len(chunks)
            captured["checkpoint_path"] = checkpoint_path
            return [WordTimestamp(word="labas", start=0.1, end=0.5, score=0.9)]

    monkeypatch.setattr("zalia_ruta.cli.LithuanianASR", _FakeASR)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "-i", str(input_video),
            "-o", str(tmp_path / "vod.srt"),
            "--transcribe-only",
            "--segments-json", str(seg_json),
            "--checkpoint", str(ckpt_path),
        ],
    )
    assert result.exit_code == 0, result.output
    mock_default_chunker.assert_not_called()
    assert captured["num_chunks"] == 1
    assert captured["checkpoint_path"] == ckpt_path


def test_cli_two_pass_flag_wiring(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from zalia_ruta.asr import WordTimestamp

    input_video = tmp_path / "vod.mp4"
    input_video.write_bytes(b"dummy")

    monkeypatch.setattr(
        "zalia_ruta.cli.probe_media",
        lambda p: {"streams": [{"codec_type": "audio"}]},
    )

    def _fake_extract(inp, out):
        sf.write(str(out), np.zeros(16000, dtype=np.float32), 16000)

    monkeypatch.setattr("zalia_ruta.cli.extract_audio_for_asr", _fake_extract)
    monkeypatch.setattr("zalia_ruta.cli.chunk_audio_file", lambda p: ([], 16000))

    seen_two_pass = []

    class _FakeASR:
        def __init__(self, **kwargs):
            seen_two_pass.append(kwargs.get("two_pass"))

        def transcribe_chunks(self, chunks, sr=16000, checkpoint_path=None):
            return [WordTimestamp(word="labas", start=0.1, end=0.5, score=0.9)]

    monkeypatch.setattr("zalia_ruta.cli.LithuanianASR", _FakeASR)

    runner = CliRunner()
    for extra_args in ([], ["--two-pass"], ["--no-two-pass"]):
        res = runner.invoke(
            main,
            ["-i", str(input_video), "-o", str(tmp_path / "vod.srt"), "--transcribe-only", *extra_args],
        )
        assert res.exit_code == 0, res.output

    assert seen_two_pass == [None, True, False]




