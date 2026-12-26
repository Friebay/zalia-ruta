from pathlib import Path
from types import SimpleNamespace

import pytest

from zalia_ruta import ffmpeg_utils


def test_run_checked_surfaces_stderr_on_failure(monkeypatch):
    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="boom: invalid codec")

    monkeypatch.setattr(ffmpeg_utils.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="ffmpeg failed \\(exit code 1\\): boom: invalid codec"):
        ffmpeg_utils._run_checked(["ffmpeg", "-version"], tool_name="ffmpeg")


@pytest.mark.parametrize(
    "ext,expected_audio,expected_sub",
    [
        (".mp4", "aac", "mov_text"),
        (".mkv", "aac", "srt"),
        (".webm", "libopus", None),
    ],
)
def test_remux_video_container_codecs(tmp_path: Path, monkeypatch, ext: str, expected_audio: str, expected_sub):
    video = tmp_path / f"in{ext}"
    audio = tmp_path / "clean.wav"
    subs = tmp_path / "subs.srt"
    out = tmp_path / f"out{ext}"
    video.write_bytes(b"v")
    audio.write_bytes(b"a")
    subs.write_text("1\n00:00:00,000 --> 00:00:00,500\nlabas\n", encoding="utf-8")

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg_utils.subprocess, "run", fake_run)

    ffmpeg_utils.remux_video_with_audio_and_subtitles(video, audio, out, subtitles_path=subs)
    cmd = captured["cmd"]
    assert cmd[cmd.index("-c:a") + 1] == expected_audio
    if expected_sub is None:
        assert "-c:s" not in cmd
        assert str(subs) not in cmd
    else:
        assert cmd[cmd.index("-c:s") + 1] == expected_sub
        assert str(subs) in cmd


def test_encode_audio_file_wav_copy_and_ffmpeg_codecs(tmp_path: Path, monkeypatch):
    in_wav = tmp_path / "clean.wav"
    in_wav.write_bytes(b"WAVBYTES")

    # .wav copies directly without invoking ffmpeg
    out_wav = tmp_path / "sub" / "out.wav"
    called = []
    monkeypatch.setattr(
        ffmpeg_utils.subprocess,
        "run",
        lambda cmd, **kwargs: (called.append(cmd), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
    )

    ffmpeg_utils.encode_audio_file(in_wav, out_wav)
    assert out_wav.read_bytes() == b"WAVBYTES"
    assert called == []

    # Compressed extensions invoke ffmpeg with expected codecs
    for ext, codec in [(".mp3", "libmp3lame"), (".m4a", "aac"), (".flac", "flac")]:
        out_audio = tmp_path / f"out{ext}"
        called.clear()
        ffmpeg_utils.encode_audio_file(in_wav, out_audio)
        assert len(called) == 1
        cmd = called[0]
        assert cmd[cmd.index("-c:a") + 1] == codec
        assert str(out_audio) == cmd[-1]
