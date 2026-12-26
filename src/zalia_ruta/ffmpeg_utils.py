import json
import shutil
import subprocess
from pathlib import Path


def _run_checked(cmd: list[str], tool_name: str = "ffmpeg") -> subprocess.CompletedProcess:
    """Runs an FFmpeg/ffprobe command and surfaces stderr on failure."""
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        err_detail = (res.stderr or res.stdout or "").strip()
        if len(err_detail) > 1200:
            err_detail = err_detail[-1200:]
        raise RuntimeError(
            f"{tool_name} failed (exit code {res.returncode}): {err_detail}"
        )
    return res


def probe_media(file_path: str | Path) -> dict:
    """Probes media file streams and format using ffprobe."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "stream=index,codec_name,codec_type,sample_rate,channels,bit_rate,duration",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json",
        str(file_path)
    ]
    res = _run_checked(cmd, tool_name="ffprobe")
    return json.loads(res.stdout)


def extract_audio_lossless(video_path: str | Path, output_wav_path: str | Path) -> Path:
    """
    Extracts the master audio stream to uncompressed 16-bit PCM WAV.
    This performs lossless decoding of the source audio stream (preserving full quality,
    original sample rate, and channels) so it can be edited sample-by-sample without recompression artifacts.
    """
    video_path = Path(video_path)
    output_wav_path = Path(output_wav_path)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-c:a", "pcm_s16le",
        str(output_wav_path)
    ]
    _run_checked(cmd, tool_name="ffmpeg")
    return output_wav_path


def extract_audio_for_asr(video_path: str | Path, output_wav_path: str | Path) -> Path:
    """
    Extracts audio resampled to 16 kHz mono 16-bit PCM WAV,
    the exact standard input format required by Whisper / ASR models.
    """
    video_path = Path(video_path)
    output_wav_path = Path(output_wav_path)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output_wav_path)
    ]
    _run_checked(cmd, tool_name="ffmpeg")
    return output_wav_path


def encode_audio_file(
    input_wav_path: str | Path,
    output_audio_path: str | Path,
    audio_bitrate: str = "320k",
) -> Path:
    """
    Encodes a WAV file to the codec appropriate for output_audio_path's extension
    (direct copy for .wav; FFmpeg transcode for .mp3/.m4a/.aac/.flac/.ogg/.opus).
    """
    input_wav_path = Path(input_wav_path)
    output_audio_path = Path(output_audio_path)
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)

    ext = output_audio_path.suffix.lower()
    if ext == ".wav":
        shutil.copyfile(input_wav_path, output_audio_path)
        return output_audio_path

    codec_map: dict[str, list[str]] = {
        ".mp3": ["-c:a", "libmp3lame", "-b:a", audio_bitrate],
        ".m4a": ["-c:a", "aac", "-b:a", audio_bitrate],
        ".aac": ["-c:a", "aac", "-b:a", audio_bitrate],
        ".flac": ["-c:a", "flac"],
        ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
        ".opus": ["-c:a", "libopus", "-b:a", "192k"],
    }
    codec_args = codec_map.get(ext, [])

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_wav_path),
        *codec_args,
        str(output_audio_path),
    ]
    _run_checked(cmd, tool_name="ffmpeg")
    return output_audio_path


def remux_video_with_audio_and_subtitles(
    video_path: str | Path,
    clean_audio_path: str | Path,
    output_video_path: str | Path,
    subtitles_path: str | Path | None = None,
    audio_bitrate: str = "320k",
) -> Path:
    """
    Combines the original lossless video stream (-c:v copy) with the cleaned audio
    and embeds the word-level subtitles using container-compatible codecs
    (mov_text for MP4/MOV/M4V, srt for MKV; skipped for containers like WebM).
    """
    video_path = Path(video_path)
    clean_audio_path = Path(clean_audio_path)
    output_video_path = Path(output_video_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    ext = output_video_path.suffix.lower()
    if ext == ".webm":
        audio_args = ["-c:a", "libopus", "-b:a", "192k"]
    else:
        audio_args = ["-c:a", "aac", "-b:a", audio_bitrate]

    sub_codec: str | None
    if subtitles_path is not None and Path(subtitles_path).exists():
        if ext in (".mp4", ".mov", ".m4v"):
            sub_codec = "mov_text"
        elif ext == ".mkv":
            sub_codec = "srt"
        else:
            sub_codec = None
    else:
        sub_codec = None

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-i", str(clean_audio_path),
    ]

    if sub_codec is not None:
        cmd.extend(["-i", str(subtitles_path)])
        cmd.extend([
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-map", "2:s:0",
            "-c:v", "copy",
            *audio_args,
            "-c:s", sub_codec,
            "-metadata:s:s:0", "language=lit",
            "-metadata:s:s:0", "title=Lietuviški subtitrai (Cenzūruota)",
        ])
    else:
        cmd.extend([
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            *audio_args,
        ])

    cmd.append(str(output_video_path))
    _run_checked(cmd, tool_name="ffmpeg")
    return output_video_path


