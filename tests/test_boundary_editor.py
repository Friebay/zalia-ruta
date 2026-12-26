import importlib.util
import json
import struct
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# Import scripts/boundary_editor.py cleanly regardless of sys.path setup.
_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "boundary_editor.py"
_SPEC = importlib.util.spec_from_file_location("boundary_editor", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
be = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(be)


def _write_synthetic_wav(path: Path, sr: int = 16000, duration_s: float = 2.0) -> None:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), sig, sr)


def _make_test_bench(tmp_path: Path) -> Path:
    bench_dir = tmp_path / "benchmark"
    (bench_dir / "audio").mkdir(parents=True)
    (bench_dir / "references").mkdir(parents=True)
    (bench_dir / "hyp" / "paprika_ct2_fp16_acoustic").mkdir(parents=True)
    (bench_dir / "hyp" / "paprika_ct2_fp16_refined").mkdir(parents=True)

    _write_synthetic_wav(bench_dir / "audio" / "clip_a.wav", duration_s=2.0)
    _write_synthetic_wav(bench_dir / "audio" / "clip_b.wav", duration_s=1.5)

    (bench_dir / "references" / "clip_a.srt").write_text(
        "1\n00:00:00,100 --> 00:00:00,500\nlabas\n\n"
        "2\n00:00:00,600 --> 00:00:01,100\nrytas\n",
        encoding="utf-8",
    )
    (bench_dir / "references" / "clip_b.srt").write_text(
        "1\n00:00:00,200 --> 00:00:00,800\nviso\n",
        encoding="utf-8",
    )

    (bench_dir / "hyp" / "paprika_ct2_fp16_acoustic" / "clip_a.json").write_text(
        json.dumps([
            {"word": "labas", "start": 0.12, "end": 0.48, "score": 0.9},
            {"word": "rytas", "start": 0.62, "end": 1.05, "score": 0.85},
        ]),
        encoding="utf-8",
    )
    (bench_dir / "hyp" / "paprika_ct2_fp16_refined" / "clip_a.json").write_text(
        json.dumps([
            {"word": "labas", "start": 0.11, "end": 0.49, "score": 0.9},
            {"word": "rytas", "start": 0.61, "end": 1.08, "score": 0.85},
        ]),
        encoding="utf-8",
    )

    manifest = {
        "clips": [
            {"id": "clip_a", "category": "profanity", "timing_audited": False, "notes": "test clip a"},
            {"id": "clip_b", "category": "speech", "notes": "missing timing_audited defaults True"},
        ]
    }
    (bench_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bench_dir


def _start_server(bench_dir: Path, clip_ids=None):
    handler = be.make_handler(bench_dir, model="paprika_ct2_fp16", clip_ids=clip_ids)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _http_get(url: str, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _http_post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_spectrogram_and_waveform_generation(tmp_path: Path):
    wav = tmp_path / "tone.wav"
    _write_synthetic_wav(wav, sr=16000, duration_s=2.0)

    png = be.generate_spectrogram_png(wav)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IHDR" in png[:32]
    assert png.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
    ihdr_len = struct.unpack(">I", png[8:12])[0]
    assert ihdr_len == 13
    width, height = struct.unpack(">II", png[16:24])
    assert width > 50 and height > 50

    dur, peaks = be.compute_waveform_peaks(wav, num_buckets=200)
    assert abs(dur - 2.0) < 0.01
    assert len(peaks) == 200
    assert all(0.0 <= p <= 1.0 for p in peaks)
    assert max(peaks) > 0.3


def test_get_endpoints_and_filtering(tmp_path: Path):
    bench_dir = _make_test_bench(tmp_path)
    server, base_url = _start_server(bench_dir)
    try:
        status, headers, body = _http_get(f"{base_url}/")
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        assert b"Boundary Editor" in body

        status, _, body = _http_get(f"{base_url}/api/clips")
        assert status == 200
        clips_data = json.loads(body.decode("utf-8"))
        assert clips_data["model"] == "paprika_ct2_fp16"
        assert [c["id"] for c in clips_data["clips"]] == ["clip_a", "clip_b"]
        assert clips_data["clips"][0]["timing_audited"] is False
        assert clips_data["clips"][1]["timing_audited"] is True
        assert clips_data["clips"][0]["cue_count"] == 2

        _, _, body_un = _http_get(f"{base_url}/api/clips?filter=unaudited")
        assert [c["id"] for c in json.loads(body_un)["clips"]] == ["clip_a"]

        _, _, body_au = _http_get(f"{base_url}/api/clips?filter=audited")
        assert [c["id"] for c in json.loads(body_au)["clips"]] == ["clip_b"]

        status, _, body_clip = _http_get(f"{base_url}/api/clip/clip_a")
        assert status == 200
        clip_a = json.loads(body_clip.decode("utf-8"))
        assert abs(clip_a["duration_s"] - 2.0) < 0.01
        assert len(clip_a["peaks"]) > 0
        assert [c["text"] for c in clip_a["cues"]] == ["labas", "rytas"]
        assert len(clip_a["guides"]["acoustic_refined"]) == 2
        assert len(clip_a["guides"]["mms_refined"]) == 2

        # Audio full + Range 206
        status, hdrs, wav_full = _http_get(f"{base_url}/api/clip/clip_a/audio")
        assert status == 200
        assert hdrs.get("Accept-Ranges") == "bytes"
        assert len(wav_full) == (bench_dir / "audio" / "clip_a.wav").stat().st_size

        status, hdrs, wav_part = _http_get(
            f"{base_url}/api/clip/clip_a/audio", headers={"Range": "bytes=0-1023"}
        )
        assert status == 206
        assert len(wav_part) == 1024
        assert hdrs.get("Content-Range", "").startswith("bytes 0-1023/")
        assert wav_part == wav_full[:1024]

        # Spectrogram PNG
        status, hdrs, png = _http_get(f"{base_url}/api/clip/clip_a/spectrogram.png")
        assert status == 200
        assert hdrs.get("Content-Type") == "image/png"
        assert png.startswith(b"\x89PNG\r\n\x1a\n")

        # Unknown clip -> 404
        status, _, _ = _http_get(f"{base_url}/api/clip/does_not_exist")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_clips_subset_filter(tmp_path: Path):
    bench_dir = _make_test_bench(tmp_path)
    server, base_url = _start_server(bench_dir, clip_ids=["clip_b"])
    try:
        status, _, body = _http_get(f"{base_url}/api/clips")
        assert status == 200
        assert [c["id"] for c in json.loads(body)["clips"]] == ["clip_b"]

        status, _, _ = _http_get(f"{base_url}/api/clip/clip_a")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_save_valid_and_mark_audited(tmp_path: Path):
    bench_dir = _make_test_bench(tmp_path)
    srt_path = bench_dir / "references" / "clip_a.srt"
    manifest_path = bench_dir / "manifest.json"
    server, base_url = _start_server(bench_dir)
    try:
        # Draft save (mark_audited: false) keeps timing_audited false
        status, res = _http_post_json(
            f"{base_url}/api/clip/clip_a/save",
            {
                "cues": [
                    {"start": 0.12, "end": 0.48, "text": "labas"},
                    {"start": 0.62, "end": 1.05, "text": "rytas"},
                ],
                "mark_audited": False,
            },
        )
        assert status == 200
        assert res["ok"] is True
        assert res["cue_count"] == 2
        assert res["timing_audited"] is False

        raw_srt = srt_path.read_bytes()
        assert not raw_srt.startswith(b"\xef\xbb\xbf")  # no BOM
        assert "00:00:00,120 --> 00:00:00,480" in raw_srt.decode("utf-8")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["clips"][0]["timing_audited"] is False

        # Save & Mark Audited flips manifest.json to true
        status, res = _http_post_json(
            f"{base_url}/api/clip/clip_a/save",
            {
                "cues": [
                    {"start": 0.13, "end": 0.47, "text": "labas"},
                    {"start": 0.63, "end": 1.04, "text": "rytas"},
                ],
                "mark_audited": True,
            },
        )
        assert status == 200
        assert res["ok"] is True
        assert res["timing_audited"] is True
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["clips"][0]["timing_audited"] is True
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "bad_cues",
    [
        # Overlapping cues
        [
            {"start": 0.10, "end": 0.60, "text": "labas"},
            {"start": 0.50, "end": 1.00, "text": "rytas"},
        ],
        # Inverted start >= end
        [{"start": 0.80, "end": 0.50, "text": "labas"}],
        # Empty text
        [{"start": 0.10, "end": 0.50, "text": "   "}],
        # Exceeds clip duration (2.0s + 0.5s tolerance)
        [{"start": 0.10, "end": 3.50, "text": "labas"}],
    ],
)
def test_save_rejects_invalid_cues_leaving_original_untouched(tmp_path: Path, bad_cues):
    bench_dir = _make_test_bench(tmp_path)
    srt_path = bench_dir / "references" / "clip_a.srt"
    manifest_path = bench_dir / "manifest.json"
    orig_srt = srt_path.read_text(encoding="utf-8")
    orig_manifest = manifest_path.read_text(encoding="utf-8")

    server, base_url = _start_server(bench_dir)
    try:
        status, res = _http_post_json(
            f"{base_url}/api/clip/clip_a/save",
            {"cues": bad_cues, "mark_audited": True},
        )
        assert status == 400
        assert res["ok"] is False
        assert isinstance(res["errors"], list) and len(res["errors"]) >= 1
        assert srt_path.read_text(encoding="utf-8") == orig_srt
        assert manifest_path.read_text(encoding="utf-8") == orig_manifest
    finally:
        server.shutdown()
        server.server_close()
