"""Local web-based word-boundary alignment editor for zalia-ruta benchmark clips.

Zero extra pip dependencies: Python stdlib (ThreadingHTTPServer, json, struct, zlib)
plus numpy, soundfile, and zalia_ruta.bench.{srt_io,validate}.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import threading
import webbrowser
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import soundfile as sf

from zalia_ruta.bench.srt_io import Cue, parse_srt, write_srt
from zalia_ruta.bench.validate import validate_cues

IO_LOCK = threading.Lock()
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Encodes an (H, W, 3) uint8 numpy array into PNG bytes using stdlib zlib/struct."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB array, got shape={rgb.shape}, dtype={rgb.dtype}")
    height, width, _ = rgb.shape
    raw_rows = np.concatenate(
        [np.zeros((height, 1), dtype=np.uint8), rgb.reshape(height, width * 3)],
        axis=1,
    )
    compressed = zlib.compress(raw_rows.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def build_magma_lut() -> np.ndarray:
    """Builds a 256x3 uint8 colormap LUT inspired by Magma."""
    stops = np.array(
        [
            [0.00, 11, 14, 20],     # #0b0e14 dark bg
            [0.18, 35, 17, 79],     # deep indigo
            [0.38, 102, 24, 114],   # purple-magenta
            [0.58, 182, 54, 121],   # crimson-rose
            [0.78, 241, 124, 62],   # amber-orange
            [0.92, 252, 198, 112],  # warm gold
            [1.00, 252, 253, 191],  # #fcfdbf pale yellow
        ],
        dtype=np.float32,
    )
    positions = stops[:, 0]
    lut = np.zeros((256, 3), dtype=np.uint8)
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    for ch in range(3):
        lut[:, ch] = np.clip(np.round(np.interp(xs, positions, stops[:, ch + 1])), 0, 255).astype(np.uint8)
    return lut


MAGMA_LUT = build_magma_lut()


def _read_mono_audio(wav_path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def generate_spectrogram_png(
    wav_path: Path,
    max_freq_hz: float = 5000.0,
    max_width: int = 2400,
) -> bytes:
    """Generates a 0–max_freq_hz log-magnitude STFT spectrogram PNG."""
    mono, sr = _read_mono_audio(wav_path)
    n_fft = 1024 if sr > 24000 else 512
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))

    hop = max(int(sr * 0.005), max(1, (mono.size - n_fft) // max(1, max_width)))
    window = np.hanning(n_fft).astype(np.float32)

    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    if frames.shape[0] == 0:
        frames = mono[:n_fft][None, :]

    spec = np.abs(np.fft.rfft(frames * window, axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    freq_mask = freqs <= max_freq_hz
    if not np.any(freq_mask):
        freq_mask[0] = True
    mag = spec[:, freq_mask].T  # (freq_bins, time_frames)

    db = 20.0 * np.log10(np.maximum(mag, 1e-7))
    ref_db = float(np.percentile(db, 99.5))
    if ref_db <= -139.0:
        norm = np.zeros_like(db, dtype=np.float32)
    else:
        floor_db = ref_db - 70.0
        norm = np.clip((db - floor_db) / 70.0, 0.0, 1.0).astype(np.float32)

    # Flip vertically so 0 Hz is at the bottom and max_freq_hz is at the top.
    idx = np.clip((norm[::-1, :] * 255.0).round(), 0, 255).astype(np.uint8)
    rgb = MAGMA_LUT[idx]
    return encode_png_rgb(rgb)


def compute_waveform_peaks(wav_path: Path, num_buckets: int = 2400) -> Tuple[float, List[float]]:
    """Returns (duration_s, normalized_peak_amplitudes)."""
    mono, sr = _read_mono_audio(wav_path)
    duration_s = float(mono.size / sr) if sr > 0 else 0.0
    if mono.size == 0:
        return 0.0, [0.0]

    buckets = min(max(1, num_buckets), mono.size)
    abs_mono = np.abs(mono)
    edges = np.linspace(0, mono.size, buckets + 1, dtype=np.int64)
    peaks: List[float] = []
    for i in range(buckets):
        start = int(edges[i])
        end = int(edges[i + 1])
        if end <= start:
            end = min(mono.size, start + 1)
        peaks.append(round(float(np.clip(abs_mono[start:end].max(), 0.0, 1.0)), 4))
    return round(duration_s, 4), peaks


def load_manifest(bench_dir: Path) -> Dict[str, Any]:
    manifest_path = bench_dir / "manifest.json"
    if not manifest_path.exists():
        return {"clips": []}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(bench_dir: Path, data: Dict[str, Any]) -> None:
    manifest_path = bench_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    manifest_path.write_text(text, encoding="utf-8")


def load_guide_tier(bench_dir: Path, system_id: str, clip_id: str) -> List[Dict[str, Any]]:
    hyp_path = bench_dir / "hyp" / system_id / f"{clip_id}.json"
    if not hyp_path.exists():
        return []
    try:
        data = json.loads(hyp_path.read_text(encoding="utf-8"))
        out: List[Dict[str, Any]] = []
        for d in data:
            out.append(
                {
                    "word": str(d.get("word", "")),
                    "start": round(float(d["start"]), 3),
                    "end": round(float(d["end"]), 3),
                }
            )
        return out
    except Exception:
        return []


def _get_audio_duration(wav_path: Path) -> Optional[float]:
    if not wav_path.exists():
        return None
    try:
        return float(sf.info(str(wav_path)).duration)
    except Exception:
        return None


def _count_srt_cues(srt_path: Path) -> int:
    if not srt_path.exists():
        return 0
    try:
        return len(parse_srt(srt_path.read_text(encoding="utf-8")))
    except Exception:
        return 0


def _parse_range_header(range_hdr: str, size: int) -> Optional[Tuple[int, int]]:
    if size <= 0 or not range_hdr.startswith("bytes="):
        return None
    spec = range_hdr[len("bytes=") :].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if start_s == "" and end_s == "":
            return None
        if start_s == "":
            suffix_len = int(end_s)
            if suffix_len <= 0:
                return None
            start = max(0, size - suffix_len)
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
    except ValueError:
        return None

    if start < 0 or start >= size or end < start:
        return None
    end = min(end, size - 1)
    return start, end


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>zalia-ruta Boundary Editor</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><rect width='16' height='16' rx='3' fill='%234f8cff'/><rect x='3' y='4' width='2' height='8' fill='%23fff'/><rect x='7' y='2' width='2' height='12' fill='%23fff'/><rect x='11' y='5' width='2' height='6' fill='%23fff'/></svg>" />
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131822;
    --panel-2: #1b2230;
    --border: #2a3346;
    --text: #e6ebf5;
    --muted: #8b97b0;
    --accent: #4f8cff;
    --accent-soft: rgba(79, 140, 255, 0.22);
    --green: #2ecc71;
    --amber: #f59e0b;
    --red: #ef4444;
    --guide: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: grid;
    grid-template-columns: 290px 1fr;
    overflow: hidden;
  }
  aside {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .sidebar-head {
    padding: 12px;
    border-bottom: 1px solid var(--border);
  }
  .sidebar-head h1 {
    font-size: 15px;
    margin: 0 0 6px 0;
    letter-spacing: 0.01em;
  }
  .stats {
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .filters {
    display: flex;
    gap: 4px;
    margin-bottom: 8px;
  }
  .btn, .filters button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    cursor: pointer;
    line-height: 1.2;
    white-space: nowrap;
  }
  .btn:hover, .filters button:hover {
    border-color: #3d4b66;
    background: #232c3d;
  }
  .btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .filters button.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .btn-primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
  }
  .btn-primary:hover { background: #3f7cf0; border-color: #3f7cf0; }
  .btn-green {
    background: #1b7443;
    border-color: #2ecc71;
    color: #fff;
    font-weight: 600;
  }
  .btn-green:hover { background: #218850; }
  .btn-danger {
    background: rgba(239, 68, 68, 0.14);
    border-color: rgba(239, 68, 68, 0.45);
    color: #fca5a5;
  }
  .btn-danger:hover { background: rgba(239, 68, 68, 0.25); }
  .search {
    width: 100%;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12px;
  }
  .clip-list {
    overflow-y: auto;
    flex: 1;
    padding: 6px;
  }
  .clip-row {
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 7px 8px;
    border-radius: 6px;
    cursor: pointer;
    border: 1px solid transparent;
    margin-bottom: 2px;
  }
  .clip-row:hover { background: var(--panel-2); }
  .clip-row.active {
    background: #1b2840;
    border-color: var(--accent);
  }
  .clip-row-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .clip-id {
    font-size: 12px;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .clip-sub {
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .badge {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 999px;
    font-weight: 600;
    flex-shrink: 0;
  }
  .b-audited { background: rgba(46, 204, 113, 0.16); color: var(--green); }
  .b-unaudited { background: rgba(245, 158, 11, 0.18); color: var(--amber); }

  main {
    display: flex;
    flex-direction: column;
    min-height: 0;
    padding: 12px 16px;
    gap: 9px;
    overflow-y: auto;
  }
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .title-block h2 {
    margin: 0;
    font-size: 18px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .tag {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    font-weight: 500;
  }
  .dirty-dot {
    font-size: 11px;
    color: var(--amber);
    font-weight: 600;
  }
  .row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .banner {
    padding: 7px 11px;
    border-radius: 6px;
    font-size: 12px;
    border: 1px solid var(--border);
    white-space: pre-wrap;
  }
  .banner-ok { background: rgba(46, 204, 113, 0.12); border-color: rgba(46, 204, 113, 0.45); color: #bbf7d0; }
  .banner-err { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.5); color: #fecaca; }
  .banner-info { background: rgba(79, 140, 255, 0.12); border-color: rgba(79, 140, 255, 0.4); color: #dbeafe; }
  .hidden { display: none !important; }

  .toolbar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .sep {
    width: 1px;
    height: 18px;
    background: var(--border);
    margin: 0 2px;
  }
  select.sel {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 12px;
  }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
    user-select: none;
  }
  .clock {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: var(--text);
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 3px 8px;
  }

  .canvas-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
    position: relative;
  }
  .canvas-stage {
    position: relative;
    width: 100%;
    overflow: hidden;
    border-radius: 5px;
    border: 1px solid #1f2736;
    background: #0b0e14;
  }
  canvas#editor {
    display: block;
    width: 100%;
    height: 424px;
    user-select: none;
    touch-action: none;
  }
  .inline-edit {
    position: absolute;
    z-index: 20;
    background: #0d1526;
    color: #fff;
    border: 2px solid var(--accent);
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 13px;
    font-weight: 600;
    outline: none;
    box-shadow: 0 6px 18px rgba(0,0,0,0.5);
  }
  .pan-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 7px;
    font-size: 11px;
    color: var(--muted);
  }
  .pan-track {
    position: relative;
    flex: 1;
    height: 14px;
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 4px;
    cursor: pointer;
    overflow: hidden;
  }
  .pan-thumb {
    position: absolute;
    top: 1px;
    bottom: 1px;
    background: rgba(79, 140, 255, 0.35);
    border: 1px solid var(--accent);
    border-radius: 3px;
    min-width: 18px;
  }

  .inspector {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .inspector input[type="text"], .inspector input[type="number"] {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 12px;
  }
  .inspector input[type="text"] { width: 170px; font-weight: 600; }
  .inspector input[type="number"] { width: 88px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  .shortcuts {
    font-size: 11px;
    color: var(--muted);
    line-height: 1.6;
  }
  kbd {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text);
    font-size: 10.5px;
  }
  .video-pane {
    border-top: 1px solid var(--border);
    background: #07090d;
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
  }
  .video-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 10px;
    font-size: 11px;
    color: var(--muted);
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .video-head button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10.5px;
    cursor: pointer;
  }
  .video-head button:hover { border-color: var(--accent); }
  #clipVideo {
    width: 100%;
    max-height: 360px;
    background: #000;
    display: block;
    object-fit: contain;
  }
  .video-pane.collapsed #clipVideo { display: none; }
</style>
</head>
<body>
<aside>
  <div class="sidebar-head">
    <h1>Boundary Editor</h1>
    <div class="stats" id="stats">Loading clips...</div>
    <div class="filters">
      <button data-filter="unaudited">Unaudited</button>
      <button data-filter="audited">Audited</button>
      <button class="active" data-filter="all">All</button>
    </div>
    <input class="search" id="search" placeholder="Search clip id..." />
    <select class="sel" id="sortSelect" style="width: 100%; margin-top: 6px;">
      <option value="manifest">Sort: Manifest order</option>
      <option value="words_asc">Sort: Words ↑ (least → most)</option>
      <option value="words_desc">Sort: Words ↓ (most → least)</option>
      <option value="dur_asc">Sort: Duration ↑ (shortest → longest)</option>
      <option value="dur_desc">Sort: Duration ↓ (longest → shortest)</option>
    </select>
  </div>
  <div class="clip-list" id="clipList"></div>
  <div class="video-pane hidden" id="videoPane">
    <div class="video-head">
      <span>Video Preview (synced, muted)</span>
      <button type="button" id="toggleVideoBtn">Hide</button>
    </div>
    <video id="clipVideo" muted playsinline preload="metadata"></video>
  </div>
</aside>

<main>
  <div class="topbar">
    <div class="title-block">
      <h2>
        <span id="clipTitle">-</span>
        <span class="tag" id="clipCategory">-</span>
        <span class="badge b-unaudited hidden" id="clipAuditBadge">-</span>
        <span class="dirty-dot hidden" id="dirtyDot">● Unsaved</span>
      </h2>
      <div class="stats" id="clipMeta">Select a clip to begin.</div>
    </div>
    <div class="row">
      <button class="btn" id="prevClipBtn">[ Prev</button>
      <button class="btn" id="nextClipBtn">Next ]</button>
      <button class="btn btn-primary" id="saveBtn">Save (Ctrl+S)</button>
      <button class="btn btn-green" id="saveAuditBtn">Save &amp; Mark Audited</button>
    </div>
  </div>

  <div class="banner hidden" id="banner"></div>

  <div class="toolbar">
    <div class="row">
      <button class="btn" id="playPlayheadBtn">▶ Play (Space)</button>
      <button class="btn" id="playWordBtn">▶ Word (W)</button>
      <button class="btn" id="playOnsetBtn">Onset (Q)</button>
      <button class="btn" id="playOffsetBtn">Offset (E)</button>
      <span class="sep"></span>
      <label class="chk"><input type="checkbox" id="showGuideChk" checked /> Guide</label>
      <select class="sel" id="guideSelect">
        <option value="acoustic_refined">Acoustic_Refined</option>
        <option value="mms_refined">MMS_Refined</option>
      </select>
      <button class="btn" id="snapGuideBtn">Snap (G)</button>
      <span class="sep"></span>
      <button class="btn" id="addCueBtn">+ Add</button>
      <button class="btn btn-danger" id="delCueBtn">Delete</button>
      <button class="btn" id="undoBtn" disabled>Undo</button>
      <button class="btn" id="redoBtn" disabled>Redo</button>
    </div>
    <div class="row">
      <button class="btn" id="zoomOutBtn">-</button>
      <button class="btn" id="zoomInBtn">+</button>
      <button class="btn" id="zoomFitBtn">Fit (0)</button>
      <span class="clock" id="zoomLabel">1.0x</span>
      <span class="clock" id="clockLabel">0.000s / 0.000s</span>
    </div>
  </div>

  <div class="canvas-card">
    <div class="canvas-stage" id="canvasStage">
      <canvas id="editor"></canvas>
      <input type="text" id="inlineEdit" class="inline-edit hidden" />
    </div>
    <div class="pan-wrap">
      <span id="viewRangeLabel">0.00s – 0.00s</span>
      <div class="pan-track" id="panTrack">
        <div class="pan-thumb" id="panThumb"></div>
      </div>
      <span id="modelLabel">model: -</span>
    </div>
  </div>

  <div class="inspector">
    <div class="row">
      <strong id="selIdxLabel">No word selected</strong>
      <label>Text: <input type="text" id="selText" disabled /></label>
      <label>Start: <input type="number" step="0.001" min="0" id="selStart" disabled /></label>
      <label>End: <input type="number" step="0.001" min="0" id="selEnd" disabled /></label>
      <span class="tag" id="selDur">-</span>
    </div>
    <div class="row" style="color: var(--muted);">
      Double-click word box to rename · Drag edges to trim · Drag body to nudge
    </div>
  </div>

  <div class="shortcuts">
    <kbd>Space</kbd> Play/Pause from playhead ·
    <kbd>W</kbd> Play word ·
    <kbd>Q</kbd> Onset [-200, +250]ms ·
    <kbd>E</kbd> Offset [-250, +200]ms ·
    <kbd>Tab</kbd>/<kbd>Shift+Tab</kbd> or <kbd>←</kbd>/<kbd>→</kbd> Select word ·
    <kbd>G</kbd> Snap to guide ·
    <kbd>Ctrl+Wheel</kbd>/<kbd>+</kbd>/<kbd>-</kbd> Zoom at cursor ·
    <kbd>Ctrl+Z</kbd>/<kbd>Ctrl+Y</kbd> Undo/Redo ·
    <kbd>Ctrl+S</kbd> Save ·
    <kbd>[</kbd>/<kbd>]</kbd> Prev/Next clip
  </div>
</main>

<script>
const MIN_CUE_DUR = 0.01;
const EDGE_PX = 8;

const LAYOUT = {
  rulerTop: 0,
  rulerH: 24,
  waveTop: 24,
  waveH: 82,
  specTop: 106,
  specH: 180,
  etalTop: 292,
  etalH: 64,
  guideTop: 362,
  guideH: 54,
  fullH: 424,
  collapsedH: 364,
};

const state = {
  model: "",
  clips: [],
  filtered: [],
  filter: "all",
  search: "",
  sort: "manifest",
  clipId: null,
  duration: 0,
  peaks: [],
  cues: [],
  guides: { acoustic_refined: [], mms_refined: [] },
  specImg: null,
  specLoaded: false,
  showGuide: true,
  guideTier: "acoustic_refined",
  selectedIdx: -1,
  viewStart: 0,
  viewEnd: 1,
  hoverTime: null,
  audioCtx: null,
  audioBufferCache: new Map(), // clipId -> AudioBuffer (LRU bounded to 20)
  audioBuffer: null,
  audioLoadPromise: null,
  playhead: 0,
  playback: null, // { src, gain, ctxStartTime, audioOffset, duration, endTime }
  playRequestId: 0,
  dirty: false,
  undoStacks: new Map(), // clipId -> array of serialized cues snapshots
  redoStacks: new Map(),
  drag: null,
  panDrag: null,
  inlineIdx: -1,
  bannerTimer: null,
  canvasW: 1000,
  canvasH: LAYOUT.fullH,
};

const els = {
  stats: document.getElementById("stats"),
  clipList: document.getElementById("clipList"),
  videoPane: document.getElementById("videoPane"),
  clipVideo: document.getElementById("clipVideo"),
  toggleVideoBtn: document.getElementById("toggleVideoBtn"),
  search: document.getElementById("search"),
  sortSelect: document.getElementById("sortSelect"),
  clipTitle: document.getElementById("clipTitle"),
  clipCategory: document.getElementById("clipCategory"),
  clipAuditBadge: document.getElementById("clipAuditBadge"),
  clipMeta: document.getElementById("clipMeta"),
  dirtyDot: document.getElementById("dirtyDot"),
  banner: document.getElementById("banner"),
  showGuideChk: document.getElementById("showGuideChk"),
  guideSelect: document.getElementById("guideSelect"),
  undoBtn: document.getElementById("undoBtn"),
  redoBtn: document.getElementById("redoBtn"),
  zoomLabel: document.getElementById("zoomLabel"),
  clockLabel: document.getElementById("clockLabel"),
  viewRangeLabel: document.getElementById("viewRangeLabel"),
  modelLabel: document.getElementById("modelLabel"),
  panTrack: document.getElementById("panTrack"),
  panThumb: document.getElementById("panThumb"),
  canvasStage: document.getElementById("canvasStage"),
  canvas: document.getElementById("editor"),
  inlineEdit: document.getElementById("inlineEdit"),
  selIdxLabel: document.getElementById("selIdxLabel"),
  selText: document.getElementById("selText"),
  selStart: document.getElementById("selStart"),
  selEnd: document.getElementById("selEnd"),
  selDur: document.getElementById("selDur"),
};

const ctx = els.canvas.getContext("2d");

function cloneCues(cues) {
  return cues.map(c => ({ start: c.start, end: c.end, text: c.text }));
}

function round3(x) {
  return Math.round(x * 1000) / 1000;
}

function showBanner(msg, kind = "info", autoHideMs = 4000) {
  if (state.bannerTimer) {
    clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  els.banner.textContent = msg;
  els.banner.className = `banner banner-${kind}`;
  if (autoHideMs > 0) {
    state.bannerTimer = setTimeout(() => {
      els.banner.classList.add("hidden");
    }, autoHideMs);
  }
}

function hideBanner() {
  if (state.bannerTimer) {
    clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  els.banner.classList.add("hidden");
}

function setDirty(flag) {
  state.dirty = flag;
  els.dirtyDot.classList.toggle("hidden", !flag);
}

function getUndoStack() {
  if (!state.undoStacks.has(state.clipId)) state.undoStacks.set(state.clipId, []);
  return state.undoStacks.get(state.clipId);
}

function getRedoStack() {
  if (!state.redoStacks.has(state.clipId)) state.redoStacks.set(state.clipId, []);
  return state.redoStacks.get(state.clipId);
}

function pushUndoSnapshot(snapshot = null) {
  if (!state.clipId) return;
  const u = getUndoStack();
  u.push(snapshot || cloneCues(state.cues));
  if (u.length > 200) u.shift();
  getRedoStack().length = 0;
  updateUndoButtons();
}

function updateUndoButtons() {
  els.undoBtn.disabled = !state.clipId || getUndoStack().length === 0;
  els.redoBtn.disabled = !state.clipId || getRedoStack().length === 0;
}

function doUndo() {
  if (!state.clipId) return;
  const u = getUndoStack();
  if (!u.length) return;
  getRedoStack().push(cloneCues(state.cues));
  state.cues = u.pop();
  state.selectedIdx = Math.min(state.selectedIdx, state.cues.length - 1);
  setDirty(true);
  updateUndoButtons();
  updateInspector();
  draw();
}

function doRedo() {
  if (!state.clipId) return;
  const r = getRedoStack();
  if (!r.length) return;
  getUndoStack().push(cloneCues(state.cues));
  state.cues = r.pop();
  state.selectedIdx = Math.min(state.selectedIdx, state.cues.length - 1);
  setDirty(true);
  updateUndoButtons();
  updateInspector();
  draw();
}

function resizeCanvas() {
  const rect = els.canvasStage.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = state.showGuide ? LAYOUT.fullH : LAYOUT.collapsedH;
  const dpr = window.devicePixelRatio || 1;
  state.canvasW = w;
  state.canvasH = h;
  els.canvas.style.height = `${h}px`;
  els.canvas.width = Math.floor(w * dpr);
  els.canvas.height = Math.floor(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function viewSpan() {
  return Math.max(0.05, state.viewEnd - state.viewStart);
}

function timeToX(t) {
  return ((t - state.viewStart) / viewSpan()) * state.canvasW;
}

function xToTime(x) {
  return state.viewStart + (x / Math.max(1, state.canvasW)) * viewSpan();
}

function clampView() {
  const d = Math.max(0.1, state.duration);
  let span = Math.min(d, Math.max(0.25, state.viewEnd - state.viewStart));
  let s = state.viewStart;
  if (s < 0) s = 0;
  if (s + span > d) s = Math.max(0, d - span);
  state.viewStart = s;
  state.viewEnd = Math.min(d, s + span);
  updateZoomPanUI();
}

function zoomAt(factor, anchorTime) {
  const d = Math.max(0.1, state.duration);
  const oldSpan = viewSpan();
  const newSpan = Math.min(d, Math.max(0.25, oldSpan * factor));
  const frac = (anchorTime - state.viewStart) / oldSpan;
  state.viewStart = anchorTime - frac * newSpan;
  state.viewEnd = state.viewStart + newSpan;
  clampView();
  draw();
}

function centerOnTime(t) {
  const span = viewSpan();
  if (t < state.viewStart + span * 0.12 || t > state.viewEnd - span * 0.12) {
    state.viewStart = t - span / 2;
    state.viewEnd = t + span / 2;
    clampView();
  }
}

function updateZoomPanUI() {
  const d = Math.max(0.1, state.duration);
  const span = viewSpan();
  const zoom = d / span;
  els.zoomLabel.textContent = `${zoom.toFixed(1)}x`;
  els.viewRangeLabel.textContent = `${state.viewStart.toFixed(2)}s – ${state.viewEnd.toFixed(2)}s`;
  const leftPct = (state.viewStart / d) * 100;
  const widthPct = Math.max(2, (span / d) * 100);
  els.panThumb.style.left = `${leftPct}%`;
  els.panThumb.style.width = `${widthPct}%`;
}

function cueBounds(idx) {
  const minS = idx > 0 ? state.cues[idx - 1].end : 0;
  const maxE = idx < state.cues.length - 1 ? state.cues[idx + 1].start : state.duration;
  return [minS, Math.max(minS + MIN_CUE_DUR, maxE)];
}

function activeGuide() {
  return state.guides[state.guideTier] || [];
}

function normalizeWord(s) {
  return (s || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "").trim();
}

function snapSelectedToGuide() {
  if (state.selectedIdx < 0 || state.selectedIdx >= state.cues.length) {
    showBanner("Select a word box first to snap to guide.", "info", 2500);
    return;
  }
  const guide = activeGuide();
  if (!guide.length) {
    showBanner(`No guide boxes available in ${state.guideTier}.`, "info", 2500);
    return;
  }
  const cue = state.cues[state.selectedIdx];
  const cueMid = (cue.start + cue.end) / 2;
  const cueNorm = normalizeWord(cue.text);

  // 1. Prefer exact normalized text match within +/- 0.5s midpoint
  let best = null;
  let bestDist = Infinity;
  if (cueNorm) {
    for (const g of guide) {
      if (normalizeWord(g.word) === cueNorm) {
        const gm = (g.start + g.end) / 2;
        const dist = Math.abs(gm - cueMid);
        if (dist <= 0.5 && dist < bestDist) {
          bestDist = dist;
          best = g;
        }
      }
    }
  }
  // 2. Fallback: greatest temporal overlap
  if (!best) {
    let bestOverlap = 0;
    for (const g of guide) {
      const ov = Math.min(cue.end, g.end) - Math.max(cue.start, g.start);
      if (ov > bestOverlap) {
        bestOverlap = ov;
        best = g;
      }
    }
  }
  // 3. Fallback: nearest midpoint
  if (!best) {
    for (const g of guide) {
      const gm = (g.start + g.end) / 2;
      const dist = Math.abs(gm - cueMid);
      if (dist < bestDist) {
        bestDist = dist;
        best = g;
      }
    }
  }
  if (!best) return;

  const [minS, maxE] = cueBounds(state.selectedIdx);
  let ns = Math.max(minS, Math.min(best.start, maxE - MIN_CUE_DUR));
  let ne = Math.min(maxE, Math.max(best.end, ns + MIN_CUE_DUR));
  ns = round3(ns);
  ne = round3(ne);

  if (Math.abs(ns - cue.start) < 0.001 && Math.abs(ne - cue.end) < 0.001) {
    showBanner(`'${cue.text}' already matches guide '${best.word}'.`, "info", 2000);
    return;
  }

  pushUndoSnapshot();
  cue.start = ns;
  cue.end = ne;
  setDirty(true);
  updateInspector();
  draw();
  showBanner(`Snapped '${cue.text}' → [${ns.toFixed(3)}, ${ne.toFixed(3)}] (guide: '${best.word}')`, "info", 2500);
}

function ensureAudioCtx() {
  if (!state.audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new AudioCtx();
  }
  return state.audioCtx;
}

async function loadAudioBuffer(clipId) {
  if (state.audioBufferCache.has(clipId)) {
    const cached = state.audioBufferCache.get(clipId);
    // Refresh LRU order
    state.audioBufferCache.delete(clipId);
    state.audioBufferCache.set(clipId, cached);
    if (state.clipId === clipId) state.audioBuffer = cached;
    return cached;
  }
  const resp = await fetch(`/api/clip/${encodeURIComponent(clipId)}/audio`);
  if (!resp.ok) {
    throw new Error(`Audio fetch failed (HTTP ${resp.status})`);
  }
  const raw = await resp.arrayBuffer();
  const ctx = ensureAudioCtx();
  const decoded = await ctx.decodeAudioData(raw);
  if (state.audioBufferCache.size >= 20) {
    const oldestKey = state.audioBufferCache.keys().next().value;
    if (oldestKey !== undefined) state.audioBufferCache.delete(oldestKey);
  }
  state.audioBufferCache.set(clipId, decoded);
  if (state.clipId === clipId) state.audioBuffer = decoded;
  return decoded;
}

function getPlayheadTime() {
  if (state.playback && state.audioCtx) {
    const elapsed = Math.max(0, state.audioCtx.currentTime - state.playback.ctxStartTime);
    return Math.min(state.playback.endTime, state.playback.audioOffset + elapsed);
  }
  return state.playhead;
}

function syncVideoToPlayhead(playing = false) {
  if (!state.hasVideo || !els.clipVideo) return;
  const v = els.clipVideo;
  if (els.videoPane.classList.contains("collapsed")) {
    if (!v.paused) { try { v.pause(); } catch (_) {} }
    return;
  }
  const target = Math.max(0, Math.min(state.duration || 0, state.playhead || 0));
  if (playing) {
    if (v.readyState >= 1 && Math.abs(v.currentTime - target) > 0.08) {
      try { v.currentTime = target; } catch (_) {}
    }
    if (v.paused) {
      v.play().catch(() => {});
    }
  } else {
    if (!v.paused) {
      try { v.pause(); } catch (_) {}
    }
    if (v.readyState >= 1 && Math.abs(v.currentTime - target) > 0.06) {
      try { v.currentTime = target; } catch (_) {}
    }
  }
}

if (els.toggleVideoBtn) {
  els.toggleVideoBtn.addEventListener("click", () => {
    const collapsed = els.videoPane.classList.toggle("collapsed");
    els.toggleVideoBtn.textContent = collapsed ? "Show" : "Hide";
    if (collapsed && els.clipVideo && !els.clipVideo.paused) {
      try { els.clipVideo.pause(); } catch (_) {}
    } else if (!collapsed) {
      syncVideoToPlayhead(Boolean(state.playback));
    }
  });
}

function stopPlayback(updatePlayhead = true) {
  state.playRequestId += 1;
  if (!state.playback) return;
  const pb = state.playback;
  if (updatePlayhead) {
    state.playhead = getPlayheadTime();
  }
  state.playback = null;
  pb.src.onended = null;
  try { pb.src.stop(); } catch (_) {}
  try { pb.src.disconnect(); } catch (_) {}
  try { pb.gain.disconnect(); } catch (_) {}
  syncVideoToPlayhead(false);
  draw();
}

async function playRange(start, end, returnToStart = false) {
  if (!state.clipId) return;
  stopPlayback(false);
  const reqId = ++state.playRequestId;
  const clipId = state.clipId;

  const ctx = ensureAudioCtx();
  if (ctx.state === "suspended") {
    try { await ctx.resume(); } catch (_) {}
  }

  let buf = state.audioBuffer;
  if (!buf && state.audioLoadPromise) {
    try {
      buf = await state.audioLoadPromise;
    } catch (err) {
      showBanner(`Audio decode failed: ${err.message || err}`, "err", 4000);
      return;
    }
  }
  if (!buf) {
    try {
      buf = await loadAudioBuffer(clipId);
    } catch (err) {
      showBanner(`Audio decode failed: ${err.message || err}`, "err", 4000);
      return;
    }
  }
  if (reqId !== state.playRequestId || state.clipId !== clipId) return;

  const s = Math.max(0, Math.min(buf.duration, start));
  const e = Math.max(s + 0.005, Math.min(buf.duration, end));
  const dur = e - s;
  if (dur <= 0) return;

  const src = ctx.createBufferSource();
  src.buffer = buf;
  const gain = ctx.createGain();

  const fade = Math.min(0.002, dur * 0.25);
  const now = ctx.currentTime + 0.005;
  gain.gain.setValueAtTime(0, now);
  gain.gain.linearRampToValueAtTime(1, now + fade);
  gain.gain.setValueAtTime(1, Math.max(now + fade, now + dur - fade));
  gain.gain.linearRampToValueAtTime(0, now + dur);

  src.connect(gain);
  gain.connect(ctx.destination);

  const pb = { src, gain, ctxStartTime: now, audioOffset: s, duration: dur, endTime: e };
  state.playback = pb;
  state.playhead = s;

  src.onended = () => {
    if (state.playback === pb) {
      state.playhead = returnToStart ? s : e;
      state.playback = null;
      try { pb.src.disconnect(); } catch (_) {}
      try { pb.gain.disconnect(); } catch (_) {}
      syncVideoToPlayhead(false);
      draw();
    }
  };

  src.start(now, s, dur);
  syncVideoToPlayhead(true);
  draw();
}

function playSelectedWord() {
  if (state.selectedIdx >= 0 && state.selectedIdx < state.cues.length) {
    const c = state.cues[state.selectedIdx];
    playRange(c.start, c.end);
  } else {
    playRange(state.playhead, state.duration);
  }
}

function toggleSpacePlay() {
  if (state.playback) {
    stopPlayback(false);
    return;
  }
  const from = state.playhead >= state.duration - 0.01 ? 0 : state.playhead;
  playRange(from, state.duration, true);
}

function playOnset() {
  if (state.selectedIdx < 0 || state.selectedIdx >= state.cues.length) return;
  const c = state.cues[state.selectedIdx];
  playRange(c.start - 0.2, c.start + 0.25);
}

function playOffset() {
  if (state.selectedIdx < 0 || state.selectedIdx >= state.cues.length) return;
  const c = state.cues[state.selectedIdx];
  playRange(c.end - 0.25, c.end + 0.2);
}

function selectCue(idx, scroll = true) {
  if (!state.cues.length) {
    state.selectedIdx = -1;
    updateInspector();
    draw();
    return;
  }
  state.selectedIdx = Math.max(0, Math.min(state.cues.length - 1, idx));
  if (scroll) {
    const c = state.cues[state.selectedIdx];
    centerOnTime((c.start + c.end) / 2);
  }
  updateInspector();
  draw();
}

function updateInspector() {
  const c = state.cues[state.selectedIdx];
  if (!c) {
    els.selIdxLabel.textContent = "No word selected";
    els.selText.value = "";
    els.selStart.value = "";
    els.selEnd.value = "";
    els.selDur.textContent = "-";
    els.selText.disabled = true;
    els.selStart.disabled = true;
    els.selEnd.disabled = true;
    return;
  }
  els.selIdxLabel.textContent = `Word #${state.selectedIdx + 1}/${state.cues.length}`;
  els.selText.disabled = false;
  els.selStart.disabled = false;
  els.selEnd.disabled = false;
  if (document.activeElement !== els.selText) els.selText.value = c.text;
  if (document.activeElement !== els.selStart) els.selStart.value = c.start.toFixed(3);
  if (document.activeElement !== els.selEnd) els.selEnd.value = c.end.toFixed(3);
  els.selDur.textContent = `${Math.round((c.end - c.start) * 1000)} ms`;
}

function addCue() {
  if (!state.clipId) return;
  let insertIdx = state.selectedIdx >= 0 ? state.selectedIdx + 1 : state.cues.length;
  let start = 0;
  let end = 0;

  if (state.cues.length === 0) {
    start = 0;
    end = Math.min(state.duration, 0.4);
  } else if (insertIdx === 0) {
    const gap = state.cues[0].start;
    if (gap >= 0.02) {
      start = Math.max(0, gap - 0.3);
      end = gap;
    }
  } else if (insertIdx < state.cues.length) {
    const prevEnd = state.cues[insertIdx - 1].end;
    const nextStart = state.cues[insertIdx].start;
    if (nextStart - prevEnd >= 0.02) {
      start = prevEnd;
      end = Math.min(nextStart, prevEnd + 0.35);
    } else {
      // Split previous cue in half if there's room
      const prev = state.cues[insertIdx - 1];
      if (prev.end - prev.start >= 0.06) {
        pushUndoSnapshot();
        const mid = round3((prev.start + prev.end) / 2);
        const origEnd = prev.end;
        prev.end = mid;
        state.cues.splice(insertIdx, 0, { start: mid, end: origEnd, text: "new" });
        setDirty(true);
        selectCue(insertIdx, true);
        openInlineEditor(insertIdx);
        return;
      }
      showBanner("No space next to selected word to insert a cue. Shrink a neighbor first.", "err", 4000);
      return;
    }
  } else {
    const prev = state.cues[state.cues.length - 1];
    if (state.duration - prev.end >= 0.02) {
      start = prev.end;
      end = Math.min(state.duration, prev.end + 0.35);
    } else if (prev.end - prev.start >= 0.06) {
      pushUndoSnapshot();
      const mid = round3((prev.start + prev.end) / 2);
      const origEnd = prev.end;
      prev.end = mid;
      state.cues.push({ start: mid, end: origEnd, text: "new" });
      setDirty(true);
      selectCue(state.cues.length - 1, true);
      openInlineEditor(state.cues.length - 1);
      return;
    } else {
      showBanner("No trailing space to insert a cue.", "err", 4000);
      return;
    }
  }

  pushUndoSnapshot();
  state.cues.splice(insertIdx, 0, { start: round3(start), end: round3(end), text: "new" });
  setDirty(true);
  selectCue(insertIdx, true);
  openInlineEditor(insertIdx);
}

function deleteSelectedCue() {
  if (state.selectedIdx < 0 || state.selectedIdx >= state.cues.length) return;
  pushUndoSnapshot();
  state.cues.splice(state.selectedIdx, 1);
  if (state.selectedIdx >= state.cues.length) state.selectedIdx = state.cues.length - 1;
  setDirty(true);
  updateInspector();
  draw();
}

function closeInlineEditor(commit) {
  if (state.inlineIdx < 0) return;
  const idx = state.inlineIdx;
  const val = els.inlineEdit.value.trim();
  state.inlineIdx = -1;
  els.inlineEdit.classList.add("hidden");
  if (commit && val && state.cues[idx] && state.cues[idx].text !== val) {
    pushUndoSnapshot();
    state.cues[idx].text = val;
    setDirty(true);
    updateInspector();
    draw();
  }
}

function openInlineEditor(idx) {
  if (idx < 0 || idx >= state.cues.length) return;
  const c = state.cues[idx];
  const x0 = timeToX(c.start);
  const x1 = timeToX(c.end);
  const left = Math.max(4, Math.min(state.canvasW - 140, x0));
  const width = Math.max(120, Math.min(260, x1 - x0 + 20));
  state.inlineIdx = idx;
  els.inlineEdit.value = c.text;
  els.inlineEdit.style.left = `${left}px`;
  els.inlineEdit.style.top = `${LAYOUT.etalTop + 14}px`;
  els.inlineEdit.style.width = `${width}px`;
  els.inlineEdit.classList.remove("hidden");
  els.inlineEdit.focus();
  els.inlineEdit.select();
}

function hitTestEtalonas(x, y) {
  if (y < LAYOUT.etalTop || y > LAYOUT.etalTop + LAYOUT.etalH) return null;
  // Prefer selected box on overlap edge proximity
  const order = [];
  if (state.selectedIdx >= 0 && state.selectedIdx < state.cues.length) order.push(state.selectedIdx);
  for (let i = 0; i < state.cues.length; i++) {
    if (i !== state.selectedIdx) order.push(i);
  }
  for (const i of order) {
    const c = state.cues[i];
    const x0 = timeToX(c.start);
    const x1 = timeToX(c.end);
    if (x1 < -EDGE_PX || x0 > state.canvasW + EDGE_PX) continue;
    const w = x1 - x0;
    const edgeTol = Math.min(EDGE_PX, Math.max(4, w * 0.28));
    if (Math.abs(x - x0) <= edgeTol) return { idx: i, mode: "left" };
    if (Math.abs(x - x1) <= edgeTol) return { idx: i, mode: "right" };
    if (x > x0 && x < x1) return { idx: i, mode: "move" };
  }
  return null;
}

function draw() {
  const W = state.canvasW;
  const H = state.canvasH;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b0e14";
  ctx.fillRect(0, 0, W, H);

  if (!state.clipId || state.duration <= 0) {
    ctx.fillStyle = "#8b97b0";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText("Select a clip from the left sidebar.", 20, 48);
    return;
  }

  if (!state.playback) {
    syncVideoToPlayhead(false);
  }

  const vs = state.viewStart;
  const ve = state.viewEnd;
  const span = viewSpan();

  // 1. Time Ruler
  ctx.fillStyle = "#111622";
  ctx.fillRect(0, LAYOUT.rulerTop, W, LAYOUT.rulerH);
  ctx.strokeStyle = "#263042";
  ctx.beginPath();
  ctx.moveTo(0, LAYOUT.rulerH);
  ctx.lineTo(W, LAYOUT.rulerH);
  ctx.stroke();

  const rawStep = span / Math.max(4, W / 110);
  const niceSteps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30];
  let step = niceSteps[niceSteps.length - 1];
  for (const s of niceSteps) {
    if (s >= rawStep) { step = s; break; }
  }
  const firstTick = Math.ceil(vs / step) * step;
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#94a3b8";
  for (let t = firstTick; t <= ve + 1e-6; t += step) {
    const x = Math.round(timeToX(t)) + 0.5;
    ctx.strokeStyle = "#263042";
    ctx.beginPath();
    ctx.moveTo(x, LAYOUT.rulerH - 7);
    ctx.lineTo(x, LAYOUT.rulerH);
    ctx.stroke();
    const label = step < 1 ? `${t.toFixed(2)}s` : `${t.toFixed(1)}s`;
    ctx.fillText(label, x + 3, 15);
  }

  // Selected word vertical highlight across waveform & spectrogram
  if (state.selectedIdx >= 0 && state.selectedIdx < state.cues.length) {
    const sc = state.cues[state.selectedIdx];
    const sx0 = timeToX(sc.start);
    const sx1 = timeToX(sc.end);
    ctx.fillStyle = "rgba(79, 140, 255, 0.10)";
    ctx.fillRect(sx0, LAYOUT.waveTop, Math.max(1, sx1 - sx0), LAYOUT.waveH);
  }

  // 2. Waveform lane
  const waveMid = LAYOUT.waveTop + LAYOUT.waveH / 2;
  ctx.strokeStyle = "#1d2534";
  ctx.beginPath();
  ctx.moveTo(0, waveMid);
  ctx.lineTo(W, waveMid);
  ctx.stroke();

  if (state.peaks && state.peaks.length) {
    const total = state.peaks.length;
    ctx.fillStyle = "#5b8def";
    for (let x = 0; x < W; x++) {
      const t0 = vs + (x / W) * span;
      const t1 = vs + ((x + 1) / W) * span;
      const i0 = Math.max(0, Math.floor((t0 / state.duration) * total));
      const i1 = Math.min(total - 1, Math.ceil((t1 / state.duration) * total));
      let pk = 0;
      for (let i = i0; i <= i1; i++) {
        if (state.peaks[i] > pk) pk = state.peaks[i];
      }
      const bh = Math.max(1, pk * (LAYOUT.waveH * 0.9));
      ctx.fillRect(x, waveMid - bh / 2, 1, bh);
    }
  }
  ctx.strokeStyle = "#243044";
  ctx.beginPath();
  ctx.moveTo(0, LAYOUT.specTop);
  ctx.lineTo(W, LAYOUT.specTop);
  ctx.stroke();

  // 3. Spectrogram lane (0-5 kHz)
  if (state.specLoaded && state.specImg && state.specImg.naturalWidth > 0) {
    const imgW = state.specImg.naturalWidth;
    const imgH = state.specImg.naturalHeight;
    const sx = (vs / state.duration) * imgW;
    const sw = Math.max(1, (span / state.duration) * imgW);
    ctx.drawImage(state.specImg, sx, 0, sw, imgH, 0, LAYOUT.specTop, W, LAYOUT.specH);
  } else {
    ctx.fillStyle = "#111622";
    ctx.fillRect(0, LAYOUT.specTop, W, LAYOUT.specH);
    ctx.fillStyle = "#8b97b0";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Loading spectrogram...", 14, LAYOUT.specTop + 26);
  }

  // Selected word boundary lines over spectrogram
  if (state.selectedIdx >= 0 && state.selectedIdx < state.cues.length) {
    const sc = state.cues[state.selectedIdx];
    ctx.strokeStyle = "rgba(79, 140, 255, 0.75)";
    ctx.lineWidth = 1.5;
    for (const edgeT of [sc.start, sc.end]) {
      const ex = timeToX(edgeT);
      if (ex >= 0 && ex <= W) {
        ctx.beginPath();
        ctx.moveTo(ex, LAYOUT.waveTop);
        ctx.lineTo(ex, LAYOUT.specTop + LAYOUT.specH);
        ctx.stroke();
      }
    }
    ctx.lineWidth = 1;
  }

  // Subtle freq labels on spectrogram
  ctx.fillStyle = "rgba(11, 14, 20, 0.65)";
  ctx.fillRect(4, LAYOUT.specTop + 4, 42, 16);
  ctx.fillRect(4, LAYOUT.specTop + LAYOUT.specH - 20, 32, 16);
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText("5 kHz", 8, LAYOUT.specTop + 15);
  ctx.fillText("0 Hz", 8, LAYOUT.specTop + LAYOUT.specH - 8);

  // 4. Etalonas editable lane
  ctx.fillStyle = "#101621";
  ctx.fillRect(0, LAYOUT.etalTop, W, LAYOUT.etalH);
  ctx.strokeStyle = "#243044";
  ctx.strokeRect(0, LAYOUT.etalTop + 0.5, W, LAYOUT.etalH - 1);

  ctx.font = "10px system-ui, sans-serif";
  ctx.fillStyle = "#64748b";
  ctx.fillText("ETALONAS", 6, LAYOUT.etalTop + 12);

  for (let i = 0; i < state.cues.length; i++) {
    const c = state.cues[i];
    if (c.end < vs || c.start > ve) continue;
    const x0 = timeToX(c.start);
    const x1 = timeToX(c.end);
    const bw = Math.max(2, x1 - x0);
    const isSel = i === state.selectedIdx;
    const by = LAYOUT.etalTop + 16;
    const bh = LAYOUT.etalH - 22;

    ctx.fillStyle = isSel ? "rgba(79, 140, 255, 0.34)" : "rgba(59, 130, 246, 0.16)";
    ctx.fillRect(x0, by, bw, bh);

    ctx.strokeStyle = isSel ? "#60a5fa" : "#3b5882";
    ctx.lineWidth = isSel ? 2 : 1;
    ctx.strokeRect(x0 + 0.5, by + 0.5, Math.max(1, bw - 1), bh - 1);

    // Grab handles on selected box
    if (isSel && bw >= 12) {
      ctx.fillStyle = "#93c5fd";
      ctx.fillRect(x0, by, 3, bh);
      ctx.fillRect(x1 - 3, by, 3, bh);
    }

    if (bw > 18) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0 + 3, by, bw - 6, bh);
      ctx.clip();
      ctx.fillStyle = isSel ? "#ffffff" : "#e2e8f0";
      ctx.font = isSel ? "600 13px system-ui, sans-serif" : "500 12px system-ui, sans-serif";
      ctx.fillText(c.text, x0 + 6, by + 26);
      ctx.restore();
    }
    ctx.lineWidth = 1;
  }

  // 5. Read-only guide lane
  if (state.showGuide) {
    ctx.fillStyle = "#0e131c";
    ctx.fillRect(0, LAYOUT.guideTop, W, LAYOUT.guideH);
    ctx.strokeStyle = "#202a3b";
    ctx.strokeRect(0, LAYOUT.guideTop + 0.5, W, LAYOUT.guideH - 1);

    const gLabel = state.guideTier === "acoustic_refined" ? "GUIDE: ACOUSTIC_REFINED (read-only)" : "GUIDE: MMS_REFINED (read-only)";
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillStyle = "#64748b";
    ctx.fillText(gLabel, 6, LAYOUT.guideTop + 12);

    const guide = activeGuide();
    for (const g of guide) {
      if (g.end < vs || g.start > ve) continue;
      const x0 = timeToX(g.start);
      const x1 = timeToX(g.end);
      const bw = Math.max(2, x1 - x0);
      const by = LAYOUT.guideTop + 16;
      const bh = LAYOUT.guideH - 22;

      ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
      ctx.fillRect(x0, by, bw, bh);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.setLineDash([3, 2]);
      ctx.strokeRect(x0 + 0.5, by + 0.5, Math.max(1, bw - 1), bh - 1);
      ctx.setLineDash([]);

      if (bw > 20) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 2, by, bw - 4, bh);
        ctx.clip();
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillText(g.word, x0 + 5, by + 20);
        ctx.restore();
      }
    }
  }

  // Hover hairline
  if (state.hoverTime !== null && state.hoverTime >= vs && state.hoverTime <= ve) {
    const hx = Math.round(timeToX(state.hoverTime)) + 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
    ctx.beginPath();
    ctx.moveTo(hx, LAYOUT.rulerH);
    ctx.lineTo(hx, H);
    ctx.stroke();
  }

  // Playhead
  const pt = getPlayheadTime();
  if (pt >= vs && pt <= ve) {
    const px = Math.round(timeToX(pt)) + 0.5;
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();
    ctx.lineWidth = 1;
  }
}

async function fetchClips() {
  const res = await fetch("/api/clips");
  if (!res.ok) {
    showBanner(`Failed to load clips (HTTP ${res.status})`, "err", 0);
    return;
  }
  const data = await res.json();
  state.model = data.model || "";
  state.clips = data.clips || [];
  els.modelLabel.textContent = `model: ${state.model}`;
  updateStats();
  applyFilters();
  if (state.filtered.length) {
    const first = state.filtered.find(c => !c.timing_audited) || state.filtered[0];
    await loadClip(first.id);
  } else {
    draw();
  }
}

function updateStats() {
  const total = state.clips.length;
  const audited = state.clips.filter(c => c.timing_audited).length;
  const unaudited = total - audited;
  els.stats.textContent = `${audited}/${total} audited · ${unaudited} unaudited`;
}

function applyFilters() {
  const q = state.search.trim().toLowerCase();
  state.filtered = state.clips.filter(c => {
    if (state.filter === "unaudited" && c.timing_audited) return false;
    if (state.filter === "audited" && !c.timing_audited) return false;
    if (q && !c.id.toLowerCase().includes(q)) return false;
    return true;
  });
  if (state.sort === "words_asc") {
    state.filtered.sort((a, b) => (a.cue_count || 0) - (b.cue_count || 0) || (a.duration_s || 0) - (b.duration_s || 0));
  } else if (state.sort === "words_desc") {
    state.filtered.sort((a, b) => (b.cue_count || 0) - (a.cue_count || 0) || (b.duration_s || 0) - (a.duration_s || 0));
  } else if (state.sort === "dur_asc") {
    state.filtered.sort((a, b) => (a.duration_s || 0) - (b.duration_s || 0));
  } else if (state.sort === "dur_desc") {
    state.filtered.sort((a, b) => (b.duration_s || 0) - (a.duration_s || 0));
  }
  renderClipList();
}

function renderClipList() {
  els.clipList.innerHTML = "";
  for (const c of state.filtered) {
    const row = document.createElement("div");
    row.className = "clip-row" + (c.id === state.clipId ? " active" : "");
    row.onclick = () => {
      if (state.dirty && !confirm("You have unsaved changes. Discard and switch clip?")) return;
      loadClip(c.id);
    };

    const top = document.createElement("div");
    top.className = "clip-row-top";
    const idEl = document.createElement("span");
    idEl.className = "clip-id";
    idEl.textContent = c.id;
    const badge = document.createElement("span");
    badge.className = "badge " + (c.timing_audited ? "b-audited" : "b-unaudited");
    badge.textContent = c.timing_audited ? "audited" : "unaudited";
    top.appendChild(idEl);
    top.appendChild(badge);

    const sub = document.createElement("div");
    sub.className = "clip-sub";
    sub.textContent = `${c.category || "-"} · ${Number(c.duration_s || 0).toFixed(2)}s · ${c.cue_count || 0}w`;

    row.appendChild(top);
    row.appendChild(sub);
    els.clipList.appendChild(row);
  }
}

async function loadClip(clipId) {
  closeInlineEditor(false);
  stopPlayback(false);
  state.playhead = 0;
  state.audioBuffer = null;
  hideBanner();

  const res = await fetch(`/api/clip/${encodeURIComponent(clipId)}`);
  if (!res.ok) {
    showBanner(`Failed to load clip '${clipId}' (HTTP ${res.status})`, "err", 0);
    return;
  }
  const data = await res.json();
  state.clipId = data.id;
  state.hasVideo = Boolean(data.has_video);
  if (state.hasVideo) {
    els.videoPane.classList.remove("hidden");
    els.clipVideo.src = `/api/clip/${encodeURIComponent(data.id)}/video`;
    els.clipVideo.load();
  } else {
    els.videoPane.classList.add("hidden");
    try { els.clipVideo.pause(); } catch (_) {}
    els.clipVideo.removeAttribute("src");
    els.clipVideo.load();
  }
  state.duration = Math.max(0.1, Number(data.duration_s || 0));
  state.peaks = data.peaks || [];
  state.cues = (data.cues || []).map(c => ({
    start: Number(c.start),
    end: Number(c.end),
    text: String(c.text),
  }));
  state.guides = data.guides || { acoustic_refined: [], mms_refined: [] };
  state.viewStart = 0;
  state.viewEnd = state.duration;
  state.selectedIdx = state.cues.length ? 0 : -1;
  setDirty(false);

  els.clipTitle.textContent = data.id;
  els.clipCategory.textContent = data.category || "-";
  els.clipAuditBadge.classList.remove("hidden");
  els.clipAuditBadge.className = "badge " + (data.timing_audited ? "b-audited" : "b-unaudited");
  els.clipAuditBadge.textContent = data.timing_audited ? "audited" : "unaudited";
  els.clipMeta.textContent = `${state.duration.toFixed(3)}s · ${state.cues.length} words · Acoustic guide: ${state.guides.acoustic_refined.length}w · MMS guide: ${state.guides.mms_refined.length}w`;

  state.audioLoadPromise = loadAudioBuffer(data.id).catch(err => {
    if (state.clipId === data.id) {
      showBanner(`Audio decode failed: ${err.message || err}`, "err", 4000);
    }
    return null;
  });

  state.specLoaded = false;
  const img = new Image();
  img.onload = () => {
    if (state.clipId === data.id) {
      state.specImg = img;
      state.specLoaded = true;
      draw();
    }
  };
  img.onerror = () => {
    if (state.clipId === data.id) {
      showBanner("Spectrogram failed to load.", "err", 4000);
    }
  };
  img.src = `/api/clip/${encodeURIComponent(data.id)}/spectrogram.png`;

  updateUndoButtons();
  updateZoomPanUI();
  updateInspector();
  renderClipList();
  const activeRow = els.clipList.querySelector(".clip-row.active");
  if (activeRow) activeRow.scrollIntoView({ block: "nearest" });
  draw();
}

async function saveClip(markAudited = false) {
  if (!state.clipId) return;
  closeInlineEditor(true);

  const payload = {
    cues: state.cues.map(c => ({
      start: round3(Number(c.start)),
      end: round3(Number(c.end)),
      text: String(c.text).trim(),
    })),
    mark_audited: Boolean(markAudited),
  };

  const res = await fetch(`/api/clip/${encodeURIComponent(state.clipId)}/save`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    const errs = (data.errors || [data.error || "Unknown error"]).join("\n• ");
    showBanner(`Save rejected (validation failed):\n• ${errs}`, "err", 0);
    return;
  }

  setDirty(false);
  const meta = state.clips.find(c => c.id === state.clipId);
  if (meta) {
    meta.timing_audited = Boolean(data.timing_audited);
    meta.cue_count = data.cue_count;
  }
  els.clipAuditBadge.className = "badge " + (data.timing_audited ? "b-audited" : "b-unaudited");
  els.clipAuditBadge.textContent = data.timing_audited ? "audited" : "unaudited";
  updateStats();
  applyFilters();
  showBanner(
    markAudited
      ? `Saved ${data.cue_count} cues and marked '${state.clipId}' as timing_audited = true.`
      : `Saved ${data.cue_count} cues to benchmark/references/${state.clipId}.srt.`,
    "ok",
    4000
  );
}

function stepClip(delta) {
  if (!state.filtered.length) return;
  const idx = state.filtered.findIndex(c => c.id === state.clipId);
  const nextIdx = Math.max(0, Math.min(state.filtered.length - 1, idx + delta));
  if (nextIdx === idx) return;
  if (state.dirty && !confirm("You have unsaved changes. Discard and switch clip?")) return;
  loadClip(state.filtered[nextIdx].id);
}

// Canvas mouse interactions
els.canvas.addEventListener("pointerdown", ev => {
  if (!state.clipId) return;
  closeInlineEditor(true);
  const rect = els.canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;

  const hit = hitTestEtalonas(x, y);
  if (hit) {
    els.canvas.setPointerCapture(ev.pointerId);
    const c = state.cues[hit.idx];
    state.selectedIdx = hit.idx;
    state.drag = {
      pointerId: ev.pointerId,
      idx: hit.idx,
      mode: hit.mode,
      startX: x,
      origStart: c.start,
      origEnd: c.end,
      snapshot: cloneCues(state.cues),
      changed: false,
    };
    updateInspector();
    draw();
    return;
  }

  // Click in ruler/waveform/spectrogram seeks playhead
  if (y < LAYOUT.etalTop) {
    const t = Math.max(0, Math.min(state.duration, xToTime(x)));
    stopPlayback(false);
    state.playhead = t;
    draw();
  }
});

els.canvas.addEventListener("pointermove", ev => {
  if (!state.clipId) return;
  const rect = els.canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  state.hoverTime = Math.max(0, Math.min(state.duration, xToTime(x)));

  if (state.drag) {
    const d = state.drag;
    const c = state.cues[d.idx];
    const dt = ((x - d.startX) / Math.max(1, state.canvasW)) * viewSpan();
    const [minS, maxE] = cueBounds(d.idx);
    const dur = d.origEnd - d.origStart;

    let ns = c.start;
    let ne = c.end;
    if (d.mode === "left") {
      ns = Math.max(minS, Math.min(d.origStart + dt, d.origEnd - MIN_CUE_DUR));
      ne = d.origEnd;
    } else if (d.mode === "right") {
      ns = d.origStart;
      ne = Math.min(maxE, Math.max(d.origEnd + dt, d.origStart + MIN_CUE_DUR));
    } else {
      ns = Math.max(minS, Math.min(d.origStart + dt, maxE - dur));
      ne = ns + dur;
    }
    ns = round3(ns);
    ne = round3(ne);
    if (ns !== c.start || ne !== c.end) {
      c.start = ns;
      c.end = ne;
      d.changed = true;
      setDirty(true);
      updateInspector();
    }
    draw();
    return;
  }

  const hit = hitTestEtalonas(x, y);
  if (hit) {
    els.canvas.style.cursor = hit.mode === "move" ? "grab" : "ew-resize";
  } else if (y < LAYOUT.etalTop) {
    els.canvas.style.cursor = "crosshair";
  } else {
    els.canvas.style.cursor = "default";
  }
  draw();
});

function finishDrag(ev) {
  if (!state.drag) return;
  if (state.drag.changed) {
    pushUndoSnapshot(state.drag.snapshot);
  }
  try { els.canvas.releasePointerCapture(ev.pointerId); } catch (_) {}
  state.drag = null;
}

els.canvas.addEventListener("pointerup", finishDrag);
els.canvas.addEventListener("pointercancel", finishDrag);
els.canvas.addEventListener("pointerleave", () => {
  state.hoverTime = null;
  if (!state.drag) draw();
});

els.canvas.addEventListener("dblclick", ev => {
  if (!state.clipId) return;
  const rect = els.canvas.getBoundingClientRect();
  const hit = hitTestEtalonas(ev.clientX - rect.left, ev.clientY - rect.top);
  if (hit) {
    state.selectedIdx = hit.idx;
    updateInspector();
    openInlineEditor(hit.idx);
  }
});

els.canvas.addEventListener("wheel", ev => {
  if (!state.clipId) return;
  const rect = els.canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  if (ev.ctrlKey || ev.metaKey) {
    ev.preventDefault();
    const anchor = xToTime(x);
    const factor = ev.deltaY > 0 ? 1.25 : 0.8;
    zoomAt(factor, anchor);
  } else if (viewSpan() < state.duration - 0.01) {
    ev.preventDefault();
    const delta = Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? ev.deltaX : ev.deltaY;
    const shift = (delta / 450) * viewSpan();
    state.viewStart += shift;
    state.viewEnd += shift;
    clampView();
    draw();
  }
}, { passive: false });

// Minimap pan track
els.panTrack.addEventListener("pointerdown", ev => {
  if (!state.clipId) return;
  const rect = els.panTrack.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const span = viewSpan();
  state.panDrag = { pointerId: ev.pointerId, rect };
  els.panTrack.setPointerCapture(ev.pointerId);
  state.viewStart = frac * state.duration - span / 2;
  state.viewEnd = state.viewStart + span;
  clampView();
  draw();
});
els.panTrack.addEventListener("pointermove", ev => {
  if (!state.panDrag) return;
  const rect = state.panDrag.rect;
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const span = viewSpan();
  state.viewStart = frac * state.duration - span / 2;
  state.viewEnd = state.viewStart + span;
  clampView();
  draw();
});
els.panTrack.addEventListener("pointerup", ev => {
  if (!state.panDrag) return;
  try { els.panTrack.releasePointerCapture(ev.pointerId); } catch (_) {}
  state.panDrag = null;
});

// Inline editor events
els.inlineEdit.addEventListener("keydown", ev => {
  if (ev.key === "Enter") { ev.preventDefault(); closeInlineEditor(true); }
  else if (ev.key === "Escape") { ev.preventDefault(); closeInlineEditor(false); }
});
els.inlineEdit.addEventListener("blur", () => closeInlineEditor(true));

// Inspector bindings
els.selText.addEventListener("change", () => {
  const c = state.cues[state.selectedIdx];
  const v = els.selText.value.trim();
  if (!c || !v || v === c.text) return;
  pushUndoSnapshot();
  c.text = v;
  setDirty(true);
  draw();
});
els.selStart.addEventListener("change", () => {
  const c = state.cues[state.selectedIdx];
  if (!c) return;
  const [minS] = cueBounds(state.selectedIdx);
  const v = round3(Math.max(minS, Math.min(parseFloat(els.selStart.value) || 0, c.end - MIN_CUE_DUR)));
  if (v === c.start) return;
  pushUndoSnapshot();
  c.start = v;
  setDirty(true);
  updateInspector();
  draw();
});
els.selEnd.addEventListener("change", () => {
  const c = state.cues[state.selectedIdx];
  if (!c) return;
  const [, maxE] = cueBounds(state.selectedIdx);
  const v = round3(Math.min(maxE, Math.max(parseFloat(els.selEnd.value) || c.end, c.start + MIN_CUE_DUR)));
  if (v === c.end) return;
  pushUndoSnapshot();
  c.end = v;
  setDirty(true);
  updateInspector();
  draw();
});

// Toolbar & sidebar bindings
document.querySelectorAll(".filters button").forEach(btn => {
  btn.onclick = () => {
    state.filter = btn.dataset.filter;
    document.querySelectorAll(".filters button").forEach(b => b.classList.toggle("active", b === btn));
    applyFilters();
  };
});
els.search.oninput = () => { state.search = els.search.value; applyFilters(); };
els.sortSelect.onchange = () => { state.sort = els.sortSelect.value; applyFilters(); };
els.showGuideChk.onchange = () => { state.showGuide = els.showGuideChk.checked; resizeCanvas(); };
els.guideSelect.onchange = () => { state.guideTier = els.guideSelect.value; draw(); };

document.getElementById("playPlayheadBtn").onclick = toggleSpacePlay;
document.getElementById("playWordBtn").onclick = playSelectedWord;
document.getElementById("playOnsetBtn").onclick = playOnset;
document.getElementById("playOffsetBtn").onclick = playOffset;
document.getElementById("snapGuideBtn").onclick = snapSelectedToGuide;
document.getElementById("addCueBtn").onclick = addCue;
document.getElementById("delCueBtn").onclick = deleteSelectedCue;
els.undoBtn.onclick = doUndo;
els.redoBtn.onclick = doRedo;
document.getElementById("zoomInBtn").onclick = () => {
  const anchor = state.selectedIdx >= 0 && state.cues[state.selectedIdx]
    ? (state.cues[state.selectedIdx].start + state.cues[state.selectedIdx].end) / 2
    : (state.viewStart + state.viewEnd) / 2;
  zoomAt(0.7, anchor);
};
document.getElementById("zoomOutBtn").onclick = () => {
  const anchor = state.selectedIdx >= 0 && state.cues[state.selectedIdx]
    ? (state.cues[state.selectedIdx].start + state.cues[state.selectedIdx].end) / 2
    : (state.viewStart + state.viewEnd) / 2;
  zoomAt(1.4, anchor);
};
document.getElementById("zoomFitBtn").onclick = () => {
  state.viewStart = 0;
  state.viewEnd = Math.max(0.1, state.duration);
  clampView();
  draw();
};
document.getElementById("prevClipBtn").onclick = () => stepClip(-1);
document.getElementById("nextClipBtn").onclick = () => stepClip(1);
document.getElementById("saveBtn").onclick = () => saveClip(false);
document.getElementById("saveAuditBtn").onclick = () => saveClip(true);

window.addEventListener("keydown", ev => {
  const tag = document.activeElement ? document.activeElement.tagName : "";
  const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
    ev.preventDefault();
    saveClip(false);
    return;
  }
  if (inInput) return;

  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
    ev.preventDefault();
    if (ev.shiftKey) doRedo(); else doUndo();
  } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
    ev.preventDefault();
    doRedo();
  } else if (ev.code === "Space") {
    ev.preventDefault();
    toggleSpacePlay();
  } else if (ev.key.toLowerCase() === "w") {
    ev.preventDefault();
    playSelectedWord();
  } else if (ev.key.toLowerCase() === "q") {
    ev.preventDefault();
    playOnset();
  } else if (ev.key.toLowerCase() === "e") {
    ev.preventDefault();
    playOffset();
  } else if (ev.key.toLowerCase() === "g") {
    ev.preventDefault();
    snapSelectedToGuide();
  } else if (ev.key === "Tab") {
    ev.preventDefault();
    selectCue(state.selectedIdx + (ev.shiftKey ? -1 : 1), true);
  } else if (ev.key === "ArrowRight") {
    ev.preventDefault();
    selectCue(state.selectedIdx + 1, true);
  } else if (ev.key === "ArrowLeft") {
    ev.preventDefault();
    selectCue(state.selectedIdx - 1, true);
  } else if (ev.key === "+" || ev.key === "=") {
    ev.preventDefault();
    document.getElementById("zoomInBtn").click();
  } else if (ev.key === "-" || ev.key === "_") {
    ev.preventDefault();
    document.getElementById("zoomOutBtn").click();
  } else if (ev.key === "0") {
    ev.preventDefault();
    document.getElementById("zoomFitBtn").click();
  } else if (ev.key === "[") {
    stepClip(-1);
  } else if (ev.key === "]") {
    stepClip(1);
  }
});

window.addEventListener("beforeunload", ev => {
  if (state.dirty) {
    ev.preventDefault();
    ev.returnValue = "";
  }
});

function tick() {
  if (state.clipId) {
    const t = getPlayheadTime();
    els.clockLabel.textContent = `${t.toFixed(3)}s / ${state.duration.toFixed(3)}s`;
    if (state.playback) draw();
  }
  requestAnimationFrame(tick);
}

new ResizeObserver(resizeCanvas).observe(els.canvasStage);
resizeCanvas();
fetchClips();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def make_handler(
    bench_dir: Path,
    model: str = "paprika_ct2_fp16",
    clip_ids: Optional[List[str]] = None,
):
    bench_dir = Path(bench_dir)
    audio_dir = bench_dir / "audio"
    ref_dir = bench_dir / "references"
    allowed_ids = set(clip_ids) if clip_ids else None

    spec_cache: Dict[Tuple[str, int], bytes] = {}
    peaks_cache: Dict[Tuple[str, int], Tuple[float, List[float]]] = {}
    cache_lock = threading.Lock()

    def _get_manifest_clips() -> List[Dict[str, Any]]:
        manifest = load_manifest(bench_dir)
        clips = manifest.get("clips", [])
        if allowed_ids is not None:
            clips = [c for c in clips if c.get("id") in allowed_ids]
        return clips

    def _find_clip(clip_id: str) -> Optional[Dict[str, Any]]:
        if not _SAFE_ID_RE.match(clip_id):
            return None
        for c in _get_manifest_clips():
            if c.get("id") == clip_id:
                return c
        return None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _resolve_video_path(self, entry: Dict[str, Any]) -> Optional[Path]:
            rel = entry.get("file")
            if not rel:
                return None
            for base in (bench_dir.parent, Path.cwd()):
                cand = (base / rel).resolve()
                if cand.is_file() and cand.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
                    return cand
            return None

        def _serve_file_range(self, file_path: Path, content_type: str) -> None:
            if not file_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = file_path.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                parsed_range = _parse_range_header(range_hdr, size)
                if parsed_range is None:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                start, end = parsed_range
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with file_path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with file_path.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def _serve_wav_range(self, wav_path: Path) -> None:
            self._serve_file_range(wav_path, "audio/wav")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            if path == "/":
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/clips":
                flt = (qs.get("filter", ["all"])[0] or "all").lower()
                items: List[Dict[str, Any]] = []
                with IO_LOCK:
                    clips = _get_manifest_clips()
                for c in clips:
                    cid = c.get("id", "")
                    timing_audited = bool(c.get("timing_audited", True))
                    if flt == "unaudited" and timing_audited:
                        continue
                    if flt == "audited" and not timing_audited:
                        continue
                    dur = _get_audio_duration(audio_dir / f"{cid}.wav")
                    items.append(
                        {
                            "id": cid,
                            "category": c.get("category", ""),
                            "timing_audited": timing_audited,
                            "duration_s": round(dur, 4) if dur is not None else 0.0,
                            "cue_count": _count_srt_cues(ref_dir / f"{cid}.srt"),
                            "notes": c.get("notes", ""),
                        }
                    )
                self._send_json({"clips": items, "model": model})
                return

            if path.startswith("/api/clip/"):
                rest = path[len("/api/clip/") :]
                parts = rest.split("/", 1)
                clip_id = parts[0]
                sub = parts[1] if len(parts) > 1 else ""

                with IO_LOCK:
                    entry = _find_clip(clip_id)
                if entry is None:
                    self._send_json({"error": f"Unknown clip '{clip_id}'"}, status=404)
                    return

                wav_path = audio_dir / f"{clip_id}.wav"
                srt_path = ref_dir / f"{clip_id}.srt"

                if sub == "":
                    cues: List[Dict[str, Any]] = []
                    if srt_path.exists():
                        for cue in parse_srt(srt_path.read_text(encoding="utf-8")):
                            cues.append(
                                {
                                    "index": cue.index,
                                    "start": round(cue.start, 3),
                                    "end": round(cue.end, 3),
                                    "text": cue.text,
                                }
                            )

                    duration_s = 0.0
                    peaks: List[float] = []
                    if wav_path.exists():
                        key = (clip_id, wav_path.stat().st_mtime_ns)
                        with cache_lock:
                            cached = peaks_cache.get(key)
                        if cached is None:
                            cached = compute_waveform_peaks(wav_path)
                            with cache_lock:
                                peaks_cache[key] = cached
                        duration_s, peaks = cached

                    video_path = self._resolve_video_path(entry)
                    self._send_json(
                        {
                            "id": clip_id,
                            "category": entry.get("category", ""),
                            "timing_audited": bool(entry.get("timing_audited", True)),
                            "notes": entry.get("notes", ""),
                            "has_video": video_path is not None,
                            "duration_s": duration_s,
                            "peaks": peaks,
                            "cues": cues,
                            "guides": {
                                "acoustic_refined": load_guide_tier(bench_dir, f"{model}_acoustic", clip_id),
                                "mms_refined": load_guide_tier(bench_dir, f"{model}_refined", clip_id),
                            },
                        }
                    )
                    return

                if sub == "audio":
                    self._serve_wav_range(wav_path)
                    return

                if sub == "video":
                    video_path = self._resolve_video_path(entry)
                    if video_path is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    mime_map = {
                        ".mp4": "video/mp4",
                        ".webm": "video/webm",
                        ".mov": "video/quicktime",
                        ".mkv": "video/x-matroska",
                    }
                    self._serve_file_range(video_path, mime_map.get(video_path.suffix.lower(), "video/mp4"))
                    return

                if sub == "spectrogram.png":
                    if not wav_path.exists():
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    key = (clip_id, wav_path.stat().st_mtime_ns)
                    with cache_lock:
                        png_bytes = spec_cache.get(key)
                    if png_bytes is None:
                        png_bytes = generate_spectrogram_png(wav_path)
                        with cache_lock:
                            spec_cache[key] = png_bytes
                    self._send_bytes(png_bytes, "image/png")
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if not path.startswith("/api/clip/") or not path.endswith("/save"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            clip_id = path[len("/api/clip/") : -len("/save")]
            if "/" in clip_id:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            with IO_LOCK:
                entry = _find_clip(clip_id)
            if entry is None:
                self._send_json({"ok": False, "errors": [f"Unknown clip '{clip_id}'"]}, status=404)
                return

            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json({"ok": False, "errors": [f"Invalid JSON payload: {exc}"]}, status=400)
                return

            raw_cues = body.get("cues")
            if not isinstance(raw_cues, list):
                self._send_json({"ok": False, "errors": ["Payload must contain a 'cues' list."]}, status=400)
                return

            cues: List[Cue] = []
            parse_errors: List[str] = []
            for idx, item in enumerate(raw_cues, start=1):
                if not isinstance(item, dict):
                    parse_errors.append(f"Cue #{idx}: expected object.")
                    continue
                try:
                    start = round(float(item["start"]), 3)
                    end = round(float(item["end"]), 3)
                except Exception:
                    parse_errors.append(f"Cue #{idx}: invalid start/end timestamps.")
                    continue
                text = str(item.get("text", "")).strip()
                cues.append(Cue(index=idx, start=start, end=end, text=text))

            if parse_errors:
                self._send_json({"ok": False, "errors": parse_errors}, status=400)
                return

            wav_path = audio_dir / f"{clip_id}.wav"
            srt_path = ref_dir / f"{clip_id}.srt"
            max_duration = _get_audio_duration(wav_path)
            errors = validate_cues(cues, max_duration=max_duration)
            if errors:
                self._send_json({"ok": False, "errors": errors}, status=400)
                return

            mark_audited = bool(body.get("mark_audited", False))
            with IO_LOCK:
                write_srt(cues, srt_path)
                manifest = load_manifest(bench_dir)
                current_audited = bool(entry.get("timing_audited", True))
                for c in manifest.get("clips", []):
                    if c.get("id") == clip_id:
                        if mark_audited:
                            c["timing_audited"] = True
                            current_audited = True
                            save_manifest(bench_dir, manifest)
                        else:
                            current_audited = bool(c.get("timing_audited", True))
                        break

            self._send_json(
                {
                    "ok": True,
                    "cue_count": len(cues),
                    "timing_audited": current_audited,
                },
                status=200,
            )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local web-based word-boundary alignment editor for zalia-ruta benchmark clips."
    )
    parser.add_argument("--clips", nargs="+", default=None, help="Optional subset of clip IDs to display.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP server port (default: 8765).")
    parser.add_argument("--bench-dir", type=Path, default=Path("benchmark"), help="Path to benchmark directory.")
    parser.add_argument("--model", type=str, default="paprika_ct2_fp16", help="Hypothesis model prefix for guide tiers.")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    args = parser.parse_args()

    handler = make_handler(args.bench_dir, model=args.model, clip_ids=args.clips)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving zalia-ruta boundary editor at {url} (Ctrl+C to stop)")
    print(f"  bench-dir: {args.bench_dir.resolve()} | model: {args.model}")
    if args.clips:
        print(f"  clips filter: {', '.join(args.clips)}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
