#!/usr/bin/env python3
"""
Long-form podcast and livestream VOD miner for Lithuanian ASR & profanity benchmark expansion.

Pipeline per source:
1. Download audio-only stream (`yt-dlp -f bestaudio`) and extract 16 kHz mono WAV.
2. Transcribe via resumable chunked ASR (`paprika_ct2_fp16` + optional secondary model or JSON).
3. Mine ~15s-42s pause-aligned windows (`find_pause_cut_points`) into Bucket A (Disagreement /
   Blind-spot), Bucket B (Confirmed Profane), and Bucket C (Clean Conversational Control).
4. Export paired `<clip_id>.wav`, `<clip_id>.draft.srt`, and `<clip_id>.mp4` into
   `incoming_podcasts/review/` for human Subtitle Edit verification.
"""

from __future__ import annotations

import argparse
import bisect
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf
import torch

# Ensure UTF-8 console output on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from zalia_ruta.asr import LithuanianASR, WordTimestamp
from zalia_ruta.bench.draft import create_disagreement_draft, write_draft_file
from zalia_ruta.bench.systems import (
    KNOWN_MODELS,
    BenchmarkRunner,
    deserialize_words,
    serialize_words,
)
from zalia_ruta.chunker import chunk_audio_file
from zalia_ruta.ffmpeg_utils import extract_audio_for_asr
from zalia_ruta.highlights import find_pause_cut_points
from zalia_ruta.postprocess import UNAMBIGUOUS_SPLIT_BIGRAMS, postprocess_words
from zalia_ruta.profanity import ProfanityDetector, clean_token


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    url: str
    prefix: str
    title: str
    max_clips: int
    target_profane: int
    target_clean: int
    filter_english_npc: bool = False


# Locked Phase 2A long-form podcast / comedy / gaming VOD sources (~16.5h total)
SOURCES: Dict[str, SourceSpec] = {
    "osrs_twitch_2918578451": SourceSpec(
        source_id="osrs_twitch_2918578451",
        url="https://www.twitch.tv/videos/2918578451",
        prefix="osrs_twitch",
        title="taupau and osrs bondo (Twitch VOD 2918578451)",
        max_clips=10,
        target_profane=5,
        target_clean=5,
        filter_english_npc=False,
    ),
    "vitaziba_piktateta": SourceSpec(
        source_id="vitaziba_piktateta",
        url="https://www.youtube.com/watch?v=Wj76geqgd-M",
        prefix="vitaziba",
        title="VITA ZIBA STAND-UP : PIKTA TETA (2025)",
        max_clips=10,
        target_profane=5,
        target_clean=5,
        filter_english_npc=False,
    ),
    "etasofija_zaidimai3": SourceSpec(
        source_id="etasofija_zaidimai3",
        url="https://www.youtube.com/watch?v=968Q8sc34zw",
        prefix="etasofija",
        title="EtaSofija - Vertinam zaidimus 3",
        max_clips=10,
        target_profane=5,
        target_clean=5,
        filter_english_npc=False,
    ),
    "pvs_roast_stonkus": SourceSpec(
        source_id="pvs_roast_stonkus",
        url="https://www.youtube.com/watch?v=26i_yTd7hBY",
        prefix="pvs_stonkus",
        title="PVS Roast of Mantas Stonkus",
        max_clips=8,
        target_profane=4,
        target_clean=4,
        filter_english_npc=False,
    ),
    "veltiepatys_265": SourceSpec(
        source_id="veltiepatys_265",
        url="https://www.youtube.com/watch?v=mXuStC8s0C8",
        prefix="veltiepatys265",
        title="Vel Tie Patys #265",
        max_clips=6,
        target_profane=3,
        target_clean=3,
        filter_english_npc=False,
    ),
    "matulis_gtav": SourceSpec(
        source_id="matulis_gtav",
        url="https://www.youtube.com/watch?v=xl5D8R3p7LU",
        prefix="matulis_gtav",
        title="MATULIS ZAIDZIA - GTA V PLATINA DONE",
        max_clips=6,
        target_profane=3,
        target_clean=3,
        filter_english_npc=True,
    ),
}

BLIND_SPOT_EXACT = frozenset({"ple", "fak", "fakas", "fakai"})

BLIND_SPOT_STEMS: Tuple[str, ...] = (
    "plet",
    "pleit",
    "plem",
    "plemb",
    "pleb",
    "naku",
    "urva",
    "urvos",
    "lemba",
    "bleba",
    "blebek",
    "blesiai",
    "bizd",
    "faking",
    "fakin",
    "vatafak",
    "tafak",
    "achuj",
    "achu",
    "suck",
    "bitch",
    "shit",
    "fuck",
    "bybi",
    "byby",
    "byben",
    "kurvai",
    "kurvas",
)

EMBEDDED_PROFANE_SUBSTRS: Tuple[str, ...] = (
    "kurva",
    "kurvo",
    "kurvu",
    "nachui",
    "nahui",
    "pizd",
    "pyzd",
    "bliat",
    "ciulbyb",
)

BORDERLINE_SPLIT_BIGRAMS = set(UNAMBIGUOUS_SPLIT_BIGRAMS.keys()) | {
    ("na", "kur"),
    ("kur", "vos"),
}

CLEAN_LOOKALIKE_SUBSTRS: Tuple[str, ...] = (
    "nac",
    "poch",
    "zach",
    "fak",
    "suk",
    "blef",
    "dubl",
    "tabl",
    "kruv",
    "kur",
    "pab",
    "susn",
    "blizg",
    "blond",
    "blyn",
    "pask",
)

ENGLISH_NPC_STOPWORDS = frozenset(
    {
        "the",
        "you",
        "what",
        "this",
        "that",
        "with",
        "your",
        "have",
        "know",
        "right",
        "going",
        "dont",
        "yeah",
    }
)


@dataclass
class CandidateWindow:
    source_id: str
    bucket: str  # "A", "B", or "C"
    start_sec: float
    end_sec: float
    duration_sec: float
    total_words: int
    words_per_sec: float
    max_internal_gap_s: float
    primary_profanity_count: int
    secondary_profanity_count: int
    profane_words: List[str]
    secondary_profane_words: List[str]
    blind_spot_hits: List[str]
    lookalike_hits: List[str]
    disagreement_reasons: List[str]
    priority_score: float
    preview_text: str


def model_tag_from_arg(model_arg: str) -> str:
    """Derives a safe filesystem-friendly tag from a model alias, path, or HF ID."""
    if model_arg in KNOWN_MODELS:
        return model_arg
    p = Path(model_arg)
    if p.suffix.lower() == ".json":
        return p.stem
    name = p.name if p.exists() or "/" in model_arg or "\\" in model_arg else model_arg
    sanitized = re.sub(r"[^a-zA-Z0-9_]+", "_", name.lower()).strip("_")
    return sanitized or "model"


def format_hhmmss_ms(seconds: float) -> str:
    """Formats seconds into HH:MM:SS.mmm for yt-dlp section downloads."""
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def find_existing_raw_audio(raw_dir: Path, source_id: str) -> Optional[Path]:
    """Finds a completed raw audio download matching `<source_id>.*`."""
    if not raw_dir.exists():
        return None
    for p in sorted(raw_dir.glob(f"{source_id}.*")):
        if not p.is_file():
            continue
        if p.name.endswith((".part", ".ytdl", ".tmp")):
            continue
        if p.stat().st_size > 0:
            return p
    return None


def download_source_audio(
    spec: SourceSpec,
    base_dir: Path,
    force: bool = False,
) -> Path:
    """Downloads audio-only stream via yt-dlp (`-f bestaudio`) and extracts 16 kHz mono WAV."""
    raw_dir = base_dir / "raw_audio"
    wav_dir = base_dir / "wav_16k"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    wav_path = wav_dir / f"{spec.source_id}.wav"
    if wav_path.exists() and wav_path.stat().st_size > 0 and not force:
        print(f"[{spec.source_id}] 16 kHz WAV already ready: {wav_path}")
        return wav_path

    raw_audio = find_existing_raw_audio(raw_dir, spec.source_id)
    if raw_audio is None or force:
        if force:
            for stale in raw_dir.glob(f"{spec.source_id}.*"):
                stale.unlink(missing_ok=True)
        out_tpl = str(raw_dir / f"{spec.source_id}.%(ext)s")
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "-o",
            out_tpl,
            spec.url,
        ]
        print(f"[{spec.source_id}] Downloading bestaudio from {spec.url} ...")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"yt-dlp failed for {spec.source_id} ({spec.url}) with exit code {res.returncode}"
            )
        raw_audio = find_existing_raw_audio(raw_dir, spec.source_id)
        if raw_audio is None:
            raise FileNotFoundError(
                f"Download appeared to finish but no raw audio file was found in {raw_dir}"
            )

    print(f"[{spec.source_id}] Extracting 16 kHz mono WAV -> {wav_path} ...")
    extract_audio_for_asr(raw_audio, wav_path)
    return wav_path


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def load_words_from_json(json_path: Path) -> List[WordTimestamp]:
    """Loads serialized word timestamps from either a miner JSON or a benchmark hyp list JSON."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return deserialize_words(data)
    if isinstance(data, dict) and isinstance(data.get("words"), list):
        return deserialize_words(data["words"])
    raise ValueError(f"Unsupported transcript JSON structure in {json_path}")


def transcribe_source_resumable(
    spec: SourceSpec,
    wav_path: Path,
    model_arg: str,
    base_dir: Path,
    runner: Optional[BenchmarkRunner] = None,
    batch_save_every: int = 10,
    force: bool = False,
    use_mms_align: bool = False,
) -> Tuple[str, List[WordTimestamp]]:
    """
    Runs chunked ASR with chunk-level resume checkpoints in
    `incoming_podcasts/transcripts/<source_id>_<model_tag>.json`.
    """
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    model_tag = model_tag_from_arg(model_arg)
    transcript_path = transcripts_dir / f"{spec.source_id}_{model_tag}.json"

    if transcript_path.exists() and not force:
        try:
            existing = json.loads(transcript_path.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and isinstance(existing.get("words"), list)
                and existing.get("complete") is True
            ):
                words = deserialize_words(existing["words"])
                print(
                    f"[{spec.source_id}] Loaded cached transcript ({model_tag}): {len(words)} words"
                )
                return model_tag, words
        except Exception:
            pass

    model_id = KNOWN_MODELS.get(model_arg, model_arg)
    chunks, sr = chunk_audio_file(wav_path)
    total_duration = round(sum(c.duration_sec for c in chunks), 3)

    saved_chunks: Dict[str, dict] = {}
    if transcript_path.exists() and not force:
        try:
            existing = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("chunks"), dict):
                saved_chunks = existing["chunks"]
        except Exception:
            saved_chunks = {}

    if runner is not None and not use_mms_align:
        asr = runner.get_asr(model_id, initial_prompt=None)
    else:
        asr = LithuanianASR(
            model_id=model_id,
            use_mms_align=use_mms_align,
            initial_prompt=None,
        )

    pending = [c for c in chunks if str(c.index) not in saved_chunks]
    if pending:
        print(
            f"[{spec.source_id}] Transcribing {len(pending)}/{len(chunks)} chunks with {model_tag} ..."
        )
    else:
        print(f"[{spec.source_id}] All {len(chunks)} chunks already cached for {model_tag}.")

    processed_since_save = 0
    for chunk in pending:
        chunk_words = asr.transcribe_chunk(
            chunk.audio,
            sr=sr,
            time_offset=chunk.start_sec,
            initial_prompt=None,
        )
        saved_chunks[str(chunk.index)] = {
            "start_sec": round(chunk.start_sec, 3),
            "end_sec": round(chunk.end_sec, 3),
            "words": serialize_words(chunk_words),
        }
        processed_since_save += 1
        if processed_since_save >= batch_save_every:
            _atomic_write_json(
                transcript_path,
                {
                    "source_id": spec.source_id,
                    "model_id": model_id,
                    "model_tag": model_tag,
                    "duration_sec": total_duration,
                    "num_chunks": len(chunks),
                    "completed_chunks": len(saved_chunks),
                    "complete": False,
                    "chunks": saved_chunks,
                },
            )
            processed_since_save = 0
            print(
                f"[{spec.source_id}] Checkpoint ({model_tag}): {len(saved_chunks)}/{len(chunks)} chunks"
            )

    all_words: List[WordTimestamp] = []
    for idx in range(len(chunks)):
        chunk_entry = saved_chunks.get(str(idx), {})
        all_words.extend(deserialize_words(chunk_entry.get("words", [])))

    # Cross-chunk seam postprocessing (e.g. 'kur' at end of chunk + 'va' at start of next)
    all_words = postprocess_words(all_words)

    _atomic_write_json(
        transcript_path,
        {
            "source_id": spec.source_id,
            "model_id": model_id,
            "model_tag": model_tag,
            "duration_sec": total_duration,
            "num_chunks": len(chunks),
            "completed_chunks": len(saved_chunks),
            "complete": True,
            "chunks": saved_chunks,
            "words": serialize_words(all_words),
        },
    )
    print(f"[{spec.source_id}] Saved complete {model_tag} transcript -> {transcript_path} ({len(all_words)} words)")
    return model_tag, all_words


def resolve_secondary_transcript(
    spec: SourceSpec,
    wav_path: Optional[Path],
    secondary_arg: Optional[str],
    base_dir: Path,
    runner: Optional[BenchmarkRunner] = None,
    force: bool = False,
) -> Optional[Tuple[str, List[WordTimestamp]]]:
    """Resolves secondary model hypothesis from a JSON file or local ASR model."""
    if not secondary_arg or secondary_arg.lower() == "none":
        return None

    candidate_path = Path(secondary_arg)
    if candidate_path.suffix.lower() == ".json":
        if not candidate_path.exists():
            print(f"[{spec.source_id}] Secondary JSON not found: {candidate_path}; continuing without it.")
            return None
        return candidate_path.stem, load_words_from_json(candidate_path)

    precomputed_json = base_dir / "transcripts" / f"{spec.source_id}_{secondary_arg}.json"
    if precomputed_json.exists() and not force:
        return secondary_arg, load_words_from_json(precomputed_json)

    # External Colab-only models (e.g. upelis) do not have local weights
    if secondary_arg.lower() == "upelis":
        print(
            f"[{spec.source_id}] External transcript {precomputed_json} not found; "
            "skipping 'upelis' secondary comparison."
        )
        return None

    if wav_path is None:
        return None

    return transcribe_source_resumable(
        spec=spec,
        wav_path=wav_path,
        model_arg=secondary_arg,
        base_dir=base_dir,
        runner=runner,
        force=force,
    )


def shift_and_sanitize_words(
    words: Sequence[WordTimestamp],
    window_start: float,
    window_end: float,
) -> List[WordTimestamp]:
    """
    Shifts word timestamps into clip-local `[0.0, duration]` coordinates while preserving
    strict non-overlapping monotonicity so `.draft.srt` cues always pass `validate_cues`.
    """
    duration = round(max(0.01, window_end - window_start), 3)
    shifted: List[WordTimestamp] = []
    prev_end = 0.0

    for w in words:
        if w.end <= window_start - 0.05 or w.start >= window_end + 0.05:
            continue
        start = max(prev_end, round(w.start - window_start, 3))
        if start >= duration:
            continue
        end = min(duration, round(w.end - window_start, 3))
        if end <= start:
            end = min(duration, round(start + 0.02, 3))
        if end <= start:
            continue
        shifted.append(WordTimestamp(word=w.word, start=start, end=end, score=w.score))
        prev_end = end

    return shifted


def _is_blind_spot_token(cleaned: str) -> bool:
    if not cleaned:
        return False
    if cleaned in BLIND_SPOT_EXACT:
        return True
    if any(cleaned == stem or cleaned.startswith(stem) for stem in BLIND_SPOT_STEMS):
        return True
    if any(sub in cleaned for sub in EMBEDDED_PROFANE_SUBSTRS):
        return True
    if cleaned.endswith("blet") and not cleaned.startswith("tabl"):
        return True
    return False


def _is_lookalike_token(cleaned: str) -> bool:
    if len(cleaned) < 4 or _is_blind_spot_token(cleaned):
        return False
    return any(sub in cleaned for sub in CLEAN_LOOKALIKE_SUBSTRS)


def _words_in_range(
    words: Sequence[WordTimestamp],
    word_starts: Sequence[float],
    start_sec: float,
    end_sec: float,
) -> List[WordTimestamp]:
    lo = bisect.bisect_left(word_starts, start_sec - 0.05)
    selected: List[WordTimestamp] = []
    for idx in range(lo, len(words)):
        w = words[idx]
        if w.start > end_sec + 0.05:
            break
        if w.start >= start_sec - 0.05 and w.end <= end_sec + 0.05:
            selected.append(w)
    return selected


def score_and_classify_windows(
    source_id: str,
    primary_words: Sequence[WordTimestamp],
    secondary_words: Optional[Sequence[WordTimestamp]] = None,
    total_duration_sec: Optional[float] = None,
    detector: Optional[ProfanityDetector] = None,
    filter_english_npc: bool = False,
    min_duration_s: float = 15.0,
    max_duration_s: float = 42.0,
    min_words_per_sec: float = 0.75,
    min_words: int = 12,
    max_internal_gap_s: float = 4.5,
) -> List[CandidateWindow]:
    """
    Builds pause-aligned candidate windows using `find_pause_cut_points` and classifies
    each eligible window into Bucket A (Disagreement / Blind-spot), Bucket B (Confirmed Profane),
    or Bucket C (Clean Conversational Control).
    """
    if len(primary_words) < min_words:
        return []

    det = detector or ProfanityDetector()
    dur_total = total_duration_sec or primary_words[-1].end
    cut_points = find_pause_cut_points(list(primary_words), total_duration_sec=dur_total)
    if len(cut_points) < 2:
        return []

    word_starts = [w.start for w in primary_words]
    sec_starts = [w.start for w in secondary_words] if secondary_words else []

    candidates: List[CandidateWindow] = []
    num_cuts = len(cut_points)
    seen_spans: set[Tuple[float, float]] = set()
    right_cursor = 0

    for left_idx in range(num_cuts - 1):
        raw_start, start_gap = cut_points[left_idx]
        # Avoid stepping right across tight zero-gap word boundaries at window start
        if left_idx > 0 and start_gap < 0.08:
            continue

        approx_win_start = max(0.0, max(raw_start, round(primary_words[left_idx].start - 0.40, 3)))
        while right_cursor <= left_idx or (
            right_cursor < num_cuts
            and (cut_points[right_cursor][0] - approx_win_start) < min_duration_s
        ):
            right_cursor += 1

        curr_r = right_cursor
        while curr_r < num_cuts:
            raw_end, end_gap = cut_points[curr_r]
            last_speech_end = primary_words[min(curr_r - 1, len(primary_words) - 1)].end
            if (last_speech_end - approx_win_start) > max_duration_s:
                break
            curr_r += 1

            if curr_r < num_cuts and end_gap < 0.08:
                continue

            win_words = _words_in_range(primary_words, word_starts, raw_start, raw_end)
            if len(win_words) < min_words:
                continue

            # Trim excessive silence padding on long stream pauses without touching speech
            first_w = win_words[0]
            last_w = win_words[-1]
            win_start = max(0.0, max(raw_start, round(first_w.start - 0.40, 3)))
            win_end = min(dur_total, min(raw_end, round(last_w.end + 0.40, 3)))
            dur = round(win_end - win_start, 3)

            if dur < min_duration_s or dur > max_duration_s:
                continue

            span_key = (win_start, win_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            # Reject dead-air stream gaps inside the clip or insufficient speech density
            wps = len(win_words) / dur
            if wps < min_words_per_sec:
                continue

            internal_gaps = [
                max(0.0, win_words[i + 1].start - win_words[i].end)
                for i in range(len(win_words) - 1)
            ]
            max_gap = max(internal_gaps) if internal_gaps else 0.0
            if max_gap > max_internal_gap_s:
                continue

            cleaned_tokens = [clean_token(w.word) for w in win_words]

            has_triple_repeat = any(
                cleaned_tokens[i]
                and cleaned_tokens[i] == cleaned_tokens[i - 1] == cleaned_tokens[i - 2]
                for i in range(2, len(cleaned_tokens))
            )
            if has_triple_repeat:
                continue

            if filter_english_npc:
                eng_hits = sum(1 for tok in cleaned_tokens if tok in ENGLISH_NPC_STOPWORDS)
                if eng_hits >= 4:
                    continue

            # Analyze profanity, blind-spot tokens/bigrams, and lookalikes
            profane_words: List[str] = []
            blind_spot_hits: List[str] = []
            lookalike_hits: List[str] = []
            low_conf_profanities: List[str] = []

            for w, tok in zip(win_words, cleaned_tokens):
                is_prof = det.is_profanity(w.word)
                if is_prof:
                    profane_words.append(w.word)
                    if w.score is not None and w.score < 0.65:
                        low_conf_profanities.append(w.word)
                elif _is_blind_spot_token(tok):
                    blind_spot_hits.append(w.word)
                if not is_prof and _is_lookalike_token(tok):
                    lookalike_hits.append(tok)

            for i in range(len(cleaned_tokens) - 1):
                pair = (cleaned_tokens[i], cleaned_tokens[i + 1])
                if pair in BORDERLINE_SPLIT_BIGRAMS:
                    blind_spot_hits.append(f"{win_words[i].word}+{win_words[i + 1].word}")

            # Secondary model comparison
            sec_profane_words: List[str] = []
            sec_disagrees = False
            disagreement_reasons: List[str] = []

            if secondary_words:
                sec_win = _words_in_range(secondary_words, sec_starts, win_start, win_end)
                sec_profane_words = [w.word for w in sec_win if det.is_profanity(w.word)]
                if len(sec_profane_words) != len(profane_words):
                    sec_disagrees = True
                    disagreement_reasons.append(
                        f"prof_count({len(profane_words)}vs{len(sec_profane_words)})"
                    )
                else:
                    p_norm = sorted(clean_token(x) for x in profane_words)
                    s_norm = sorted(clean_token(x) for x in sec_profane_words)
                    if p_norm != s_norm:
                        sec_disagrees = True
                        disagreement_reasons.append("prof_token_diff")

            if blind_spot_hits:
                disagreement_reasons.append(f"blind_spot({len(blind_spot_hits)})")
            if low_conf_profanities:
                disagreement_reasons.append(f"low_conf({len(low_conf_profanities)})")

            is_bucket_a = sec_disagrees or bool(blind_spot_hits) or bool(low_conf_profanities)
            duration_fit = 1.0 - abs(dur - 26.0) / 26.0
            boundary_pause_bonus = min(start_gap, 1.0) + min(end_gap, 1.0)

            if is_bucket_a:
                bucket = "A"
                priority_score = (
                    10.0 * (1 if sec_disagrees else 0)
                    + 6.0 * len(blind_spot_hits)
                    + 4.0 * len(low_conf_profanities)
                    + 2.0 * len(profane_words)
                    + 1.5 * boundary_pause_bonus
                    + 2.0 * duration_fit
                )
            elif len(profane_words) >= 1 and 1.0 <= wps <= 4.2:
                bucket = "B"
                priority_score = (
                    5.0 * min(len(profane_words), 4)
                    + 1.5 * boundary_pause_bonus
                    + 2.0 * duration_fit
                    + 0.5 * min(wps, 3.5)
                )
            elif (
                len(profane_words) == 0
                and len(sec_profane_words) == 0
                and not blind_spot_hits
                and wps >= 1.8
            ):
                bucket = "C"
                priority_score = (
                    4.0 * len(set(lookalike_hits))
                    + 1.5 * min(wps, 4.0)
                    + 1.5 * boundary_pause_bonus
                    + 2.0 * duration_fit
                )
            else:
                continue

            preview = " ".join(w.word for w in win_words[:18])
            if len(win_words) > 18:
                preview += " ..."

            candidates.append(
                CandidateWindow(
                    source_id=source_id,
                    bucket=bucket,
                    start_sec=win_start,
                    end_sec=win_end,
                    duration_sec=dur,
                    total_words=len(win_words),
                    words_per_sec=round(wps, 2),
                    max_internal_gap_s=round(max_gap, 2),
                    primary_profanity_count=len(profane_words),
                    secondary_profanity_count=len(sec_profane_words),
                    profane_words=profane_words,
                    secondary_profane_words=sec_profane_words,
                    blind_spot_hits=blind_spot_hits,
                    lookalike_hits=sorted(set(lookalike_hits)),
                    disagreement_reasons=disagreement_reasons,
                    priority_score=round(priority_score, 3),
                    preview_text=preview,
                )
            )

    return candidates


def _overlaps_any(
    cand: CandidateWindow,
    chosen: Sequence[CandidateWindow],
    min_separation_s: float,
) -> bool:
    for item in chosen:
        if not (
            cand.end_sec + min_separation_s <= item.start_sec
            or cand.start_sec >= item.end_sec + min_separation_s
        ):
            return True
    return False


def select_balanced_candidates(
    candidates: Sequence[CandidateWindow],
    target_profane: int,
    target_clean: int,
    min_separation_s: float = 10.0,
) -> List[CandidateWindow]:
    """
    Selects non-overlapping candidates prioritizing Bucket A then Bucket B for
    `target_profane` slots, and Bucket C for `target_clean` slots.
    """
    selected: List[CandidateWindow] = []

    bucket_a = sorted(
        (c for c in candidates if c.bucket == "A"),
        key=lambda c: c.priority_score,
        reverse=True,
    )
    bucket_b = sorted(
        (c for c in candidates if c.bucket == "B"),
        key=lambda c: c.priority_score,
        reverse=True,
    )
    bucket_c = sorted(
        (c for c in candidates if c.bucket == "C"),
        key=lambda c: c.priority_score,
        reverse=True,
    )

    profane_count = 0
    max_initial_a = (target_profane - 1) if (target_profane >= 3 and bucket_b) else target_profane
    for cand in bucket_a:
        if profane_count >= max_initial_a:
            break
        if _overlaps_any(cand, selected, min_separation_s):
            continue
        selected.append(cand)
        profane_count += 1

    for pool in (bucket_b, bucket_a):
        for cand in pool:
            if profane_count >= target_profane:
                break
            if cand in selected or _overlaps_any(cand, selected, min_separation_s):
                continue
            selected.append(cand)
            profane_count += 1

    clean_count = 0
    for cand in bucket_c:
        if clean_count >= target_clean:
            break
        if _overlaps_any(cand, selected, min_separation_s):
            continue
        selected.append(cand)
        clean_count += 1

    selected.sort(key=lambda c: c.start_sec)
    return selected


def _slice_wav(wav_path: Path, out_wav: Path, start_sec: float, end_sec: float) -> float:
    """Reads only `[start_sec, end_sec]` from 16 kHz WAV and writes `out_wav`."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(wav_path)) as f:
        sr = f.samplerate
        start_sample = max(0, int(round(start_sec * sr)))
        end_sample = min(len(f), int(round(end_sec * sr)))
        frames = max(1, end_sample - start_sample)
        f.seek(start_sample)
        audio_slice = f.read(frames, dtype="int16")
    sf.write(str(out_wav), audio_slice, sr, subtype="PCM_16")
    return round(len(audio_slice) / sr, 3)


def _export_waveform_mp4(clip_wav: Path, clip_mp4: Path) -> None:
    """Renders a lightweight 640x360 waveform + exact audio MP4 fallback for Subtitle Edit."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(clip_wav),
        "-filter_complex",
        "[0:a]showwaves=s=640x360:mode=line:colors=0x44cc88:rate=25[v]",
        "-map",
        "[v]",
        "-map",
        "0:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(clip_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def _export_video_clip(
    source_url: str,
    clip_wav: Path,
    clip_mp4: Path,
    start_sec: float,
    end_sec: float,
    video_mode: str,
) -> str:
    """Exports an H.264/AAC MP4 synced to `clip_wav` via yt-dlp section download or waveform."""
    if video_mode == "skip":
        return "skipped"

    clip_mp4.parent.mkdir(parents=True, exist_ok=True)
    if clip_mp4.exists() and clip_mp4.stat().st_size > 0:
        return "cached-mp4"
    if video_mode == "yt-dlp-section":
        section_spec = f"*{format_hhmmss_ms(start_sec)}-{format_hhmmss_ms(end_sec)}"
        with tempfile.TemporaryDirectory(prefix="zr_sec_") as tmpdir:
            tmp_dir = Path(tmpdir)
            out_tpl = str(tmp_dir / "section.%(ext)s")
            yt_cmd = [
                "yt-dlp",
                "--no-playlist",
                "--download-sections",
                section_spec,
                "--force-keyframes-at-cuts",
                "-f",
                "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
                "-o",
                out_tpl,
                source_url,
            ]
            try:
                yt_res = subprocess.run(
                    yt_cmd, capture_output=True, text=True, timeout=180, check=False
                )
                downloaded = [
                    p
                    for p in tmp_dir.glob("section.*")
                    if not p.name.endswith((".part", ".ytdl")) and p.stat().st_size > 0
                ]
                if yt_res.returncode == 0 and downloaded:
                    mux_cmd = [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(downloaded[0]),
                        "-i",
                        str(clip_wav),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-shortest",
                        str(clip_mp4),
                    ]
                    mux_res = subprocess.run(
                        mux_cmd, capture_output=True, text=True, timeout=120, check=False
                    )
                    if mux_res.returncode == 0 and clip_mp4.exists():
                        return "yt-dlp-section"
            except Exception as exc:
                print(f"  [WARN] Section video download failed ({exc}); falling back to waveform MP4.")

    _export_waveform_mp4(clip_wav, clip_mp4)
    return "ffmpeg-waveform"


def export_selected_candidates(
    spec: SourceSpec,
    selected: Sequence[CandidateWindow],
    wav_path: Path,
    primary_words: Sequence[WordTimestamp],
    secondary_label: Optional[str],
    secondary_words: Optional[Sequence[WordTimestamp]],
    base_dir: Path,
    video_mode: str = "yt-dlp-section",
) -> List[dict]:
    """Exports WAV slices, disagreement `.draft.srt`, and MP4 files into `incoming_podcasts/review/`."""
    review_dir = base_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = review_dir / "candidates_manifest.json"

    existing_manifest: Dict[str, dict] = {}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = loaded
        except Exception:
            existing_manifest = {}

    p_starts = [w.start for w in primary_words]
    s_starts = [w.start for w in secondary_words] if secondary_words else []

    exported_records: List[dict] = []
    for idx, cand in enumerate(selected, start=1):
        clip_id = f"{spec.prefix}_{idx:02d}"
        clip_wav = review_dir / f"{clip_id}.wav"
        clip_srt = review_dir / f"{clip_id}.draft.srt"
        clip_mp4 = review_dir / f"{clip_id}.mp4"

        actual_dur = _slice_wav(wav_path, clip_wav, cand.start_sec, cand.end_sec)

        win_primary = _words_in_range(primary_words, p_starts, cand.start_sec, cand.end_sec)
        shifted_primary = shift_and_sanitize_words(win_primary, cand.start_sec, cand.end_sec)

        alt_lists: List[List[WordTimestamp]] = []
        alt_labels: List[str] = []
        if secondary_words is not None and secondary_label:
            win_sec = _words_in_range(secondary_words, s_starts, cand.start_sec, cand.end_sec)
            shifted_sec = shift_and_sanitize_words(win_sec, cand.start_sec, cand.end_sec)
            if shifted_sec:
                alt_lists.append(shifted_sec)
                alt_labels.append(secondary_label)

        write_draft_file(clip_srt, shifted_primary, alt_lists, alt_labels)
        actual_video_mode = _export_video_clip(
            spec.url, clip_wav, clip_mp4, cand.start_sec, cand.end_sec, video_mode
        )

        rec = {
            "clip_id": clip_id,
            "source_id": spec.source_id,
            "title": spec.title,
            "url": spec.url,
            "wav": str(clip_wav),
            "draft_srt": str(clip_srt),
            "mp4": str(clip_mp4) if actual_video_mode != "skipped" else None,
            "video_mode": actual_video_mode,
            "actual_duration_sec": actual_dur,
            "cues_count": len(shifted_primary),
            **asdict(cand),
        }
        existing_manifest[clip_id] = rec
        exported_records.append(rec)
        print(
            f"  Exported {clip_id} [Bucket {cand.bucket}] "
            f"{format_hhmmss_ms(cand.start_sec)} -> {format_hhmmss_ms(cand.end_sec)} "
            f"({actual_dur:.1f}s, {cand.words_per_sec:.2f} wps, "
            f"prof={cand.primary_profanity_count}/{cand.secondary_profanity_count}, "
            f"video={actual_video_mode})"
        )

    _atomic_write_json(manifest_path, existing_manifest)
    return exported_records


def _compute_targets(spec: SourceSpec, max_clips_override: Optional[int]) -> Tuple[int, int]:
    if max_clips_override is None:
        return spec.target_profane, spec.target_clean
    target_profane = int(math.ceil(max_clips_override / 2.0))
    target_clean = max(0, max_clips_override - target_profane)
    return target_profane, target_clean


def _release_runner_vram(runner: BenchmarkRunner) -> None:
    """Frees cached ASR models from GPU VRAM before loading a different model."""
    if getattr(runner, "_asr_models", None):
        runner._asr_models.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_pipeline(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir)
    if "all" in args.source:
        source_ids = list(SOURCES.keys())
    else:
        for sid in args.source:
            if sid not in SOURCES:
                raise ValueError(
                    f"Unknown source '{sid}'. Valid choices: {', '.join(SOURCES.keys())}, all"
                )
        source_ids = args.source

    runner = BenchmarkRunner(Path("benchmark"))
    detector = ProfanityDetector()
    primary_tag = model_tag_from_arg(args.primary_model)

    for sid in source_ids:
        spec = SOURCES[sid]
        print(f"\n=== Processing {spec.source_id}: {spec.title} ===")

        wav_path = base_dir / "wav_16k" / f"{spec.source_id}.wav"
        if args.stage in ("download", "all"):
            wav_path = download_source_audio(spec, base_dir, force=args.force)
        elif not wav_path.exists() and args.stage != "mine":
            raise FileNotFoundError(
                f"WAV missing for {spec.source_id} at {wav_path}. Run --stage download first."
            )

        if args.stage == "download":
            continue

        primary_words: Optional[List[WordTimestamp]] = None
        secondary_result: Optional[Tuple[str, List[WordTimestamp]]] = None

        if args.stage in ("transcribe", "all"):
            _, primary_words = transcribe_source_resumable(
                spec=spec,
                wav_path=wav_path,
                model_arg=args.primary_model,
                base_dir=base_dir,
                runner=runner,
                batch_save_every=args.batch_save_every,
                force=args.force,
                use_mms_align=args.use_mms_align,
            )
            _release_runner_vram(runner)
            secondary_result = resolve_secondary_transcript(
                spec=spec,
                wav_path=wav_path,
                secondary_arg=args.secondary_model,
                base_dir=base_dir,
                runner=runner,
                force=args.force,
            )
            _release_runner_vram(runner)

        if args.stage == "transcribe":
            continue

        if primary_words is None:
            p_json = base_dir / "transcripts" / f"{spec.source_id}_{primary_tag}.json"
            if not p_json.exists():
                raise FileNotFoundError(
                    f"Primary transcript not found at {p_json}. Run --stage transcribe first."
                )
            primary_words = load_words_from_json(p_json)

        if secondary_result is None:
            secondary_result = resolve_secondary_transcript(
                spec=spec,
                wav_path=None,
                secondary_arg=args.secondary_model,
                base_dir=base_dir,
                runner=None,
                force=False,
            )

        sec_label, sec_words = secondary_result if secondary_result else (None, None)
        total_dur = float(sf.info(str(wav_path)).duration) if wav_path.exists() else None

        candidates = score_and_classify_windows(
            source_id=spec.source_id,
            primary_words=primary_words,
            secondary_words=sec_words,
            total_duration_sec=total_dur,
            detector=detector,
            filter_english_npc=spec.filter_english_npc,
        )
        counts = {b: sum(1 for c in candidates if c.bucket == b) for b in ("A", "B", "C")}
        print(
            f"[{spec.source_id}] Scored {len(candidates)} candidate windows "
            f"(Bucket A={counts['A']}, B={counts['B']}, C={counts['C']})"
        )

        target_profane, target_clean = _compute_targets(spec, args.max_clips)
        selected = select_balanced_candidates(
            candidates,
            target_profane=target_profane,
            target_clean=target_clean,
        )

        candidates_path = base_dir / "transcripts" / f"{spec.source_id}_candidates.json"
        _atomic_write_json(
            candidates_path,
            {
                "source_id": spec.source_id,
                "target_profane": target_profane,
                "target_clean": target_clean,
                "bucket_counts": counts,
                "selected": [asdict(c) for c in selected],
            },
        )
        print(
            f"[{spec.source_id}] Selected {len(selected)} non-overlapping clips -> {candidates_path}"
        )

        if args.stage == "mine":
            continue

        if not wav_path.exists():
            raise FileNotFoundError(f"Cannot export clips without WAV at {wav_path}.")

        export_selected_candidates(
            spec=spec,
            selected=selected,
            wav_path=wav_path,
            primary_words=primary_words,
            secondary_label=sec_label,
            secondary_words=sec_words,
            base_dir=base_dir,
            video_mode=args.video_mode,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine balanced profanity, disagreement, and clean control benchmark clips from long VODs."
    )
    parser.add_argument(
        "--source",
        nargs="+",
        default=["all"],
        help=f"Source IDs to process or 'all'. Available: {', '.join(SOURCES.keys())}",
    )
    parser.add_argument(
        "--stage",
        choices=["download", "transcribe", "mine", "export", "all"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--primary-model",
        default="paprika_ct2_fp16",
        help="Primary ASR model key/path (default: paprika_ct2_fp16).",
    )
    parser.add_argument(
        "--secondary-model",
        default="azuolas",
        help="Secondary model key, .json path, or 'none' (default: azuolas).",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="Override per-source clip count cap (split ~50/50 profane/clean).",
    )
    parser.add_argument(
        "--video-mode",
        choices=["yt-dlp-section", "ffmpeg-waveform", "skip"],
        default="yt-dlp-section",
        help="How to export paired review MP4 files (default: yt-dlp-section).",
    )
    parser.add_argument(
        "--base-dir",
        default="incoming_podcasts",
        help="Working directory for raw audio, transcripts, and review exports.",
    )
    parser.add_argument(
        "--batch-save-every",
        type=int,
        default=10,
        help="Save resumable chunk checkpoint every N chunks (default: 10).",
    )
    parser.add_argument(
        "--use-mms-align",
        action="store_true",
        default=False,
        help="Run MMS forced alignment during chunk transcription (slower, optional).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-download audio or re-transcribe even if caches exist.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
