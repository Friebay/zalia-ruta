"""Fast, speaker-stratified alignment benchmark harness for zalia-ruta.

Anti-overfitting design:
- Locks 12 stratified clips (6 diverse non-karalius + 6 karalius) as an untouched holdout.
- Defaults to --split dev (45 clips). Never peek at --split holdout during tuning.
- Reports Overall, karalius, and non_karalius strata separately.
- Evaluates both oracle reference text (pure alignment) and e2e ASR hypotheses.
- Provides paired clip-level bootstrap significance testing (--compare).
- Provides per-clip constant-offset diagnostics (--diagnose-offsets).
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import click
import numpy as np
import soundfile as sf
import torch
import torchaudio

from zalia_ruta.acoustic_refiner import refine_word_boundaries
from zalia_ruta.asr import MMSWordAligner, WordTimestamp, _LT_DIACRITICS, clean_for_mms
from zalia_ruta.bench.score import (
    _extract_clean_strings,
    calculate_pause_bleed,
    compute_alignment_matches,
    filter_cues_and_regions,
)
from zalia_ruta.bench.srt_io import parse_srt
from zalia_ruta.bench.systems import deserialize_words

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmark"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
AUDIO_DIR = BENCH_DIR / "audio"
REFS_DIR = BENCH_DIR / "references"
E2E_HYP_DIR = BENCH_DIR / "hyp" / "paprika_ct2_fp16_raw"
OUT_DIR = BENCH_DIR / "reports" / "align_experiments"

# Locked untouched holdout set (12 clips: 6 non-karalius speakers + 6 stratified karalius)
HOLDOUT_CLIPS: frozenset[str] = frozenset(
    {
        # Non-karalius (6 unique speakers/videos)
        "gecas",
        "sinica",
        "kaimo_reikalai",
        "vaziuok_nachuj",
        "dzonis_01",
        "yt_shorts_1ymi",
        # karalius (6 stratified across profanity, reaction, speech, silence)
        "karalius_prof_12",
        "karalius_prof_68",
        "karalius_10s_02",
        "karalius_10s_05",
        "karalius_silence_05",
        "karalius_silence_07",
    }
)

DIAGNOSTIC_MUST_INCLUDE: Tuple[str, ...] = (
    "sinkevicius",
    "karalius_short_01",
    "karalius_10s_04",
    "driveris_05",
    "karalius_silence_09",
)

AlignFn = Callable[[np.ndarray, int, Union[List[WordTimestamp], List[str]]], List[WordTimestamp]]


def stratum_of(clip_id: str) -> str:
    return "karalius" if clip_id.startswith("karalius") else "non_karalius"


def load_audited_clips(split: str) -> List[dict]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audited = [c for c in manifest["clips"] if c.get("timing_audited", True)]
    audited_ids = {c["id"] for c in audited}
    missing_holdout = HOLDOUT_CLIPS - audited_ids
    if missing_holdout:
        raise click.ClickException(f"HOLDOUT_CLIPS not in audited manifest: {sorted(missing_holdout)}")

    if split == "dev":
        return [c for c in audited if c["id"] not in HOLDOUT_CLIPS]
    if split == "holdout":
        return [c for c in audited if c["id"] in HOLDOUT_CLIPS]
    if split == "all":
        return audited
    raise click.ClickException(f"Invalid split: {split}")


def load_audio_16k(clip_id: str) -> Tuple[np.ndarray, int]:
    wav_path = AUDIO_DIR / f"{clip_id}.wav"
    if not wav_path.exists():
        raise click.ClickException(f"Missing audio file: {wav_path}")
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != 16000:
        raise click.ClickException(f"Expected 16000 Hz audio for {clip_id}, got {sr} Hz")
    return audio, sr


def compute_vad_speech_mask(audio: np.ndarray, sr: int, num_frames: int) -> np.ndarray:
    """Return boolean mask (len=num_frames) where True indicates Silero VAD speech."""
    if num_frames <= 0 or len(audio) == 0:
        return np.ones(max(0, num_frames), dtype=bool)
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if sr != 16000:
        raise click.ClickException(f"Silero VAD expects 16000 Hz audio, got {sr} Hz")
    audio_f32 = audio.astype(np.float32, copy=False)
    opts = VadOptions(
        threshold=0.35,
        min_speech_duration_ms=50,
        min_silence_duration_ms=250,
        speech_pad_ms=150,
    )
    segments = get_speech_timestamps(audio_f32, vad_options=opts, sampling_rate=sr)
    if not segments:
        return np.ones(num_frames, dtype=bool)

    ratio = len(audio_f32) / num_frames
    frame_centers = (np.arange(num_frames, dtype=np.float64) + 0.5) * ratio
    mask = np.zeros(num_frames, dtype=bool)
    for seg in segments:
        mask |= (frame_centers >= float(seg["start"])) & (frame_centers <= float(seg["end"]))
    if not mask.any():
        return np.ones(num_frames, dtype=bool)
    return mask


def align_mms_custom(
    model: torch.nn.Module,
    tokenizer,
    aligner,
    device: str,
    audio: np.ndarray,
    words: Union[List[WordTimestamp], List[str]],
    sr: int = 16000,
    use_star: bool = False,
    use_vad_mask: bool = False,
    vad_penalty: float = 15.0,
) -> List[WordTimestamp]:
    """Align words with optional MMS <star> wildcard tokens and Silero VAD emission masking."""
    if not words or len(audio) == 0:
        return [
            w if isinstance(w, WordTimestamp) else WordTimestamp(word=str(w), start=0.0, end=0.3)
            for w in words
        ]

    results: List[WordTimestamp] = []
    for w in words:
        if isinstance(w, WordTimestamp):
            results.append(WordTimestamp(word=w.word, start=w.start, end=w.end, score=w.score))
        else:
            results.append(WordTimestamp(word=str(w), start=0.0, end=0.3))

    valid_indices: List[int] = []
    cleaned_words: List[str] = []
    for idx, wt in enumerate(results):
        cw = clean_for_mms(wt.word)
        if cw:
            valid_indices.append(idx)
            cleaned_words.append(cw)

    if not cleaned_words:
        return results

    try:
        if use_star:
            transcript_tokens: List[str] = ["*"]
            for cw in cleaned_words:
                transcript_tokens.append(cw)
                transcript_tokens.append("*")
        else:
            transcript_tokens = cleaned_words

        tokens = tokenizer(transcript_tokens)

        audio_f32 = audio.astype(np.float32, copy=False)
        if audio_f32.ndim == 1:
            wav_tensor = torch.from_numpy(audio_f32).unsqueeze(0)
        elif audio_f32.ndim == 2:
            wav_tensor = torch.from_numpy(audio_f32)
            if wav_tensor.shape[0] > 1 and wav_tensor.shape[1] == 1:
                wav_tensor = wav_tensor.transpose(0, 1)
        else:
            return results

        wav_tensor = wav_tensor.to(device)
        with torch.inference_mode():
            emission, _ = model(wav_tensor)

        emission = emission[0].cpu().clone()  # (T, num_tokens)
        num_samples = wav_tensor.size(1)
        num_frames = emission.size(0)

        if use_vad_mask:
            speech_mask = compute_vad_speech_mask(audio_f32, sr, num_frames)
            non_speech = torch.from_numpy(~speech_mask)
            if non_speech.any():
                # Penalize letter columns 1..27; leave blank (0) and optional star (28) untouched.
                emission[non_speech, 1:28] -= vad_penalty

        spans_list = aligner(emission, tokens)
        ratio = num_samples / num_frames

        for pos, orig_idx in enumerate(valid_indices):
            span = spans_list[2 * pos + 1] if use_star else spans_list[pos]
            if not span:
                continue

            start_sec = (span[0].start * ratio) / sr
            end_sec = (span[-1].end * ratio) / sr
            if end_sec <= start_sec:
                end_sec = start_sec + 0.05

            results[orig_idx].start = round(float(start_sec), 3)
            results[orig_idx].end = round(float(end_sec), 3)

    except Exception as exc:
        click.echo(f"[align_mms_custom] fallback triggered (star={use_star}, vad={use_vad_mask}): {exc}")

    return results


def compute_centered_rms(
    audio: np.ndarray,
    win_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """Compute RMS energy where frame i is centered at sample i * hop_samples."""
    if len(audio) == 0:
        return np.array([0.0], dtype=np.float32)
    win_samples = max(1, win_samples)
    hop_samples = max(1, hop_samples)
    pad_left = win_samples // 2
    pad_right = win_samples - 1 - pad_left
    padded = np.pad(audio.astype(np.float32, copy=False), (pad_left, pad_right), mode="constant")
    sq = padded * padded
    csum = np.pad(np.cumsum(sq, dtype=np.float64), (1, 0), mode="constant")
    window_sums = csum[win_samples:] - csum[:-win_samples]
    window_means = np.maximum(0.0, window_sums[::hop_samples] / float(win_samples))
    return np.sqrt(window_means).astype(np.float32)


UNVOICED_CHARS = frozenset("sšzžcčfhtkp")


def refine_word_boundaries_v2(
    audio: np.ndarray,
    words: List[WordTimestamp],
    sr: int = 16000,
    win_ms: float = 15.0,
    hop_ms: float = 2.5,
    energy_threshold_ratio: float = 0.12,
    max_onset_extend_s: float = 0.030,
    max_offset_extend_s: float = 0.045,
    pre_pause_offset_extend_s: float = 0.090,
    min_pause_clearance_s: float = 0.025,
    use_highband: bool = False,
) -> List[WordTimestamp]:
    """Acoustic Refiner v2: centered RMS, p5 noise floor, optional >2.5 kHz unvoiced sibilant/plosive detection."""
    if not words or len(audio) == 0:
        return words

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio_f32 = audio.astype(np.float32, copy=False)

    win_samples = max(1, int(round((win_ms / 1000.0) * sr)))
    hop_samples = max(1, int(round((hop_ms / 1000.0) * sr)))

    rms = compute_centered_rms(audio_f32, win_samples, hop_samples)
    num_frames = len(rms)
    if num_frames == 0:
        return words

    noise_floor = float(np.percentile(rms, 5))
    total_audio_s = len(audio_f32) / sr

    hf_rms: Optional[np.ndarray] = None
    hf_noise = 0.0
    if use_highband:
        hp = torchaudio.functional.highpass_biquad(
            torch.from_numpy(audio_f32), sample_rate=sr, cutoff_freq=2500.0
        ).numpy()
        hf_rms = compute_centered_rms(hp, win_samples, hop_samples)
        hf_noise = float(np.percentile(hf_rms, 5))

    def time_to_frame(t: float) -> int:
        return int(round(t * sr / hop_samples))

    refined: List[WordTimestamp] = []
    prev_end = 0.0

    for i, w in enumerate(words):
        orig_start = max(0.0, w.start)
        orig_end = min(total_audio_s, max(orig_start + 0.02, w.end))

        if i + 1 < len(words):
            next_start = max(orig_end, words[i + 1].start)
            initial_gap = next_start - orig_end
            is_pre_pause = initial_gap > 0.150
        else:
            next_start = total_audio_s
            initial_gap = total_audio_s - orig_end
            is_pre_pause = True

        s_frame = min(num_frames - 1, max(0, time_to_frame(orig_start)))
        e_frame = min(num_frames - 1, max(s_frame + 1, time_to_frame(orig_end)))

        word_rms_slice = rms[s_frame:e_frame]
        peak_rms = float(np.max(word_rms_slice)) if len(word_rms_slice) > 0 else 0.0

        if peak_rms <= noise_floor * 1.2:
            s_clamped = max(prev_end + min_pause_clearance_s if i > 0 else 0.0, orig_start)
            e_clamped = min(next_start - min_pause_clearance_s if i + 1 < len(words) else total_audio_s, orig_end)
            refined.append(
                WordTimestamp(
                    word=w.word,
                    start=round(s_clamped, 3),
                    end=round(max(s_clamped + 0.03, e_clamped), 3),
                    score=w.score,
                )
            )
            prev_end = refined[-1].end
            continue

        threshold = max(noise_floor * 1.25, peak_rms * energy_threshold_ratio)

        w_clean = "".join(ch for ch in w.word.strip().lower() if ch.isalpha())
        onset_unvoiced = bool(w_clean) and w_clean[0] in UNVOICED_CHARS
        offset_unvoiced = bool(w_clean) and w_clean[-1] in UNVOICED_CHARS

        hf_active = False
        hf_thresh = 0.0
        if hf_rms is not None and (onset_unvoiced or offset_unvoiced):
            hf_slice = hf_rms[s_frame:e_frame]
            hf_peak = float(np.max(hf_slice)) if len(hf_slice) > 0 else 0.0
            if hf_peak > hf_noise * 2.0:
                hf_active = True
                hf_thresh = max(hf_noise * 2.5, hf_peak * 0.15)

        def is_frame_active(frame_idx: int, allow_hf: bool) -> bool:
            if rms[frame_idx] >= threshold:
                return True
            if allow_hf and hf_active and hf_rms is not None and hf_rms[frame_idx] >= hf_thresh:
                return True
            return False

        # --- 1. Backward Onset Search ---
        left_bound_s = prev_end + min_pause_clearance_s if i > 0 else 0.0
        earliest_allowed_s = max(left_bound_s, orig_start - max_onset_extend_s)
        earliest_frame = max(0, time_to_frame(earliest_allowed_s))

        curr_frame = s_frame
        while curr_frame > earliest_frame and is_frame_active(curr_frame - 1, onset_unvoiced):
            curr_frame -= 1

        new_start = round(curr_frame * (hop_samples / sr), 3)
        new_start = max(left_bound_s, min(new_start, orig_start))

        # --- 2. Forward Offset / Decay Search ---
        if is_pre_pause:
            allowed_forward_s = min(pre_pause_offset_extend_s, initial_gap * 0.40)
        else:
            allowed_forward_s = min(max_offset_extend_s, max(0.0, initial_gap - min_pause_clearance_s))

        right_bound_s = next_start - min_pause_clearance_s if i + 1 < len(words) else total_audio_s
        latest_allowed_s = min(right_bound_s, orig_end + allowed_forward_s)
        latest_frame = min(num_frames - 1, time_to_frame(latest_allowed_s))

        curr_frame = e_frame
        while curr_frame < latest_frame and is_frame_active(curr_frame, offset_unvoiced):
            curr_frame += 1

        new_end = round(curr_frame * (hop_samples / sr), 3)
        new_end = min(right_bound_s, max(new_end, orig_end))
        if new_end <= new_start:
            new_end = new_start + 0.030

        refined.append(
            WordTimestamp(
                word=w.word,
                start=round(new_start, 3),
                end=round(new_end, 3),
                score=w.score,
            )
        )
        prev_end = new_end

    return refined


def align_mms_surgical_star(
    mms: MMSWordAligner,
    star_tuple: tuple,
    audio: np.ndarray,
    words: Union[List[WordTimestamp], List[str]],
    sr: int = 16000,
) -> List[WordTimestamp]:
    """Run default MMS_FA; re-align with <star> only if any word looks stretched across silence."""
    base = mms.align(audio, words, sr=sr, time_offset=0.0)
    has_stretched = any(
        (w.end - w.start) > max(1.5, 0.25 * len(clean_for_mms(w.word)))
        for w in base
    )
    if not has_stretched:
        return base
    model, tokenizer, fa_aligner, device = star_tuple
    return align_mms_custom(
        model,
        tokenizer,
        fa_aligner,
        device,
        audio,
        words,
        sr=sr,
        use_star=True,
        use_vad_mask=False,
    )


def align_mms_tta4(
    base_align_fn: AlignFn,
    audio: np.ndarray,
    words: Union[List[WordTimestamp], List[str]],
    sr: int = 16000,
    phase_ms: Sequence[float] = (0.0, 5.0, 10.0, 15.0),
) -> List[WordTimestamp]:
    """Zero-shot 4-phase sub-frame TTA via front zero-padding and median word boundaries."""
    if not words or len(audio) == 0:
        return base_align_fn(audio, sr, words)

    audio_f32 = audio.astype(np.float32, copy=False)
    passes: List[List[WordTimestamp]] = []

    for ms in phase_ms:
        pad_samples = int(round((ms / 1000.0) * sr))
        pad_s = pad_samples / sr
        padded = np.pad(audio_f32, (pad_samples, 0), mode="constant") if pad_samples > 0 else audio_f32

        if isinstance(words[0], WordTimestamp):
            words_copy: Union[List[WordTimestamp], List[str]] = [
                WordTimestamp(
                    word=w.word,
                    start=max(0.0, w.start + pad_s),
                    end=max(0.0, w.end + pad_s),
                    score=w.score,
                )
                for w in words  # type: ignore[union-attr]
            ]
        else:
            words_copy = list(words)  # type: ignore[arg-type]

        aligned = base_align_fn(padded, sr, words_copy)
        shifted = [
            WordTimestamp(
                word=w.word,
                start=max(0.0, w.start - pad_s),
                end=max(0.0, w.end - pad_s),
                score=w.score,
            )
            for w in aligned
        ]
        passes.append(shifted)

    n_words = len(passes[0])
    out: List[WordTimestamp] = []
    for i in range(n_words):
        med_start = float(np.median([p[i].start for p in passes]))
        med_end = float(np.median([p[i].end for p in passes]))
        med_start = max(0.0, med_start)
        med_end = max(med_start + 0.030, med_end)
        out.append(
            WordTimestamp(
                word=passes[0][i].word,
                start=round(med_start, 3),
                end=round(med_end, 3),
                score=passes[0][i].score,
            )
        )
    return out


_UROMAN_MAP = str.maketrans(
    {
        "ą": "a",
        "Ą": "a",
        "č": "ch",
        "Č": "ch",
        "ę": "e",
        "Ę": "e",
        "ė": "e",
        "Ė": "e",
        "į": "i",
        "Į": "i",
        "š": "sh",
        "Š": "sh",
        "ų": "u",
        "Ų": "u",
        "ū": "u",
        "Ū": "u",
        "ž": "zh",
        "Ž": "zh",
    }
)
_MMS_VALID_RE = re.compile(r"[^a-z'\-]")


def clean_for_mms_uroman(word: str) -> str:
    """Romanization preserving Lithuanian affricates/sibilants (č->ch, š->sh, ž->zh) for MMS_FA."""
    text = word.translate(_UROMAN_MAP).lower()
    return _MMS_VALID_RE.sub("", text).strip("-'")


def align_mms_uroman(
    mms: MMSWordAligner,
    audio: np.ndarray,
    words: Union[List[WordTimestamp], List[str]],
    sr: int = 16000,
) -> List[WordTimestamp]:
    """Align words with MMS_FA using uroman-style Lithuanian mapping (č->ch, š->sh, ž->zh)."""
    if not words or len(audio) == 0:
        return [
            w if isinstance(w, WordTimestamp) else WordTimestamp(word=str(w), start=0.0, end=0.3)
            for w in words
        ]

    results: List[WordTimestamp] = []
    for w in words:
        if isinstance(w, WordTimestamp):
            results.append(WordTimestamp(word=w.word, start=w.start, end=w.end, score=w.score))
        else:
            results.append(WordTimestamp(word=str(w), start=0.0, end=0.3))

    valid_indices: List[int] = []
    cleaned_words: List[str] = []
    for idx, wt in enumerate(results):
        cw = clean_for_mms_uroman(wt.word)
        if cw:
            valid_indices.append(idx)
            cleaned_words.append(cw)

    if not cleaned_words:
        return results

    try:
        tokens = mms.tokenizer(cleaned_words)
        audio_f32 = audio.astype(np.float32, copy=False)
        wav_tensor = torch.from_numpy(audio_f32).unsqueeze(0).to(mms.device)
        with torch.inference_mode():
            emission, _ = mms.model(wav_tensor)
        emission = emission[0].cpu()
        spans_list = mms.aligner(emission, tokens)
        ratio = wav_tensor.size(1) / emission.size(0)
        for orig_idx, span in zip(valid_indices, spans_list):
            if not span:
                continue
            start_sec = (span[0].start * ratio) / sr
            end_sec = (span[-1].end * ratio) / sr
            if end_sec <= start_sec:
                end_sec = start_sec + 0.05
            results[orig_idx].start = round(float(start_sec), 3)
            results[orig_idx].end = round(float(end_sec), 3)
    except Exception as exc:
        click.echo(f"[align_mms_uroman] fallback triggered: {exc}")
    return results


class HFCTCAligner:
    """Generic HuggingFace Wav2Vec2/XLS-R/MMS-1B CTC forced aligner using torchaudio.functional.forced_align."""

    def __init__(
        self,
        model_id: str,
        adapter_lang: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        from transformers import AutoModelForCTC, AutoProcessor

        self.model_id = model_id
        self.adapter_lang = adapter_lang
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

        click.echo(f"[HFCTCAligner] Loading '{model_id}' (adapter={adapter_lang}) on {self.device} ({self.torch_dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        if adapter_lang is not None and hasattr(self.processor.tokenizer, "set_target_lang"):
            self.processor.tokenizer.set_target_lang(adapter_lang)

        self.model = AutoModelForCTC.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
        )
        if adapter_lang is not None and hasattr(self.model, "load_adapter"):
            self.model.load_adapter(adapter_lang)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.vocab: Dict[str, int] = dict(self.processor.tokenizer.get_vocab())
        pad_id = self.processor.tokenizer.pad_token_id
        self.blank_id: int = int(pad_id) if pad_id is not None else 0

        if "|" in self.vocab:
            self.word_delim_id: Optional[int] = int(self.vocab["|"])
        elif " " in self.vocab:
            self.word_delim_id = int(self.vocab[" "])
        else:
            self.word_delim_id = None

        if "a" in self.vocab:
            self.uppercase = False
        elif "A" in self.vocab:
            self.uppercase = True
        else:
            self.uppercase = False

        # Warm up on 0.5s silence and detect FP16 NaNs early
        dummy = np.zeros(8000, dtype=np.float32)
        self._check_fp16_stability(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        click.echo(
            f"[HFCTCAligner] Ready: vocab={len(self.vocab)}, blank_id={self.blank_id}, "
            f"word_delim_id={self.word_delim_id}, uppercase={self.uppercase}, dtype={self.torch_dtype}"
        )

    def _switch_to_fp32(self) -> None:
        if self.torch_dtype == torch.float32:
            return
        click.echo(f"[HFCTCAligner] NaN detected in FP16 logits for '{self.model_id}'; switching to FP32.")
        self.torch_dtype = torch.float32
        self.model = self.model.float()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _check_fp16_stability(self, dummy: np.ndarray) -> None:
        try:
            feats = self.processor(dummy, sampling_rate=16000, return_tensors="pt")
            inp = feats.input_values.to(device=self.device, dtype=self.torch_dtype)
            with torch.inference_mode():
                logits = self.model(inp).logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                self._switch_to_fp32()
        except Exception as exc:
            click.echo(f"[HFCTCAligner] warmup note: {exc}")

    def _tokenize_word(self, word: str) -> List[int]:
        w = word.strip()
        if self.uppercase:
            w = w.upper()
        else:
            w = w.lower()
        ids: List[int] = []
        for ch in w:
            if ch in self.vocab:
                ids.append(int(self.vocab[ch]))
            else:
                ascii_ch = ch.translate(_LT_DIACRITICS)
                ascii_ch = ascii_ch.upper() if self.uppercase else ascii_ch.lower()
                if ascii_ch in self.vocab:
                    ids.append(int(self.vocab[ascii_ch]))
        return ids

    def align(
        self,
        audio: np.ndarray,
        words: Union[List[WordTimestamp], List[str]],
        sr: int = 16000,
    ) -> List[WordTimestamp]:
        if not words or len(audio) == 0:
            return [
                w if isinstance(w, WordTimestamp) else WordTimestamp(word=str(w), start=0.0, end=0.3)
                for w in words
            ]

        results: List[WordTimestamp] = []
        for w in words:
            if isinstance(w, WordTimestamp):
                results.append(WordTimestamp(word=w.word, start=w.start, end=w.end, score=w.score))
            else:
                results.append(WordTimestamp(word=str(w), start=0.0, end=0.3))

        targets: List[int] = []
        word_ranges: List[Tuple[int, int, int]] = []  # (orig_idx, start_pos, end_pos)
        for idx, wt in enumerate(results):
            tok_ids = self._tokenize_word(wt.word)
            if not tok_ids:
                continue
            if word_ranges and self.word_delim_id is not None:
                targets.append(self.word_delim_id)
            s_pos = len(targets)
            targets.extend(tok_ids)
            e_pos = len(targets)
            word_ranges.append((idx, s_pos, e_pos))

        if not targets:
            return results

        try:
            audio_f32 = audio.astype(np.float32, copy=False)
            feats = self.processor(audio_f32, sampling_rate=sr, return_tensors="pt")
            inp = feats.input_values.to(device=self.device, dtype=self.torch_dtype)
            with torch.inference_mode():
                logits = self.model(inp).logits

            if torch.isnan(logits).any() or torch.isinf(logits).any():
                self._switch_to_fp32()
                inp = feats.input_values.to(device=self.device, dtype=self.torch_dtype)
                with torch.inference_mode():
                    logits = self.model(inp).logits

            log_probs = torch.log_softmax(logits.float(), dim=-1).cpu()  # (1, T, C)
            num_frames = int(log_probs.size(1))
            if len(targets) > num_frames:
                click.echo(f"[HFCTCAligner] targets ({len(targets)}) > frames ({num_frames}); fallback.")
                return results

            targets_tensor = torch.tensor([targets], dtype=torch.int32)
            aligned_tokens, scores = torchaudio.functional.forced_align(
                log_probs, targets_tensor, blank=self.blank_id
            )
            spans = torchaudio.functional.merge_tokens(
                aligned_tokens[0], scores[0], blank=self.blank_id
            )
            if len(spans) != len(targets):
                click.echo(
                    f"[HFCTCAligner] span mismatch: len(spans)={len(spans)} != len(targets)={len(targets)}; fallback."
                )
                return results

            ratio = len(audio_f32) / num_frames
            for orig_idx, s_pos, e_pos in word_ranges:
                start_sec = (spans[s_pos].start * ratio) / sr
                end_sec = (spans[e_pos - 1].end * ratio) / sr
                if end_sec <= start_sec:
                    end_sec = start_sec + 0.05
                results[orig_idx].start = round(float(start_sec), 3)
                results[orig_idx].end = round(float(end_sec), 3)

        except Exception as exc:
            click.echo(f"[HFCTCAligner] fallback triggered for '{self.model_id}': {exc}")

        return results


HF_CTC_MODELS: Dict[str, Tuple[str, Optional[str]]] = {
    "voxpopuli_lt": ("facebook/wav2vec2-base-lt-voxpopuli-v2", None),
    "deividas_xlsr_lt": ("DeividasM/wav2vec2-large-xlsr-53-lithuanian", None),
    "m3hrdadfi_xlsr_lt": ("m3hrdadfi/wav2vec2-large-xlsr-lithuanian", None),
    "mms_1b_lit": ("facebook/mms-1b-all", "lit"),
}


class AlignerFactory:
    """Lazy model holder and extensible registry for alignment backends."""

    def __init__(self) -> None:
        self._mms_default: Optional[MMSWordAligner] = None
        self._mms_star: Optional[tuple] = None
        self._hf_ctc: Dict[str, HFCTCAligner] = {}

    def get_hf_ctc(self, key: str) -> HFCTCAligner:
        if key not in self._hf_ctc:
            model_id, adapter_lang = HF_CTC_MODELS[key]
            self._hf_ctc[key] = HFCTCAligner(model_id, adapter_lang=adapter_lang)
        return self._hf_ctc[key]

    def get_mms_default(self) -> MMSWordAligner:
        if self._mms_default is None:
            self._mms_default = MMSWordAligner()
            # Warm up CUDA kernels so clip 1 does not absorb one-time init latency
            dummy = np.zeros(8000, dtype=np.float32)
            self._mms_default.align(dummy, ["labas"], sr=16000, time_offset=0.0)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        return self._mms_default

    def get_mms_star(self) -> tuple:
        if self._mms_star is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            bundle = torchaudio.pipelines.MMS_FA
            tokenizer = bundle.get_tokenizer()
            aligner = bundle.get_aligner()
            model = bundle.get_model(with_star=True).to(device)
            model.eval()
            dummy = np.zeros(8000, dtype=np.float32)
            align_mms_custom(
                model,
                tokenizer,
                aligner,
                device,
                dummy,
                ["labas"],
                sr=16000,
                use_star=True,
                use_vad_mask=False,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._mms_star = (model, tokenizer, aligner, device)
        return self._mms_star

    def build(self, name: str) -> AlignFn:
        if name == "mms_refined":
            aligner = self.get_mms_default()
            return lambda audio, sr, words: aligner.align(audio, words, sr=sr, time_offset=0.0)
        if name == "mms_acoustic":
            aligner = self.get_mms_default()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = aligner.align(audio, words, sr=sr, time_offset=0.0)
                return refine_word_boundaries(audio, base, sr=sr)

            return _run
        if name == "mms_star_acoustic":
            model, tokenizer, fa_aligner, device = self.get_mms_star()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_custom(
                    model, tokenizer, fa_aligner, device, audio, words, sr=sr, use_star=True, use_vad_mask=False
                )
                return refine_word_boundaries(audio, base, sr=sr)

            return _run
        if name == "mms_vad_acoustic":
            mms = self.get_mms_default()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_custom(
                    mms.model, mms.tokenizer, mms.aligner, mms.device, audio, words, sr=sr, use_star=False, use_vad_mask=True
                )
                return refine_word_boundaries(audio, base, sr=sr)

            return _run
        if name == "mms_star_vad_acoustic":
            model, tokenizer, fa_aligner, device = self.get_mms_star()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_custom(
                    model, tokenizer, fa_aligner, device, audio, words, sr=sr, use_star=True, use_vad_mask=True
                )
                return refine_word_boundaries(audio, base, sr=sr)

            return _run
        if name == "mms_tta4_acoustic":
            mms = self.get_mms_default()
            single_fn: AlignFn = lambda audio, sr, words: mms.align(audio, words, sr=sr, time_offset=0.0)

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_tta4(single_fn, audio, words, sr=sr)
                return refine_word_boundaries(audio, base, sr=sr)

            return _run
        if name == "mms_ac_v2_clean":
            mms = self.get_mms_default()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = mms.align(audio, words, sr=sr, time_offset=0.0)
                return refine_word_boundaries_v2(
                    audio, base, sr=sr, use_highband=False, pre_pause_offset_extend_s=0.045
                )

            return _run
        if name == "mms_ac_v2_sibilant":
            mms = self.get_mms_default()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = mms.align(audio, words, sr=sr, time_offset=0.0)
                return refine_word_boundaries_v2(
                    audio, base, sr=sr, use_highband=True, pre_pause_offset_extend_s=0.090
                )

            return _run
        if name == "mms_phase3_combo":
            mms = self.get_mms_default()
            star_tuple = self.get_mms_star()
            single_fn = lambda audio, sr, words: align_mms_surgical_star(mms, star_tuple, audio, words, sr=sr)

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_tta4(single_fn, audio, words, sr=sr)
                return refine_word_boundaries_v2(
                    audio, base, sr=sr, use_highband=True, pre_pause_offset_extend_s=0.090
                )

            return _run
        if name == "mms_uroman_sibilant":
            mms = self.get_mms_default()

            def _run(audio: np.ndarray, sr: int, words: Union[List[WordTimestamp], List[str]]) -> List[WordTimestamp]:
                base = align_mms_uroman(mms, audio, words, sr=sr)
                return refine_word_boundaries_v2(
                    audio, base, sr=sr, use_highband=True, pre_pause_offset_extend_s=0.090
                )

            return _run
        for key in HF_CTC_MODELS:
            if name == f"{key}_ctc":
                ctc = self.get_hf_ctc(key)
                return lambda audio, sr, words, _c=ctc: _c.align(audio, words, sr=sr)
            if name == f"{key}_sibilant":
                ctc = self.get_hf_ctc(key)

                def _run(
                    audio: np.ndarray,
                    sr: int,
                    words: Union[List[WordTimestamp], List[str]],
                    _c: HFCTCAligner = ctc,
                ) -> List[WordTimestamp]:
                    base = _c.align(audio, words, sr=sr)
                    return refine_word_boundaries_v2(
                        audio, base, sr=sr, use_highband=True, pre_pause_offset_extend_s=0.090
                    )

                return _run
        raise click.ClickException(f"Unknown aligner: {name}")


ALIGNER_CHOICES = (
    "mms_refined",
    "mms_acoustic",
    "mms_star_acoustic",
    "mms_vad_acoustic",
    "mms_star_vad_acoustic",
    "mms_tta4_acoustic",
    "mms_ac_v2_clean",
    "mms_ac_v2_sibilant",
    "mms_phase3_combo",
    "mms_uroman_sibilant",
    "voxpopuli_lt_ctc",
    "voxpopuli_lt_sibilant",
    "deividas_xlsr_lt_ctc",
    "deividas_xlsr_lt_sibilant",
    "m3hrdadfi_xlsr_lt_ctc",
    "m3hrdadfi_xlsr_lt_sibilant",
    "mms_1b_lit_ctc",
    "mms_1b_lit_sibilant",
)


def summarize_records(records: Sequence[dict], label: str) -> dict:
    st_abs: List[float] = []
    en_abs: List[float] = []
    st_signed: List[float] = []
    en_signed: List[float] = []
    macro_w50: List[float] = []
    bleeds: List[float] = []
    total_lat = 0.0
    total_dur = 0.0
    peak_vram = 0.0

    for r in records:
        total_lat += r["latency_s"]
        total_dur += r["duration_s"]
        peak_vram = max(peak_vram, r.get("peak_vram_mb", 0.0))
        bleeds.append(r["pause_bleed_pct"])
        if r["matched_words"] > 0:
            w50_clip = sum(1 for we in r["word_errors"] if we["st_abs"] <= 50.0 and we["en_abs"] <= 50.0)
            macro_w50.append(100.0 * w50_clip / r["matched_words"])
        for we in r["word_errors"]:
            st_abs.append(we["st_abs"])
            en_abs.append(we["en_abs"])
            st_signed.append(we["st_diff"])
            en_signed.append(we["en_diff"])

    n_words = len(st_abs)
    if n_words > 0:
        sa = np.asarray(st_abs, dtype=np.float64)
        ea = np.asarray(en_abs, dtype=np.float64)
        micro_25 = float(np.mean((sa <= 25.0) & (ea <= 25.0)) * 100.0)
        micro_50 = float(np.mean((sa <= 50.0) & (ea <= 50.0)) * 100.0)
        micro_100 = float(np.mean((sa <= 100.0) & (ea <= 100.0)) * 100.0)
        st_med = float(np.median(sa))
        en_med = float(np.median(ea))
        st_bias = float(np.median(st_signed))
        en_bias = float(np.median(en_signed))
        catastrophic = int(np.sum((sa > 250.0) | (ea > 250.0)))
    else:
        micro_25 = micro_50 = micro_100 = st_med = en_med = st_bias = en_bias = 0.0
        catastrophic = 0

    return {
        "stratum": label,
        "clips": len(records),
        "scored_clips": len(macro_w50),
        "matched_words": n_words,
        "micro_25_pct": round(micro_25, 2),
        "micro_50_pct": round(micro_50, 2),
        "micro_100_pct": round(micro_100, 2),
        "macro_50_pct": round(float(np.mean(macro_w50)) if macro_w50 else 0.0, 2),
        "st_med_ms": round(st_med, 1),
        "en_med_ms": round(en_med, 1),
        "st_med_bias_ms": round(st_bias, 1),
        "en_med_bias_ms": round(en_bias, 1),
        "catastrophic_250ms": catastrophic,
        "pause_bleed_pct": round(float(np.mean(bleeds)) if bleeds else 0.0, 2),
        "rtf": round(total_lat / total_dur, 4) if total_dur > 0 else 0.0,
        "peak_vram_mb": round(peak_vram, 1),
    }


def print_summary_table(title: str, summaries: Sequence[dict]) -> None:
    click.echo(f"\n=== {title} ===")
    header = (
        f"{'Stratum':<13} {'Clips':>5} {'MatchW':>6} {'<=25ms':>7} {'<=50ms':>7} "
        f"{'<=100m':>7} {'Mac50%':>7} {'StMed':>6} {'EnMed':>6} {'Cat>250':>7} "
        f"{'Bleed%':>7} {'RTF':>6} {'VRAM(MB)':>8}"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for s in summaries:
        click.echo(
            f"{s['stratum']:<13} {s['clips']:>5d} {s['matched_words']:>6d} "
            f"{s['micro_25_pct']:>6.1f}% {s['micro_50_pct']:>6.1f}% {s['micro_100_pct']:>6.1f}% "
            f"{s['macro_50_pct']:>6.1f}% {s['st_med_ms']:>6.1f} {s['en_med_ms']:>6.1f} "
            f"{s['catastrophic_250ms']:>7d} {s['pause_bleed_pct']:>6.1f}% "
            f"{s['rtf']:>6.4f} {s['peak_vram_mb']:>8.1f}"
        )


def run_single_eval(
    aligner_name: str,
    align_fn: AlignFn,
    mode: str,
    split: str,
    clips: List[dict],
) -> dict:
    postprocess = mode == "e2e"
    records: List[dict] = []

    for c in clips:
        cid = c["id"]
        audio, sr = load_audio_16k(cid)
        duration_s = float(len(audio) / sr)

        ref_path = REFS_DIR / f"{cid}.srt"
        if not ref_path.exists():
            raise click.ClickException(f"Missing reference SRT: {ref_path}")
        ref_cues = parse_srt(ref_path.read_text(encoding="utf-8"))
        clean_refs_oracle, _ = filter_cues_and_regions(ref_cues)

        if mode == "oracle":
            input_words: Union[List[WordTimestamp], List[str]] = [cue.text for cue in clean_refs_oracle]
        elif mode == "e2e":
            hyp_path = E2E_HYP_DIR / f"{cid}.json"
            if not hyp_path.exists():
                raise click.ClickException(f"Missing cached hyp: {hyp_path}")
            input_words = deserialize_words(json.loads(hyp_path.read_text(encoding="utf-8")))
        else:
            raise click.ClickException(f"Invalid mode: {mode}")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        aligned = align_fn(audio, sr, input_words)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_s = float(time.perf_counter() - t0)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
        )

        clean_refs, clean_hyps, _, _ = _extract_clean_strings(
            ref_cues, aligned, postprocess=postprocess
        )
        matches = compute_alignment_matches(clean_refs, clean_hyps)
        pause_bleed = calculate_pause_bleed(clean_refs, clean_hyps)

        word_errors = []
        for ref_c, hyp_w in matches:
            st_diff = (hyp_w.start - ref_c.start) * 1000.0
            en_diff = (hyp_w.end - ref_c.end) * 1000.0
            word_errors.append(
                {
                    "word": ref_c.text,
                    "ref_start": round(ref_c.start, 3),
                    "ref_end": round(ref_c.end, 3),
                    "hyp_start": round(hyp_w.start, 3),
                    "hyp_end": round(hyp_w.end, 3),
                    "st_diff": round(st_diff, 1),
                    "en_diff": round(en_diff, 1),
                    "st_abs": round(abs(st_diff), 1),
                    "en_abs": round(abs(en_diff), 1),
                }
            )

        records.append(
            {
                "clip_id": cid,
                "category": c.get("category", "unknown"),
                "stratum": stratum_of(cid),
                "youtube_id": c.get("youtube_id"),
                "duration_s": round(duration_s, 3),
                "latency_s": round(latency_s, 4),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "ref_words": len(clean_refs),
                "hyp_words": len(clean_hyps),
                "matched_words": len(matches),
                "pause_bleed_pct": pause_bleed,
                "word_errors": word_errors,
            }
        )

    kar_recs = [r for r in records if r["stratum"] == "karalius"]
    non_recs = [r for r in records if r["stratum"] == "non_karalius"]
    summaries = {
        "overall": summarize_records(records, "Overall"),
        "karalius": summarize_records(kar_recs, "karalius"),
        "non_karalius": summarize_records(non_recs, "non_karalius"),
    }

    return {
        "aligner": aligner_name,
        "mode": mode,
        "split": split,
        "holdout_locked_count": len(HOLDOUT_CLIPS),
        "summaries": summaries,
        "clips": records,
    }


def run_diagnose_offsets(eval_data: dict) -> None:
    shifts = np.arange(-60, 61, 5, dtype=np.float64)
    rows = []
    for r in eval_data["clips"]:
        wes = r["word_errors"]
        if not wes:
            continue
        st_d = np.array([w["st_diff"] for w in wes], dtype=np.float64)
        en_d = np.array([w["en_diff"] for w in wes], dtype=np.float64)
        orig_w50 = float(np.mean((np.abs(st_d) <= 50.0) & (np.abs(en_d) <= 50.0)) * 100.0)
        best_shift = 0.0
        best_w50 = orig_w50
        for sh in shifts:
            w50 = float(np.mean((np.abs(st_d + sh) <= 50.0) & (np.abs(en_d + sh) <= 50.0)) * 100.0)
            if w50 > best_w50 + 1e-9 or (abs(w50 - best_w50) <= 1e-9 and abs(sh) < abs(best_shift)):
                best_w50 = w50
                best_shift = float(sh)
        # Also compute best shift by minimizing median combined absolute error
        best_mae_shift = 0.0
        best_mae = float(np.median(np.abs(st_d)) + np.median(np.abs(en_d)))
        for sh in shifts:
            mae = float(np.median(np.abs(st_d + sh)) + np.median(np.abs(en_d + sh)))
            if mae < best_mae - 1e-9 or (abs(mae - best_mae) <= 1e-9 and abs(sh) < abs(best_mae_shift)):
                best_mae = mae
                best_mae_shift = float(sh)

        rows.append(
            {
                "clip_id": r["clip_id"],
                "n": len(wes),
                "orig_w50": orig_w50,
                "best_shift": best_shift,
                "shifted_w50": best_w50,
                "gain": best_w50 - orig_w50,
                "st_bias": float(np.median(st_d)),
                "en_bias": float(np.median(en_d)),
                "st_abs_med": float(np.median(np.abs(st_d))),
                "en_abs_med": float(np.median(np.abs(en_d))),
                "best_mae_shift": best_mae_shift,
            }
        )

    rows_sorted = sorted(rows, key=lambda x: (-x["gain"], -x["n"], x["clip_id"]))
    top10 = rows_sorted[:10]
    top_ids = {x["clip_id"] for x in top10}
    must_extra = [x for x in rows if x["clip_id"] in DIAGNOSTIC_MUST_INCLUDE and x["clip_id"] not in top_ids]

    click.echo(
        f"\n=== Constant-Offset Diagnostic ({eval_data['aligner']}, {eval_data['mode']}, {eval_data['split']}) ==="
    )
    click.echo("Shift convention: pred_shifted = pred + shift (so shift=-20ms means prediction was ~20ms LATE).")
    header = (
        f"{'Clip':<22} {'n':>4} {'Orig50%':>7} {'Shift':>6} {'New50%':>7} {'Gain':>6} "
        f"{'StBias':>7} {'EnBias':>7} {'StMed':>6} {'EnMed':>6} {'MAEShf':>6}"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for x in top10 + must_extra:
        tag = "*" if x["clip_id"] in DIAGNOSTIC_MUST_INCLUDE else " "
        click.echo(
            f"{x['clip_id']:<21}{tag} {x['n']:>4d} {x['orig_w50']:>6.1f}% {x['best_shift']:>+5.0f}ms "
            f"{x['shifted_w50']:>6.1f}% {x['gain']:>+5.1f} {x['st_bias']:>+6.1f} {x['en_bias']:>+6.1f} "
            f"{x['st_abs_med']:>6.1f} {x['en_abs_med']:>6.1f} {x['best_mae_shift']:>+5.0f}ms"
        )
    click.echo("(* = explicitly tracked diagnostic clip)")

    # Global constant-shift check across all dev words (diagnostic only, not applied)
    all_st = np.array([w["st_diff"] for r in eval_data["clips"] for w in r["word_errors"]], dtype=np.float64)
    all_en = np.array([w["en_diff"] for r in eval_data["clips"] for w in r["word_errors"]], dtype=np.float64)
    if len(all_st) > 0:
        g_orig = float(np.mean((np.abs(all_st) <= 50.0) & (np.abs(all_en) <= 50.0)) * 100.0)
        g_best_sh, g_best_w50 = 0.0, g_orig
        for sh in shifts:
            w50 = float(np.mean((np.abs(all_st + sh) <= 50.0) & (np.abs(all_en + sh) <= 50.0)) * 100.0)
            if w50 > g_best_w50 + 1e-9:
                g_best_w50, g_best_sh = w50, float(sh)
        click.echo(
            f"Global sweep (n={len(all_st)}): orig={g_orig:.2f}%, best_shift={g_best_sh:+.0f}ms -> {g_best_w50:.2f}% "
            f"(delta={g_best_w50 - g_orig:+.2f} pp), global med bias st={np.median(all_st):+.1f}ms en={np.median(all_en):+.1f}ms"
        )


def _clip_counts(clip_rec: dict) -> Tuple[int, int, int]:
    wes = clip_rec["word_errors"]
    n = len(wes)
    c50 = sum(1 for w in wes if w["st_abs"] <= 50.0 and w["en_abs"] <= 50.0)
    c25 = sum(1 for w in wes if w["st_abs"] <= 25.0 and w["en_abs"] <= 25.0)
    return n, c25, c50


def paired_bootstrap_compare(
    base_data: dict,
    cand_data: dict,
    n_resamples: int = 10000,
    seed: int = 42,
) -> None:
    base_map = {r["clip_id"]: r for r in base_data["clips"]}
    cand_map = {r["clip_id"]: r for r in cand_data["clips"]}
    shared_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared_ids:
        raise click.ClickException("No shared clips between baseline and candidate JSON files.")

    click.echo(
        f"\n=== Paired Clip-Level Bootstrap ({n_resamples} resamples, seed={seed}) ==="
    )
    click.echo(
        f"Baseline : {base_data['aligner']} ({base_data['mode']}, {base_data['split']})"
    )
    click.echo(
        f"Candidate: {cand_data['aligner']} ({cand_data['mode']}, {cand_data['split']})"
    )
    click.echo(f"Shared clips: {len(shared_ids)}\n")

    header = (
        f"{'Stratum':<13} {'Clips':>5} {'Metric':<7} {'Base%':>7} {'Cand%':>7} "
        f"{'Delta':>7} {'95% CI':>17} {'p-val':>8}"
    )
    click.echo(header)
    click.echo("-" * len(header))

    rng = np.random.default_rng(seed)

    strata = [
        ("Overall", shared_ids),
        ("karalius", [cid for cid in shared_ids if stratum_of(cid) == "karalius"]),
        ("non_karalius", [cid for cid in shared_ids if stratum_of(cid) == "non_karalius"]),
    ]

    for label, ids in strata:
        if not ids:
            continue
        bn = np.zeros(len(ids), dtype=np.float64)
        bc25 = np.zeros(len(ids), dtype=np.float64)
        bc50 = np.zeros(len(ids), dtype=np.float64)
        cn = np.zeros(len(ids), dtype=np.float64)
        cc25 = np.zeros(len(ids), dtype=np.float64)
        cc50 = np.zeros(len(ids), dtype=np.float64)
        for i, cid in enumerate(ids):
            bn[i], bc25[i], bc50[i] = _clip_counts(base_map[cid])
            cn[i], cc25[i], cc50[i] = _clip_counts(cand_map[cid])

        idx_samples = rng.integers(0, len(ids), size=(n_resamples, len(ids)))

        for metric_name, bc, cc in (("<=50ms", bc50, cc50), ("<=25ms", bc25, cc25)):
            base_rate = float(bc.sum() / bn.sum() * 100.0) if bn.sum() > 0 else 0.0
            cand_rate = float(cc.sum() / cn.sum() * 100.0) if cn.sum() > 0 else 0.0
            obs_delta = cand_rate - base_rate

            bs_bn = bn[idx_samples].sum(axis=1)
            bs_cn = cn[idx_samples].sum(axis=1)
            bs_bc = bc[idx_samples].sum(axis=1)
            bs_cc = cc[idx_samples].sum(axis=1)
            valid = (bs_bn > 0) & (bs_cn > 0)
            deltas = (bs_cc[valid] / bs_cn[valid] - bs_bc[valid] / bs_bn[valid]) * 100.0

            ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
            # Two-sided bootstrap p-value around 0
            p_pos = float(np.mean(deltas <= 0.0))
            p_neg = float(np.mean(deltas >= 0.0))
            p_val = min(1.0, 2.0 * min(p_pos, p_neg))

            click.echo(
                f"{label:<13} {len(ids):>5d} {metric_name:<7} {base_rate:>6.2f}% {cand_rate:>6.2f}% "
                f"{obs_delta:>+6.2f} [{ci_lo:>+6.2f}, {ci_hi:>+6.2f}] {p_val:>8.4f}"
            )


@click.command()
@click.option(
    "--aligner",
    type=click.Choice(ALIGNER_CHOICES),
    default="mms_acoustic",
    show_default=True,
    help="Aligner backend to evaluate.",
)
@click.option(
    "--mode",
    type=click.Choice(["oracle", "e2e", "both"]),
    default="both",
    show_default=True,
    help="Evaluation text source: oracle ref text, cached e2e ASR hyps, or both.",
)
@click.option(
    "--split",
    type=click.Choice(["dev", "holdout", "all"]),
    default="dev",
    show_default=True,
    help="Dataset split (keep holdout untouched during development).",
)
@click.option(
    "--save",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON output path (defaults to benchmark/reports/align_experiments/<aligner>_<mode>_<split>.json).",
)
@click.option(
    "--compare",
    type=(click.Path(exists=True, dir_okay=False, path_type=Path), click.Path(exists=True, dir_okay=False, path_type=Path)),
    default=None,
    help="Run paired clip-level bootstrap comparison on (baseline_json, candidate_json).",
)
@click.option(
    "--diagnose-offsets",
    is_flag=True,
    default=False,
    help="Sweep constant shifts (-60ms..+60ms, 5ms step) and print top-10 gainers plus tracked clips.",
)
def main(
    aligner: str,
    mode: str,
    split: str,
    save: Optional[Path],
    compare: Optional[Tuple[Path, Path]],
    diagnose_offsets: bool,
) -> None:
    if compare is not None:
        base_data = json.loads(compare[0].read_text(encoding="utf-8"))
        cand_data = json.loads(compare[1].read_text(encoding="utf-8"))
        paired_bootstrap_compare(base_data, cand_data)
        return

    clips = load_audited_clips(split)
    click.echo(
        f"Loaded {len(clips)} clips for split='{split}' "
        f"(karalius={sum(stratum_of(c['id'])=='karalius' for c in clips)}, "
        f"non_karalius={sum(stratum_of(c['id'])=='non_karalius' for c in clips)}; "
        f"locked holdout={len(HOLDOUT_CLIPS)} clips)"
    )

    factory = AlignerFactory()
    align_fn = factory.build(aligner)
    modes = ["oracle", "e2e"] if mode == "both" else [mode]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for m in modes:
        data = run_single_eval(aligner, align_fn, m, split, clips)
        if save is not None:
            out_path = save if len(modes) == 1 else save.with_name(f"{save.stem}_{m}{save.suffix}")
        else:
            out_path = OUT_DIR / f"{aligner}_{m}_{split}.json"
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        s = data["summaries"]
        print_summary_table(
            f"{aligner} | mode={m} | split={split}",
            [s["overall"], s["karalius"], s["non_karalius"]],
        )
        click.echo(f"Saved -> {out_path}")

        if diagnose_offsets:
            run_diagnose_offsets(data)


if __name__ == "__main__":
    main()
