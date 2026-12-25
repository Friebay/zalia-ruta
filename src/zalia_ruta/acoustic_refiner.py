from typing import List, Optional
import numpy as np
import torch
import torchaudio

from zalia_ruta.asr import WordTimestamp

_UNVOICED_CHARS = frozenset("sšzžcčfhtkp")


def compute_frame_rms(
    audio: np.ndarray,
    win_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """
    Computes root-mean-square (RMS) energy across sliding windows using fast cumulative sums.
    """
    if len(audio) < win_samples:
        return np.array([np.sqrt(np.mean(audio**2))] if len(audio) > 0 else [0.0], dtype=np.float32)

    sq = audio.astype(np.float32) ** 2
    csum = np.pad(np.cumsum(sq), (1, 0), mode="constant")
    window_sums = csum[win_samples:] - csum[:-win_samples]
    window_means = np.maximum(0.0, window_sums[::hop_samples] / win_samples)
    return np.sqrt(window_means)


def compute_centered_rms(
    audio: np.ndarray,
    win_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """
    Computes RMS energy where frame i is centered at sample i * hop_samples,
    eliminating the +win_ms/2 left-edge framing offset.
    """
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


def refine_word_boundaries(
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
    use_highband: bool = True,
) -> List[WordTimestamp]:
    """
    Acoustically refines MMS-aligned word boundaries to eliminate negative end bias
    and onset truncation without bleeding into inter-word pauses.

    Uses centered RMS framing, a 5th-percentile noise floor, optional >2.5 kHz
    high-band detection for unvoiced Lithuanian sibilants/fricatives/plosives
    (s, š, z, ž, c, č, f, h, t, k, p), and a wider tail extension cap before pauses.

    Args:
        audio: 1D float numpy array (mono audio samples).
        words: List of WordTimestamp objects from MMS forced alignment.
        sr: Sample rate in Hz (default: 16000).
        win_ms: RMS measurement window in milliseconds (default: 15 ms).
        hop_ms: RMS hop step in milliseconds (default: 2.5 ms).
        energy_threshold_ratio: Fraction of local word peak RMS considered speech (default: 0.12 = 12%).
        max_onset_extend_s: Maximum backward extension for word onset (default: 30 ms).
        max_offset_extend_s: Maximum forward extension in continuous speech (default: 45 ms).
        pre_pause_offset_extend_s: Maximum forward extension before a >150 ms pause (default: 90 ms).
        min_pause_clearance_s: Safety margin to prevent adjacent words from touching (default: 25 ms).
        use_highband: Enable >2.5 kHz high-band detection for unvoiced edge consonants (default: True).

    Returns:
        New List of WordTimestamp objects with acoustically refined start and end times.
    """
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
    if use_highband and sr > 5000:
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

        # Next word's start constraint
        if i + 1 < len(words):
            next_start = max(orig_end, words[i + 1].start)
            initial_gap = next_start - orig_end
            is_pre_pause = initial_gap > 0.150
        else:
            next_start = total_audio_s
            initial_gap = total_audio_s - orig_end
            is_pre_pause = True

        # Find peak RMS within the MMS word span
        s_frame = min(num_frames - 1, max(0, time_to_frame(orig_start)))
        e_frame = min(num_frames - 1, max(s_frame + 1, time_to_frame(orig_end)))

        word_rms_slice = rms[s_frame:e_frame]
        peak_rms = float(np.max(word_rms_slice)) if len(word_rms_slice) > 0 else 0.0

        if peak_rms <= noise_floor * 1.2:
            # Word span has virtually no energy above noise; preserve original bounds safely
            s_clamped = max(prev_end + min_pause_clearance_s if i > 0 else 0.0, orig_start)
            e_clamped = min(next_start - min_pause_clearance_s if i + 1 < len(words) else total_audio_s, orig_end)
            refined.append(WordTimestamp(word=w.word, start=round(s_clamped, 3), end=round(max(s_clamped + 0.03, e_clamped), 3), score=w.score))
            prev_end = refined[-1].end
            continue

        threshold = max(noise_floor * 1.25, peak_rms * energy_threshold_ratio)

        w_clean = "".join(ch for ch in w.word.strip().lower() if ch.isalpha())
        onset_unvoiced = bool(w_clean) and w_clean[0] in _UNVOICED_CHARS
        offset_unvoiced = bool(w_clean) and w_clean[-1] in _UNVOICED_CHARS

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
