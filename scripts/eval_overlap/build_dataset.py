"""Build deterministic zero-label synthetic 2-speaker overlap eval set (zalia-2mix-eval).

Uses audited, clean, solo clips from benchmark/manifest.json.
Produces:
  - output/eval_overlap/zalia-2mix-eval/mix_001..mix_030/{mix.wav, s1_aligned.wav, s2_aligned.wav}
  - output/eval_overlap/zalia-2mix-eval/manifest.json
  - output/eval_overlap/zalia-2mix-eval/solo_manifest.json
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

# Ensure repo src/ is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zalia_ruta.bench.score import filter_cues_and_regions, normalize_word  # noqa: E402
from zalia_ruta.bench.srt_io import Cue, parse_srt  # noqa: E402
from zalia_ruta.profanity import ProfanityDetector  # noqa: E402

BENCH_DIR = REPO_ROOT / "benchmark"
OUT_DIR = REPO_ROOT / "output" / "eval_overlap" / "zalia-2mix-eval"
SR = 16000
SEED = 42

EXCLUDED_PREFIXES = {
    "veltiepatys",
    "pvs",
    "vaziuok",
    "lietuvameme",
    "radwimpslover",
    "ltu",
    "joku",
    "dzonis",
    "dedes",
    "ragnaras",
}

FEMALE_PREFIXES = {"etasofija", "vitaziba"}
FEMALE_IDS = {"np_ieva_tech", "np_psichologes", "np_skaiva"}

TARGET_PAIRS = 30
TARGET_CROSS_GENDER = 10
MAX_MIX_DUR_S = 28.0
MIN_CLIP_DUR_S = 4.0
MAX_MALE_DUR_S = 24.0
MAX_FEMALE_DUR_S = 27.0
TARGET_SOLO = 18


def speaker_id_for_clip(clip: dict) -> str:
    cid = clip["id"]
    prefix = cid.split("_")[0]
    if prefix == "yt":
        ytid = clip.get("youtube_id") or cid
        return f"yt_{ytid}"
    if prefix == "np":
        return cid
    return prefix


def gender_for_clip(clip: dict) -> str:
    cid = clip["id"]
    prefix = cid.split("_")[0]
    if cid in FEMALE_IDS or prefix in FEMALE_PREFIXES:
        return "F"
    return "M"


def active_speech_rms(audio: np.ndarray, cues: List[Cue], sr: int = SR) -> float:
    mask = np.zeros(len(audio), dtype=bool)
    for c in cues:
        s = max(0, min(len(audio), int(round(c.start * sr))))
        e = max(s, min(len(audio), int(round(c.end * sr))))
        if e > s:
            mask[s:e] = True
    if mask.any():
        active = audio[mask]
    else:
        active = audio
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
    return max(rms, 1e-8)


def compute_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    est64 = est.astype(np.float64)
    noise = est64 - ref64
    num = np.sum(ref64 ** 2)
    den = np.sum(noise ** 2)
    if den <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(max(num, 1e-12) / den))


def aac_roundtrip_align(mix_raw: np.ndarray, work_dir: Path, sr: int = SR) -> Tuple[np.ndarray, int, float]:
    """Encode to AAC 128 kbps and decode back, aligning priming delay via cross-correlation."""
    raw_wav = work_dir / "_tmp_raw.wav"
    m4a = work_dir / "_tmp_mix.m4a"
    dec_wav = work_dir / "_tmp_dec.wav"
    n = len(mix_raw)

    sf.write(str(raw_wav), mix_raw.astype(np.float32), sr, subtype="PCM_16")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_wav),
            "-c:a", "aac", "-b:a", "128k",
            str(m4a),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(m4a),
            "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le",
            str(dec_wav),
        ],
        check=True,
    )

    dec, dec_sr = sf.read(str(dec_wav), dtype="float32")
    if dec_sr != sr:
        raise RuntimeError(f"Expected {sr} Hz decoded AAC, got {dec_sr}")
    if dec.ndim > 1:
        dec = dec.mean(axis=1)

    # Search integer lag in [-2048, +2048] maximizing dot product
    max_lag = 2048
    ref_pad = np.pad(mix_raw.astype(np.float64), (max_lag, max_lag))
    dec64 = dec.astype(np.float64)

    # Compare overlapping window using FFT correlation for speed & exactness
    fft_len = 1 << int(math.ceil(math.log2(len(ref_pad) + len(dec64))))
    corr = np.fft.irfft(np.fft.rfft(dec64, fft_len) * np.conj(np.fft.rfft(mix_raw.astype(np.float64), fft_len)), fft_len)

    best_lag = 0
    best_val = -1e30
    for lag in range(-max_lag, max_lag + 1):
        idx = lag % fft_len
        val = corr[idx]
        if val > best_val:
            best_val = val
            best_lag = lag

    # Shift dec by best_lag: aligned[t] = dec[t + best_lag]
    aligned = np.zeros(n, dtype=np.float32)
    if best_lag >= 0:
        src_start = best_lag
        copy_len = min(n, max(0, len(dec) - src_start))
        if copy_len > 0:
            aligned[:copy_len] = dec[src_start:src_start + copy_len]
    else:
        dst_start = -best_lag
        copy_len = min(len(dec), max(0, n - dst_start))
        if copy_len > 0:
            aligned[dst_start:dst_start + copy_len] = dec[:copy_len]

    sdr_db = compute_sdr(mix_raw, aligned)

    for tmp in (raw_wav, m4a, dec_wav):
        if tmp.exists():
            tmp.unlink()

    return aligned, int(best_lag), round(sdr_db, 2)


def interval_overlaps(s: float, e: float, intervals: List[List[float]]) -> bool:
    for a, b in intervals:
        if max(s, a) < min(e, b):
            return True
    return False


def load_candidate_pool(detector: ProfanityDetector) -> List[dict]:
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    pool: List[dict] = []

    for c in manifest["clips"]:
        cid = c["id"]
        notes = c.get("notes", "")
        cat = c.get("category", "")
        if "[DRAFT" in notes:
            continue
        if cat == "silence":
            continue
        prefix = cid.split("_")[0]
        if prefix in EXCLUDED_PREFIXES:
            continue

        wav_path = BENCH_DIR / "audio" / f"{cid}.wav"
        ref_path = BENCH_DIR / "references" / f"{cid}.srt"
        if not wav_path.exists() or not ref_path.exists():
            continue

        raw_cues = parse_srt(ref_path.read_text(encoding="utf-8"))
        if any(cu.text.strip() in ("#SKIP", "???") for cu in raw_cues):
            continue

        eval_cues, _ = filter_cues_and_regions(raw_cues)
        if len(eval_cues) < 4:
            continue

        info = sf.info(str(wav_path))
        dur = float(info.duration)
        gender = gender_for_clip(c)
        max_dur = MAX_FEMALE_DUR_S if gender == "F" else MAX_MALE_DUR_S
        if dur < MIN_CLIP_DUR_S or dur > max_dur:
            continue

        prof_cues = [
            {"word": cu.text, "start": round(cu.start, 3), "end": round(cu.end, 3)}
            for cu in eval_cues
            if detector.is_profanity(cu.text)
        ]

        # Also check raw cues normalized check in case punctuation differed
        pool.append({
            "id": cid,
            "speaker": speaker_id_for_clip(c),
            "prefix": prefix,
            "gender": gender,
            "category": cat,
            "duration_s": round(dur, 3),
            "wav_path": str(wav_path),
            "ref_path": str(ref_path),
            "cues": eval_cues,
            "text": " ".join(cu.text for cu in eval_cues),
            "n_words": len(eval_cues),
            "profanities": prof_cues,
            "has_profanity": len(prof_cues) > 0,
        })

    return pool


def select_pairs(pool: List[dict], rng: random.Random) -> List[Tuple[dict, dict, float, float]]:
    """Deterministically select 30 diverse different-speaker pairs with ~10 cross-gender and >=20 profane."""
    female_clips = [c for c in pool if c["gender"] == "F"]
    male_clips = [c for c in pool if c["gender"] == "M"]
    rng.shuffle(female_clips)
    rng.shuffle(male_clips)

    selected: List[Tuple[dict, dict, float, float]] = []
    used_pair_keys = set()
    clip_use_count: Dict[str, int] = {}

    def can_pair(a: dict, b: dict, overlap_ratio: float) -> Tuple[bool, float]:
        if a["speaker"] == b["speaker"]:
            return False, 0.0
        key = tuple(sorted((a["id"], b["id"])))
        if key in used_pair_keys:
            return False, 0.0
        ov_dur = overlap_ratio * min(a["duration_s"], b["duration_s"])
        mix_dur = a["duration_s"] + b["duration_s"] - ov_dur
        if mix_dur > MAX_MIX_DUR_S:
            return False, 0.0
        return True, mix_dur

    def count_overlap_profs(s1: dict, s2: dict, overlap_ratio: float) -> int:
        ov_dur = overlap_ratio * min(s1["duration_s"], s2["duration_s"])
        ov_start = s1["duration_s"] - ov_dur
        ov_end = s1["duration_s"]
        cnt = 0
        for p in s1["profanities"]:
            if max(p["start"], ov_start) < min(p["end"], ov_end):
                cnt += 1
        for p in s2["profanities"]:
            if max(p["start"] + ov_start, ov_start) < min(p["end"] + ov_start, ov_end):
                cnt += 1
        return cnt

    # Sort helper preferring less-used clips and diverse speakers
    male_prof = [c for c in male_clips if c["has_profanity"]]
    male_clean = [c for c in male_clips if not c["has_profanity"]]
    fem_prof = [c for c in female_clips if c["has_profanity"]]
    fem_clean = [c for c in female_clips if not c["has_profanity"]]

    # 1. Select TARGET_CROSS_GENDER pairs (F + M)
    fem_cycle = fem_prof + fem_clean
    male_for_fg = male_prof + male_clean
    attempts = 0
    while len(selected) < TARGET_CROSS_GENDER and attempts < 5000:
        attempts += 1
        f_sorted = sorted(fem_cycle, key=lambda c: (clip_use_count.get(c["id"], 0), rng.random()))
        m_sorted = sorted(male_for_fg, key=lambda c: (clip_use_count.get(c["id"], 0), not c["has_profanity"], rng.random()))
        if not f_sorted or not m_sorted:
            break
        found = False
        for fc in f_sorted[:4]:
            for mc in m_sorted[:15]:
                # Randomly decide order s1/s2
                s1, s2 = (fc, mc) if rng.random() < 0.5 else (mc, fc)
                ov_r = rng.uniform(0.30, 0.75)
                ok, _ = can_pair(s1, s2, ov_r)
                if not ok:
                    continue
                # Avoid reusing any single male clip across cross-gender pairs
                if clip_use_count.get(mc["id"], 0) >= 1:
                    continue
                sir_db = rng.uniform(-5.0, 5.0)
                selected.append((s1, s2, round(sir_db, 2), round(ov_r, 3)))
                used_pair_keys.add(tuple(sorted((s1["id"], s2["id"]))))
                clip_use_count[s1["id"]] = clip_use_count.get(s1["id"], 0) + 1
                clip_use_count[s2["id"]] = clip_use_count.get(s2["id"], 0) + 1
                found = True
                break
            if found:
                break
        if not found:
            break

    # 2. Select remaining SAME-GENDER (M + M) pairs
    # Prefer distinct speakers and profane clips so >=20 pairs have profanity and >=25 GT profs land in overlap
    speaker_use_count: Dict[str, int] = {}
    for s1, s2, _, _ in selected:
        speaker_use_count[s1["speaker"]] = speaker_use_count.get(s1["speaker"], 0) + 1
        speaker_use_count[s2["speaker"]] = speaker_use_count.get(s2["speaker"], 0) + 1

    def male_priority(c: dict, want_prof: bool):
        return (
            clip_use_count.get(c["id"], 0),
            0 if (c["has_profanity"] == want_prof) else 1,
            speaker_use_count.get(c["speaker"], 0) // 4,
            rng.random(),
        )

    attempts = 0
    while len(selected) < TARGET_PAIRS and attempts < 500:
        attempts += 1
        n_prof_pairs = sum(1 for a, b, _, _ in selected if a["has_profanity"] or b["has_profanity"])
        n_ov_profs = sum(count_overlap_profs(a, b, r) for a, b, _, r in selected)
        want_prof = (n_prof_pairs < 24) or (n_ov_profs < 32)

        avail = [c for c in male_clips if clip_use_count.get(c["id"], 0) == 0]
        if len(avail) < 2:
            break
        cands = sorted(avail, key=lambda c: male_priority(c, want_prof))
        s1 = cands[0]
        partners = [c for c in cands[1:] if c["speaker"] != s1["speaker"]]
        rng.shuffle(partners)
        partners.sort(key=lambda c: (
            0 if (want_prof and c["has_profanity"]) else (1 if want_prof else 0),
            speaker_use_count.get(c["speaker"], 0) // 5,
        ))
        found = False
        for s2 in partners[:30]:
            ov_r = rng.uniform(0.25, 0.75)
            ok, _ = can_pair(s1, s2, ov_r)
            if not ok:
                continue
            if want_prof and not (s1["has_profanity"] or s2["has_profanity"]):
                continue
            if want_prof and n_ov_profs < 32 and count_overlap_profs(s1, s2, ov_r) == 0:
                continue
            sir_db = rng.uniform(-5.0, 5.0)
            selected.append((s1, s2, round(sir_db, 2), round(ov_r, 3)))
            used_pair_keys.add(tuple(sorted((s1["id"], s2["id"]))))
            clip_use_count[s1["id"]] = clip_use_count.get(s1["id"], 0) + 1
            clip_use_count[s2["id"]] = clip_use_count.get(s2["id"], 0) + 1
            speaker_use_count[s1["speaker"]] = speaker_use_count.get(s1["speaker"], 0) + 1
            speaker_use_count[s2["speaker"]] = speaker_use_count.get(s2["speaker"], 0) + 1
            found = True
            break
        if not found:
            for s2 in partners[:30]:
                ov_r = rng.uniform(0.25, 0.75)
                ok, _ = can_pair(s1, s2, ov_r)
                if ok:
                    sir_db = rng.uniform(-5.0, 5.0)
                    selected.append((s1, s2, round(sir_db, 2), round(ov_r, 3)))
                    used_pair_keys.add(tuple(sorted((s1["id"], s2["id"]))))
                    clip_use_count[s1["id"]] = clip_use_count.get(s1["id"], 0) + 1
                    clip_use_count[s2["id"]] = clip_use_count.get(s2["id"], 0) + 1
                    speaker_use_count[s1["speaker"]] = speaker_use_count.get(s1["speaker"], 0) + 1
                    speaker_use_count[s2["speaker"]] = speaker_use_count.get(s2["speaker"], 0) + 1
                    break

    return selected


def select_solo_clips(pool: List[dict], rng: random.Random) -> List[dict]:
    """Select 18 diverse solo regression clips (~9 speech, ~9 profanity)."""
    # Prefer one clip per distinct speaker first
    clean = [c for c in pool if not c["has_profanity"] and c["duration_s"] <= 25.0]
    prof = [c for c in pool if c["has_profanity"] and c["duration_s"] <= 25.0]
    rng.shuffle(clean)
    rng.shuffle(prof)

    def pick_diverse(cands: List[dict], target: int) -> List[dict]:
        chosen = []
        seen_spk = set()
        for c in cands:
            if c["speaker"] not in seen_spk:
                chosen.append(c)
                seen_spk.add(c["speaker"])
                if len(chosen) == target:
                    return chosen
        for c in cands:
            if c not in chosen:
                chosen.append(c)
                if len(chosen) == target:
                    return chosen
        return chosen

    half = TARGET_SOLO // 2
    solo = pick_diverse(clean, half) + pick_diverse(prof, TARGET_SOLO - half)
    return solo


def main() -> None:
    rng = random.Random(SEED)
    detector = ProfanityDetector()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool = load_candidate_pool(detector)
    n_fem = sum(1 for c in pool if c["gender"] == "F")
    n_male = sum(1 for c in pool if c["gender"] == "M")
    n_prof = sum(1 for c in pool if c["has_profanity"])
    print(f"Eligible clean solo pool: {len(pool)} clips (F={n_fem}, M={n_male}, profane={n_prof})")

    pairs = select_pairs(pool, rng)
    print(f"Selected {len(pairs)} pairs")

    manifest_pairs = []
    total_ov_profs = 0
    total_profs = 0
    n_cross = 0
    n_prof_pairs = 0

    for idx, (s1, s2, sir_db, ov_ratio) in enumerate(pairs, start=1):
        pair_id = f"mix_{idx:03d}"
        pair_dir = OUT_DIR / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)

        a1, sr1 = sf.read(s1["wav_path"], dtype="float32")
        a2, sr2 = sf.read(s2["wav_path"], dtype="float32")
        assert sr1 == SR and sr2 == SR, f"Unexpected sr: {sr1}, {sr2}"
        if a1.ndim > 1:
            a1 = a1.mean(axis=1)
        if a2.ndim > 1:
            a2 = a2.mean(axis=1)

        dur1 = len(a1) / SR
        dur2 = len(a2) / SR
        rms1 = active_speech_rms(a1, s1["cues"], SR)
        rms2 = active_speech_rms(a2, s2["cues"], SR)

        # Scale s2 so 20*log10(rms1 / rms2_scaled) == sir_db
        target_rms2 = rms1 / (10.0 ** (sir_db / 20.0))
        a2_scaled = a2 * (target_rms2 / rms2)

        overlap_dur = ov_ratio * min(dur1, dur2)
        offset_s2 = dur1 - overlap_dur
        offset_samples = int(round(offset_s2 * SR))
        total_samples = offset_samples + len(a2_scaled)

        s1_aligned = np.zeros(total_samples, dtype=np.float32)
        s2_aligned = np.zeros(total_samples, dtype=np.float32)
        s1_aligned[:len(a1)] = a1
        s2_aligned[offset_samples:offset_samples + len(a2_scaled)] = a2_scaled

        mix_raw = s1_aligned + s2_aligned
        peak = float(np.max(np.abs(mix_raw)))
        if peak > 0.95:
            gain = 0.95 / peak
            s1_aligned *= gain
            s2_aligned *= gain
            mix_raw *= gain

        overlap_intervals = [[round(offset_s2, 3), round(dur1, 3)]]

        # AAC 128 kbps round-trip with exact sample-lag alignment
        mix_aac, lag_samples, aac_sdr_db = aac_roundtrip_align(mix_raw, pair_dir, SR)

        mix_wav = pair_dir / "mix.wav"
        s1_wav = pair_dir / "s1_aligned.wav"
        s2_wav = pair_dir / "s2_aligned.wav"
        sf.write(str(mix_wav), mix_aac.astype(np.float32), SR, subtype="FLOAT")
        sf.write(str(s1_wav), s1_aligned.astype(np.float32), SR, subtype="FLOAT")
        sf.write(str(s2_wav), s2_aligned.astype(np.float32), SR, subtype="FLOAT")

        s1_words = [
            {"word": cu.text, "start": round(cu.start, 3), "end": round(cu.end, 3)}
            for cu in s1["cues"]
        ]
        s2_words = [
            {"word": cu.text, "start": round(cu.start + offset_s2, 3), "end": round(cu.end + offset_s2, 3)}
            for cu in s2["cues"]
        ]

        s1_profs = [
            {
                "word": p["word"],
                "start": p["start"],
                "end": p["end"],
                "in_overlap": interval_overlaps(p["start"], p["end"], overlap_intervals),
            }
            for p in s1["profanities"]
        ]
        s2_profs = [
            {
                "word": p["word"],
                "start": round(p["start"] + offset_s2, 3),
                "end": round(p["end"] + offset_s2, 3),
                "in_overlap": interval_overlaps(p["start"] + offset_s2, p["end"] + offset_s2, overlap_intervals),
            }
            for p in s2["profanities"]
        ]

        pair_profs = s1_profs + s2_profs
        ov_profs = sum(1 for p in pair_profs if p["in_overlap"])
        total_profs += len(pair_profs)
        total_ov_profs += ov_profs
        if pair_profs:
            n_prof_pairs += 1
        gender_pair = "cross" if s1["gender"] != s2["gender"] else "same"
        if gender_pair == "cross":
            n_cross += 1

        manifest_pairs.append({
            "pair_id": pair_id,
            "s1_id": s1["id"],
            "s2_id": s2["id"],
            "s1_speaker": s1["speaker"],
            "s2_speaker": s2["speaker"],
            "s1_gender": s1["gender"],
            "s2_gender": s2["gender"],
            "gender_pair": gender_pair,
            "sir_db": sir_db,
            "overlap_ratio": ov_ratio,
            "offset_s2": round(offset_s2, 3),
            "duration_s": round(total_samples / SR, 3),
            "overlap_intervals": overlap_intervals,
            "aac_lag_samples": lag_samples,
            "aac_sdr_db": aac_sdr_db,
            "s1_text": s1["text"],
            "s2_text": s2["text"],
            "s1_words": s1_words,
            "s2_words": s2_words,
            "s1_profanities": s1_profs,
            "s2_profanities": s2_profs,
            "mix_wav": str(mix_wav),
            "s1_aligned_wav": str(s1_wav),
            "s2_aligned_wav": str(s2_wav),
        })

    solo_clips = select_solo_clips(pool, rng)
    solo_manifest = []
    for c in solo_clips:
        solo_manifest.append({
            "clip_id": c["id"],
            "speaker": c["speaker"],
            "gender": c["gender"],
            "category": c["category"],
            "duration_s": c["duration_s"],
            "wav_path": c["wav_path"],
            "text": c["text"],
            "words": [
                {"word": cu.text, "start": round(cu.start, 3), "end": round(cu.end, 3)}
                for cu in c["cues"]
            ],
            "profanities": c["profanities"],
        })

    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"seed": SEED, "sr": SR, "pairs": manifest_pairs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "solo_manifest.json").write_text(
        json.dumps({"seed": SEED, "sr": SR, "clips": solo_manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    min_sdr = min(p["aac_sdr_db"] for p in manifest_pairs)
    max_dur = max(p["duration_s"] for p in manifest_pairs)
    print(f"Done! {len(manifest_pairs)} pairs -> {OUT_DIR / 'manifest.json'}")
    print(f"  Cross-gender: {n_cross}, Same-gender: {len(manifest_pairs) - n_cross}")
    print(f"  Pairs with profanity: {n_prof_pairs}/{len(manifest_pairs)}")
    print(f"  Total GT profanities: {total_profs}, inside overlap: {total_ov_profs}")
    print(f"  Max mix duration: {max_dur:.2f}s, Min AAC round-trip SDR: {min_sdr:.2f} dB")
    print(f"  Solo regression clips: {len(solo_manifest)} (clean={sum(1 for c in solo_manifest if not c['profanities'])}, prof={sum(1 for c in solo_manifest if c['profanities'])})")


if __name__ == "__main__":
    main()
