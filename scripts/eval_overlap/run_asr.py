"""Pass 2: Dual paprika_ct2 ASR + energy gate + cross-stem duplicate leakage detection.

Run in the main zalia-ruta uv environment (`uv run python scripts/eval_overlap/run_asr.py --mode mix|solo|real`).
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zalia_ruta.asr import LithuanianASR, WordTimestamp  # noqa: E402
from zalia_ruta.bench.score import is_filler_or_special, normalize_word, strip_lt_diacritics  # noqa: E402
from zalia_ruta.bench.systems import CT2_LOCAL_PATH  # noqa: E402
from zalia_ruta.postprocess import postprocess_words  # noqa: E402
from zalia_ruta.profanity import ProfanityDetector  # noqa: E402

EVAL_DIR = REPO_ROOT / "output" / "eval_overlap"
SR = 16000
SILENT_STEM_REL_DB = 20.0
SILENT_STEM_ABS_DBFS = -45.0
DUP_TIME_TOL_S = 0.45


def rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    return float(20.0 * np.log10(max(rms, 1e-8)))


def local_rms(audio: np.ndarray, start_s: float, end_s: float, sr: int = SR, pad_s: float = 0.05) -> float:
    s = max(0, int(round((start_s - pad_s) * sr)))
    e = min(len(audio), max(s + 1, int(round((end_s + pad_s) * sr))))
    seg = audio[s:e]
    return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 0.0


def words_to_dicts(words: List[WordTimestamp], detector: ProfanityDetector) -> List[dict]:
    out = []
    for w in words:
        norm = normalize_word(w.word)
        if not norm or is_filler_or_special(w.word):
            continue
        out.append({
            "word": norm,
            "raw_word": w.word,
            "start": round(float(w.start), 3),
            "end": round(float(w.end), 3),
            "score": round(float(w.score), 4) if w.score is not None else None,
            "is_profanity": bool(detector.is_profanity(w.word) or detector.is_profanity(norm)),
        })
    return out


def words_match_dup(w1: str, w2: str) -> bool:
    if w1 == w2:
        return True
    p1 = strip_lt_diacritics(w1)
    p2 = strip_lt_diacritics(w2)
    if p1 == p2:
        return True
    if len(p1) >= 5 and len(p2) >= 5:
        if difflib.SequenceMatcher(None, p1, p2).ratio() >= 0.85:
            return True
    return False


def deduplicate_cross_stem(
    w1_list: List[dict],
    w2_list: List[dict],
    audio1: np.ndarray,
    audio2: np.ndarray,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Drop leaked duplicate words from the quieter stem within ±0.45s overlap window."""
    drop1 = set()
    drop2 = set()
    leaked_pairs = []

    for i, a in enumerate(w1_list):
        if i in drop1:
            continue
        for j, b in enumerate(w2_list):
            if j in drop2:
                continue
            if not (a["start"] < b["end"] + DUP_TIME_TOL_S and a["end"] > b["start"] - DUP_TIME_TOL_S):
                continue
            if not words_match_dup(a["word"], b["word"]):
                continue

            s_win = min(a["start"], b["start"])
            e_win = max(a["end"], b["end"])
            e1 = local_rms(audio1, s_win, e_win)
            e2 = local_rms(audio2, s_win, e_win)
            if abs(e1 - e2) > 1e-6:
                keep = 1 if e1 >= e2 else 2
            else:
                sc1 = a["score"] if a["score"] is not None else 0.0
                sc2 = b["score"] if b["score"] is not None else 0.0
                keep = 1 if sc1 >= sc2 else 2

            if keep == 1:
                drop2.add(j)
            else:
                drop1.add(i)

            leaked_pairs.append({
                "w1": a["word"],
                "w2": b["word"],
                "t": round((a["start"] + b["start"]) / 2.0, 3),
                "kept_stem": keep,
                "rms1": round(e1, 5),
                "rms2": round(e2, 5),
            })
            break

    dedup1 = [w for i, w in enumerate(w1_list) if i not in drop1]
    dedup2 = [w for j, w in enumerate(w2_list) if j not in drop2]
    return dedup1, dedup2, leaked_pairs


def load_items(mode: str) -> List[Tuple[str, Path, Path]]:
    """Returns list of (item_id, mix_wav, sep_dir)."""
    if mode == "mix":
        m = json.loads((EVAL_DIR / "zalia-2mix-eval" / "manifest.json").read_text(encoding="utf-8"))
        return [
            (p["pair_id"], Path(p["mix_wav"]), EVAL_DIR / "separated" / "mix" / p["pair_id"])
            for p in m["pairs"]
        ]
    if mode == "solo":
        m = json.loads((EVAL_DIR / "zalia-2mix-eval" / "solo_manifest.json").read_text(encoding="utf-8"))
        return [
            (c["clip_id"], Path(c["wav_path"]), EVAL_DIR / "separated" / "solo" / c["clip_id"])
            for c in m["clips"]
        ]
    if mode == "real":
        real_root = EVAL_DIR / "real_overlap"
        items = []
        for d in sorted(real_root.glob("real_*")):
            mix_wav = d / "mix.wav"
            if d.is_dir() and mix_wav.exists():
                items.append((d.name, mix_wav, d))
        return items
    raise ValueError(f"Unknown mode: {mode}")


def load_audio_16k(path: Path) -> np.ndarray:
    a, sr = sf.read(str(path), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    assert sr == SR, f"Expected {SR}Hz, got {sr} for {path}"
    return a


def transcribe_timed(asr: LithuanianASR, audio: np.ndarray) -> Tuple[List[WordTimestamp], float, float]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    words = asr.transcribe_chunk(audio, sr=SR, time_offset=0.0)
    words = postprocess_words(words)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    return words, float(t1 - t0), peak_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mix", "solo", "real"], required=True)
    args = parser.parse_args()

    items = load_items(args.mode)
    if not items:
        print(f"No items for mode={args.mode}", file=sys.stderr)
        sys.exit(1)

    model_path = str(CT2_LOCAL_PATH) if CT2_LOCAL_PATH.exists() else "RobertasTa/paprika-whisper-lt-v3-ct2-int8"
    print(f"Loading paprika_ct2 (initial_prompt=None, matching zalia-bench): {model_path}")
    asr = LithuanianASR(model_path, use_mms_align=False, initial_prompt=None)
    # Warm up CUDA
    asr.transcribe_chunk(np.zeros(8000, dtype=np.float32), sr=SR, time_offset=0.0, initial_prompt=None)

    detector = ProfanityDetector()
    out_dir = EVAL_DIR / "asr"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.mode}_predictions.json"

    results: Dict[str, dict] = {}
    for idx, (item_id, mix_path, sep_dir) in enumerate(items, start=1):
        mix_audio = load_audio_16k(mix_path)
        est1_audio = load_audio_16k(sep_dir / "est1.wav")
        est2_audio = load_audio_16k(sep_dir / "est2.wav")
        dur_s = len(mix_audio) / SR

        # System 1: Baseline on mix
        base_wt, base_lat, base_vram = transcribe_timed(asr, mix_audio)
        base_words = words_to_dicts(base_wt, detector)

        # System 2: Dual paprika_ct2 on separated stems
        dbfs1 = rms_dbfs(est1_audio)
        dbfs2 = rms_dbfs(est2_audio)

        e1_wt, e1_lat, e1_vram = transcribe_timed(asr, est1_audio)
        e2_wt, e2_lat, e2_vram = transcribe_timed(asr, est2_audio)
        e1_raw = words_to_dicts(e1_wt, detector)
        e2_raw = words_to_dicts(e2_wt, detector)

        # Energy gate for near-silent stems
        gated_stem = None
        e1_gated = e1_raw
        e2_gated = e2_raw
        if dbfs1 < SILENT_STEM_ABS_DBFS or (dbfs2 - dbfs1) > SILENT_STEM_REL_DB:
            gated_stem = 1
            e1_gated = []
        elif dbfs2 < SILENT_STEM_ABS_DBFS or (dbfs1 - dbfs2) > SILENT_STEM_REL_DB:
            gated_stem = 2
            e2_gated = []

        # Cross-stem duplicate leakage detection on RAW stems (measure separator leakage honestly)
        _, _, raw_leaked_pairs = deduplicate_cross_stem(e1_raw, e2_raw, est1_audio, est2_audio)
        raw_total_words = len(e1_raw) + len(e2_raw)
        raw_leakage_pct = (len(raw_leaked_pairs) / raw_total_words * 100.0) if raw_total_words > 0 else 0.0

        # Deduplicate on energy-gated stems for final System 2 Dedup output
        e1_dedup, e2_dedup, gated_leaked_pairs = deduplicate_cross_stem(e1_gated, e2_gated, est1_audio, est2_audio)

        results[item_id] = {
            "duration_s": round(dur_s, 3),
            "est1_rms_dbfs": round(dbfs1, 2),
            "est2_rms_dbfs": round(dbfs2, 2),
            "gated_stem": gated_stem,
            "baseline": {
                "latency_s": round(base_lat, 4),
                "rtf": round(base_lat / dur_s, 4) if dur_s else 0.0,
                "peak_vram_mb": round(base_vram, 1),
                "text": " ".join(w["word"] for w in base_words),
                "words": base_words,
            },
            "sep_dual": {
                "latency_s": round(e1_lat + e2_lat, 4),
                "est1_latency_s": round(e1_lat, 4),
                "est2_latency_s": round(e2_lat, 4),
                "rtf": round((e1_lat + e2_lat) / dur_s, 4) if dur_s else 0.0,
                "peak_vram_mb": round(max(e1_vram, e2_vram), 1),
                "est1_raw_text": " ".join(w["word"] for w in e1_raw),
                "est2_raw_text": " ".join(w["word"] for w in e2_raw),
                "est1_raw_words": e1_raw,
                "est2_raw_words": e2_raw,
                "est1_dedup_text": " ".join(w["word"] for w in e1_dedup),
                "est2_dedup_text": " ".join(w["word"] for w in e2_dedup),
                "est1_dedup_words": e1_dedup,
                "est2_dedup_words": e2_dedup,
                "raw_leaked_word_count": len(raw_leaked_pairs),
                "raw_total_words": raw_total_words,
                "raw_leakage_pct": round(raw_leakage_pct, 2),
                "leaked_pairs": raw_leaked_pairs[:30],
                "gated_leaked_count": len(gated_leaked_pairs),
            },
        }
        print(
            f"  [{idx}/{len(items)}] {item_id} (dur={dur_s:.1f}s) "
            f"base={base_lat:.2f}s dual={e1_lat + e2_lat:.2f}s "
            f"dBFS=({dbfs1:.1f},{dbfs2:.1f}) gate={gated_stem} "
            f"leak={len(raw_leaked_pairs)}/{raw_total_words} ({raw_leakage_pct:.1f}%)"
        )

    out_path.write_text(
        json.dumps({"model": model_path, "mode": args.mode, "items": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    del asr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Saved ASR predictions -> {out_path}")


if __name__ == "__main__":
    main()
