"""Download 7 specific YouTube Shorts with Phase 5 drafts AND mine @NaujienųPortalas/shorts for rare/difficult Lithuanian words."""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf

from zalia_ruta.asr import LithuanianASR
from zalia_ruta.bench.youtube import parse_youtube_json3
from zalia_ruta.chunker import chunk_audio_file
from zalia_ruta.profanity import ProfanityDetector
from zalia_ruta.subtitles import generate_srt

EXPLICIT_SHORTS: List[Tuple[str, str]] = [
    ("yt_short_FKfnsxY9wgk", "https://www.youtube.com/shorts/FKfnsxY9wgk"),
    ("yt_short_2bWRBFKDov4", "https://www.youtube.com/shorts/2bWRBFKDov4"),
    ("yt_short_oI3jJs5qqg", "https://www.youtube.com/shorts/oI3jJs-5qqg"),
    ("yt_short_nGT_mTQYVM0", "https://www.youtube.com/shorts/nGT_mTQYVM0"),
    ("yt_short_9L613rjWUCk", "https://www.youtube.com/shorts/9L613rjWUCk"),
    ("yt_short_O3r_wHzHG4c", "https://www.youtube.com/shorts/O3r-wHzHG4c"),
    ("yt_short_PdOTKbmY4xE", "https://www.youtube.com/shorts/PdOTKbmY4xE"),
]

OUT_DIR = Path("incoming_podcasts/yt_shorts_batch")
SUB_DIR = Path("incoming_podcasts/naujienu_portalas_subs")
CHANNEL_URL = "https://www.youtube.com/@Naujien%C5%B3Portalas/shorts"
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def process_explicit_shorts() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: List[Tuple[str, Path, Path]] = []

    print(f"=== PART 1: Downloading {len(EXPLICIT_SHORTS)} explicit Shorts ===")
    for name, url in EXPLICIT_SHORTS:
        mp4 = OUT_DIR / f"{name}.mp4"
        wav = OUT_DIR / f"{name}.wav"
        if not mp4.exists():
            res = subprocess.run(
                [
                    "yt-dlp",
                    "-f",
                    "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
                    "--merge-output-format",
                    "mp4",
                    "-o",
                    str(mp4),
                    url,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0 or not mp4.exists():
                err = (res.stderr or res.stdout or "").strip().splitlines()
                print(f"  [FAIL] {name}: {err[-1][:120] if err else 'failed'}")
                continue
        if not wav.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(mp4), "-ar", "16000", "-ac", "1", str(wav), "-loglevel", "error"],
                check=False,
            )
        if wav.exists():
            downloaded.append((name, mp4, wav))
            print(f"  [OK]   {name} ({mp4.stat().st_size / 1e6:.1f} MB)")

    if not downloaded:
        return

    local_ct2 = Path("models/paprika-whisper-lt-v3-ct2-int8_float16")
    model_id = str(local_ct2) if local_ct2.exists() else "RobertasTa/paprika-whisper-lt-v3-ct2-int8"
    asr = LithuanianASR(
        model_id=model_id,
        backend="faster-whisper",
        use_mms_align=True,
        initial_prompt=None,
    )
    det = ProfanityDetector()

    print("\n=== EXPLICIT SHORTS SUMMARY ===")
    hdr = f"{'Clip':<24} {'Dur':>5} {'Words':>5} {'Prof':>4} {'Hard Words (>=12 chars)':<42} {'Preview'}"
    print(hdr)
    print("-" * 125)
    for name, mp4, wav in downloaded:
        dur = sf.info(str(wav)).duration
        chunks, sr = chunk_audio_file(wav)
        words = asr.transcribe_chunks(chunks, sr=sr)
        srt_path = OUT_DIR / f"{name}.srt"
        generate_srt(words, output_srt_path=srt_path, mark_bleeps=False)
        profs = [w.word for w in words if det.is_profanity(w.word)]
        hard = sorted({w.word for w in words if len(w.word) >= 12}, key=lambda x: -len(x))[:4]
        preview = " ".join(w.word for w in words[:10])
        print(f"{name:<24} {dur:4.1f}s {len(words):5d} {len(profs):4d} {', '.join(hard):<42} {preview[:45]}")


def mine_naujienu_portalas(limit: int = 50) -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== PART 2: Mining top {limit} Shorts from @NaujienųPortalas/shorts (captions only) ===")

    # 1. List video IDs and titles
    res = subprocess.run(
        ["yt-dlp", "--flat-playlist", "--playlist-end", str(limit), "--dump-single-json", CHANNEL_URL],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not res.stdout.strip():
        print("  [FAIL] Could not list channel shorts:", (res.stderr or "")[:200])
        return

    pl = json.loads(res.stdout)
    entries = pl.get("entries", [])
    print(f"  Found {len(entries)} Shorts. Fetching lt-orig auto-captions (no video download)...")

    titles: Dict[str, str] = {}
    for e in entries:
        vid = e.get("id")
        if vid:
            titles[vid] = e.get("title", "")

    # 2. Batch-fetch auto-subs only
    subprocess.run(
        [
            "yt-dlp",
            "--playlist-end",
            str(limit),
            "--write-auto-sub",
            "--sub-lang",
            "lt-orig,lt",
            "--sub-format",
            "json3",
            "--skip-download",
            "--ignore-errors",
            "-o",
            str(SUB_DIR / "%(id)s.%(ext)s"),
            CHANNEL_URL,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    # 3. Parse captions and compute corpus doc-frequency + length-weighted rarity score
    docs: Dict[str, List[str]] = {}
    df: Counter[str] = Counter()
    for vid in titles:
        cand = SUB_DIR / f"{vid}.lt-orig.json3"
        if not cand.exists():
            cand = SUB_DIR / f"{vid}.lt.json3"
        if not cand.exists():
            continue
        try:
            words = parse_youtube_json3(cand)
        except Exception:
            continue
        toks = [m.group(0).lower() for w in words for m in [WORD_RE.search(w.word)] if m]
        if len(toks) < 15:
            continue
        docs[vid] = toks
        for t in set(toks):
            df[t] += 1

    print(f"  Parsed Lithuanian captions for {len(docs)}/{len(entries)} Shorts.")
    if not docs:
        return

    n_docs = len(docs)
    scored = []
    for vid, toks in docs.items():
        # Score rare & morphologically complex Lithuanian words:
        # Must appear in <= 2 docs and length >= 11 chars (or >= 9 chars with >= 2 diacritics / rare letters f,h,c,č,ž,š)
        hard_words: List[Tuple[float, str]] = []
        seen = set()
        for t in toks:
            if t in seen:
                continue
            seen.add(t)
            if df[t] > 2:
                continue
            dia = sum(ch in "ąčęėįšųūž" for ch in t)
            rare_cons = sum(ch in "fhčžšc" for ch in t)
            if len(t) >= 12 or (len(t) >= 10 and (dia >= 2 or rare_cons >= 2)):
                idf = math.log((n_docs + 1) / (df[t] + 1))
                w_score = idf * (len(t) - 8) * (1.0 + 0.15 * dia)
                hard_words.append((w_score, t))
        hard_words.sort(reverse=True)
        # Density of rare/complex words per 100 words + top-word complexity
        density = (len(hard_words) / max(1, len(toks))) * 100.0
        total_score = sum(x[0] for x in hard_words[:12]) + density * 2.0
        scored.append((total_score, len(hard_words), len(toks), vid, [w for _, w in hard_words[:8]]))

    scored.sort(reverse=True)
    print("\n=== TOP 12 HARDEST / RAREST LITHUANIAN VOCABULARY SHORTS (@NaujienųPortalas) ===")
    for rank, (sc, nhard, ntok, vid, topw) in enumerate(scored[:12], 1):
        title = titles.get(vid, "")[:55]
        print(f"  {rank:2d}. https://www.youtube.com/shorts/{vid} | words={ntok:3d} hard={nhard:2d} | {title}")
        print(f"      Rare/hard words: {', '.join(topw)}")


if __name__ == "__main__":
    process_explicit_shorts()
    mine_naujienu_portalas(limit=50)
