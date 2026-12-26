"""Download a batch of TikTok URLs, extract 16kHz WAVs, and run single-load Phase 5 ASR+alignment.

Outputs VLC-auto-paired .mp4 + .srt + .wav under incoming_podcasts/tiktok_batch/
and prints a summary table with duration, word count, profanity hits, and preview.
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

import soundfile as sf

from zalia_ruta.asr import LithuanianASR
from zalia_ruta.chunker import chunk_audio_file
from zalia_ruta.profanity import ProfanityDetector
from zalia_ruta.subtitles import generate_srt

URLS: List[Tuple[str, str]] = [
    ("tt_ginas_01", "https://www.tiktok.com/@ginas_lt03/video/7716563103923637543"),
    ("tt_ginas_02", "https://www.tiktok.com/@ginas_lt03/video/7722499255725870375"),
    ("tt_forumcinemas_01", "https://www.tiktok.com/@forumcinemaslt/video/7719818123817323798"),
    ("tt_blaviesciunas_01", "https://www.tiktok.com/@blaviesciunasnt/video/772035652963901775"),
    ("tt_automobsupirkimas_01", "https://www.tiktok.com/@automobsupirkimas/video/7720974128701885718"),
    ("tt_vilniauspaukstynas_01", "https://www.tiktok.com/@vilniauspaukstynas/video/7722514574863273249"),
    ("tt_lietuvalt_01", "https://www.tiktok.com/@lietuva.lt/video/7278896567241805089"),
    ("tt_radijasbegalvos_01", "https://www.tiktok.com/@radijasbegalvos/video/7200076707720629510"),
    ("tt_lietuvoslegendos_01", "https://www.tiktok.com/@lietuvoslegendos/video/6914719476827114758"),
    ("tt_lietuvoslegendos_02", "https://www.tiktok.com/@lietuvoslegendos/video/7447999863708503318"),
    ("tt_danas_stasiunas_01", "https://www.tiktok.com/@danas_stasiunas/video/7232317120334318875"),
    ("tt_songokuno_01", "https://www.tiktok.com/@songokuno/video/7502375933752446231"),
    ("tt_the138_01", "https://www.tiktok.com/@the138/video/7563336932307062038"),
    ("tt_murzius_01", "https://www.tiktok.com/@murzius.luvztunaz/video/7671208307629002006"),
    ("tt_aimazing97_01", "https://www.tiktok.com/@aimazing97/video/7722565032692878594"),
    ("tt_mindaugaslaskovas_01", "https://www.tiktok.com/@mindaugaslaskovas/video/7559579746883980566"),
    ("tt_spinta_spintele_01", "https://www.tiktok.com/@spinta_spintele/video/7679049274516065558"),
    ("tt_brahamas_01", "https://www.tiktok.com/@brahamas_/video/7509089349208706326"),
    ("tt_namukurejas_01", "https://www.tiktok.com/@namukurejas/video/7722860956111359235"),
    ("tt_brahamas_02", "https://www.tiktok.com/@brahamas_/video/7717321924421979414"),
    ("tt_brahamas_03", "https://www.tiktok.com/@brahamas_/video/7683139394991099158"),
    ("tt_brahamas_04", "https://www.tiktok.com/@brahamas_/video/7679436943460945174"),
    ("tt_perliukai_01", "https://www.tiktok.com/@_lietuviski_perliukai_/video/7639796090971131158"),
]

OUT_DIR = Path("incoming_podcasts/tiktok_batch")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: List[Tuple[str, Path, Path]] = []
    failed: List[Tuple[str, str, str]] = []

    print(f"Downloading {len(URLS)} TikTok clips to {OUT_DIR}...")
    for name, url in URLS:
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
                err = (res.stderr or res.stdout or "unknown error").strip().splitlines()
                msg = err[-1][:120] if err else "download failed"
                print(f"  [FAIL] {name:26s} -> {msg}")
                failed.append((name, url, msg))
                continue
        if not wav.exists():
            r2 = subprocess.run(
                ["ffmpeg", "-y", "-i", str(mp4), "-ar", "16000", "-ac", "1", str(wav), "-loglevel", "error"],
                capture_output=True,
                text=True,
            )
            if r2.returncode != 0 or not wav.exists():
                print(f"  [FAIL] {name:26s} -> ffmpeg extract failed")
                failed.append((name, url, "ffmpeg extract failed"))
                continue
        downloaded.append((name, mp4, wav))
        print(f"  [OK]   {name:26s} ({mp4.stat().st_size / 1e6:.1f} MB)")

    print(f"\nDownloaded {len(downloaded)}/{len(URLS)} clips (failed: {len(failed)}).")
    if not downloaded:
        return

    # Single-load paprika_ct2 + Phase 5 MMS_FA + Acoustic Refiner v2
    local_ct2 = Path("models/paprika-whisper-lt-v3-ct2-int8_float16")
    model_id = str(local_ct2) if local_ct2.exists() else "RobertasTa/paprika-whisper-lt-v3-ct2-int8"
    asr = LithuanianASR(
        model_id=model_id,
        backend="faster-whisper",
        use_mms_align=True,
        initial_prompt=None,
    )
    det = ProfanityDetector()

    print("\n=== TIKTOK BATCH TRANSCRIPTION & PROFANITY SUMMARY ===")
    hdr = f"{'Clip':<26} {'Dur':>5} {'Words':>5} {'Prof':>4} {'Swear Words':<32} {'Preview'}"
    print(hdr)
    print("-" * 125)

    for name, mp4, wav in downloaded:
        info = sf.info(str(wav))
        dur = info.duration
        chunks, sr = chunk_audio_file(wav)
        words = asr.transcribe_chunks(chunks, sr=sr)
        srt_path = OUT_DIR / f"{name}.srt"
        generate_srt(words, output_srt_path=srt_path, mark_bleeps=False)

        profs = [w.word for w in words if det.is_profanity(w.word)]
        preview = " ".join(w.word for w in words[:12])
        prof_str = ", ".join(profs[:4]) + (f" (+{len(profs)-4})" if len(profs) > 4 else "")
        print(f"{name:<26} {dur:4.1f}s {len(words):5d} {len(profs):4d} {prof_str:<32} {preview[:55]}")

    if failed:
        print("\n=== FAILED DOWNLOADS ===")
        for name, url, msg in failed:
            print(f"  {name}: {url} -> {msg}")


if __name__ == "__main__":
    main()
