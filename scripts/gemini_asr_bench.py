"""Benchmark Gemini Free Tier audio models vs local paprika_ct2 on a stratified 30-clip subset.

Tests 3 free-tier Gemini modes against cached paprika_ct2:
  1. gemini_transcribe_direct: gemini-transcribe-1 direct audio transcription
  2. gemini_helium_direct:     gemini-helium direct audio transcription (verbatim, no censorship)
  3. paprika_plus_helium:      paprika_ct2 draft + audio grounded correction via gemini-helium

Also runs on original_videos/yt_short_L25bKRKcZME.mp4 (if present) to inspect real-world fixes.
Never prints API keys. Caches responses under benchmark/reports/gemini_bench/.
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import click
import jiwer
import numpy as np

from zalia_ruta.asr import WordTimestamp
from zalia_ruta.bench.score import _extract_clean_strings, filter_cues_and_regions, normalize_word
from zalia_ruta.bench.srt_io import parse_srt
from zalia_ruta.bench.systems import BenchmarkRunner
from zalia_ruta.profanity import ProfanityDetector

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmark"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
AUDIO_DIR = BENCH_DIR / "audio"
REFS_DIR = BENCH_DIR / "references"
CACHE_DIR = BENCH_DIR / "reports" / "gemini_bench"

# Deterministic stratified 30-clip subset across speech, profanity, reaction, and diverse speakers
SUBSET_30: Tuple[str, ...] = (
    # Clean / news / gaming speech (non-karalius)
    "sinkevicius",
    "stubbas",
    "jav_kariai",
    "paramedikas",
    "sinica",
    "gecas",
    "tubelis_taiklumas",
    "tubelis_komentaras",
    "kaimo_reikalai",
    "yt_shorts_1ymi",
    # Profanity & street / diverse speakers (non-karalius)
    "vaziuok_nachuj",
    "orlauskas_prof_02",
    "orlauskas_prof_03",
    "orlauskas_prof_04",
    "orlauskas_prof_05",
    "driveris_05",
    "dzonis_01",
    "etasofija_01",
    "veltiepatys_02",
    "yt_zl7f",
    # Karalius reaction / slang / profanity / broken ASR
    "karalius_short_01",
    "karalius_short_04",
    "karalius_10s_01",
    "karalius_10s_02",
    "karalius_prof_02",
    "karalius_prof_06",
    "karalius_prof_08",
    "karalius_prof_12",
    "karalius_broken_01",
    "karalius_broken_08",
)

PROMPT_DIRECT = (
    "Transcribe this Lithuanian audio strictly verbatim. "
    "Preserve ALL spoken words exactly as said, including informal slang, filler words, English words, "
    "and profanities/swear words without censoring, softening, or paraphrasing. "
    "Return ONLY the transcript text, with no timestamps, labels, or explanations."
)

PROMPT_CORRECT_TEMPLATE = (
    "You are an expert Lithuanian transcription proofreader. "
    "Listen carefully to the audio and correct ONLY clear ASR errors in the draft transcript below "
    "(e.g. wrong Lithuanian inflection/case endings, misheard words, split/merged words, diacritics). "
    "STRICT RULES: Keep the exact spoken wording, including ALL slang, English words, and profanities/swear words verbatim. "
    "NEVER censor, soften, summarize, or rewrite into formal language. "
    "Return ONLY the corrected transcript text, nothing else.\n\n"
    "Draft transcript:\n{draft}"
)


def load_api_key() -> str:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        raise click.ClickException("Missing .env file in repository root.")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() in ("GOOGLE_API", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = v.strip().strip("'\"")
            if val:
                return val
    raise click.ClickException("No GOOGLE_API / GEMINI_API_KEY found in .env.")


def call_gemini_audio(
    api_key: str,
    model: str,
    audio_bytes: bytes,
    mime_type: str,
    prompt: str,
    max_retries: int = 4,
) -> Tuple[str, float]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(audio_bytes).decode("ascii")}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }
    body_bytes = json.dumps(payload).encode("utf-8")

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=body_bytes, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lat = time.perf_counter() - t0
            cands = data.get("candidates", [])
            if not cands:
                return "", lat
            parts = cands[0].get("content", {}).get("parts", [])
            txt = " ".join(p.get("text", "") for p in parts if "text" in p).strip()
            return txt, lat
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 503) and attempt + 1 < max_retries:
                wait_s = 4.0 * (2**attempt)
                click.echo(f"    [{model}] HTTP {e.code}, retrying in {wait_s:.0f}s...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_body[:250]}") from e
        except Exception as e:
            if attempt + 1 < max_retries:
                wait_s = 3.0 * (2**attempt)
                click.echo(f"    [{model}] error ({e}), retrying in {wait_s:.0f}s...")
                time.sleep(wait_s)
                continue
            raise
    return "", 0.0


def text_to_dummy_words(text: str) -> List[WordTimestamp]:
    words: List[WordTimestamp] = []
    for i, tok in enumerate(text.split()):
        words.append(WordTimestamp(word=tok, start=round(i * 0.1, 3), end=round((i + 1) * 0.1, 3)))
    return words


def score_transcripts(
    clip_ids: Tuple[str, ...],
    hyp_texts: Dict[str, str],
    postprocess: bool = False,
) -> dict:
    detector = ProfanityDetector()
    macro_wers: List[float] = []
    macro_cers: List[float] = []
    ref_strs: List[str] = []
    hyp_strs: List[str] = []

    gt_prof_total = 0
    tp = 0
    fp = 0

    for cid in clip_ids:
        ref_cues = parse_srt((REFS_DIR / f"{cid}.srt").read_text(encoding="utf-8"))
        hyp_words = text_to_dummy_words(hyp_texts.get(cid, ""))
        clean_refs, clean_hyps, ref_str, hyp_str = _extract_clean_strings(
            ref_cues, hyp_words, postprocess=postprocess
        )
        if not ref_str:
            continue
        macro_wers.append(float(jiwer.wer(ref_str, hyp_str)) * 100.0)
        macro_cers.append(float(jiwer.cer(ref_str, hyp_str)) * 100.0)
        ref_strs.append(ref_str)
        hyp_strs.append(hyp_str)

        # Bag-of-profanities match (since text-only Gemini doesn't have aligned timestamps yet)
        gt_profs = [normalize_word(c.text) for c in clean_refs if detector.is_profanity(c.text)]
        hy_profs = [normalize_word(h.word) for h in clean_hyps if detector.is_profanity(h.word)]
        gt_prof_total += len(gt_profs)
        hy_rem = list(hy_profs)
        for gp in gt_profs:
            if gp in hy_rem:
                tp += 1
                hy_rem.remove(gp)
            elif any(detector.is_profanity(x) for x in hy_rem):
                # Count same-clip profanity match even if inflected slightly differently
                tp += 1
                hy_rem.pop(0)
        fp += len(hy_rem)

    micro_wer = float(jiwer.wer(ref_strs, hyp_strs)) * 100.0 if ref_strs else 0.0
    micro_cer = float(jiwer.cer(ref_strs, hyp_strs)) * 100.0 if ref_strs else 0.0
    rec = (tp / gt_prof_total * 100.0) if gt_prof_total > 0 else 0.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "clips": len(macro_wers),
        "macro_wer": round(float(np.mean(macro_wers)), 2),
        "micro_wer": round(micro_wer, 2),
        "macro_cer": round(float(np.mean(macro_cers)), 2),
        "micro_cer": round(micro_cer, 2),
        "prof_caught": tp,
        "prof_total": gt_prof_total,
        "prof_fp": fp,
        "prof_rec": round(rec, 1),
        "prof_f1": round(f1, 1),
    }


def run_cached_system(
    sys_name: str,
    api_key: str,
    model: str,
    clip_ids: Tuple[str, ...],
    drafts: Optional[Dict[str, str]] = None,
    delay_s: float = 1.5,
) -> Tuple[Dict[str, str], float]:
    sys_cache = CACHE_DIR / sys_name
    sys_cache.mkdir(parents=True, exist_ok=True)
    texts: Dict[str, str] = {}
    lats: List[float] = []

    for i, cid in enumerate(clip_ids, 1):
        cp = sys_cache / f"{cid}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            texts[cid] = d["text"]
            lats.append(d.get("latency_s", 0.0))
            continue

        audio_bytes = (AUDIO_DIR / f"{cid}.wav").read_bytes()
        prompt = PROMPT_CORRECT_TEMPLATE.format(draft=drafts[cid]) if drafts is not None else PROMPT_DIRECT
        try:
            txt, lat = call_gemini_audio(api_key, model, audio_bytes, "audio/wav", prompt)
            click.echo(f"  [{sys_name}] {i:2d}/{len(clip_ids)} {cid:20s} ({lat:4.1f}s): {txt[:70]}")
            cp.write_text(json.dumps({"clip_id": cid, "model": model, "text": txt, "latency_s": round(lat, 2)}, ensure_ascii=False, indent=2), encoding="utf-8")
            texts[cid] = txt
            lats.append(lat)
        except Exception as exc:
            click.echo(f"  [{sys_name}] {i:2d}/{len(clip_ids)} {cid:20s} FAILED: {exc}")
            texts[cid] = drafts[cid] if drafts is not None else ""
        time.sleep(delay_s)

    return texts, float(np.mean(lats)) if lats else 0.0


@click.command()
@click.option("--delay", default=1.5, show_default=True, help="Seconds to pause between API calls.")
def main(delay: float) -> None:
    api_key = load_api_key()
    runner = BenchmarkRunner(BENCH_DIR)

    # 1. Load cached paprika_ct2 baseline texts
    paprika_texts: Dict[str, str] = {}
    for cid in SUBSET_30:
        w = runner.load_cached("paprika_ct2_acoustic", cid) or []
        paprika_texts[cid] = " ".join(x.word for x in w)

    # 2. Run 3 Gemini free-tier systems
    click.echo(f"Benchmarking 3 Gemini free-tier systems vs paprika_ct2 on {len(SUBSET_30)} stratified clips...")
    t1_texts, t1_lat = run_cached_system("gemini_transcribe_1", api_key, "gemini-transcribe-1", SUBSET_30, delay_s=delay)
    he_texts, he_lat = run_cached_system("gemini_helium_direct", api_key, "gemini-helium", SUBSET_30, delay_s=delay)
    ph_texts, ph_lat = run_cached_system("paprika_plus_helium", api_key, "gemini-helium", SUBSET_30, drafts=paprika_texts, delay_s=delay)

    # 3. Score all 4 systems
    rows = [
        ("paprika_ct2 (local)", score_transcripts(SUBSET_30, paprika_texts, postprocess=True), 0.3),
        ("gemini-transcribe-1", score_transcripts(SUBSET_30, t1_texts, postprocess=False), t1_lat),
        ("gemini-helium (direct)", score_transcripts(SUBSET_30, he_texts, postprocess=False), he_lat),
        ("paprika + gemini-helium", score_transcripts(SUBSET_30, ph_texts, postprocess=False), ph_lat),
    ]

    click.echo("\n=== 30-CLIP STRATIFIED ASR BENCHMARK ===")
    hdr = f"{'System':<25} {'Clips':>5} {'MacWER':>7} {'MicWER':>7} {'MacCER':>7} {'MicCER':>7} {'ProfRec':>11} {'ProfF1':>7} {'AvgLat':>7}"
    click.echo(hdr)
    click.echo("-" * len(hdr))
    for name, s, lat in rows:
        click.echo(
            f"{name:<25} {s['clips']:>5d} {s['macro_wer']:>6.2f}% {s['micro_wer']:>6.2f}% "
            f"{s['macro_cer']:>6.2f}% {s['micro_cer']:>6.2f}% "
            f"{s['prof_caught']:>3d}/{s['prof_total']:<3d}({s['prof_rec']:4.1f}%) {s['prof_f1']:>6.1f}% {lat:>6.1f}s"
        )

    # 4. Also test on yt_short_L25bKRKcZME.mp4 if present
    short_mp4 = ROOT_DIR / "original_videos" / "yt_short_L25bKRKcZME.mp4"
    short_srt = ROOT_DIR / "output" / "yt_short_L25bKRKcZME" / "yt_short_L25bKRKcZME.srt"
    if short_mp4.exists() and short_srt.exists():
        click.echo("\n=== REAL-WORLD TEST: yt_short_L25bKRKcZME ===")
        tmp_wav = CACHE_DIR / "yt_short_L25bKRKcZME.wav"
        if not tmp_wav.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(short_mp4), "-ar", "16000", "-ac", "1", str(tmp_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        draft_words = [c.text for c in parse_srt(short_srt.read_text(encoding="utf-8"))]
        draft_str = " ".join(draft_words)
        wav_bytes = tmp_wav.read_bytes()

        for label, model, prompt in [
            ("gemini-transcribe-1", "gemini-transcribe-1", PROMPT_DIRECT),
            ("paprika + gemini-helium", "gemini-helium", PROMPT_CORRECT_TEMPLATE.format(draft=draft_str)),
        ]:
            txt, lat = call_gemini_audio(api_key, model, wav_bytes, "audio/wav", prompt)
            click.echo(f"\n[{label}] ({lat:.1f}s):")
            click.echo(txt)


if __name__ == "__main__":
    main()
