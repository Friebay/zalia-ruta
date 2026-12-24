#!/usr/bin/env python3
"""
Promote human-reviewed podcast/stream clips from incoming_podcasts/review/ into benchmark/.

Strictly read-only on the review directory:
- Skips clips whose .draft.srt still contains unresolved '|' disagreement markers.
- Validates every ready clip with validate_reference_file() plus 1-word-per-cue and
  digit/tag sanity checks.
- Copies WAV -> benchmark/audio/<id>.wav and clean UTF-8 SRT -> benchmark/references/<id>.srt.
- Appends schema-valid entries to benchmark/manifest.json with timing_audited: false.

Usage:
    # Preview what is ready right now (no files written):
    uv run python scripts/promote_podcast_clips.py --dry-run

    # Promote all ready clips:
    uv run python scripts/promote_podcast_clips.py

    # Promote only specific clips or source prefixes:
    uv run python scripts/promote_podcast_clips.py --clips etasofija_01 matulis_gtav_01
    uv run python scripts/promote_podcast_clips.py --source matulis_gtav
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

import soundfile as sf

from zalia_ruta.bench.srt_io import parse_srt
from zalia_ruta.bench.validate import validate_reference_file
from zalia_ruta.profanity import ProfanityDetector

DEFAULT_REVIEW_DIR = Path("incoming_podcasts/review")
DEFAULT_BENCH_DIR = Path("benchmark")

ALLOWED_HASH_TAGS = {"#SKIP"}


@dataclass
class ClipCheckResult:
    clip_id: str
    status: str  # "ready", "unreviewed", "existing", "invalid", "missing_wav"
    bucket: str = "?"
    category: str = "speech"
    duration_sec: float = 0.0
    cues_count: int = 0
    profanity_count: int = 0
    pipe_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    manifest_entry: Optional[Dict[str, Any]] = None


def extract_youtube_id(url: str) -> Optional[str]:
    """Extracts an 11-character YouTube video ID from a URL, or None if not YouTube."""
    if not url:
        return None
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        vid = qs.get("v", [None])[0]
        if vid:
            return vid
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
            return parts[1]
    elif "youtu.be" in host:
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            return parts[0]
    return None


def validate_promoted_srt(
    srt_path: Path,
    max_duration: Optional[float] = None,
) -> tuple[List[str], List[str], int, int]:
    """
    Validates a reviewed .draft.srt for benchmark promotion.

    Returns (errors, warnings, cues_count, profanity_count).
    """
    errors = validate_reference_file(srt_path, max_duration=max_duration)
    warnings: List[str] = []

    raw_text = srt_path.read_text(encoding="utf-8-sig")
    try:
        cues = parse_srt(raw_text)
    except Exception as e:
        if not errors:
            errors.append(f"Failed to parse SRT: {e}")
        return errors, warnings, 0, 0

    detector = ProfanityDetector()
    prof_count = 0

    for idx, cue in enumerate(cues, start=1):
        text = cue.text.strip()
        if not text:
            continue

        if text.startswith("#"):
            if text not in ALLOWED_HASH_TAGS:
                errors.append(
                    f"Cue #{idx}: unexpected '#' tag '{text}' (allowed: {sorted(ALLOWED_HASH_TAGS)})."
                )
            continue

        if "#" in text:
            errors.append(f"Cue #{idx}: unexpected inline '#' in '{text}'.")

        if len(text.split()) > 1:
            errors.append(
                f"Cue #{idx}: contains multiple words ('{text}'); benchmark references require 1 word per cue."
            )

        if any(ch.isdigit() for ch in text):
            warnings.append(
                f"Cue #{idx}: contains digit(s) ('{text}'); repo convention spells out spoken numbers."
            )

        if detector.is_profanity(text):
            prof_count += 1

    return errors, warnings, len(cues), prof_count


def build_manifest_entry(
    clip_id: str,
    meta: Dict[str, Any],
    duration_sec: float,
    profanity_count: int,
    review_dir: Path,
) -> Dict[str, Any]:
    """Builds a benchmark/manifest.json entry consistent with existing repo schema."""
    category = "profanity" if profanity_count > 0 else "speech"
    url = str(meta.get("url", "") or "").strip()
    yt_id = extract_youtube_id(url)
    bucket = str(meta.get("bucket", "") or "").strip()
    title = str(meta.get("title", "") or "").strip()
    start_sec = meta.get("start_sec")
    end_sec = meta.get("end_sec")

    rel_source = f"{review_dir.as_posix()}/{clip_id}.mp4"
    notes_parts = []
    if title:
        notes_parts.append(title)
    if bucket:
        notes_parts.append(f"bucket {bucket}")
    if start_sec is not None and end_sec is not None:
        notes_parts.append(f"{float(start_sec):.1f}s-{float(end_sec):.1f}s")
    if url:
        notes_parts.append(f"source: {url}")
    notes_parts.append(f"{duration_sec:.1f}s, {profanity_count} profanity tokens")

    entry: Dict[str, Any] = {
        "id": clip_id,
        "file": rel_source,
    }
    if yt_id:
        entry["youtube_id"] = yt_id
    entry["category"] = category
    entry["timing_audited"] = False
    entry["notes"] = "; ".join(notes_parts)
    return entry


def inspect_review_clips(
    review_dir: Path = DEFAULT_REVIEW_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    clip_filter: Optional[Sequence[str]] = None,
    source_prefixes: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> List[ClipCheckResult]:
    """Inspects review_dir without modifying any files."""
    manifest_file = bench_dir / "manifest.json"
    existing_ids: set[str] = set()
    if manifest_file.exists():
        bench_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        existing_ids = {c["id"] for c in bench_manifest.get("clips", [])}

    cand_manifest_path = review_dir / "candidates_manifest.json"
    cand_manifest: Dict[str, Dict[str, Any]] = {}
    if cand_manifest_path.exists():
        cand_manifest = json.loads(cand_manifest_path.read_text(encoding="utf-8"))

    clip_filter_set = set(clip_filter) if clip_filter else None
    prefix_tuple = tuple(source_prefixes) if source_prefixes else None

    draft_files = sorted(review_dir.glob("*.draft.srt"))
    results: List[ClipCheckResult] = []

    for srt_path in draft_files:
        clip_id = srt_path.name[: -len(".draft.srt")]
        if clip_filter_set is not None and clip_id not in clip_filter_set:
            continue
        if prefix_tuple is not None and not clip_id.startswith(prefix_tuple):
            continue

        meta = cand_manifest.get(clip_id, {})
        bucket = str(meta.get("bucket", "?"))

        if clip_id in existing_ids and not overwrite:
            results.append(ClipCheckResult(clip_id=clip_id, status="existing", bucket=bucket))
            continue

        raw_text = srt_path.read_text(encoding="utf-8-sig", errors="replace")
        pipe_count = raw_text.count("|")
        if pipe_count > 0:
            results.append(
                ClipCheckResult(
                    clip_id=clip_id,
                    status="unreviewed",
                    bucket=bucket,
                    pipe_count=pipe_count,
                )
            )
            continue

        wav_path = review_dir / f"{clip_id}.wav"
        if not wav_path.exists():
            results.append(
                ClipCheckResult(
                    clip_id=clip_id,
                    status="missing_wav",
                    bucket=bucket,
                    errors=[f"Paired WAV not found: {wav_path}"],
                )
            )
            continue

        info = sf.info(str(wav_path))
        duration_sec = round(float(info.duration), 3)

        errors, warnings, cues_count, prof_count = validate_promoted_srt(
            srt_path,
            max_duration=duration_sec,
        )
        if errors:
            results.append(
                ClipCheckResult(
                    clip_id=clip_id,
                    status="invalid",
                    bucket=bucket,
                    duration_sec=duration_sec,
                    cues_count=cues_count,
                    profanity_count=prof_count,
                    errors=errors,
                    warnings=warnings,
                )
            )
            continue

        entry = build_manifest_entry(
            clip_id=clip_id,
            meta=meta,
            duration_sec=duration_sec,
            profanity_count=prof_count,
            review_dir=review_dir,
        )
        results.append(
            ClipCheckResult(
                clip_id=clip_id,
                status="ready",
                bucket=bucket,
                category=entry["category"],
                duration_sec=duration_sec,
                cues_count=cues_count,
                profanity_count=prof_count,
                warnings=warnings,
                manifest_entry=entry,
            )
        )

    return results


def promote_clips(
    review_dir: Path = DEFAULT_REVIEW_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    clip_filter: Optional[Sequence[str]] = None,
    source_prefixes: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> List[ClipCheckResult]:
    """Validates and promotes ready clips into benchmark/ (read-only on review_dir)."""
    results = inspect_review_clips(
        review_dir=review_dir,
        bench_dir=bench_dir,
        clip_filter=clip_filter,
        source_prefixes=source_prefixes,
        overwrite=overwrite,
    )
    ready = [r for r in results if r.status == "ready"]
    if dry_run or not ready:
        return results

    audio_dir = bench_dir / "audio"
    refs_dir = bench_dir / "references"
    manifest_file = bench_dir / "manifest.json"
    audio_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    if manifest_file.exists():
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    else:
        manifest_data = {"clips": []}

    clips_list: List[Dict[str, Any]] = manifest_data.setdefault("clips", [])
    index_by_id = {c["id"]: idx for idx, c in enumerate(clips_list)}

    for r in ready:
        src_wav = review_dir / f"{r.clip_id}.wav"
        src_srt = review_dir / f"{r.clip_id}.draft.srt"
        dst_wav = audio_dir / f"{r.clip_id}.wav"
        dst_srt = refs_dir / f"{r.clip_id}.srt"

        shutil.copy2(src_wav, dst_wav)
        # Strip UTF-8 BOM if Subtitle Edit added one and normalize line endings
        clean_srt = src_srt.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        dst_srt.write_text(clean_srt, encoding="utf-8")

        assert r.manifest_entry is not None
        if r.clip_id in index_by_id:
            clips_list[index_by_id[r.clip_id]] = r.manifest_entry
        else:
            index_by_id[r.clip_id] = len(clips_list)
            clips_list.append(r.manifest_entry)

    manifest_file.write_text(
        json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and promote human-reviewed podcast clips into benchmark/."
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=DEFAULT_REVIEW_DIR,
        help=f"Directory containing reviewed .draft.srt and .wav files (default: {DEFAULT_REVIEW_DIR}).",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=DEFAULT_BENCH_DIR,
        help=f"Target benchmark directory (default: {DEFAULT_BENCH_DIR}).",
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Optional explicit list of clip IDs to check/promote.",
    )
    parser.add_argument(
        "--source",
        nargs="+",
        default=None,
        help="Optional clip ID prefixes to filter by (e.g. etasofija matulis_gtav).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview validation and promotion results without copying files or editing manifest.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite clips that already exist in benchmark/manifest.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    results = promote_clips(
        review_dir=args.review_dir,
        bench_dir=args.bench_dir,
        clip_filter=args.clips,
        source_prefixes=args.source,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    ready = [r for r in results if r.status == "ready"]
    unreviewed = [r for r in results if r.status == "unreviewed"]
    existing = [r for r in results if r.status == "existing"]
    invalid = [r for r in results if r.status in ("invalid", "missing_wav")]

    mode = "DRY-RUN" if args.dry_run else "PROMOTE"
    print(f"=== Podcast Clip Promotion ({mode}) ===")
    print(
        f"Scanned: {len(results)} | Ready: {len(ready)} | "
        f"Unreviewed (has '|'): {len(unreviewed)} | Already in benchmark: {len(existing)} | "
        f"Invalid: {len(invalid)}"
    )

    if ready:
        prof_clips = sum(1 for r in ready if r.category == "profanity")
        clean_clips = len(ready) - prof_clips
        total_prof_tokens = sum(r.profanity_count for r in ready)
        verb = "Would promote" if args.dry_run else "Promoted"
        print(
            f"\n{verb} {len(ready)} clip(s) "
            f"({prof_clips} profanity [{total_prof_tokens} tokens], {clean_clips} clean speech):"
        )
        for r in ready:
            warn_str = f"  [WARN: {len(r.warnings)}]" if r.warnings else ""
            print(
                f"  + {r.clip_id:24s} bucket={r.bucket} cat={r.category:9s} "
                f"{r.duration_sec:5.1f}s  {r.cues_count:3d} cues  prof={r.profanity_count}{warn_str}"
            )
            for w in r.warnings:
                print(f"      WARN: {w}")

    if invalid:
        print(f"\nInvalid clips ({len(invalid)}) — NOT promoted:")
        for r in invalid:
            print(f"  ! {r.clip_id} ({r.status}):")
            for err in r.errors:
                print(f"      ERROR: {err}")

    if unreviewed:
        print(f"\nSkipped {len(unreviewed)} unreviewed clip(s) still containing '|'.")

    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
