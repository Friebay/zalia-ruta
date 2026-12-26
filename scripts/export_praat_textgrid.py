#!/usr/bin/env python3
"""
Export benchmark clips to Praat-compatible .wav + .TextGrid pairs in praat_samples/.

Each exported TextGrid includes up to 3 IntervalTiers:
- Etalonas: current human reference SRT cues (benchmark/references/<id>.srt)
- MMS_Refined: cached <model>_refined word boundaries
- Acoustic_Refined: cached <model>_acoustic word boundaries (default model: paprika_ct2_fp16,
  with fallback to paprika if the preferred model has no cached output for that clip)

Usage:
    # Export specific clips:
    uv run python scripts/export_praat_textgrid.py --clips driveris_01 klajumas_01

    # Preview a stratified 20-clip unaudited batch for Phase 2C:
    uv run python scripts/export_praat_textgrid.py --select-batch 20 --dry-run

    # Export that stratified batch to praat_samples/:
    uv run python scripts/export_praat_textgrid.py --select-batch 20
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf

from zalia_ruta.bench.srt_io import parse_srt
from zalia_ruta.bench.systems import BenchmarkRunner
from zalia_ruta.bench.validate import is_draft_clip

DEFAULT_BENCH_DIR = Path("benchmark")
DEFAULT_OUT_DIR = Path("praat_samples")
DEFAULT_MODEL = "paprika_ct2_fp16"


def _escape_tg_text(text: str) -> str:
    """Escapes double quotes for Praat TextGrid string literals."""
    return text.replace('"', '""')


def build_tier_intervals(items: Sequence[Any], duration: float) -> List[Tuple[float, float, str]]:
    """
    Converts word/cue items into contiguous, non-overlapping Praat IntervalTier tuples
    covering [0.0, duration].
    """
    intervals: List[Tuple[float, float, str]] = []
    curr_t = 0.0
    for it in items:
        s = float(getattr(it, "start"))
        e = float(getattr(it, "end"))
        txt = str(getattr(it, "text", None) or getattr(it, "word", "")).strip()

        s = max(curr_t, min(s, duration))
        e = max(s, min(e, duration))
        if e <= s:
            continue

        if s > curr_t:
            intervals.append((curr_t, s, ""))
        intervals.append((s, e, txt))
        curr_t = e

    if curr_t < duration:
        intervals.append((curr_t, duration, ""))
    if not intervals and duration > 0:
        intervals.append((0.0, duration, ""))
    return intervals


def _speaker_group(clip_id: str) -> str:
    """Extracts a speaker/source group prefix (e.g. 'driveris_01' -> 'driveris')."""
    # Strip trailing _<digits> (and optional _short/_prof/_silence/_broken)
    base = re.sub(r"_\d+$", "", clip_id)
    base = re.sub(r"_(prof|silence|broken|short|10s)$", "", base)
    return base or clip_id


def select_stratified_batch(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    count: int = 20,
    prefixes: Optional[Sequence[str]] = None,
    include_already_exported: bool = False,
) -> List[Dict[str, Any]]:
    """
    Selects a stratified batch of unaudited clips (timing_audited == False) balanced
    across speaker/source groups and categories (profanity vs clean speech).

    Skips clips that already have '<clip_id>_adjusted.TextGrid' in out_dir (and, unless
    include_already_exported=True, skips clips already exported as '<clip_id>.TextGrid').
    """
    manifest_file = bench_dir / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips = manifest_data.get("clips", [])
    prefix_tuple = tuple(prefixes) if prefixes else None

    candidates: List[Dict[str, Any]] = []
    for c in clips:
        if is_draft_clip(c):
            continue
        if c.get("timing_audited", True) is not False:
            continue
        cid = c["id"]
        if prefix_tuple and not cid.startswith(prefix_tuple):
            continue
        if not (bench_dir / "audio" / f"{cid}.wav").exists():
            continue
        if (out_dir / f"{cid}_adjusted.TextGrid").exists():
            continue
        if not include_already_exported and (out_dir / f"{cid}.TextGrid").exists():
            continue
        candidates.append(c)

    # Group by (category, speaker_group) and round-robin pick for diversity
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        grp = f"{c.get('category', 'speech')}::{_speaker_group(c['id'])}"
        by_group[grp].append(c)

    # Deterministic ordering: sort clips within each group by ID, and groups by name
    for grp in by_group:
        by_group[grp].sort(key=lambda x: x["id"])

    # Interleave profanity and non-profanity groups so both are well-represented
    prof_groups = sorted(g for g in by_group if g.startswith("profanity::"))
    other_groups = sorted(g for g in by_group if not g.startswith("profanity::"))
    ordered_groups: List[str] = []
    max_len = max(len(prof_groups), len(other_groups)) if (prof_groups or other_groups) else 0
    for i in range(max_len):
        if i < len(prof_groups):
            ordered_groups.append(prof_groups[i])
        if i < len(other_groups):
            ordered_groups.append(other_groups[i])

    selected: List[Dict[str, Any]] = []
    while len(selected) < count:
        progressed = False
        for grp in ordered_groups:
            if by_group[grp]:
                selected.append(by_group[grp].pop(0))
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break

    return selected


def export_clip_to_textgrid(
    clip_id: str,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    model: str = DEFAULT_MODEL,
) -> Path:
    """Exports a single benchmark clip's WAV and multi-tier TextGrid into out_dir."""
    runner = BenchmarkRunner(bench_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_wav = bench_dir / "audio" / f"{clip_id}.wav"
    if not src_wav.exists():
        raise FileNotFoundError(f"Benchmark audio not found: {src_wav}")

    dst_wav = out_dir / f"{clip_id}.wav"
    shutil.copy2(src_wav, dst_wav)

    info = sf.info(str(dst_wav))
    total_dur = float(info.duration)

    ref_file = bench_dir / "references" / f"{clip_id}.srt"
    ref_cues = (
        parse_srt(ref_file.read_text(encoding="utf-8-sig"))
        if ref_file.exists()
        else []
    )

    mms_words = runner.load_cached(f"{model}_refined", clip_id)
    if not mms_words and model != "paprika":
        mms_words = runner.load_cached("paprika_refined", clip_id)
    mms_words = mms_words or []

    ac_words = runner.load_cached(f"{model}_acoustic", clip_id)
    if not ac_words and model != "paprika":
        ac_words = runner.load_cached("paprika_acoustic", clip_id)
    ac_words = ac_words or []

    tiers: List[Tuple[str, List[Tuple[float, float, str]]]] = []
    if ref_cues:
        tiers.append(("Etalonas", build_tier_intervals(ref_cues, total_dur)))
    if mms_words:
        tiers.append(("MMS_Refined", build_tier_intervals(mms_words, total_dur)))
    if ac_words:
        tiers.append(("Acoustic_Refined", build_tier_intervals(ac_words, total_dur)))

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "0.0",
        f"{total_dur:.6f}",
        "<exists>",
        f"{len(tiers)}",
    ]

    for name, intervals in tiers:
        lines.extend([
            '"IntervalTier"',
            f'"{name}"',
            "0.0",
            f"{total_dur:.6f}",
            f"{len(intervals)}",
        ])
        for s, e, txt in intervals:
            lines.extend([
                f"{s:.6f}",
                f"{e:.6f}",
                f'"{_escape_tg_text(txt)}"',
            ])

    tg_path = out_dir / f"{clip_id}.TextGrid"
    tg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tier_names = ", ".join(t[0] for t in tiers) or "none"
    print(f"[{clip_id}] Exported {tg_path} (tiers: {tier_names})")
    return tg_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export benchmark clips to Praat .wav + .TextGrid pairs."
    )
    parser.add_argument(
        "--clip",
        "--clips",
        dest="clips",
        nargs="+",
        default=None,
        help="One or more clip IDs to export (e.g. --clips driveris_01 klajumas_01).",
    )
    parser.add_argument(
        "--select-batch",
        type=int,
        default=None,
        help="Automatically select N stratified unaudited clips (timing_audited: false) across speakers/categories.",
    )
    parser.add_argument(
        "--prefixes",
        nargs="+",
        default=None,
        help="Optional clip ID prefixes to restrict --select-batch (e.g. driveris klajumas etasofija).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Cached model prefix for MMS_Refined/Acoustic_Refined tiers (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=DEFAULT_BENCH_DIR,
        help=f"Benchmark directory (default: {DEFAULT_BENCH_DIR}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for Praat samples (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--include-already-exported",
        action="store_true",
        default=False,
        help="Allow --select-batch to re-export clips that already have a .TextGrid in --out-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="List target clips without writing any files.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    target_ids: List[str] = []
    if args.clips:
        target_ids.extend(args.clips)

    if args.select_batch is not None:
        selected = select_stratified_batch(
            bench_dir=args.bench_dir,
            out_dir=args.out_dir,
            count=args.select_batch,
            prefixes=args.prefixes,
            include_already_exported=args.include_already_exported,
        )
        for c in selected:
            if c["id"] not in target_ids:
                target_ids.append(c["id"])

    if not target_ids:
        parser.error("Specify --clips <id ...> or --select-batch <N>.")

    if args.dry_run:
        print(f"DRY-RUN: Would export {len(target_ids)} clip(s) to {args.out_dir} (model={args.model}):")
        for cid in target_ids:
            print(f"  - {cid}")
        return 0

    for cid in target_ids:
        export_clip_to_textgrid(
            clip_id=cid,
            bench_dir=args.bench_dir,
            out_dir=args.out_dir,
            model=args.model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
