import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def _load_script(name: str):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


promote_mod = _load_script("promote_podcast_clips")
export_tg_mod = _load_script("export_praat_textgrid")
import_tg_mod = _load_script("import_praat_textgrid")


def _write_wav(path: Path, duration_s: float = 2.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.zeros(int(sr * duration_s), dtype=np.float32)
    sf.write(str(path), samples, sr)


def _write_srt(path: Path, cues: list[tuple[str, str, str]], bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for idx, (s, e, txt) in enumerate(cues, start=1):
        blocks.append(f"{idx}\n{s} --> {e}\n{txt}\n")
    encoding = "utf-8-sig" if bom else "utf-8"
    path.write_text("\n".join(blocks), encoding=encoding)


def test_extract_youtube_id():
    assert promote_mod.extract_youtube_id("https://www.youtube.com/watch?v=968Q8sc34zw") == "968Q8sc34zw"
    assert promote_mod.extract_youtube_id("https://youtu.be/Wj76geqgd-M?t=10") == "Wj76geqgd-M"
    assert promote_mod.extract_youtube_id("https://www.twitch.tv/videos/2918578451") is None
    assert promote_mod.extract_youtube_id("") is None


def test_promote_clips_dry_run_and_apply(tmp_path: Path):
    review_dir = tmp_path / "review"
    bench_dir = tmp_path / "benchmark"
    bench_dir.mkdir(parents=True)
    (bench_dir / "manifest.json").write_text(json.dumps({"clips": []}), encoding="utf-8")

    # 1. Clean ready clip (with BOM and #SKIP)
    _write_wav(review_dir / "etasofija_01.wav", duration_s=3.0)
    _write_srt(
        review_dir / "etasofija_01.draft.srt",
        [
            ("00:00:00,100", "00:00:00,400", "#SKIP"),
            ("00:00:00,500", "00:00:00,900", "labas"),
            ("00:00:1,000", "00:00:01,500", "rytas"),
        ],
        bom=True,
    )

    # 2. Profane ready clip (Twitch URL -> no youtube_id)
    _write_wav(review_dir / "osrs_twitch_01.wav", duration_s=2.5)
    _write_srt(
        review_dir / "osrs_twitch_01.draft.srt",
        [
            ("00:00:00,200", "00:00:00,600", "nu"),
            ("00:00:00,700", "00:00:01,100", "blet"),
        ],
    )

    # 3. Unreviewed clip (contains '|')
    _write_wav(review_dir / "vitaziba_01.wav", duration_s=2.0)
    _write_srt(
        review_dir / "vitaziba_01.draft.srt",
        [("00:00:00,100", "00:00:00,500", "kaip|kur")],
    )

    # 4. Invalid clip (multi-word cue)
    _write_wav(review_dir / "bad_clip_01.wav", duration_s=2.0)
    _write_srt(
        review_dir / "bad_clip_01.draft.srt",
        [("00:00:00,100", "00:00:00,800", "du zodziai")],
    )

    cand_manifest = {
        "etasofija_01": {
            "title": "EtaSofija VOD",
            "url": "https://www.youtube.com/watch?v=968Q8sc34zw",
            "bucket": "C",
            "start_sec": 100.0,
            "end_sec": 103.0,
        },
        "osrs_twitch_01": {
            "title": "OSRS Twitch VOD",
            "url": "https://www.twitch.tv/videos/2918578451",
            "bucket": "A",
            "start_sec": 50.0,
            "end_sec": 52.5,
        },
    }
    (review_dir / "candidates_manifest.json").write_text(
        json.dumps(cand_manifest), encoding="utf-8"
    )

    # Dry-run should not create any files in benchmark/
    dry_res = promote_mod.promote_clips(review_dir=review_dir, bench_dir=bench_dir, dry_run=True)
    by_id = {r.clip_id: r for r in dry_res}
    assert by_id["etasofija_01"].status == "ready"
    assert by_id["etasofija_01"].category == "speech"
    assert by_id["osrs_twitch_01"].status == "ready"
    assert by_id["osrs_twitch_01"].category == "profanity"
    assert by_id["vitaziba_01"].status == "unreviewed"
    assert by_id["bad_clip_01"].status == "invalid"
    assert not (bench_dir / "audio").exists()

    # Actual promotion copies only ready clips and leaves review_dir untouched
    promote_mod.promote_clips(review_dir=review_dir, bench_dir=bench_dir, dry_run=False)
    assert (bench_dir / "audio" / "etasofija_01.wav").exists()
    assert (bench_dir / "references" / "etasofija_01.srt").exists()
    assert (bench_dir / "audio" / "osrs_twitch_01.wav").exists()
    assert not (bench_dir / "audio" / "vitaziba_01.wav").exists()
    assert not (bench_dir / "audio" / "bad_clip_01.wav").exists()

    # BOM stripped on promoted SRT
    promoted_bytes = (bench_dir / "references" / "etasofija_01.srt").read_bytes()
    assert not promoted_bytes.startswith(b"\xef\xbb\xbf")

    # Manifest entries match schema
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    clips_by_id = {c["id"]: c for c in manifest["clips"]}
    assert set(clips_by_id.keys()) == {"etasofija_01", "osrs_twitch_01"}
    assert clips_by_id["etasofija_01"]["youtube_id"] == "968Q8sc34zw"
    assert clips_by_id["etasofija_01"]["category"] == "speech"
    assert clips_by_id["etasofija_01"]["timing_audited"] is False
    assert "youtube_id" not in clips_by_id["osrs_twitch_01"]
    assert clips_by_id["osrs_twitch_01"]["category"] == "profanity"
    assert clips_by_id["osrs_twitch_01"]["timing_audited"] is False

    # Re-running skips already-promoted clips
    second_res = promote_mod.promote_clips(review_dir=review_dir, bench_dir=bench_dir, dry_run=True)
    second_by_id = {r.clip_id: r for r in second_res}
    assert second_by_id["etasofija_01"].status == "existing"
    assert second_by_id["osrs_twitch_01"].status == "existing"


def test_export_praat_textgrid_and_roundtrip_import(tmp_path: Path):
    bench_dir = tmp_path / "benchmark"
    out_dir = tmp_path / "praat_samples"
    cid = "driveris_01"

    _write_wav(bench_dir / "audio" / f"{cid}.wav", duration_s=2.0)
    _write_srt(
        bench_dir / "references" / f"{cid}.srt",
        [
            ("00:00:00,200", "00:00:00,600", "labas"),
            ("00:00:00,800", "00:00:01,200", "rytas"),
        ],
    )
    (bench_dir / "manifest.json").write_text(
        json.dumps({"clips": [{"id": cid, "category": "profanity", "timing_audited": False}]}),
        encoding="utf-8",
    )

    # Cached paprika_ct2_fp16_acoustic hypothesis
    hyp_dir = bench_dir / "hyp" / "paprika_ct2_fp16_acoustic"
    hyp_dir.mkdir(parents=True)
    (hyp_dir / f"{cid}.json").write_text(
        json.dumps([
            {"word": "labas", "start": 0.21, "end": 0.59, "score": 0.9},
            {"word": "rytas", "start": 0.81, "end": 1.19, "score": 0.9},
        ]),
        encoding="utf-8",
    )

    tg_path = export_tg_mod.export_clip_to_textgrid(
        clip_id=cid,
        bench_dir=bench_dir,
        out_dir=out_dir,
        model="paprika_ct2_fp16",
    )
    assert tg_path.exists()
    assert (out_dir / f"{cid}.wav").exists()

    # Round-trip parse with import_praat_textgrid
    et_intervals = import_tg_mod.parse_praat_textgrid(tg_path, target_tier_name="Etalonas")
    ac_intervals = import_tg_mod.parse_praat_textgrid(tg_path, target_tier_name="Acoustic_Refined")
    assert [t for _, _, t in et_intervals] == ["labas", "rytas"]
    assert [t for _, _, t in ac_intervals] == ["labas", "rytas"]

    # Import with --mark-audited flips timing_audited to True
    import_tg_mod.import_textgrid_to_reference(
        clip_id=cid,
        target_tier="Acoustic_Refined",
        mark_audited=True,
        bench_dir=bench_dir,
        praat_dir=out_dir,
    )
    updated_manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["clips"][0]["timing_audited"] is True


def test_select_stratified_batch_balances_groups_and_skips_audited(tmp_path: Path):
    bench_dir = tmp_path / "benchmark"
    out_dir = tmp_path / "praat_samples"
    out_dir.mkdir(parents=True)

    clips = [
        {"id": "audited_01", "category": "profanity", "timing_audited": True},
        {"id": "legacy_01", "category": "speech"},  # missing -> treated as True
        {"id": "driveris_01", "category": "profanity", "timing_audited": False},
        {"id": "driveris_02", "category": "profanity", "timing_audited": False},
        {"id": "klajumas_01", "category": "profanity", "timing_audited": False},
        {"id": "etasofija_01", "category": "speech", "timing_audited": False},
        {"id": "etasofija_02", "category": "speech", "timing_audited": False},
        {"id": "vitaziba_01", "category": "speech", "timing_audited": False},
    ]
    for c in clips:
        _write_wav(bench_dir / "audio" / f"{c['id']}.wav", duration_s=1.0)
    (bench_dir / "manifest.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")

    # Mark driveris_01 as already adjusted in praat_samples -> should be skipped
    (out_dir / "driveris_01_adjusted.TextGrid").write_text("dummy", encoding="utf-8")

    selected = export_tg_mod.select_stratified_batch(
        bench_dir=bench_dir,
        out_dir=out_dir,
        count=4,
    )
    sel_ids = [c["id"] for c in selected]
    assert len(sel_ids) == 4
    assert "audited_01" not in sel_ids
    assert "legacy_01" not in sel_ids
    assert "driveris_01" not in sel_ids
    # Round-robin across profanity and speech groups
    cats = [c["category"] for c in selected]
    assert cats.count("profanity") == 2
    assert cats.count("speech") == 2


def test_draft_clips_skipped_by_praat_batch_and_hf_export(tmp_path: Path, monkeypatch):
    bench_dir = tmp_path / "benchmark"
    out_dir = tmp_path / "praat_samples"
    out_dir.mkdir(parents=True)

    clips = [
        {"id": "real_01", "category": "speech", "timing_audited": False, "notes": "reviewed"},
        {"id": "draft_01", "category": "speech", "timing_audited": False, "draft": True, "notes": "[DRAFT]"},
    ]
    for c in clips:
        _write_wav(bench_dir / "audio" / f"{c['id']}.wav", duration_s=1.0)
        _write_srt(bench_dir / "references" / f"{c['id']}.srt", [("00:00:00,100", "00:00:00,500", "labas")])
    (bench_dir / "manifest.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")

    # Praat stratified selector must never pick draft clips
    selected = export_tg_mod.select_stratified_batch(bench_dir=bench_dir, out_dir=out_dir, count=5)
    assert [c["id"] for c in selected] == ["real_01"]

    # Hugging Face exporter skips drafts by default and includes them with include_drafts=True
    export_hf_mod = _load_script("export_hf_dataset")
    monkeypatch.setattr(export_hf_mod, "BENCH_DIR", bench_dir)
    default_recs = export_hf_mod.load_and_validate_records()
    assert [r["id"] for r in default_recs] == ["real_01"]
    all_recs = export_hf_mod.load_and_validate_records(include_drafts=True)
    assert [r["id"] for r in all_recs] == ["real_01", "draft_01"]
