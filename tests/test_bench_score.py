import pytest
from zalia_ruta.asr import WordTimestamp
from zalia_ruta.bench.score import calculate_pause_bleed, compute_alignment_matches, score_system
from zalia_ruta.bench.srt_io import Cue


def test_score_system_text_and_timing():
    ref_cues = [
        Cue(index=1, start=1.0, end=1.5, text="labas"),
        Cue(index=2, start=2.0, end=2.5, text="rytas"),
        Cue(index=3, start=3.0, end=3.5, text="Lietuva"),
    ]

    # Hypothesis with 100% text match and exact timing shifted +40ms
    hyp_words = [
        WordTimestamp(word="labas", start=1.04, end=1.54),
        WordTimestamp(word="rytas", start=2.04, end=2.54),
        WordTimestamp(word="Lietuva", start=3.04, end=3.54),
    ]

    res = score_system("test_sys", "clip1", ref_cues, hyp_words)
    assert res.wer == 0.0
    assert res.cer == 0.0
    assert res.timing is not None
    assert res.timing.matched_words == 3
    assert abs(res.timing.start_med_ms - 40.0) < 1.0
    assert abs(res.timing.end_med_ms - 40.0) < 1.0
    # Within 50ms should be 100%
    assert res.timing.within_50ms_pct == 100.0


def test_pause_bleed_calculation():
    # Gap between word 1 and 2 is 1.5s to 2.5s (1.0s total silence)
    ref_cues = [
        Cue(index=1, start=1.0, end=1.5, text="pirmas"),
        Cue(index=2, start=2.5, end=3.0, text="antras"),
    ]

    # Hypothesis word bleeds into gap from 1.5s to 1.8s (0.3s bleed into 1.0s gap = 30%)
    hyp_words = [
        WordTimestamp(word="pirmas", start=1.0, end=1.8),
        WordTimestamp(word="antras", start=2.5, end=3.0),
    ]

    bleed = calculate_pause_bleed(ref_cues, hyp_words, min_gap_s=0.15)
    assert bleed == 30.0


def test_special_tokens_excluded():
    ref_cues = [
        Cue(index=1, start=1.0, end=1.5, text="~ee"),
        Cue(index=2, start=2.0, end=2.5, text="tikras"),
        Cue(index=3, start=3.0, end=3.5, text="#SKIP"),
    ]
    hyp_words = [
        WordTimestamp(word="tikras", start=2.0, end=2.5),
    ]

    res = score_system("test_sys", "clip1", ref_cues, hyp_words)
    assert res.ref_words_count == 1
    assert res.wer == 0.0


def test_brand_name_normalization():
    from zalia_ruta.bench.score import normalize_word

    assert normalize_word("Facebook'o") == normalize_word("feisbuko")
    assert normalize_word("Facebook'e") == normalize_word("feisbuke")
    assert normalize_word("YouTube's") == normalize_word("jutubės")
    assert normalize_word("discord'ą") == normalize_word("diskordą")
    assert normalize_word("dicord'as") == normalize_word("diskordas")
    assert normalize_word("Edge'ą") == normalize_word("edžą")


def test_compute_profanity_metrics(tmp_path):
    from unittest.mock import MagicMock
    from zalia_ruta.bench.score import compute_profanity_metrics_for_system
    from zalia_ruta.bench.srt_io import write_srt

    refs_dir = tmp_path / "references"
    refs_dir.mkdir(parents=True)
    cues = [
        Cue(index=1, start=1.0, end=1.5, text="labas"),
        Cue(index=2, start=2.0, end=2.5, text="blet"),
        Cue(index=3, start=3.0, end=3.5, text="kurva"),
    ]
    write_srt(cues, refs_dir / "c1.srt")

    mock_runner = MagicMock()
    # Model caught 'blet' at 2.0-2.5, missed 'kurva', and added an extra false alarm 'nachui' at 5.0
    mock_runner.load_cached.return_value = [
        WordTimestamp(word="blet", start=2.0, end=2.4),
        WordTimestamp(word="saule", start=3.0, end=3.5),
        WordTimestamp(word="nachui", start=5.0, end=5.5),
    ]

    manifest_clips = [{"id": "c1"}]
    pm = compute_profanity_metrics_for_system(manifest_clips, tmp_path, mock_runner, "test_sys")
    assert pm.total_gt == 2
    assert pm.caught == 1
    assert pm.missed == 1
    assert pm.false_alarms == 1
    assert pm.recall_pct == 50.0
    assert pm.precision_pct == 50.0
    assert pm.f1_pct == 50.0


def test_compute_profanity_metrics_skips_unscored_clips(tmp_path):
    from unittest.mock import MagicMock
    from zalia_ruta.bench.score import compute_profanity_metrics_for_system
    from zalia_ruta.bench.srt_io import write_srt

    refs_dir = tmp_path / "references"
    refs_dir.mkdir(parents=True)
    write_srt([Cue(index=1, start=1.0, end=1.5, text="blet")], refs_dir / "scored_hit.srt")
    write_srt([Cue(index=1, start=1.0, end=1.5, text="kurva")], refs_dir / "scored_empty.srt")
    write_srt([Cue(index=1, start=1.0, end=1.5, text="nachui")], refs_dir / "unscored_clip.srt")

    cached = {
        "scored_hit": [WordTimestamp(word="blet", start=1.0, end=1.5)],
        "scored_empty": [],
        "unscored_clip": None,
    }
    mock_runner = MagicMock()
    mock_runner.load_cached.side_effect = lambda _sys, cid: cached[cid]

    manifest_clips = [{"id": "scored_hit"}, {"id": "scored_empty"}, {"id": "unscored_clip"}]
    pm = compute_profanity_metrics_for_system(manifest_clips, tmp_path, mock_runner, "test_sys")
    # unscored_clip (None) is excluded; scored_empty ([]) still counts as a miss
    assert pm.total_gt == 2
    assert pm.caught == 1
    assert pm.missed == 1
    assert pm.false_alarms == 0
    assert pm.recall_pct == 50.0
    assert pm.precision_pct == 100.0


def test_score_and_profanity_postprocess_replay(tmp_path):
    from unittest.mock import MagicMock
    from zalia_ruta.bench.score import compute_profanity_metrics_for_system
    from zalia_ruta.bench.srt_io import write_srt

    ref_cues = [
        Cue(index=1, start=1.0, end=1.4, text="kurva"),
        Cue(index=2, start=1.5, end=1.9, text="nachui"),
    ]
    hyp_words = [
        WordTimestamp(word="kur", start=1.0, end=1.18),
        WordTimestamp(word="va", start=1.21, end=1.4),
        WordTimestamp(word="na", start=1.5, end=1.65),
        WordTimestamp(word="chui", start=1.68, end=1.9),
    ]

    # Without postprocess: split words cause 200% WER (2 subs + 2 ins over 2 ref words) / 0 caught
    res_raw = score_system("test_sys", "c2", ref_cues, hyp_words, postprocess=False)
    assert res_raw.wer == 200.0
    assert res_raw.hyp_words_count == 4

    # With postprocess replay: merged words achieve 0% WER
    res_pp = score_system("test_sys", "c2", ref_cues, hyp_words, postprocess=True)
    assert res_pp.wer == 0.0
    assert res_pp.hyp_words_count == 2

    refs_dir = tmp_path / "references"
    refs_dir.mkdir(parents=True)
    write_srt(ref_cues, refs_dir / "c2.srt")

    mock_runner = MagicMock()
    mock_runner.load_cached.return_value = hyp_words

    pm_raw = compute_profanity_metrics_for_system([{"id": "c2"}], tmp_path, mock_runner, "test_sys", postprocess=False)
    assert pm_raw.caught == 0
    assert pm_raw.missed == 2

    pm_pp = compute_profanity_metrics_for_system([{"id": "c2"}], tmp_path, mock_runner, "test_sys", postprocess=True)
    assert pm_pp.caught == 2
    assert pm_pp.missed == 0
    assert pm_pp.false_alarms == 0
    assert pm_pp.f1_pct == 100.0


def test_slang_and_particle_equivalences():
    from zalia_ruta.bench.score import normalize_word

    assert normalize_word("blėt") == normalize_word("ble") == normalize_word("blet") == "blet"
    assert normalize_word("vat") == normalize_word("va") == "va"

    ref_cues = [
        Cue(index=1, start=1.0, end=1.4, text="vat"),
        Cue(index=2, start=1.5, end=1.9, text="blėt"),
    ]
    hyp_words = [
        WordTimestamp(word="va", start=1.0, end=1.4),
        WordTimestamp(word="ble", start=1.5, end=1.9),
    ]
    res = score_system("test_sys", "c_equiv", ref_cues, hyp_words)
    assert res.wer == 0.0
    assert res.cer == 0.0


def test_vocal_fillers_and_contextual_letter_a():
    # Multi-vowel/nasal vocal fillers + standalone hesitation "a" are ignored when
    # the reference has no contextual letter "A".
    ref_hesitation = [
        Cue(index=1, start=0.2, end=0.6, text="a"),
        Cue(index=2, start=0.7, end=1.1, text="blemba"),
        Cue(index=3, start=1.2, end=1.5, text="aaa"),
        Cue(index=4, start=1.6, end=2.0, text="a"),
        Cue(index=5, start=2.1, end=2.5, text="va"),
    ]
    hyp_omits_fillers = [
        WordTimestamp(word="blemba", start=0.7, end=1.1),
        WordTimestamp(word="va", start=2.1, end=2.5),
    ]
    hyp_includes_fillers = [
        WordTimestamp(word="a", start=0.2, end=0.6),
        WordTimestamp(word="blemba", start=0.7, end=1.1),
        WordTimestamp(word="ėė", start=1.2, end=1.5),
        WordTimestamp(word="hmm", start=1.6, end=2.0),
        WordTimestamp(word="va", start=2.1, end=2.5),
    ]
    res_omit = score_system("test_sys", "c_hes_omit", ref_hesitation, hyp_omits_fillers)
    res_incl = score_system("test_sys", "c_hes_incl", ref_hesitation, hyp_includes_fillers)
    assert res_omit.ref_words_count == 2
    assert res_omit.wer == 0.0
    assert res_incl.wer == 0.0

    # Contextual letter "A" (e.g. "vitaminas A") is preserved and required.
    ref_letter_a = [
        Cue(index=1, start=1.0, end=1.6, text="vitaminas"),
        Cue(index=2, start=1.7, end=2.0, text="a"),
    ]
    hyp_with_a = [
        WordTimestamp(word="vitaminas", start=1.0, end=1.6),
        WordTimestamp(word="A", start=1.7, end=2.0),
    ]
    hyp_missing_a = [
        WordTimestamp(word="vitaminas", start=1.0, end=1.6),
    ]
    res_with_a = score_system("test_sys", "c_vita_ok", ref_letter_a, hyp_with_a)
    res_missing_a = score_system("test_sys", "c_vita_miss", ref_letter_a, hyp_missing_a)
    assert res_with_a.ref_words_count == 2
    assert res_with_a.wer == 0.0
    assert res_missing_a.wer == 50.0


def test_tiktok_asymmetric_timing_metric():
    ref_cues = [
        Cue(index=1, start=1.00, end=1.40, text="vienas"),  # -80ms start, +120ms end -> TikTok PASS, strict <=50ms FAIL
        Cue(index=2, start=2.00, end=2.40, text="du"),      # -200ms start (early pop) -> TikTok FAIL
        Cue(index=3, start=3.00, end=3.40, text="trys"),    # -80ms end (early vanish) -> TikTok FAIL
        Cue(index=4, start=4.00, end=4.40, text="keturi"),  # exact -> PASS both
    ]
    hyp_words = [
        WordTimestamp(word="vienas", start=0.92, end=1.52),
        WordTimestamp(word="du", start=1.80, end=2.40),
        WordTimestamp(word="trys", start=3.00, end=3.32),
        WordTimestamp(word="keturi", start=4.00, end=4.40),
    ]
    res = score_system("test_sys", "c_tiktok", ref_cues, hyp_words)
    assert res.timing is not None
    assert res.timing.within_50ms_pct == 25.0
    assert res.timing.tiktok_pct == 50.0
    assert res.timing.within_50ms_count == 1
    assert res.timing.tiktok_count == 2


def test_aggregate_system_scores_micro_vs_macro():
    from zalia_ruta.bench.score import ScoreResult, TimingMetrics, aggregate_system_scores

    # Clip A: 10 matched words, 100% <=50ms (10/10), 100% TikTok (10/10)
    res_a = ScoreResult(
        system_id="sys1",
        clip_id="clip_short",
        ref_words_count=10,
        hyp_words_count=10,
        wer=0.0,
        cer=0.0,
        wer_no_diacritics=0.0,
        timing=TimingMetrics(
            matched_words=10,
            start_med_ms=10.0,
            start_mean_ms=10.0,
            start_p90_ms=20.0,
            end_med_ms=10.0,
            end_mean_ms=10.0,
            end_p90_ms=20.0,
            within_25ms_pct=100.0,
            within_50ms_pct=100.0,
            within_100ms_pct=100.0,
            start_bias_ms=0.0,
            end_bias_ms=0.0,
            pause_bleed_pct=0.0,
            tiktok_pct=100.0,
            within_50ms_count=10,
            tiktok_count=10,
        ),
    )

    # Clip B: 90 matched words, 50% <=50ms (45/90), 80% TikTok (72/90)
    res_b = ScoreResult(
        system_id="sys1",
        clip_id="clip_long",
        ref_words_count=90,
        hyp_words_count=90,
        wer=10.0,
        cer=5.0,
        wer_no_diacritics=8.0,
        timing=TimingMetrics(
            matched_words=90,
            start_med_ms=40.0,
            start_mean_ms=45.0,
            start_p90_ms=90.0,
            end_med_ms=40.0,
            end_mean_ms=45.0,
            end_p90_ms=90.0,
            within_25ms_pct=30.0,
            within_50ms_pct=50.0,
            within_100ms_pct=90.0,
            start_bias_ms=5.0,
            end_bias_ms=10.0,
            pause_bleed_pct=2.0,
            tiktok_pct=80.0,
            within_50ms_count=45,
            tiktok_count=72,
        ),
    )

    # Clip C: timing_audited=False -> must be excluded from both Macro and Micro timing
    res_c = ScoreResult(
        system_id="sys1",
        clip_id="clip_unaudited",
        ref_words_count=50,
        hyp_words_count=50,
        wer=20.0,
        cer=10.0,
        wer_no_diacritics=15.0,
        timing=TimingMetrics(
            matched_words=50,
            start_med_ms=5.0,
            start_mean_ms=5.0,
            start_p90_ms=10.0,
            end_med_ms=5.0,
            end_mean_ms=5.0,
            end_p90_ms=10.0,
            within_25ms_pct=0.0,
            within_50ms_pct=0.0,
            within_100ms_pct=0.0,
            start_bias_ms=0.0,
            end_bias_ms=0.0,
            pause_bleed_pct=50.0,
            tiktok_pct=0.0,
            within_50ms_count=0,
            tiktok_count=0,
        ),
    )

    agg = aggregate_system_scores(
        [res_a, res_b, res_c],
        clip_timing_audited={"clip_short": True, "clip_long": True, "clip_unaudited": False},
    )
    assert agg["clips"] == 3
    assert agg["audited_clips"] == 2
    assert agg["matched_words"] == 100
    assert agg["within_50"] == pytest.approx(75.0)
    assert agg["micro_within_50"] == pytest.approx(55.0)
    assert agg["tiktok"] == pytest.approx(90.0)
    assert agg["micro_tiktok"] == pytest.approx(82.0)


def test_bench_cli_score_renders_micro_and_macro_columns(tmp_path, monkeypatch):
    import json
    from click.testing import CliRunner
    from zalia_ruta.bench import cli as bench_cli
    from zalia_ruta.bench.srt_io import write_srt

    bench_dir = tmp_path / "benchmark"
    refs_dir = bench_dir / "references"
    hyp_dir = bench_dir / "hyp" / "paprika_acoustic"
    refs_dir.mkdir(parents=True)
    hyp_dir.mkdir(parents=True)

    manifest = {
        "clips": [
            {"id": "c_short", "file": "c_short.mp4", "timing_audited": True},
            {"id": "c_long", "file": "c_long.mp4", "timing_audited": True},
        ]
    }
    manifest_path = bench_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Clip 1: 1 word, exact match (100% <=50ms, 100% TikTok)
    write_srt([Cue(index=1, start=1.0, end=1.4, text="vienas")], refs_dir / "c_short.srt")
    (hyp_dir / "c_short.json").write_text(
        json.dumps([{"word": "vienas", "start": 1.0, "end": 1.4, "score": 0.9}]),
        encoding="utf-8",
    )

    # Clip 2: 3 words, 1 exact + 2 off by +200ms (33.3% <=50ms, 33.3% TikTok)
    write_srt(
        [
            Cue(index=1, start=1.0, end=1.4, text="du"),
            Cue(index=2, start=2.0, end=2.4, text="trys"),
            Cue(index=3, start=3.0, end=3.4, text="keturi"),
        ],
        refs_dir / "c_long.srt",
    )
    (hyp_dir / "c_long.json").write_text(
        json.dumps([
            {"word": "du", "start": 1.0, "end": 1.4, "score": 0.9},
            {"word": "trys", "start": 2.2, "end": 2.6, "score": 0.9},
            {"word": "keturi", "start": 3.2, "end": 3.6, "score": 0.9},
        ]),
        encoding="utf-8",
    )

    monkeypatch.setattr(bench_cli, "BENCH_DIR", bench_dir)
    monkeypatch.setattr(bench_cli, "MANIFEST_PATH", manifest_path)

    runner = CliRunner()
    res = runner.invoke(bench_cli.main, ["score", "--system", "paprika_acoustic"])
    assert res.exit_code == 0, res.output
    assert "Macro ≤50ms*" in res.output
    assert "Micro ≤50ms*" in res.output
    assert "Macro TikTok%*" in res.output
    assert "Micro TikTok%*" in res.output

    # Macro = (100.0 + 33.3) / 2 = 66.7%, Micro = (1 + 1) / 4 = 50.0%
    report_md = (bench_dir / "reports" / "results.md").read_text(encoding="utf-8")
    assert "Macro ≤50ms*" in report_md
    assert "Micro ≤50ms*" in report_md
    assert "66.7%" in report_md
    assert "50.0%" in report_md


def test_is_draft_clip_and_score_skips_drafts_by_default(tmp_path, monkeypatch):
    import json
    from click.testing import CliRunner
    from zalia_ruta.bench import cli as bench_cli
    from zalia_ruta.bench.srt_io import write_srt
    from zalia_ruta.bench.validate import is_draft_clip

    assert is_draft_clip({"id": "a", "draft": True}) is True
    assert is_draft_clip({"id": "b", "notes": "[DRAFT - needs human review]"}) is True
    assert is_draft_clip({"id": "c", "notes": "audited"}) is False

    bench_dir = tmp_path / "benchmark"
    refs_dir = bench_dir / "references"
    hyp_dir = bench_dir / "hyp" / "paprika_acoustic"
    refs_dir.mkdir(parents=True)
    hyp_dir.mkdir(parents=True)

    manifest = {
        "clips": [
            {"id": "c_real", "file": "c_real.mp4", "timing_audited": True},
            {"id": "c_draft", "file": "c_draft.mp4", "timing_audited": False, "draft": True, "notes": "[DRAFT]"},
        ]
    }
    manifest_path = bench_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    write_srt([Cue(index=1, start=1.0, end=1.4, text="labas")], refs_dir / "c_real.srt")
    write_srt([Cue(index=1, start=1.0, end=1.4, text="blet")], refs_dir / "c_draft.srt")

    (hyp_dir / "c_real.json").write_text(
        json.dumps([{"word": "labas", "start": 1.0, "end": 1.4, "score": 0.9}]),
        encoding="utf-8",
    )
    (hyp_dir / "c_draft.json").write_text(
        json.dumps([{"word": "blet", "start": 1.0, "end": 1.4, "score": 0.9}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(bench_cli, "BENCH_DIR", bench_dir)
    monkeypatch.setattr(bench_cli, "MANIFEST_PATH", manifest_path)

    runner = CliRunner()
    res_default = runner.invoke(bench_cli.main, ["score", "--system", "paprika_acoustic"])
    assert res_default.exit_code == 0, res_default.output
    assert "Skipping 1 draft clip(s)" in res_default.output
    assert "c_real" in res_default.output
    assert "c_draft" not in res_default.output
    assert "0/0" in res_default.output  # profanity GT from draft excluded

    res_inc = runner.invoke(bench_cli.main, ["score", "--system", "paprika_acoustic", "--include-drafts"])
    assert res_inc.exit_code == 0, res_inc.output
    assert "c_draft" in res_inc.output
    assert "1/1" in res_inc.output





