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



