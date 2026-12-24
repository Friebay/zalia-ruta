import sys
from pathlib import Path
from typing import List

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_podcast_clips import (
    _is_blind_spot_token,
    _is_lookalike_token,
    score_and_classify_windows,
    select_balanced_candidates,
    shift_and_sanitize_words,
)
from zalia_ruta.asr import WordTimestamp
from zalia_ruta.bench.draft import create_disagreement_draft
from zalia_ruta.bench.validate import validate_cues


def _make_utterance(
    tokens: List[str],
    start_time: float,
    step_s: float = 0.5,
    word_dur_s: float = 0.35,
    score: float = 0.95,
) -> List[WordTimestamp]:
    words: List[WordTimestamp] = []
    t = start_time
    for tok in tokens:
        words.append(
            WordTimestamp(
                word=tok,
                start=round(t, 3),
                end=round(t + word_dur_s, 3),
                score=score,
            )
        )
        t += step_s
    return words


def test_speech_density_and_dead_air_filtering():
    # Window 1 (0s-24s): too sparse (10 words over 24s = 0.42 wps < 0.75) -> rejected
    sparse_words = _make_utterance(["labas"] * 10, start_time=0.5, step_s=2.4, word_dur_s=0.3)

    # 120s dead air, followed by dense clean speech with lookalikes (145s-165s)
    dense_tokens = [
        "nacionalinis",
        "susitarimas",
        "sukasi",
        "labai",
        "greitai",
        "tablete",
        "dubliavimas",
        "blizga",
        "blynai",
        "tikrai",
        "paskui",
        "gerai",
        "matosi",
        "viskas",
        "cia",
        "musu",
        "zaidime",
        "veikia",
        "puikiai",
        "kiekviena",
        "diena",
        "dabar",
        "einam",
        "toliau",
        "ziuret",
        "kas",
        "bus",
        "toliau",
        "seni",
        "mano",
        "drauge",
        "ačiū",
        "visiems",
        "kas",
        "žiūri",
        "šį",
        "vakarą",
        "dar",
        "kartą",
        "varom",
    ]
    dense_words = _make_utterance(dense_tokens, start_time=145.0, step_s=0.45, word_dur_s=0.3)

    all_words = sparse_words + dense_words
    candidates = score_and_classify_windows(
        source_id="test_twitch",
        primary_words=all_words,
        total_duration_sec=180.0,
    )

    assert len(candidates) >= 1
    top_cand = max(candidates, key=lambda c: c.priority_score)
    assert {"nacionalinis", "sukasi", "tablete"}.issubset(top_cand.lookalike_hits)
    # Sparse 0..24s window and the 120s dead-air gap must never be selected
    for cand in candidates:
        assert cand.start_sec >= 140.0
        assert cand.words_per_sec >= 0.75
        assert cand.max_internal_gap_s <= 4.5
        assert cand.bucket == "C"


def test_bucket_classification_and_balanced_selection():
    # Segment 1 (0..20s): Bucket B (standard profanity, both models agree)
    seg_b_tokens = ["nu", "tai", "blet", "kaip", "ce"] * 8
    seg_b_primary = _make_utterance(seg_b_tokens, start_time=1.0, step_s=0.45)
    seg_b_secondary = _make_utterance(seg_b_tokens, start_time=1.0, step_s=0.45)

    # 12s pause separation before Segment 2 (32..52s): Bucket A (blind spot + secondary disagree)
    seg_a_tokens = ["nu", "na", "kur", "ple", "ka"] * 8
    seg_a_primary = _make_utterance(seg_a_tokens, start_time=34.0, step_s=0.45)
    # Secondary misses or detects "kurva" while primary has clean/blind-spot tokens
    seg_a_sec_tokens = ["nu", "kurva", "ka", "ten", "darai"] * 8
    seg_a_secondary = _make_utterance(seg_a_sec_tokens, start_time=34.0, step_s=0.45)

    # 12s pause separation before Segment 3 (64..84s): Bucket C clean dense control
    seg_c_tokens = ["nacionalinis", "tablete", "sukasi", "gerai", "viskas"] * 8
    seg_c_primary = _make_utterance(seg_c_tokens, start_time=66.0, step_s=0.45)
    seg_c_secondary = _make_utterance(seg_c_tokens, start_time=66.0, step_s=0.45)

    candidates = score_and_classify_windows(
        source_id="test_mix",
        primary_words=seg_b_primary + seg_a_primary + seg_c_primary,
        secondary_words=seg_b_secondary + seg_a_secondary + seg_c_secondary,
        total_duration_sec=90.0,
    )

    buckets_found = {c.bucket for c in candidates}
    assert {"A", "B", "C"}.issubset(buckets_found)

    # Request 1 profane + 1 clean -> Bucket A should outrank Bucket B
    selected = select_balanced_candidates(
        candidates, target_profane=1, target_clean=1, min_separation_s=10.0
    )
    assert len(selected) == 2
    assert [c.bucket for c in selected] == ["A", "C"]

    # Request 2 profane + 1 clean -> Bucket B, A, C
    selected_all = select_balanced_candidates(
        candidates, target_profane=2, target_clean=1, min_separation_s=10.0
    )
    assert [c.bucket for c in selected_all] == ["B", "A", "C"]


def test_filter_english_npc_rejects_english_dialogue():
    eng_tokens = [
        "what",
        "are",
        "you",
        "going",
        "to",
        "do",
        "with",
        "that",
        "car",
        "right",
        "now",
        "yeah",
        "know",
        "this",
        "is",
        "crazy",
        "shit",
    ] * 3
    eng_words = _make_utterance(eng_tokens, start_time=1.0, step_s=0.4)

    kept_without_filter = score_and_classify_windows(
        source_id="gta_off",
        primary_words=eng_words,
        total_duration_sec=25.0,
        filter_english_npc=False,
    )
    filtered_out = score_and_classify_windows(
        source_id="gta_on",
        primary_words=eng_words,
        total_duration_sec=25.0,
        filter_english_npc=True,
    )
    assert len(kept_without_filter) > 0
    assert filtered_out == []


def test_shift_and_sanitize_words_produces_valid_draft_cues():
    # Intentional slight overlap (w2.start < w1.end) and global offset
    raw_words = [
        WordTimestamp(word="labas", start=120.200, end=120.600),
        WordTimestamp(word="kur", start=120.580, end=120.900),
        WordTimestamp(word="va", start=120.900, end=121.300),
        WordTimestamp(word="seni", start=140.500, end=141.000),
    ]
    win_start = 120.0
    win_end = 141.2
    shifted = shift_and_sanitize_words(raw_words, win_start, win_end)
    assert len(shifted) == 4
    assert shifted[0].start == 0.2
    assert shifted[1].start >= shifted[0].end  # Overlap eliminated cleanly

    # Without alt disagreement markers, validate_cues must pass cleanly
    cues = create_disagreement_draft(shifted, [], [])
    errors = validate_cues(cues, max_duration=round(win_end - win_start, 3))
    assert errors == []


def test_blind_spot_refinements_and_repetition_filter():
    for tok in ("vaikurva", "nublet"):
        assert _is_blind_spot_token(tok) is True
        assert _is_lookalike_token(tok) is False

    for tok in ("tablete", "faktas", "pleisteko"):
        assert _is_blind_spot_token(tok) is False

    rep_tokens = [
        "vienas",
        "du",
        "trys",
        "keturi",
        "penki",
        "sesi",
        "septyni",
        "astuoni",
        "devyni",
        "desimt",
        "vienuolika",
        "dvylika",
        "trylika",
        "keturiolika",
        "penkiolika",
        "huja",
        "huja",
        "huja",
        "sesiolika",
        "septyniolika",
        "astuoniolika",
        "devyniolika",
        "dvidesimt",
        "labas",
        "rytas",
        "gerai",
        "viskas",
        "cia",
        "musu",
        "zaidime",
        "veikia",
        "puikiai",
    ]
    rep_words = _make_utterance(rep_tokens, start_time=1.0, step_s=0.6, word_dur_s=0.35)
    assert (
        score_and_classify_windows(
            source_id="test_rep",
            primary_words=rep_words,
            total_duration_sec=25.0,
        )
        == []
    )
