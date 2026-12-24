import pytest

from zalia_ruta.asr import WordTimestamp
from zalia_ruta.postprocess import postprocess_words


def test_postprocess_merges_unambiguous_split_profanities():
    words = [
        WordTimestamp("atrodo", 0.10, 0.54, score=0.95),
        WordTimestamp("kur", 0.62, 0.75, score=0.80),
        WordTimestamp("va", 0.78, 0.86, score=0.65),
        WordTimestamp("genijus", 1.16, 1.72, score=0.92),
    ]
    out = postprocess_words(words)
    assert [w.word for w in out] == ["atrodo", "kurva", "genijus"]
    assert out[1].start == 0.62
    assert out[1].end == 0.86
    assert out[1].score == 0.65


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ("kur", "va", "kurva"),
        ("Kur", "va,", "Kurva,"),
        ("kur", "vą", "kurvą"),
        ("kur", "wa", "kurwa"),
        ("KUR", "VA", "KURVA"),
        ("na", "chui", "nachui"),
        ("na", "chuj", "nachuj"),
        ("na", "hui", "nahui"),
        ("na", "xui", "naxui"),
        ("na", "xuj", "naxuj"),
        ("po", "chui", "pochui"),
        ("po", "chuj", "pochuj"),
        ("po", "hui", "pohui"),
        ("po", "xui", "poxui"),
    ],
)
def test_postprocess_supported_pairs_and_surface_preservation(first, second, expected):
    words = [
        WordTimestamp(first, 1.0, 1.2),
        WordTimestamp(second, 1.25, 1.5),
    ]
    out = postprocess_words(words)
    assert len(out) == 1
    assert out[0].word == expected
    assert out[0].start == 1.0
    assert out[0].end == 1.5
    assert out[0].score is None


def test_postprocess_respects_gap_cutoff():
    # Gap of 0.25s > default max_gap_s=0.20s should NOT merge
    far = [
        WordTimestamp("kur", 1.0, 1.2),
        WordTimestamp("va", 1.45, 1.7),
    ]
    assert [w.word for w in postprocess_words(far)] == ["kur", "va"]

    # Exact boundary gap 0.20s (including float drift like 1.3 - 1.1) SHOULD merge
    boundary = [
        WordTimestamp("kur", 1.0, 1.1),
        WordTimestamp("va", 1.3, 1.5),
    ]
    assert [w.word for w in postprocess_words(boundary)] == ["kurva"]

    # Negative overlap gap should NOT merge
    overlap = [
        WordTimestamp("kur", 1.0, 1.4),
        WordTimestamp("va", 1.3, 1.6),
    ]
    assert [w.word for w in postprocess_words(overlap)] == ["kur", "va"]


def test_postprocess_does_not_merge_clean_or_punctuated_phrases():
    words = [
        WordTimestamp("na", 0.0, 0.1),
        WordTimestamp("kur", 0.13, 0.3),
        WordTimestamp("eini", 0.35, 0.6),
        WordTimestamp("po", 1.0, 1.1),
        WordTimestamp("chata", 1.13, 1.4),
        WordTimestamp("kur", 2.0, 2.2),
        WordTimestamp("vos", 2.23, 2.5),
        WordTimestamp("kur,", 3.0, 3.2),
        WordTimestamp("va", 3.23, 3.5),
    ]
    out = postprocess_words(words)
    assert [w.word for w in out] == ["na", "kur", "eini", "po", "chata", "kur", "vos", "kur,", "va"]


def test_postprocess_is_idempotent():
    words = [
        WordTimestamp("na", 0.0, 0.15, score=0.7),
        WordTimestamp("chui", 0.18, 0.45, score=0.9),
        WordTimestamp("kur", 0.6, 0.75, score=0.8),
        WordTimestamp("va", 0.78, 0.95, score=0.85),
    ]
    once = postprocess_words(words)
    twice = postprocess_words(once)
    assert once == twice


def test_lithuanian_asr_transcribe_chunks_applies_postprocess(monkeypatch):
    import numpy as np
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    asr = LithuanianASR.__new__(LithuanianASR)
    asr.device = "cpu"

    chunks = [
        AudioChunk(index=0, start_sample=0, end_sample=16000, start_sec=0.0, end_sec=1.0, duration_sec=1.0, audio=np.zeros(16000, dtype=np.float32)),
        AudioChunk(index=1, start_sample=16000, end_sample=32000, start_sec=1.0, end_sec=2.0, duration_sec=1.0, audio=np.zeros(16000, dtype=np.float32)),
    ]
    per_chunk = [
        [WordTimestamp("kur", 0.85, 0.98, score=0.9)],
        [WordTimestamp("va", 1.02, 1.25, score=0.8)],
    ]
    monkeypatch.setattr(asr, "transcribe_chunk", lambda *args, **kwargs: per_chunk.pop(0))

    words = asr.transcribe_chunks(chunks, sr=16000)
    assert len(words) == 1
    assert words[0].word == "kurva"
    assert words[0].start == 0.85
    assert words[0].end == 1.25
    assert words[0].score == 0.8
