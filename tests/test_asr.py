import numpy as np
import pytest
import torch

from zalia_ruta.asr import MMSWordAligner, WordTimestamp, acoustic_refine_words, clean_for_mms


def test_word_timestamp_creation():
    wt = WordTimestamp(word="lietuva", start=1.23, end=1.85)
    assert wt.word == "lietuva"
    assert wt.start == 1.23
    assert wt.end == 1.85
    assert "lietuva" in repr(wt)


def test_clean_for_mms():
    # Lithuanian uroman-style mapping (č->ch, š->sh, ž->zh)
    assert clean_for_mms("ąčęėįšųūž") == "acheeishuuzh"
    assert clean_for_mms("ĄČĘĖĮŠŲŪŽ") == "acheeishuuzh"
    assert clean_for_mms("Lietuvos") == "lietuvos"

    # Punctuation stripping
    assert clean_for_mms("labas,") == "labas"
    assert clean_for_mms("„žodis“!") == "zhodis"
    assert clean_for_mms("-kaip-") == "kaip"
    assert clean_for_mms("gal-but") == "gal-but"

    # Non-letter / digits handling
    assert clean_for_mms("123") == ""
    assert clean_for_mms("---") == ""
    assert clean_for_mms("???") == ""


def test_mms_aligner_fallback_guarantee():
    aligner = MMSWordAligner(device="cpu")

    audio = np.zeros(16000 * 2, dtype=np.float32)

    # Word list containing a number that produces no CTC tokens
    words = [
        WordTimestamp(word="pirmas", start=0.1, end=0.6),
        WordTimestamp(word="12345", start=0.6, end=1.1),
        WordTimestamp(word="antras", start=1.1, end=1.7),
    ]

    aligned = aligner.align(audio, words, sr=16000, time_offset=0.0)

    # All 3 words must be preserved in exact order
    assert len(aligned) == 3
    assert [w.word for w in aligned] == ["pirmas", "12345", "antras"]

    # "12345" had no clean tokens, so its Whisper fallback timestamps MUST be preserved
    assert aligned[1].start == 0.6
    assert aligned[1].end == 1.1

    # Empty inputs guarantee
    assert aligner.align(np.array([], dtype=np.float32), words) == words
    assert aligner.align(audio, []) == []


def test_mms_aligner_synthetic_audio():
    aligner = MMSWordAligner(device="cpu")

    # Generate 1.5 seconds of synthetic audio
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    audio = 0.3 * np.sin(2 * np.pi * 300 * t).astype(np.float32)

    words = [
        WordTimestamp(word="labas", start=0.0, end=0.5),
        WordTimestamp(word="vakaras", start=0.5, end=1.2),
    ]

    offset = 5.0
    aligned = aligner.align(audio, words, sr=sr, time_offset=offset)

    assert len(aligned) == 2
    for w in aligned:
        assert w.start >= offset
        assert w.end > w.start
        assert w.end <= offset + 2.0


def test_acoustic_refine_words():
    sr = 16000
    # Create 3 seconds of audio:
    # 0.0s - 0.4s: silence
    # 0.4s - 0.9s: speech burst (sine wave)
    # 0.9s - 1.8s: breath / silence (900 ms gap!)
    # 1.8s - 2.4s: speech burst (sine wave)
    # 2.4s - 3.0s: silence
    audio = np.zeros(sr * 3, dtype=np.float32)
    t1 = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
    audio[int(0.4 * sr) : int(0.9 * sr)] = 0.5 * np.sin(2 * np.pi * 400 * t1)

    t2 = np.linspace(0, 0.6, int(0.6 * sr), endpoint=False)
    audio[int(1.8 * sr) : int(2.4 * sr)] = 0.5 * np.sin(2 * np.pi * 400 * t2)

    # Whisper naively gives contiguous tiling without gaps:
    raw_words = [
        WordTimestamp(word="ble", start=0.0, end=1.0),
        WordTimestamp(word="šiandien", start=1.0, end=2.8),
    ]

    refined = acoustic_refine_words(raw_words, audio, sr=sr, time_offset=0.0)
    assert len(refined) == 2

    # First word onset was at 0.4s, so start should NOT be 0.0s
    assert refined[0].start >= 0.35
    # First word ends near 0.9s
    assert refined[0].end <= 0.95

    # Second word begins near 1.8s, so start should NOT be 1.0s
    assert refined[1].start >= 1.75
    # Second word ends near 2.4s, so end should NOT be 2.8s
    assert refined[1].end <= 2.45

    # There MUST be a significant gap between word 0 and word 1
    gap = refined[1].start - refined[0].end
    assert gap > 0.60, f"Expected gap > 600ms, got {gap*1000:.0f}ms"


def test_lithuanian_asr_backend_resolution():
    from pathlib import Path
    from zalia_ruta.asr import LithuanianASR, DEFAULT_INITIAL_PROMPT

    ct2_path = Path("models/paprika-whisper-lt-v3-ct2-int8_float16")
    if ct2_path.exists():
        asr = LithuanianASR(model_id=str(ct2_path), device="cpu", backend="auto", use_mms_align=False)
        assert asr.effective_backend == "faster-whisper"
        assert asr.compute_type == "int8"
        assert asr.initial_prompt == DEFAULT_INITIAL_PROMPT

        # Custom prompt
        asr_custom = LithuanianASR(model_id=str(ct2_path), device="cpu", backend="auto", use_mms_align=False, initial_prompt="blet nachui")
        assert asr_custom.initial_prompt == "blet nachui"

        # Disabled prompt
        asr_disabled = LithuanianASR(model_id=str(ct2_path), device="cpu", backend="auto", use_mms_align=False, initial_prompt=None)
        assert asr_disabled.initial_prompt is None


def test_detect_repetition_loop_cases():
    from zalia_ruta.asr import detect_repetition_loop

    # Empty
    empty_res = detect_repetition_loop([])
    assert empty_res == {"is_loop": False, "dup_ratio": 0.0, "max_consecutive_run": 0, "reason": ""}

    # Natural Lithuanian sentence
    natural = [
        WordTimestamp(w, i * 0.3, (i + 1) * 0.3)
        for i, w in enumerate(["šiandien", "mes", "einame", "žiūrėti", "naujo", "filmo", "kine", "kartu", "su", "draugais"])
    ]
    nat_res = detect_repetition_loop(natural)
    assert nat_res["is_loop"] is False
    assert nat_res["max_consecutive_run"] == 1

    # Single-token consecutive repetition >= 5 (with punctuation/case variation)
    single_rep = [
        WordTimestamp(w, i * 0.2, (i + 1) * 0.2)
        for i, w in enumerate(["Taip,", "taip.", "taip!", "TAIP", "taip"])
    ]
    rep_res = detect_repetition_loop(single_rep)
    assert rep_res["is_loop"] is True
    assert rep_res["max_consecutive_run"] == 5

    # 2-word phrase repeated 4x consecutively
    phrase2 = [
        WordTimestamp(w, i * 0.2, (i + 1) * 0.2)
        for i, w in enumerate(["aš", "nežinau"] * 4)
    ]
    assert detect_repetition_loop(phrase2)["is_loop"] is True

    # 3-word phrase repeated 4x consecutively
    phrase3 = [
        WordTimestamp(w, i * 0.2, (i + 1) * 0.2)
        for i, w in enumerate(["kas", "čia", "vyksta"] * 4)
    ]
    assert detect_repetition_loop(phrase3)["is_loop"] is True

    # High duplicate ratio >= 0.70 when len(words) >= 12 (non-consecutive)
    high_dup = [
        WordTimestamp(w, i * 0.2, (i + 1) * 0.2)
        for i, w in enumerate(["a", "b", "c", "a", "b", "a", "c", "b", "a", "c", "b", "a"])
    ]
    hd_res = detect_repetition_loop(high_dup)
    assert hd_res["is_loop"] is True
    assert hd_res["dup_ratio"] >= 0.70


def test_transcribe_chunks_loop_recovery_and_drop():
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    asr = object.__new__(LithuanianASR)
    asr.device = "cpu"

    chunks = [
        AudioChunk(0, 0, 16000, 0.0, 1.0, 1.0, np.zeros(16000, dtype=np.float32)),
        AudioChunk(1, 16000, 32000, 1.0, 2.0, 1.0, np.zeros(16000, dtype=np.float32)),
    ]

    calls = []

    def fake_transcribe_chunk(audio, sr=16000, time_offset=0.0, initial_prompt=LithuanianASR._SENTINEL):
        calls.append((time_offset, initial_prompt))
        if time_offset == 0.0:
            if initial_prompt == "":
                # Retry succeeds with clean words
                return [WordTimestamp("labas", 0.1, 0.4, 0.9), WordTimestamp("rytas", 0.5, 0.9, 0.9)]
            # Initial call loops
            return [WordTimestamp("taip", 0.1 * i, 0.1 * (i + 1), 0.5) for i in range(6)]
        else:
            # Both initial and retry loop -> should be dropped
            return [WordTimestamp("nu", 1.0 + 0.1 * i, 1.0 + 0.1 * (i + 1), 0.5) for i in range(6)]

    asr.transcribe_chunk = fake_transcribe_chunk
    result = asr.transcribe_chunks(chunks, sr=16000)

    assert [w.word for w in result] == ["labas", "rytas"]
    # Chunk 0 called twice (default + retry ""), chunk 1 called twice (default + retry "")
    assert len(calls) == 4
    assert calls[1] == (0.0, "")
    assert calls[3] == (1.0, "")


def test_transcribe_chunks_jsonl_checkpoint_resume_and_mismatch(tmp_path):
    import json
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    asr = object.__new__(LithuanianASR)
    asr.device = "cpu"

    chunks = [
        AudioChunk(0, 0, 16000, 0.0, 1.0, 1.0, np.zeros(16000, dtype=np.float32)),
        AudioChunk(1, 16000, 32000, 1.0, 2.0, 1.0, np.zeros(16000, dtype=np.float32)),
        AudioChunk(2, 32000, 48000, 2.0, 3.0, 1.0, np.zeros(16000, dtype=np.float32)),
    ]

    ckpt = tmp_path / "sub" / "vod.checkpoint.jsonl"
    # Pre-populate chunk 0 as already completed
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(
        json.dumps({
            "chunk_idx": 0,
            "start_sec": 0.02,  # within 0.05s tolerance
            "end_sec": 1.0,
            "words": [{"word": "pirmas", "start": 0.1, "end": 0.5, "score": 0.91}],
        }) + "\n",
        encoding="utf-8",
    )

    transcribed_offsets = []

    def fake_transcribe_chunk(audio, sr=16000, time_offset=0.0, initial_prompt=LithuanianASR._SENTINEL):
        transcribed_offsets.append(time_offset)
        word = "antras" if time_offset == 1.0 else "trečias"
        return [WordTimestamp(word, time_offset + 0.1, time_offset + 0.5, 0.85)]

    asr.transcribe_chunk = fake_transcribe_chunk
    words = asr.transcribe_chunks(chunks, sr=16000, checkpoint_path=ckpt)

    # Chunk 0 was skipped; chunks 1 and 2 were transcribed and appended
    assert transcribed_offsets == [1.0, 2.0]
    assert [w.word for w in words] == ["pirmas", "antras", "trečias"]

    lines = [json.loads(line) for line in ckpt.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [entry["chunk_idx"] for entry in lines] == [0, 1, 2]

    # Stale checkpoint mismatch (> 0.05s) must raise ValueError
    mismatched_chunks = [
        AudioChunk(0, 0, 16000, 0.5, 1.5, 1.0, np.zeros(16000, dtype=np.float32)),
        AudioChunk(1, 16000, 32000, 1.5, 2.5, 1.0, np.zeros(16000, dtype=np.float32)),
        AudioChunk(2, 32000, 48000, 2.5, 3.5, 1.0, np.zeros(16000, dtype=np.float32)),
    ]
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        asr.transcribe_chunks(mismatched_chunks, sr=16000, checkpoint_path=ckpt)


def test_transcribe_chunks_cuda_cache_hygiene(monkeypatch):
    from unittest.mock import MagicMock
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    asr = object.__new__(LithuanianASR)
    asr.device = "cuda"
    asr.transcribe_chunk = lambda audio, sr=16000, time_offset=0.0, initial_prompt=LithuanianASR._SENTINEL: [
        WordTimestamp("žodis", time_offset, time_offset + 0.2, 0.9)
    ]

    mock_empty_cache = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", mock_empty_cache)

    chunks = [
        AudioChunk(i, i * 100, (i + 1) * 100, float(i), float(i + 1), 1.0, np.zeros(100, dtype=np.float32))
        for i in range(50)
    ]
    asr.transcribe_chunks(chunks, sr=16000)

    assert mock_empty_cache.call_count == 2


def test_should_use_two_pass_auto_and_overrides(monkeypatch):
    from types import SimpleNamespace
    from zalia_ruta.asr import should_use_two_pass

    # Disabled when MMS alignment is off regardless of GPU or override
    assert should_use_two_pass("cuda", use_mms_align=False, two_pass=True) is False
    assert should_use_two_pass("cuda", use_mms_align=False, two_pass=None) is False

    # Explicit overrides when MMS alignment is enabled
    assert should_use_two_pass("cpu", use_mms_align=True, two_pass=True) is True
    assert should_use_two_pass("cuda", use_mms_align=True, two_pass=False) is False

    # Auto-detection on <= 6 GiB VRAM GPUs
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=4 * (1024 ** 3)),
    )
    assert should_use_two_pass("cuda", use_mms_align=True, two_pass=None) is True

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=6 * (1024 ** 3)),
    )
    assert should_use_two_pass("cuda", use_mms_align=True, two_pass=None) is True

    # Auto-detection stays off on > 6 GiB GPUs (e.g. 16 GiB T4) and on CPU
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=16 * (1024 ** 3)),
    )
    assert should_use_two_pass("cuda", use_mms_align=True, two_pass=None) is False
    assert should_use_two_pass("cpu", use_mms_align=True, two_pass=None) is False


def test_two_pass_ordering_and_vram_release(monkeypatch):
    import gc
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import zalia_ruta.asr as asr_mod
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    events = []

    asr = object.__new__(LithuanianASR)
    asr.device = "cuda"
    asr.use_mms_align = True
    asr.two_pass = True
    asr._aligner = None

    # Attach fake faster-whisper and transformers handles to verify unload_whisper clears them
    mock_inner_unload = MagicMock(side_effect=lambda: events.append("ct2_unload_model"))
    asr._fw_model = SimpleNamespace(model=SimpleNamespace(unload_model=mock_inner_unload))
    asr.pipe = object()
    asr.model = object()
    asr._prompt_ids_tensor = object()

    mock_gc = MagicMock(side_effect=lambda: events.append("gc.collect"))
    mock_empty_cache = MagicMock(side_effect=lambda: events.append("cuda.empty_cache"))
    monkeypatch.setattr(gc, "collect", mock_gc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", mock_empty_cache)

    aligner_inits = []

    class FakeMMSAligner:
        def __init__(self, device=None):
            aligner_inits.append(device)
            events.append("mms_init")
            self.model = object()

    monkeypatch.setattr(asr_mod, "MMSWordAligner", FakeMMSAligner)

    def fake_transcribe_chunk(
        audio,
        sr=16000,
        time_offset=0.0,
        initial_prompt=LithuanianASR._SENTINEL,
        apply_mms_align=None,
    ):
        assert apply_mms_align is False
        assert asr._aligner is None  # MMS must NOT be loaded during Pass 1
        events.append(f"whisper:{time_offset:.1f}")
        return [WordTimestamp(f"w{int(time_offset)}", time_offset + 0.1, time_offset + 0.5, 0.9)]

    def fake_align_words(audio, words, sr=16000, time_offset=0.0):
        assert asr._fw_model is None  # Whisper must already be unloaded during Pass 2
        assert asr._aligner is not None
        events.append(f"align:{time_offset:.1f}")
        return [
            WordTimestamp(w.word, round(w.start + 0.05, 3), round(w.end - 0.05, 3), w.score)
            for w in words
        ]

    asr.transcribe_chunk = fake_transcribe_chunk
    asr.align_words = fake_align_words

    chunks = [
        AudioChunk(i, i * 16000, (i + 1) * 16000, float(i), float(i + 1), 1.0, np.zeros(16000, dtype=np.float32))
        for i in range(3)
    ]

    result = asr.transcribe_chunks(chunks, sr=16000)

    # All 3 Whisper chunks run before unload; unload runs before single MMS init; align runs on all 3 with per-chunk cache flush; then unload aligner
    assert events == [
        "whisper:0.0",
        "whisper:1.0",
        "whisper:2.0",
        "ct2_unload_model",
        "gc.collect",
        "cuda.empty_cache",
        "mms_init",
        "align:0.0",
        "cuda.empty_cache",
        "align:1.0",
        "cuda.empty_cache",
        "align:2.0",
        "cuda.empty_cache",
        "gc.collect",
        "cuda.empty_cache",
    ]
    assert aligner_inits == ["cuda"]
    assert asr._fw_model is None
    assert asr.pipe is None
    assert asr.model is None
    assert asr._prompt_ids_tensor is None
    assert asr._aligner is None
    assert [(w.word, w.start, w.end) for w in result] == [
        ("w0", 0.15, 0.45),
        ("w1", 1.15, 1.45),
        ("w2", 2.15, 2.45),
    ]


def test_two_pass_checkpoint_resume_legacy_pass1_and_pass2(tmp_path, monkeypatch):
    import json
    import zalia_ruta.asr as asr_mod
    from zalia_ruta.asr import LithuanianASR
    from zalia_ruta.chunker import AudioChunk

    class FakeMMSAligner:
        def __init__(self, device=None):
            self.model = object()

    monkeypatch.setattr(asr_mod, "MMSWordAligner", FakeMMSAligner)

    chunks = [
        AudioChunk(i, i * 16000, (i + 1) * 16000, float(i), float(i + 1), 1.0, np.zeros(16000, dtype=np.float32))
        for i in range(3)
    ]

    def make_asr(whisper_log, align_log):
        asr = object.__new__(LithuanianASR)
        asr.device = "cpu"
        asr.use_mms_align = True
        asr.two_pass = True
        asr._aligner = None
        asr._fw_model = None
        asr.pipe = None
        asr.model = None
        asr._prompt_ids_tensor = None

        def fake_transcribe_chunk(
            audio,
            sr=16000,
            time_offset=0.0,
            initial_prompt=LithuanianASR._SENTINEL,
            apply_mms_align=None,
        ):
            whisper_log.append(int(time_offset))
            return [WordTimestamp(f"raw{int(time_offset)}", time_offset + 0.1, time_offset + 0.6, 0.8)]

        def fake_align_words(audio, words, sr=16000, time_offset=0.0):
            align_log.append(int(time_offset))
            return [
                WordTimestamp(f"aligned{int(time_offset)}", time_offset + 0.2, time_offset + 0.5, w.score)
                for w in words
            ]

        asr.transcribe_chunk = fake_transcribe_chunk
        asr.align_words = fake_align_words
        return asr

    # Case 1: Legacy single-pass checkpoint (no 'aligned' key) -> chunk 0 skipped in BOTH Pass 1 and Pass 2
    ckpt_legacy = tmp_path / "legacy.jsonl"
    ckpt_legacy.write_text(
        json.dumps({
            "chunk_idx": 0,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "words": [{"word": "legacy0", "start": 0.12, "end": 0.48, "score": 0.95}],
        }) + "\n",
        encoding="utf-8",
    )
    w_log, a_log = [], []
    res_legacy = make_asr(w_log, a_log).transcribe_chunks(chunks, sr=16000, checkpoint_path=ckpt_legacy)
    assert w_log == [1, 2]
    assert a_log == [1, 2]
    assert [w.word for w in res_legacy] == ["legacy0", "aligned1", "aligned2"]

    # Case 2: Mid-Pass 1 crash (chunk 0 saved with aligned=False) -> Pass 1 resumes at 1,2; Pass 2 aligns 0,1,2
    ckpt_p1 = tmp_path / "pass1_resume.jsonl"
    ckpt_p1.write_text(
        json.dumps({
            "chunk_idx": 0,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "words": [{"word": "raw0", "start": 0.1, "end": 0.6, "score": 0.8}],
            "aligned": False,
        }) + "\n",
        encoding="utf-8",
    )
    w_log, a_log = [], []
    res_p1 = make_asr(w_log, a_log).transcribe_chunks(chunks, sr=16000, checkpoint_path=ckpt_p1)
    assert w_log == [1, 2]
    assert a_log == [0, 1, 2]
    assert [w.word for w in res_p1] == ["aligned0", "aligned1", "aligned2"]

    # Case 3: Mid-Pass 2 crash (0,1,2 transcribed; 0 already aligned) -> Pass 1 skipped; Pass 2 aligns 1,2 only
    ckpt_p2 = tmp_path / "pass2_resume.jsonl"
    ckpt_p2.write_text(
        "\n".join([
            json.dumps({"chunk_idx": 0, "start_sec": 0.0, "end_sec": 1.0, "words": [{"word": "raw0", "start": 0.1, "end": 0.6, "score": 0.8}], "aligned": False}),
            json.dumps({"chunk_idx": 1, "start_sec": 1.0, "end_sec": 2.0, "words": [{"word": "raw1", "start": 1.1, "end": 1.6, "score": 0.8}], "aligned": False}),
            json.dumps({"chunk_idx": 2, "start_sec": 2.0, "end_sec": 3.0, "words": [{"word": "raw2", "start": 2.1, "end": 2.6, "score": 0.8}], "aligned": False}),
            json.dumps({"chunk_idx": 0, "start_sec": 0.0, "end_sec": 1.0, "words": [{"word": "aligned0", "start": 0.2, "end": 0.5, "score": 0.8}], "aligned": True}),
        ]) + "\n",
        encoding="utf-8",
    )
    w_log, a_log = [], []
    res_p2 = make_asr(w_log, a_log).transcribe_chunks(chunks, sr=16000, checkpoint_path=ckpt_p2)
    assert w_log == []
    assert a_log == [1, 2]
    assert [w.word for w in res_p2] == ["aligned0", "aligned1", "aligned2"]



