# PART_A_SPEC.md — `zalia-ruta` Engine Upgrades for `clip_creation` Integration

> **Status:** Completed, GPU-validated on GTX 1650 (94 unit tests passing), and merged into `main`.

This specification defines the self-contained engineering tasks to complete in `zalia-ruta` so it can serve as the local Lithuanian ASR + forced-alignment engine for the sibling `clip_creation` pipeline (replacing Colab WhisperX + `DeividasM/wav2vec2`).

**Environment constraint:** This spec is designed to run cleanly in a CPU-only cloud Remote Agent container. Do **not** download multi-GB HuggingFace models or run live CUDA/Gemini API calls in tests. All new logic must be covered by fast, deterministic unit tests using mocks/synthetic audio (`uv run pytest` must exit 0).

---

## Task 1: CLI `--export-json` and `--segments-json` Support

### 1.1 `--export-json <path>` in `src/zalia_ruta/cli.py`
Add an optional CLI flag `--export-json` (type `click.Path(dir_okay=False, path_type=Path)`, default `None`).

- When set, write the final aligned `words: List[WordTimestamp]` as a UTF-8 JSON file (creating parent directories if needed) using the **exact flat list schema** consumed by `clip_creation`:
  ```json
  [
    {"word": "labas", "start": 1.24, "end": 1.58, "score": 0.912},
    {"word": "rytas", "start": 1.62, "end": 1.98, "score": 0.874}
  ]
  ```
- Requirements:
  - Round `start` and `end` to 3 decimal places (`round(float(w.start), 3)`).
  - Include `"score"`: if `w.score is not None`, `round(float(w.score), 3)`, else `None`.
  - Ensure `ensure_ascii=False` so Lithuanian diacritics (`ąčęėįšųūž`) are written cleanly.
  - Must work in **all** modes: default bleep mode, `--transcribe-only`, and `--transcript <file.txt>`.
  - Words must be sorted by `start` ascending.

### 1.2 `--segments-json <path>` in `src/zalia_ruta/cli.py` + `src/zalia_ruta/chunker.py`
Add an optional CLI flag `--segments-json` (type `click.Path(exists=True, dir_okay=False, path_type=Path)`, default `None`).

- Purpose: Allow `clip_creation` to pass pre-computed `<27s` silence-cut chunk boundaries (from `auto-editor` Premiere XML) instead of running `zalia-ruta`'s default energy chunker.
- Input JSON format: a list of objects with `start` and `end` in seconds (floats), e.g.:
  ```json
  [
    {"start": 0.0, "end": 24.5},
    {"start": 24.5, "end": 49.2}
  ]
  ```
- Add a helper `load_chunks_from_segments_json(wav_path: Path, segments_json_path: Path) -> Tuple[List[AudioChunk], int]` in `src/zalia_ruta/chunker.py`:
  - Validates JSON is a non-empty list of dicts with numeric `start` and `end`, `0 <= start < end`.
  - Clamps `end` to audio duration; skips segments with `< 1` sample.
  - Slices the 16 kHz mono WAV into `AudioChunk(audio=..., start_sec=start, end_sec=end)` objects matching the existing `chunk_audio_file` return signature.
  - Raises `ValueError` with a clear message on malformed JSON or empty valid segments.
- In `cli.py`, when `--segments-json` is provided (and `--transcript` is not set), call `load_chunks_from_segments_json(asr_wav, segments_json)` instead of `chunk_audio_file(asr_wav)`.

---

## Task 2: Long-VOD Safety (Per-Chunk Checkpointing, Repetition-Loop Guard, CUDA Hygiene)

`clip_creation` runs `zalia-ruta` on 3–4 hour Twitch VODs (500+ chunks). Add production safeguards to `LithuanianASR.transcribe_chunks()` in `src/zalia_ruta/asr.py` and expose via CLI flags:

### 2.1 Repetition-Loop Detection & Recovery (`src/zalia_ruta/asr.py`)
Port the verified `paprika-v2` loop guard:
- Create a pure helper function `detect_repetition_loop(words: List[WordTimestamp], min_words: int = 8) -> dict`:
  - Returns `{"is_loop": bool, "dup_ratio": float, "max_consecutive_run": int, "reason": str}`.
  - Flag `is_loop = True` if:
    - Any single normalized token repeats consecutively `>= 5` times (`max_consecutive_run >= 5`), OR
    - For chunks with `>= min_words` words, repeated n-gram / bigram ratio or `1 - (unique_tokens / total_tokens)` exceeds a high threshold (specifically: `dup_ratio >= 0.70` when `len(words) >= 12`, or any 2-word/3-word phrase repeats `>= 4` times consecutively).
- During `transcribe_chunks()`:
  - If a chunk triggers `detect_repetition_loop()["is_loop"]`:
    - Log a clear warning with chunk index and `[start_sec, end_sec]`.
    - Retry that single chunk **once** with `initial_prompt=""` (and `condition_on_previous_text=False` if `faster-whisper`).
    - If the retry still triggers `is_loop`, drop the hallucinated chunk words (return `[]` for that chunk) rather than poisoning the transcript, and log that the chunk was skipped.

### 2.2 Per-Chunk JSONL Checkpointing (`--checkpoint <path>`)
- Add optional CLI flag `--checkpoint` (type `click.Path(dir_okay=False, path_type=Path)`, default `None`) and optional parameter `checkpoint_path: Optional[Path] = None` to `LithuanianASR.transcribe_chunks()`.
- Format: newline-delimited JSON (`.jsonl`), one line per completed chunk:
  ```json
  {"chunk_idx": 0, "start_sec": 0.0, "end_sec": 24.5, "words": [{"word": "...", "start": 0.1, "end": 0.4, "score": 0.9}]}
  ```
- Behavior:
  - On start, if `checkpoint_path` exists, load completed `chunk_idx` entries whose `(start_sec, end_sec)` match within `0.05s` (if mismatched, raise `ValueError` to prevent resuming a stale checkpoint from a different file).
  - Skip already-completed chunks and append each newly completed chunk immediately (with `flush()`).
  - Reassemble all words in `chunk_idx` order at the end.

### 2.3 CUDA Cache Hygiene
- In `transcribe_chunks()`, every 25 chunks (when `torch.cuda.is_available()`), call `torch.cuda.empty_cache()` to prevent VRAM fragmentation over 500+ chunks on 4 GB GPUs.

---

## Task 3: `ProfanityDetector` Real-World Bug Fixes (`src/zalia_ruta/profanity.py`)

Two real bugs were observed on the TikTok benchmark batch:
1. **False Positive (`palapiškį`):**
   - `palapiškį` normalizes to `palapiski` (via NFKD stripping `š`→`s`), which falsely matched `r"^.*(pis[tk]|...).*$"` on the substring `pisk`.
   - Fix: Tighten the `pis[tk]/pisa/piso/pys[tk]` rule so it only matches valid Lithuanian profanity stems/prefixes (e.g. standalone `pis*`/`pys*` or valid Lithuanian verbal/adjectival prefixes like `nu|su|at|atsi|ap|apsi|pa|pasi|pri|prisi|už|uz|iš|is|per|į|i|ne|nebe|tebe|užsi|uzsi|išsi|issi|nusi|susi|parsi|prasi`), **not** arbitrary mid-word substrings like `palapiškį`, `episkopas`, `spiskas`, `įspįsk`.
   - Verify no regressions on existing profanity tests (`pist`, `pyst`, `nupiso`, `supistas`, `atsipisk`, `pyzda`, `chuj`, etc.).
2. **False Negative (`šūdų`, `šūdus`, `šūdas`, `šūde`, `šūdo`, `šūdinas`):**
   - **CRITICAL TRAP:** Do **not** simply add `^sud.*` after NFKD diacritic stripping! Lithuanian has hundreds of clean words starting with `sud-` (`sudaryti`, `sudėtinga`, `sudie`, `suderinti`, `sudėtis`, `sudeginti`, `sudaužyti`).
   - Fix: Match `šūd` on the **diacritic-preserved** lowercased/punctuation-stripped token (e.g. `clean_token_preserve_diacritics(word)` matching `r"^(ap|pa|pri|su|už|iš|ne)?šūd(as|ai|ą|o|u|ų|us|e|ui|am|ams|ais|in.*|mali.*|žmog.*|niek.*)?$"`).
   - Add unit tests in `tests/test_profanity.py` proving:
     - `palapiškį`, `episkopas`, `sudaryti`, `sudėtinga`, `sudie`, `suderinti`, `sudėtis` → `False`
     - `šūdas`, `šūdų`, `šūdus`, `šūde`, `šūdo`, `šūdinas`, `apšūdytas` → `True`
     - All existing `ProfanityDetector` tests continue to pass.

---

## Task 4: Benchmark Scoring Upgrade (`src/zalia_ruta/bench/`)

1. In `src/zalia_ruta/bench/score.py` and `src/zalia_ruta/bench/cli.py`:
   - Currently `zalia-bench score` reports Macro `≤50ms` and Macro `TikTok%` across audited clips.
   - Add **Micro `≤50ms`** (word-weighted percentage across all matched words in timing-audited clips) and **Micro `TikTok%`** (word-weighted percentage across all matched words in timing-audited clips) to both the score summary dict and the rendered Markdown/console Executive Summary table.
   - Add unit tests in `tests/test_bench_score.py` verifying Micro vs Macro calculation when clips have different word counts.

---

## Task 5: Documentation Refresh (`AGENTS.md` and `README.md`)

Update [AGENTS.md](AGENTS.md) and [README.md](README.md) so they match current ground truth:
- Document `--transcript <file.txt>` (external transcript alignment via Phase 5 `MMS_FA` + Acoustic Refiner v2).
- Document `--export-json <path>`, `--segments-json <path>`, and `--checkpoint <path>`.
- Correct the outdated claim in `AGENTS.md` that HF `transformers` FP16 beats `faster-whisper` CT2 INT8 (203-clip benchmark showed `paprika_ct2` INT8_FP16 is best local ASR at `15.72%` MacWER / `14.25%` MicWER and 37x real-time on GTX 1650; `paprika_ct2_fp16` is best for profanity recall at `92.83%` F1).
- Document the `TikTok%` metric (`start` in `[-100, +60] ms`, `end` in `[-50, +150] ms`).

---

## Acceptance Criteria (Definition of Done)

1. All changes are implemented on a **new git branch** (e.g., `feat/part-a-clip-creation-bridge`), never force-pushed to `main`.
2. `uv run pytest` passes 100% (0 failures, 0 errors).
3. `uv run zalia-bench validate` passes with 0 errors.
4. No temporary/debug files or model binaries are committed.
5. Final summary lists:
   - Exact files modified/added
   - Exact test count (`X passed`)
   - Any edge cases or follow-up items left for local GPU testing.
