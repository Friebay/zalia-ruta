# Zalia-Ruta Implementation Plan: Priority 1 & Priority 2

> **Scope status:** Priority 1 (rule & deterministic post-processing improvements) + Priority 2 (long-form podcast & stream expansion + targeted Praat timing audits). **Priority 3 (speaker separation / diarization) is explicitly dropped after zero-label eval — see [benchmark/reports/overlap_separation_eval.md](benchmark/reports/overlap_separation_eval.md).**

## How a Fresh Agent Should Execute This Plan
1. **Read first:** `AGENTS.md` and this `PLAN.md` (everything needed is self-contained here).
2. **Start with Phase 0 -> Phase 1 (Priority 1):** Complete `P1-0.1` through `P1-3.1` autonomously in order, updating checkboxes (`[x]`) as steps finish.
3. **Human-in-the-loop stops in Phase 2:** Stop and hand off to the user at `P2-2.1` (Subtitle Edit review of drafted clips) and `P2-3.3` (Praat boundary adjustments).
4. **Bandwidth tip:** Because Twitch VOD `2918578451` can expire and total VOD runtime is ~16.5 hours, fetch `-f bestaudio` early in Phase 2A before full video extraction.

---

## Historical Baseline Snapshot (170 Clips, 6 560 Words, 417 GT Profanities)
*(See [benchmark/reports/results.md](benchmark/reports/results.md) for current 203-clip numbers; `benchmark/manifest.json` now tracks 240 total entries = 203 scored + 2 audited `np_*` + 35 fenced `draft: true` clips.)*

| Metric / System | `paprika_ct2_fp16_acoustic` | `paprika_ct2_acoustic` | `upelis_acoustic` |
|---|---:|---:|---:|
| Micro WER% | `14.21%` | `13.73%` | `15.73%` |
| Macro WER% | `15.85%` | `15.62%` | `17.63%` |
| Micro CER% | `5.02%` | `4.75%` | `6.38%` |
| Profanity Caught / Total | `360 / 417` | `351 / 417` | `294 / 417` |
| Recall% | `86.33%` | `84.17%` | `70.50%` |
| Precision% | `99.72%` (`1` FA) | `100.00%` (`0` FA) | `100.00%` (`0` FA) |
| **Profanity F1%** | **`92.54%`** | `91.41%` | `82.70%` |

- **Timing audit coverage:** `25` human Praat-audited clips (`timing_audited: true` / `PRAAT_AUDITED_CLIPS`), `145` unaudited clips (`timing_audited: false`).
- **Known single FA on `paprika_ct2_fp16_acoustic`:** `klajumas_01` predicted `achujenas` where GT reference wrote `achuenas` (orthographic disagreement, 0 true clean-word FAs).

---

## Execution Order & Why It Matters

Do **Phase 0 (Baseline Audit & Clean-Speech Guard)** first, then **Phase 1 (Priority 1 Safe Rules + Token Post-Processing)** and **Phase 2 (Priority 2 Podcast Mining Pipeline)**, and finally **Phase 3 (Re-validate Priority 1 on Unseen Podcast Holdout + Praat Audits + Publish)**.

> [!IMPORTANT]
> Never finalize aggressive Priority 1 rules solely on the 170 existing clips. Any rule or token merge added in Phase 1 MUST survive the unseen clean/mixed podcast holdout collected in Phase 2 with **zero new clean-speech false alarms** and **Micro WER <= 14.21%** on `paprika_ct2_fp16_acoustic`.

---

## Priority 1 — Profanity Rules & Deterministic Post-Processing

### Guardrails (Non-Negotiable Acceptance Criteria)
- **Scope constraint:** Changes allowed only in [`src/zalia_ruta/profanity.py`](src/zalia_ruta/profanity.py), a new [`src/zalia_ruta/postprocess.py`](src/zalia_ruta/postprocess.py), its wire-in in [`src/zalia_ruta/asr.py`](src/zalia_ruta/asr.py) / [`src/zalia_ruta/cli.py`](src/zalia_ruta/cli.py) / [`src/zalia_ruta/bench/`](src/zalia_ruta/bench/), and tests. No ASR decoding/hyperparameter tuning or multi-model ensembling.
- **Zero-regression gates:**
  1. `paprika_ct2_fp16_acoustic` **Micro WER <= 14.21%** and **Macro WER <= 15.85%** (must not degrade).
  2. **Precision >= 99.70%** and **0 new false alarms on clean speech** (both existing `speech` clips and Priority 2 clean podcast segments).
  3. **Profanity F1 > 92.54%** on the 170-clip baseline (and improved recall without FAs on the expanded benchmark).
  4. `uv run pytest` passes 100%.

### Phase 0: Pre-Flight Audit & Replay Tooling
- [x] **P1-0.1 — Audit existing regex false-positive risk in `DEFAULT_PROFANITY_PATTERNS`:**
  - Inspect [`src/zalia_ruta/profanity.py`](src/zalia_ruta/profanity.py) line 26: `r"^(na|po|za)[chx]+u?[ijy]?.*$"`. Note that `[chx]+` followed by optional `u` and `.*$` currently matches clean Lithuanian/Slavic words starting with `nac...`, `nach...`, `poc...`, `poch...`, `zac...`, `zach...` (e.g. `nacionalinis`, `nachat`, `pochod`). Tighten this pattern to require the actual `ch/h/x + u` or exact truncated root (`r"^(na|po|za)(ch|h|x)(u[ijyv]?.*|$)"` — verify against all current GT matches first!).
- [x] **P1-0.2 — Audit GT vs Hyp corpus bigrams before writing any merge rule:**
  - Write a read-only analysis script (e.g., extend [`scripts/analyze_errors.py`](scripts/analyze_errors.py) or run one-off check in `scratch/`) over all `170` clips checking every occurrence of candidate split fragments (`kur`, `va`, `na`, `chui`, `ple`, `naku`, `urva`, `bleba`) in **clean** context across all `170` GT references and cached `paprika_ct2_fp16_acoustic` hypotheses.
  - Specifically check how often `kur` + `va`, `na` + `chui`, `na` + `kur` appear legitimately as non-profane bigrams (e.g. `"kur va dabar"`, `"na kur tu"`). **Drop any pair that appears cleanly even once.**
- [x] **P1-0.3 — Add deterministic zero-GPU post-processing replay support in `zalia-bench`:**
  - In [`src/zalia_ruta/bench/score.py`](src/zalia_ruta/bench/score.py) or [`src/zalia_ruta/bench/cli.py`](src/zalia_ruta/bench/cli.py), ensure experiments can evaluate candidate `postprocess_words()` transforms over cached `benchmark/hyp/<system>/<clip>.json` deterministically without re-running GPU ASR, while keeping live production parity when enabled in [`LithuanianASR.transcribe_chunks`](src/zalia_ruta/asr.py).

### Phase 1A: Safe `ProfanityDetector` Pattern Fixes (Zero WER Impact)
`ProfanityDetector` regexes never alter `Micro WER%` (verified in [`score_system`](src/zalia_ruta/bench/score.py)). Apply only linguistically general morphology/compound rules:
- [x] **P1-1.1 — Allow compound prefix before `bliad`/`blet` when unambiguous (`brutalubliad` miss):**
  - Root cause observed: `karalius_prof_102` missed `brutalubliad` because line 24 (`r"^(ble+[iy]?($|[tdch]|mb)|blia[tdchmb]|buliot).*$"`) is `^`-anchored.
  - Change carefully: allow unanchored `blia[tdch]` / `blėt` / `blet` compounds where clean words don't exist, and add unit tests for false-positive traps (`koplet`, `tablete`, `dubliavimas`, `publik`, `šablon`, `problem`).
- [x] **P1-1.2 — Expand `dalbajob` / `job` voicing & case inflections (`dalbajovams`, `bajobų` misses):**
  - Line 36 currently has `r"^.*(job[atn]|jeb[atn]|dalbajob|dolbajob).*$"`, which misses `dalbajovams` (`b` -> `v` lenition/ASR drift) and `bajobų` (`job` + plural genitive `-ų` instead of `[atn]`).
  - Generalize to `dalba[jv]ob|dolba[jv]ob|bajob` (or `job[aeioutnuų]`), verifying zero clean Lithuanian collisions (`žvejyb`, `darbuotoj`, etc.).
- [x] **P1-1.3 — Carefully evaluate phonetic ASR near-misses with linguistic review (NO one-off hacks):**
  - Test individually with clean-corpus checks before keeping:
    - `ble+` extensions (`bleba`, `blebėk`, `blešiai`) — check clean roots (`blefuot`, `blėst`, `blevyzg`).
    - `bizd` alongside `pyzd`/`pizd` — check clean roots (`bizdas` rare/dialect? Verify against Lithuanian frequency list / clean clips).
    - **Reject by default unless proven 0-FA on podcast holdout:** short/ambiguous tokens (`ple`, `plėt`, `urva`, `urvos` -> collides with `urvas` = cave, `naku` -> check `nakū`, `lemba` -> collides with `lemputė`/`lempa` slang/names).
- [x] **P1-1.4 — Add English loanword profanity patterns (Locked Decision):**
  - Include unambiguous standalone/inflected English profanities (e.g., `fuck*`, `motherfuck*`, `shit*`, `bullshit*`, `bitch*` — verify exact spelling/clean traps in Phase 0) in `DEFAULT_PROFANITY_PATTERNS` inside [`src/zalia_ruta/profanity.py`](src/zalia_ruta/profanity.py).
  - **Exclude short/ambiguous 3–4 letter roots** (`ass`, `hell`, `dick`, `cock`) that collide with clean Lithuanian stems or common benign words (`as`/`aš`, `hello`, `class`, `diktantas`, etc.) unless disambiguated without false alarms.
- [x] **P1-1.5 — Update [`tests/test_profanity.py`](tests/test_profanity.py):**
  - Add positive test cases for every new inflection/compound and explicit negative trap assertions (`nacionalinis`, `urvas`, `tablete`, `dubliavimas`, `blefas`, `suka` verb stems, etc.).

### Phase 1B: Deterministic Token Post-Processing (`postprocess.py`)
- [x] **P1-2.1 — Create [`src/zalia_ruta/postprocess.py`](src/zalia_ruta/postprocess.py):**
  - Implement `postprocess_words(words: List[WordTimestamp], max_gap_s: float = 0.20) -> List[WordTimestamp]`.
  - **Only merge adjacent word pairs `(w[i], w[i+1])`** when ALL conditions hold:
    1. `(clean_token(w[i]), clean_token(w[i+1]))` is in an explicit **unambiguous split-swear table** validated by Phase 0 bigram audit — initially candidates are:
       - `("kur", "va")` / `("kur", "wa")` -> `"kurva"` (with inflection suffix preserved if present, e.g., `vos` -> `kurvos`) **ONLY after verifying `kur va` has 0 clean occurrences**; otherwise require acoustic continuity (`gap <= 0.08s`) + sentence/syntactic check or skip.
       - `("na", "chui")`, `("na", "chuj")`, `("na", "hui")`, `("na", "xui")`, `("na", "xuj")` -> `"nachui"` / merged spelling.
       - `("po", "chui")`, `("po", "chuj")`, `("po", "hui")`, `("po", "xui")` -> `"pochui"`.
       - **Do NOT merge `("na", "kur")`** (`na` + `kur` = common clean filler phrase *"na, kur..."*!).
    2. Timestamp sanity: `0.0 <= w[i+1].start - w[i].end <= max_gap_s`. Merged `WordTimestamp` gets `start=w[i].start`, `end=w[i+1].end`, minimum/weighted `score`.
- [x] **P1-2.2 — Wire `postprocess_words` into the single upstream point:**
  - Apply at the end of [`LithuanianASR.transcribe_chunks`](src/zalia_ruta/asr.py) (or right after chunk stitching) so [`cli.py`](src/zalia_ruta/cli.py) (`find_intervals`, `generate_srt`, `find_profanity_highlight_windows`) and [`BenchmarkRunner`](src/zalia_ruta/bench/systems.py) automatically share identical behavior.
  - Add dedicated unit tests in `tests/test_postprocess.py` verifying timestamp span merging, punctuation/diacritics preservation, gap cutoffs (`> max_gap_s` does NOT merge), and non-profane phrase non-merging (`"na kur eini"`, `"po chata"` if clean, etc.).

### Phase 1C: Benchmark Verification (Pre-Holdout Checkpoint)
- [x] **P1-3.1 — Run regression checks and score:**
  - `uv run pytest`
  - Evaluate updated rules + post-processing on `paprika_ct2_fp16_acoustic` and `paprika_ct2_acoustic`.
  - Record before/after table: `Micro WER%`, `Macro WER%`, `Caught/417`, `Missed`, `False Alarms`, `Precision%`, `F1%`. Revert any single rule that raises WER or adds a clean FA.

---

## Priority 2 — Long-Form Podcast Expansion (~30–50 Clips) & Targeted Praat Audits

### Goals & Design Principles
- **Target size:** `30–50` new clips (`~15–25` cross-model disagreement / profane clips + `~15–25` clean conversational podcast clips = balanced **~50/50 split**).
- **Avoid selection bias:** Never mine only where `paprika_ct2_fp16` already detects profanity. Run **both `paprika_ct2_fp16` and `upelis`** (plus optionally acoustic/energy speech density) to find:
  1. Segments where `upelis` (or human keyword spot) catches a profanity `paprika_ct2_fp16` missed or split.
  2. Segments where `paprika_ct2_fp16` outputs suspicious near-misses / rare slang.
  3. Randomly sampled **clean conversational/multi-topic segments** (formal discussions, rapid banter, overlapping filler, foreign loanwords) specifically designed to stress-test `ProfanityDetector` false alarms!
- **Targeted Praat audits:** Perform human Praat boundary audits (`timing_audited: true`) on **`15–25` clips** drawn across new social clips (`driveris_*`, `klajumas_*`, `lukasdaah_*`) and new podcast clips.

### Phase 2A: Automated Podcast & Long-Form Mining Pipeline
- [x] **P2-1.1 — Locked initial long-form sources (~16.5h total):**
  - **Comedy / stage / podcast sources:**
    1. `https://www.youtube.com/watch?v=Wj76geqgd-M` (*VITA ŽIBA STAND-UP : PIKTA TETA (2025)*, `45:05`) — primary solo female stand-up batch (~8–12 clips).
    2. `https://www.youtube.com/watch?v=26i_yTd7hBY` (*PVS Roast of Mantas Stonkus*, `3:02:44`) — **capped at ~8–10 single-speaker podium clips** (exclude panel/crowd crosstalk & heavy applause roar).
    3. `https://www.youtube.com/watch?v=mXuStC8s0C8` (*Vėl Tie Patys #265*, `3:29:57`) — **capped at ~6–8 clean turn-taking clips** (mitigates host overlap with `veltiepatys_01..04`).
    - *Excluded:* `u20tf5HRKy8` (age-gated in unauthenticated `yt-dlp`).
  - **Livestream VOD sources (occasional swearing + Bucket C clean speech):**
    4. `https://www.youtube.com/watch?v=968Q8sc34zw` (*EtaSofija — Vertinam žaidimus 3*, `3:35:22`) — female streamer commentary; high priority for both Bucket C clean speech and organic profanity.
    5. `https://www.twitch.tv/videos/2918578451` (*taupau and osrs bondo*, `1:59:21`) — solo OSRS Twitch VOD (**download `-f bestaudio` early before Twitch VOD expiry**; enforce speech-density check to skip quiet stream gaps).
    6. `https://www.youtube.com/watch?v=xl5D8R3p7LU` (*MATULIS ŽAIDŽIA — GTA V PLATINA DONE*, `4:00:09`) — gaming VOD (**filter out segments with overlapping English GTA V NPC dialogue / loud in-game radio**; cap at ~6–8 clean Lithuanian commentary/profanity clips).
  - *Target total across all 6 sources:* `~30–50` balanced clips (`~50%` Bucket A/B profanity/disagreements + `~50%` Bucket C clean dense Lithuanian).
- [x] **P2-1.2 — Build [`scripts/mine_podcast_clips.py`](scripts/mine_podcast_clips.py):**
  - Reuses existing [`chunk_audio_file`](src/zalia_ruta/chunker.py), [`find_pause_cut_points`](src/zalia_ruta/highlights.py), and [`BenchmarkRunner`](src/zalia_ruta/bench/systems.py) helpers (do not duplicate FFmpeg or chunking logic).
  - Pipeline per long-form episode / VOD:
    1. Download **audio-only first** (`yt-dlp -f bestaudio`) and extract 16 kHz mono WAV via FFmpeg (only fetch/trim MP4 video for the final selected ~30–50 windows so 3h+ VODs don't waste bandwidth/disk).
    2. Transcribe with **`paprika_ct2_fp16`** (`backend="faster-whisper"` / CT2 FP16) AND **`upelis`** (locally or via Colab JSON import) over chunked audio.
    3. Score every ~15s–45s pause-aligned window using `find_pause_cut_points` (rejecting dead-air/low-density stream gaps via minimum word count/rate, e.g. `>= 15` spoken words per 20s) so cuts **never split mid-word**, tagging windows into 3 buckets:
       - **Bucket A (Disagreement / Blind-spot candidates):** `upelis` detects profanity or high CER/token disagreement around profanity patterns while `paprika_ct2_fp16` misses or splits it, OR `paprika_ct2_fp16` outputs borderline/high-risk bigrams (`kur`+`va`, `na`+`chui`, `na`+`kur`, `ple`, `naku`).
       - **Bucket B (Confirmed Profane / Solo banter):** Rapid natural profanity without simultaneous multi-speaker shouting.
       - **Bucket C (Clean Conversational Control):** Zero profanity flagged by either model, dense Lithuanian speech (`nac-/poch-` prefixes, English/Russian loanwords) to stress-test false alarms.
    4. Export balanced candidate batch (`~15–25` Bucket A/B + `~15–25` Bucket C) into `incoming_podcasts/review/` as paired `<clip_id>.wav`, `<clip_id>.mp4` (FFmpeg H.264/AAC for Subtitle Edit), and initial `<clip_id>.draft.srt` (generated via [`create_disagreement_draft`](src/zalia_ruta/bench/draft.py) so reviewer sees `paprika` vs `upelis` diffs inline!).

### Phase 2B: Human Review & Benchmark Promotion
- [x] **P2-2.1 — Human Subtitle Edit pass (transcript & profanity spelling verification):**
  - Human reviews `incoming_podcasts/review/*.draft.srt` in Subtitle Edit alongside `<clip_id>.mp4`:
    - Strip `#` disagreement tags, ensure 1 word per cue, mark noise/unintelligible spans with `#SKIP` / `???` per repo convention, verify clean vs profane spellings.
- [x] **P2-2.2 — Promote audited batch into `benchmark/`:**
  - Verify all incoming `.srt` files pass [`validate_reference_file`](src/zalia_ruta/bench/validate.py).
  - Copy WAVs to `benchmark/audio/`, validated SRTs to `benchmark/references/`, append entries to [`benchmark/manifest.json`](benchmark/manifest.json) with `"timing_audited": false` (until Praat-audited), `"category": "podcast_profanity"` / `"podcast_clean"` (or `"profanity"` / `"speech"` consistent with existing [`manifest.json`](benchmark/manifest.json) schema — check `analyze_errors.py` / `export_hf_dataset.py` before choosing category strings).
  - Clean/archive temporary `incoming_podcasts/` working artifacts cleanly before commit.
- [x] **P2-2.3 — Run baseline + Phase 1 models on new clips:**
  - Run `upelis` and all Priority 1 / baseline repo systems (locally or via updated Colab script) on the new `30–50` clips so all active columns in `benchmark/hyp/` cover `100%` of clips (`200–220` clips total).

### Phase 2C: Targeted Praat Timing Audits (15–25 Clips)
- [x] **P2-3.1 — Parameterize TextGrid export script:**
  - Update [`scripts/export_praat_textgrid.py`](scripts/export_praat_textgrid.py) to accept `--clip` (or `--clips`) CLI arguments instead of hardcoded `"karalius_short_04"`.
- [ ] **P2-3.2 — Export stratified `15–25` clip batch to `praat_samples/`:**
  - Select mix of:
    - ~8–12 high-profanity social clips from the 38 unaudited additions (`driveris_*`, `klajumas_01`, `lukasdaah_*`, `veltiepatys_*`)
    - ~7–13 new podcast clips (fast turns + clean banter)
  - Export paired `.wav` + `.TextGrid` (`Etalonas`, `MMS_Refined`, `Acoustic_Refined` tiers).
- [ ] **P2-3.3 — Human Praat / Boundary Editor adjustment & re-import:**
  - Human adjusts boundaries on `Acoustic_Refined` (or `Etalonas`) tier in Praat and saves `praat_samples/<clip_id>_adjusted.TextGrid` (or uses the local web tool `uv run python scripts/boundary_editor.py`, which writes validated SRTs and updates `timing_audited: true` directly).
  - Agent imports Praat files via `uv run python scripts/import_praat_textgrid.py --clip <clip_id> --tier Acoustic_Refined --mark-audited`, and adds the clip IDs to `PRAAT_AUDITED_CLIPS` in [`scripts/export_hf_dataset.py`](scripts/export_hf_dataset.py).

---

## Phase 3: Final Holdout Validation, Scoring & Release

- [ ] **P3-1 — Validate & Score full expanded benchmark (`200–220` clips):**
  - `uv run zalia-bench validate` -> zero errors.
  - `uv run zalia-bench score --all-systems` -> verify `Priority 1` changes achieve:
    - Strictly **0 false alarms** on all clean podcast holdout clips (`Precision >= 99.7%`).
    - **Micro WER <= 14.21%** (or improved over baseline) on `paprika_ct2_fp16_acoustic`.
    - Higher **Profanity F1%** than unpatched `paprika_ct2_fp16_acoustic`.
  - If any Priority 1 rule triggered a clean false alarm on Bucket C podcast clips, **prune or tighten that rule immediately and re-score**.
- [ ] **P3-2 — Full test suite & documentation sync:**
  - `uv run pytest` -> 100% passing.
  - Update [`README.md`](README.md), [`benchmark/reports/results.md`](benchmark/reports/results.md), and [`scripts/export_hf_dataset.py`](scripts/export_hf_dataset.py) with final clip counts and metrics.
  - Commit, push to GitHub, and publish updated dataset to Hugging Face (`Frararo/zalia-ruta-bench-lt`).

---

## Optional Additions Before Phase 2A Mining
- Supply 1–2 formal/clean non-gaming Lithuanian interview/news podcasts if you also want non-casual clean Bucket C coverage beyond streams (optional; does not block Phase 0 or Priority 1).
