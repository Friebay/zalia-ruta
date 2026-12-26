# Speech Separation Evaluation (`zalia-2mix-eval`) — Archived No-Go Experiment

**Date:** 2026-12-26  
**Status:** **Archived / Dropped (No-Go)** — do not integrate into `zalia-ruta` unless heated multi-speaker debates become a core target and missed overlapped bleeps are a real production bottleneck.  
**Hardware:** NVIDIA GeForce GTX 1650 (4096 MiB VRAM)  
**Separator:** `clearvoice:MossFormer2_SS_16K` (isolated Python 3.11 venv, `torch 2.6.0+cu124`)  
**ASR:** `models/paprika-whisper-lt-v3-ct2-int8_float16` (`initial_prompt=None`, matching `zalia-bench`'s `paprika_ct2`)  
**Scoring:** `meeteval==0.4.3` `cpWER`, `zalia_ruta.profanity.ProfanityDetector` (`±0.35s` tolerance), PIT `SI-SDRi`  
**Raw metrics JSON:** [`benchmark/reports/overlap_separation_metrics.json`](overlap_separation_metrics.json)  
**Experiment scripts:** [`scripts/eval_overlap/`](../../scripts/eval_overlap/) (`build_dataset.py`, `run_separator.py`, `run_asr.py`, `evaluate.py`)

---

## 1. Decision Summary

- **NO-GO for general transcription / subtitles:** `MossFormer2_SS_16K` collapsed solo speech (`+55.16 pp` WER), degraded Macro `cpWER` (`+5.56 pp`), switched speaker permutations across solo/overlap transitions (`24/28` pairs), and ran `8.4×` slower (`1.033` vs `0.123` RTF).
- **NO-GO for reaction streams (`pauldemiko` ear-check):** Removing background news audio on `real_04` and `real_06` added no practical value; reaction streamers pause YouTube for real commentary anyway, leaving almost no sustained simultaneous speech-on-speech.
- **Only measured win (debates / equal-loudness overlap bleeping only):** Overlapped profanity recall rose **`+16.95 pp`** (`27/59 → 37/59`, `100%` precision, `0` new FA) and hard-SIR (`|SIR| ≤ 2 dB`) Micro cpWER dropped `-11.49 pp` (`82.38% → 70.89%`). Even there, `70.9%` cpWER is still unusable for clean subtitles, and real debate acoustics (room reverb, mic bleed, 3+ speakers, clipping) remain untested.

---

## 2. Dataset & Protocol (`zalia-2mix-eval`, Zero Manual Labeling)

- **Source pool:** 144 clean, solo, non-draft audited clips from `benchmark/manifest.json` (`F=9`, `M=135`; excluded `silence`, `[DRAFT]`, `#SKIP`/`???`, and multi-speaker/crowd-roar prefixes `veltiepatys`, `pvs`, `vaziuok`, `lietuvameme`, `radwimpslover`, `ltu`, `joku`, `dzonis`, `dedes`, `ragnaras`).
- **Synthetic mixtures (`seed=42`):** 28 different-speaker pairs (`10` cross-gender F+M, `18` same-gender M+M), active-speech RMS SIR uniform in `[-5, +5] dB`, partial overlap `[25%, 75%]` with solo lead-in/lead-out (`max duration 27.85s`), FFmpeg AAC 128 kbps encode/decode round-trip with FFT cross-correlation lag alignment (`min aligned SDR 25.98 dB`). Total GT profanities: `127` (`59` directly inside overlap intervals).
- **Solo regression set:** 18 clean solo clips (`9` clean, `9` profane) from the same pool.
- **Two-pass VRAM hygiene:** Pass 1 separated all 53 clips (`28` mix + `18` solo + `7` real) to disk (`470 MB` peak PyTorch VRAM, `0` CPU fallbacks) and exited cleanly before Pass 2 (`paprika_ct2`, ~`1.29 GiB` VRAM per `nvidia-smi`).

---

## 3. Benchmark Results

| Metric | System 1: Baseline `paprika_ct2` | System 2: `MossFormer2` → Dual `paprika_ct2` (Raw) | System 2: Dedup + Energy Gate | Delta (Dedup − Base) |
|---|---:|---:|---:|---:|
| **cpWER% All (Micro / Macro)** | 73.19% / 74.54% | 74.01% / 81.50% | **72.78% / 80.10%** | -0.41 pp / **+5.56 pp** |
| **cpWER% Cross-Gender (10 pairs)** | 61.57% / 65.44% | 79.48% / 86.41% | **77.61% / 84.42%** | **+16.04 pp / +18.98 pp** |
| **cpWER% Same-Gender (18 pairs)** | 78.55% / 79.60% | 71.49% / 78.77% | **70.54% / 77.70%** | **-8.01 pp / -1.90 pp** |
| **cpWER% Hard SIR (`\|SIR\| ≤ 2 dB`)** | 82.38% / 86.68% | 71.29% / 85.09% | **70.89% / 84.37%** | **-11.49 pp / -2.31 pp** |
| **cpWER% Easy SIR (`\|SIR\| > 2 dB`)** | 69.30% / 69.68% | 75.17% / 80.06% | **73.57% / 78.39%** | +4.27 pp / +8.71 pp |
| **Overlapped Profanity (59 GT)** | 27/59 (R=45.76%, P=100%, F1=62.79%, FA=0) | 37/59 (R=62.71%, P=100%, F1=77.08%, FA=0) | **37/59 (R=62.71%, P=100%, F1=77.08%, FA=0)** | **+16.95 pp R / +14.29 pp F1** |
| **All-Mix Profanity (127 GT)** | 78/127 (R=61.42%, P=98.73%, F1=75.73%, FA=1) | 90/127 (R=70.87%, P=98.90%, F1=82.57%, FA=1) | **90/127 (R=70.87%, P=98.90%, F1=82.57%, FA=1)** | **+9.45 pp R / +6.84 pp F1** |
| **SI-SDRi Full Clip (dB)** | — | — | **-4.35 dB** (cross `-5.76`, same `-3.57`) | — |
| **SI-SDRi Overlap Only (dB)** | — | — | **+5.24 dB** (cross `+10.42`, same `+2.36`) | — |
| **Cross-Stem Leakage (Mix)** | — | 42/2077 (**2.02%**) | 0/28 energy-gated | — |
| **Solo WER% (18 clips, Micro / Macro)** | 13.88% / 15.70% | 68.67% / 88.77% | **69.04% / 88.86%** | **+55.16 pp / +73.16 pp** |
| **Solo Profanity F1 / FA** | 91.80% / 0 FA | 86.21% / 0 FA | **86.21% / 0 FA** | -5.59 pp F1 / 0 FA |
| **Mean RTF** | **0.123** (~8.1× RT) | — | **1.033** (sep `0.686` + dual ASR `0.346`) | **8.4× slower** |
| **Peak VRAM** | ~1.29 GiB (`nvidia-smi`, CT2 outside PyTorch) | — | Sep: **470 MB** PyTorch (`0` CPU fallbacks) | Fits 4 GB two-pass |

---

## 4. Key Failure Modes Documented

1. **ClearVoice independently RMS-normalizes both output stems (`|diff| = 0.00 dB` on 53/53 clips).** Near-empty stems during solo speech or solo lead-in/lead-out are boosted to full speech loudness (`-28.5` to `-34.4 dBFS`), defeating relative-energy gating (`0/28` mix, `0/18` solo) and causing heavy Whisper hallucinations (e.g., `driveris_04` solo WER `27.8% → 372.2%`, `59` hallucinated words on `est2`; cross-gender cpWER `+16.04 pp` despite `+10.42 dB` overlap SI-SDRi).
2. **Permutation switching across solo/overlap boundaries (`24/28` pairs).** Waveform separation worked inside the overlap zone (`+5.24 dB`, cross-gender `+10.42 dB`), but flipped speaker assignment between lead-in, overlap, and lead-out (`-4.35 dB` full-clip SI-SDRi).
3. **`initial_prompt` stem-drop hazard.** An initial pass accidentally left `LithuanianASR`'s default `initial_prompt` enabled, which silently wiped out valid separated stems (`driveris_04_est1`: `0w → 18w`, `mix_008_est1`: `0w → 37w`, `mix_008_est2`: `0w → 18w`, `yt_zl7f_est1`: `0w → 11w`). Production parity required `initial_prompt=None`.

---

## 5. Real-Audio Check (`pauldemiko_2026-12-13_v2957825817`)

- Verified two `1.0x`-speed public YouTube videos reacted to in VOD `2957825817`:
  1. `https://www.youtube.com/watch?v=VJ-OQ5NTffw` (TV3 Žinios — 9 stumbrai segment; `real_01`..`real_05`, best `real_04` at `11624–11642s`).
  2. `https://www.youtube.com/watch?v=MkHOeChsf3g` (LRT Pulsetto technical analysis; `real_06` `9603–9620s`, `real_07` `9740–9756s`).
- **Overlap frequency finding:** Zero `5+s` continuous speech-on-speech overlaps were found across all checked news segments (Paul pauses YouTube for commentary >1–3s).
- **Ear-check outcome:** `real_06` briefly separated Paul (`est1`) from the LRT scientist (`est2`), then leaked `21/73` (`28.8%`) words across both stems. User ear-check confirmed removing news audio added no value on `real_04` and `real_06`.

---

## 6. If Revisited Later (Debates Only)

Before integrating any separator for heated multi-speaker debates:
1. Test **3–5 real 15s Lithuanian debate crosstalk clips** (with real room reverb, mic bleed, and 3+ voices) first.
2. Never run a separator always-on or for main subtitles — gate strictly behind an overlap detector (e.g., `pyannote/segmentation-3.0` OSD) and use a **non-RMS-normalized** separator purely as a **bleep-interval sidecar**.
3. To reproduce `zalia-2mix-eval`, create an isolated Python 3.11 venv (do not modify root `pyproject.toml` / `uv.lock`) with `torch==2.6.0+cu124`, `torchaudio==2.6.0+cu124`, `clearvoice`, `meeteval` (Windows MSVC requires `CL="/std:c++20"`), `kaldialign`, `soundfile`, `scipy`, then run `build_dataset.py` → `run_separator.py` → `run_asr.py` → `evaluate.py`.
