"""Pass 3: Evaluate cpWER, Overlapped Profanity R/P/F1, SI-SDRi, Solo regression, RTF/VRAM.

Run inside scripts/eval_overlap/.venv-overlap/Scripts/python.exe (has meeteval, numpy, soundfile, scipy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import meeteval
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "output" / "eval_overlap"
SR = 16000


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref64 = ref.astype(np.float64) - np.mean(ref.astype(np.float64))
    est64 = est.astype(np.float64) - np.mean(est.astype(np.float64))
    ref_energy = np.sum(ref64 ** 2)
    if ref_energy <= 1e-12:
        return 0.0
    proj = (np.dot(est64, ref64) / ref_energy) * ref64
    noise = est64 - proj
    num = np.sum(proj ** 2)
    den = np.sum(noise ** 2)
    if den <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(max(num, 1e-12) / den))


def pit_si_sdri(s1: np.ndarray, s2: np.ndarray, mix: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> float:
    n = min(len(s1), len(s2), len(mix), len(e1), len(e2))
    s1, s2, mix, e1, e2 = s1[:n], s2[:n], mix[:n], e1[:n], e2[:n]
    base1 = si_sdr(s1, mix)
    base2 = si_sdr(s2, mix)
    perm_a = ((si_sdr(s1, e1) - base1) + (si_sdr(s2, e2) - base2)) / 2.0
    perm_b = ((si_sdr(s1, e2) - base1) + (si_sdr(s2, e1) - base2)) / 2.0
    return float(max(perm_a, perm_b))


def dedup_prof_events(events: List[dict], tol_s: float = 0.35) -> List[dict]:
    """Deduplicate identical-time profanity detections across stems so one bleep isn't double-counted."""
    if not events:
        return []
    ordered = sorted(events, key=lambda x: (x["start"], x["end"]))
    kept = [ordered[0]]
    for ev in ordered[1:]:
        prev = kept[-1]
        if ev["start"] < prev["end"] + tol_s and ev["end"] > prev["start"] - tol_s and ev["word"] == prev["word"]:
            kept[-1] = {
                "word": prev["word"],
                "start": min(prev["start"], ev["start"]),
                "end": max(prev["end"], ev["end"]),
            }
        else:
            kept.append(ev)
    return kept


def score_profanity_events(gt_list: List[dict], hyp_list: List[dict], tol_s: float = 0.35) -> Dict[str, int]:
    tp = 0
    fn = 0
    fp = 0
    for gt in gt_list:
        if any(hw["start"] < gt["end"] + tol_s and hw["end"] > gt["start"] - tol_s for hw in hyp_list):
            tp += 1
        else:
            fn += 1
    for hw in hyp_list:
        if not any(hw["start"] < gt["end"] + tol_s and hw["end"] > gt["start"] - tol_s for gt in gt_list):
            fp += 1
    return {"total_gt": len(gt_list), "tp": tp, "fn": fn, "fp": fp}


def prf_from_counts(c: Dict[str, int]) -> Dict[str, float]:
    tp, fn, fp = c["tp"], c["fn"], c["fp"]
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "total_gt": c["total_gt"],
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "recall_pct": round(rec, 2),
        "precision_pct": round(prec, 2),
        "f1_pct": round(f1, 2),
    }


def in_any_interval(start: float, end: float, intervals: List[List[float]], pad_s: float = 0.0) -> bool:
    for a, b in intervals:
        if max(start, a - pad_s) < min(end, b + pad_s):
            return True
    return False


def agg_cpwer(items: List[Tuple[int, int, float]]) -> Dict[str, float]:
    tot_err = sum(e for e, _, _ in items)
    tot_len = sum(l for _, l, _ in items)
    micro = (tot_err / tot_len * 100.0) if tot_len else 0.0
    macro = (sum(r for _, _, r in items) / len(items) * 100.0) if items else 0.0
    return {"micro_pct": round(micro, 2), "macro_pct": round(macro, 2), "errors": tot_err, "length": tot_len}


def eval_mix() -> dict:
    manifest = json.loads((EVAL_DIR / "zalia-2mix-eval" / "manifest.json").read_text(encoding="utf-8"))
    preds = json.loads((EVAL_DIR / "asr" / "mix_predictions.json").read_text(encoding="utf-8"))
    sep_metrics = json.loads((EVAL_DIR / "separated" / "mix" / "_sep_metrics.json").read_text(encoding="utf-8"))

    systems = ["baseline", "sep_raw", "sep_dedup"]
    cpwer_all = {s: [] for s in systems}
    cpwer_cross = {s: [] for s in systems}
    cpwer_same = {s: [] for s in systems}
    cpwer_hard_sir = {s: [] for s in systems}  # |SIR| <= 2 dB
    cpwer_easy_sir = {s: [] for s in systems}  # |SIR| > 2 dB

    prof_ov_counts = {s: {"total_gt": 0, "tp": 0, "fn": 0, "fp": 0} for s in systems}
    prof_all_counts = {s: {"total_gt": 0, "tp": 0, "fn": 0, "fp": 0} for s in systems}

    sdr_full_all, sdr_full_cross, sdr_full_same = [], [], []
    sdr_ov_all, sdr_ov_cross, sdr_ov_same = [], [], []

    total_leaked = 0
    total_raw_words = 0
    gated_count = 0
    per_pair = []

    for pair in manifest["pairs"]:
        pid = pair["pair_id"]
        pr = preds["items"][pid]
        refs = [pair["s1_text"], pair["s2_text"]]
        ov_ints = pair["overlap_intervals"]

        hyps_map = {
            "baseline": [pr["baseline"]["text"], ""],
            "sep_raw": [pr["sep_dual"]["est1_raw_text"], pr["sep_dual"]["est2_raw_text"]],
            "sep_dedup": [pr["sep_dual"]["est1_dedup_text"], pr["sep_dual"]["est2_dedup_text"]],
        }

        pair_cpwer = {}
        for s in systems:
            res = meeteval.wer.wer.cp.cp_word_error_rate(reference=refs, hypothesis=hyps_map[s])
            tup = (int(res.errors), int(res.length), float(res.error_rate))
            cpwer_all[s].append(tup)
            if pair["gender_pair"] == "cross":
                cpwer_cross[s].append(tup)
            else:
                cpwer_same[s].append(tup)
            if abs(pair["sir_db"]) <= 2.0:
                cpwer_hard_sir[s].append(tup)
            else:
                cpwer_easy_sir[s].append(tup)
            pair_cpwer[s] = round(float(res.error_rate) * 100.0, 2)

        # Profanity evaluation
        gt_all = pair["s1_profanities"] + pair["s2_profanities"]
        gt_ov = [g for g in gt_all if g["in_overlap"]]

        hyp_profs_map = {
            "baseline": [w for w in pr["baseline"]["words"] if w["is_profanity"]],
            "sep_raw": dedup_prof_events(
                [w for w in pr["sep_dual"]["est1_raw_words"] + pr["sep_dual"]["est2_raw_words"] if w["is_profanity"]]
            ),
            "sep_dedup": dedup_prof_events(
                [w for w in pr["sep_dual"]["est1_dedup_words"] + pr["sep_dual"]["est2_dedup_words"] if w["is_profanity"]]
            ),
        }

        for s in systems:
            c_all = score_profanity_events(gt_all, hyp_profs_map[s])
            for k, v in c_all.items():
                prof_all_counts[s][k] += v

            hyp_ov = [h for h in hyp_profs_map[s] if in_any_interval(h["start"], h["end"], ov_ints, pad_s=0.35)]
            c_ov = score_profanity_events(gt_ov, hyp_ov)
            for k, v in c_ov.items():
                prof_ov_counts[s][k] += v

        # SI-SDRi
        s1_a, _ = sf.read(pair["s1_aligned_wav"], dtype="float32")
        s2_a, _ = sf.read(pair["s2_aligned_wav"], dtype="float32")
        mix_a, _ = sf.read(pair["mix_wav"], dtype="float32")
        sep_dir = EVAL_DIR / "separated" / "mix" / pid
        e1_a, _ = sf.read(str(sep_dir / "est1.wav"), dtype="float32")
        e2_a, _ = sf.read(str(sep_dir / "est2.wav"), dtype="float32")

        sdri_full = pit_si_sdri(s1_a, s2_a, mix_a, e1_a, e2_a)
        a_s = int(round(ov_ints[0][0] * SR))
        b_s = int(round(ov_ints[0][1] * SR))
        sdri_ov = pit_si_sdri(s1_a[a_s:b_s], s2_a[a_s:b_s], mix_a[a_s:b_s], e1_a[a_s:b_s], e2_a[a_s:b_s])

        sdr_full_all.append(sdri_full)
        sdr_ov_all.append(sdri_ov)
        if pair["gender_pair"] == "cross":
            sdr_full_cross.append(sdri_full)
            sdr_ov_cross.append(sdri_ov)
        else:
            sdr_full_same.append(sdri_full)
            sdr_ov_same.append(sdri_ov)

        total_leaked += pr["sep_dual"]["raw_leaked_word_count"]
        total_raw_words += pr["sep_dual"]["raw_total_words"]
        if pr["gated_stem"] is not None:
            gated_count += 1

        per_pair.append({
            "pair_id": pid,
            "s1": pair["s1_id"],
            "s2": pair["s2_id"],
            "gender": pair["gender_pair"],
            "sir_db": pair["sir_db"],
            "overlap_ratio": pair["overlap_ratio"],
            "duration_s": pair["duration_s"],
            "cpwer": pair_cpwer,
            "si_sdri_full_db": round(sdri_full, 2),
            "si_sdri_ov_db": round(sdri_ov, 2),
            "raw_leakage_pct": pr["sep_dual"]["raw_leakage_pct"],
            "gated_stem": pr["gated_stem"],
        })

    sep_items = list(sep_metrics["items"].values())
    asr_items = list(preds["items"].values())

    return {
        "separator": sep_metrics["separator"],
        "n_pairs": len(manifest["pairs"]),
        "n_cross": len(sdr_full_cross),
        "n_same": len(sdr_full_same),
        "cpwer": {
            "all": {s: agg_cpwer(cpwer_all[s]) for s in systems},
            "cross_gender": {s: agg_cpwer(cpwer_cross[s]) for s in systems},
            "same_gender": {s: agg_cpwer(cpwer_same[s]) for s in systems},
            "hard_sir_le2db": {s: agg_cpwer(cpwer_hard_sir[s]) for s in systems},
            "easy_sir_gt2db": {s: agg_cpwer(cpwer_easy_sir[s]) for s in systems},
        },
        "profanity_overlap": {s: prf_from_counts(prof_ov_counts[s]) for s in systems},
        "profanity_all_mix": {s: prf_from_counts(prof_all_counts[s]) for s in systems},
        "si_sdri_db": {
            "full_mean": round(float(np.mean(sdr_full_all)), 2),
            "full_cross_mean": round(float(np.mean(sdr_full_cross)), 2) if sdr_full_cross else 0.0,
            "full_same_mean": round(float(np.mean(sdr_full_same)), 2) if sdr_full_same else 0.0,
            "overlap_mean": round(float(np.mean(sdr_ov_all)), 2),
            "overlap_cross_mean": round(float(np.mean(sdr_ov_cross)), 2) if sdr_ov_cross else 0.0,
            "overlap_same_mean": round(float(np.mean(sdr_ov_same)), 2) if sdr_ov_same else 0.0,
        },
        "leakage": {
            "total_leaked_words": total_leaked,
            "total_raw_words": total_raw_words,
            "leakage_pct": round(total_leaked / total_raw_words * 100.0, 2) if total_raw_words else 0.0,
            "gated_pairs": gated_count,
        },
        "compute": {
            "baseline_mean_rtf": round(float(np.mean([x["baseline"]["rtf"] for x in asr_items])), 4),
            "baseline_peak_vram_mb": round(float(max(x["baseline"]["peak_vram_mb"] for x in asr_items)), 1),
            "sep_mean_rtf": round(float(np.mean([x["rtf"] for x in sep_items])), 4),
            "sep_peak_vram_mb": round(float(max(x["peak_vram_mb"] for x in sep_items)), 1),
            "sep_cpu_fallbacks": sum(1 for x in sep_items if x["device"] != "cuda"),
            "dual_asr_mean_rtf": round(float(np.mean([x["sep_dual"]["rtf"] for x in asr_items])), 4),
            "dual_asr_peak_vram_mb": round(float(max(x["sep_dual"]["peak_vram_mb"] for x in asr_items)), 1),
            "sys2_total_mean_rtf": round(
                float(np.mean([x["rtf"] for x in sep_items]) + np.mean([x["sep_dual"]["rtf"] for x in asr_items])),
                4,
            ),
        },
        "per_pair": per_pair,
    }


def eval_solo() -> dict:
    manifest = json.loads((EVAL_DIR / "zalia-2mix-eval" / "solo_manifest.json").read_text(encoding="utf-8"))
    preds = json.loads((EVAL_DIR / "asr" / "solo_predictions.json").read_text(encoding="utf-8"))
    sep_metrics = json.loads((EVAL_DIR / "separated" / "solo" / "_sep_metrics.json").read_text(encoding="utf-8"))

    systems = ["baseline", "sep_raw", "sep_dedup"]
    wer_all = {s: [] for s in systems}
    prof_counts = {s: {"total_gt": 0, "tp": 0, "fn": 0, "fp": 0} for s in systems}
    gated_count = 0
    total_leaked = 0
    total_raw_words = 0

    per_clip = []
    for c in manifest["clips"]:
        cid = c["clip_id"]
        pr = preds["items"][cid]
        refs = [c["text"], ""]

        hyps_map = {
            "baseline": [pr["baseline"]["text"], ""],
            "sep_raw": [pr["sep_dual"]["est1_raw_text"], pr["sep_dual"]["est2_raw_text"]],
            "sep_dedup": [pr["sep_dual"]["est1_dedup_text"], pr["sep_dual"]["est2_dedup_text"]],
        }
        clip_wer = {}
        for s in systems:
            res = meeteval.wer.wer.cp.cp_word_error_rate(reference=refs, hypothesis=hyps_map[s])
            wer_all[s].append((int(res.errors), int(res.length), float(res.error_rate)))
            clip_wer[s] = round(float(res.error_rate) * 100.0, 2)

        gt_p = c["profanities"]
        hyp_p_map = {
            "baseline": [w for w in pr["baseline"]["words"] if w["is_profanity"]],
            "sep_raw": dedup_prof_events(
                [w for w in pr["sep_dual"]["est1_raw_words"] + pr["sep_dual"]["est2_raw_words"] if w["is_profanity"]]
            ),
            "sep_dedup": dedup_prof_events(
                [w for w in pr["sep_dual"]["est1_dedup_words"] + pr["sep_dual"]["est2_dedup_words"] if w["is_profanity"]]
            ),
        }
        for s in systems:
            cc = score_profanity_events(gt_p, hyp_p_map[s])
            for k, v in cc.items():
                prof_counts[s][k] += v

        if pr["gated_stem"] is not None:
            gated_count += 1
        total_leaked += pr["sep_dual"]["raw_leaked_word_count"]
        total_raw_words += pr["sep_dual"]["raw_total_words"]

        per_clip.append({
            "clip_id": cid,
            "wer": clip_wer,
            "dbfs": [pr["est1_rms_dbfs"], pr["est2_rms_dbfs"]],
            "gated_stem": pr["gated_stem"],
            "raw_leakage_pct": pr["sep_dual"]["raw_leakage_pct"],
            "base_text": pr["baseline"]["text"],
            "est1_raw_text": pr["sep_dual"]["est1_raw_text"],
            "est2_raw_text": pr["sep_dual"]["est2_raw_text"],
        })

    base_micro = agg_cpwer(wer_all["baseline"])["micro_pct"]
    dedup_micro = agg_cpwer(wer_all["sep_dedup"])["micro_pct"]
    raw_micro = agg_cpwer(wer_all["sep_raw"])["micro_pct"]

    return {
        "n_clips": len(manifest["clips"]),
        "wer": {s: agg_cpwer(wer_all[s]) for s in systems},
        "wer_delta_raw_pp": round(raw_micro - base_micro, 2),
        "wer_delta_dedup_pp": round(dedup_micro - base_micro, 2),
        "profanity": {s: prf_from_counts(prof_counts[s]) for s in systems},
        "gated_clips": gated_count,
        "leakage_pct": round(total_leaked / total_raw_words * 100.0, 2) if total_raw_words else 0.0,
        "sep_mean_rtf": round(float(np.mean([x["rtf"] for x in sep_metrics["items"].values()])), 4),
        "per_clip": per_clip,
    }


def main() -> None:
    mix_res = eval_mix()
    solo_res = eval_solo()
    summary = {"mix": mix_res, "solo": solo_res}

    out_path = EVAL_DIR / "metrics_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== ZALIA-2MIX-EVAL SUMMARY ===")
    print(f"Separator: {mix_res['separator']} | Pairs: {mix_res['n_pairs']} (cross={mix_res['n_cross']}, same={mix_res['n_same']})")
    print("\n--- cpWER% (Micro / Macro) ---")
    for grp in ("all", "cross_gender", "same_gender", "hard_sir_le2db", "easy_sir_gt2db"):
        b = mix_res["cpwer"][grp]["baseline"]
        r = mix_res["cpwer"][grp]["sep_raw"]
        d = mix_res["cpwer"][grp]["sep_dedup"]
        print(f"  {grp:16s} | Base: {b['micro_pct']:5.2f}% / {b['macro_pct']:5.2f}% | SepRaw: {r['micro_pct']:5.2f}% / {r['macro_pct']:5.2f}% | SepDedup: {d['micro_pct']:5.2f}% / {d['macro_pct']:5.2f}%")

    print("\n--- Overlapped Profanity (R / P / F1, FA) ---")
    for s in ("baseline", "sep_raw", "sep_dedup"):
        p = mix_res["profanity_overlap"][s]
        print(f"  {s:10s} | {p['tp']}/{p['total_gt']} | R={p['recall_pct']:5.2f}% P={p['precision_pct']:5.2f}% F1={p['f1_pct']:5.2f}% FA={p['fp']}")

    print("\n--- All-Mixture Profanity (R / P / F1, FA) ---")
    for s in ("baseline", "sep_raw", "sep_dedup"):
        p = mix_res["profanity_all_mix"][s]
        print(f"  {s:10s} | {p['tp']}/{p['total_gt']} | R={p['recall_pct']:5.2f}% P={p['precision_pct']:5.2f}% F1={p['f1_pct']:5.2f}% FA={p['fp']}")

    print("\n--- SI-SDRi (dB) ---")
    sd = mix_res["si_sdri_db"]
    print(f"  Full:    all={sd['full_mean']:+.2f} dB | cross={sd['full_cross_mean']:+.2f} dB | same={sd['full_same_mean']:+.2f} dB")
    print(f"  Overlap: all={sd['overlap_mean']:+.2f} dB | cross={sd['overlap_cross_mean']:+.2f} dB | same={sd['overlap_same_mean']:+.2f} dB")

    print("\n--- Cross-Stem Leakage ---")
    lk = mix_res["leakage"]
    print(f"  Raw leaked words: {lk['total_leaked_words']}/{lk['total_raw_words']} ({lk['leakage_pct']:.2f}%) | Energy-gated pairs: {lk['gated_pairs']}/{mix_res['n_pairs']}")

    print("\n--- Solo Regression (18 clips) ---")
    sw = solo_res["wer"]
    print(f"  Base:     {sw['baseline']['micro_pct']:5.2f}% micro / {sw['baseline']['macro_pct']:5.2f}% macro | FA={solo_res['profanity']['baseline']['fp']} | F1={solo_res['profanity']['baseline']['f1_pct']:.2f}%")
    print(f"  SepRaw:   {sw['sep_raw']['micro_pct']:5.2f}% micro / {sw['sep_raw']['macro_pct']:5.2f}% macro (delta={solo_res['wer_delta_raw_pp']:+.2f} pp) | FA={solo_res['profanity']['sep_raw']['fp']} | F1={solo_res['profanity']['sep_raw']['f1_pct']:.2f}%")
    print(f"  SepDedup: {sw['sep_dedup']['micro_pct']:5.2f}% micro / {sw['sep_dedup']['macro_pct']:5.2f}% macro (delta={solo_res['wer_delta_dedup_pp']:+.2f} pp) | FA={solo_res['profanity']['sep_dedup']['fp']} | F1={solo_res['profanity']['sep_dedup']['f1_pct']:.2f}%")
    print(f"  Energy-gated solo clips: {solo_res['gated_clips']}/{solo_res['n_clips']} | Raw solo leakage: {solo_res['leakage_pct']:.2f}%")

    print("\n--- Compute / VRAM ---")
    co = mix_res["compute"]
    print(f"  Baseline paprika_ct2: RTF={co['baseline_mean_rtf']:.3f} | Peak VRAM={co['baseline_peak_vram_mb']:.0f} MB")
    print(f"  Separator:            RTF={co['sep_mean_rtf']:.3f} | Peak VRAM={co['sep_peak_vram_mb']:.0f} MB | CPU fallbacks={co['sep_cpu_fallbacks']}")
    print(f"  Dual paprika_ct2:     RTF={co['dual_asr_mean_rtf']:.3f} | Peak VRAM={co['dual_asr_peak_vram_mb']:.0f} MB")
    print(f"  System 2 Total:       RTF={co['sys2_total_mean_rtf']:.3f}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
