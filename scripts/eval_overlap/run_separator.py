"""Pass 1: Pretrained 2-speaker speech separation into disk stems.

Run strictly inside scripts/eval_overlap/.venv-overlap/Scripts/python.exe so the
separator releases 100% of 4 GB GPU VRAM on exit before Pass 2 (paprika_ct2).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "output" / "eval_overlap"
SR = 16000


def load_items(mode: str) -> List[Tuple[str, Path, Path]]:
    """Returns list of (item_id, input_wav, output_dir)."""
    sep_root = EVAL_DIR / "separated" / mode
    if mode == "mix":
        m = json.loads((EVAL_DIR / "zalia-2mix-eval" / "manifest.json").read_text(encoding="utf-8"))
        return [(p["pair_id"], Path(p["mix_wav"]), sep_root / p["pair_id"]) for p in m["pairs"]]
    if mode == "solo":
        m = json.loads((EVAL_DIR / "zalia-2mix-eval" / "solo_manifest.json").read_text(encoding="utf-8"))
        return [(c["clip_id"], Path(c["wav_path"]), sep_root / c["clip_id"]) for c in m["clips"]]
    if mode == "real":
        real_root = EVAL_DIR / "real_overlap"
        items = []
        for d in sorted(real_root.glob("real_*")):
            mix_wav = d / "mix.wav"
            if d.is_dir() and mix_wav.exists():
                items.append((d.name, mix_wav, d))
        return items
    raise ValueError(f"Unknown mode: {mode}")


class ClearVoiceSeparator:
    def __init__(self, model_name: str = "MossFormer2_SS_16K"):
        from clearvoice import ClearVoice

        self.name = f"clearvoice:{model_name}"
        self.model = ClearVoice(task="speech_separation", model_names=[model_name])
        self.device = self._detect_device()

    def _detect_device(self) -> str:
        # ClearVoice wraps models inside .models[0].device
        try:
            m = self.model.models[0]
            dev = getattr(m, "device", None)
            if dev is not None:
                return str(dev)
        except Exception:
            pass
        return "cuda" if torch.cuda.is_available() else "cpu"

    def separate(self, wav_path: Path, n_samples: int) -> Tuple[np.ndarray, np.ndarray, str]:
        # ClearVoice accepts numpy float32 array shaped (1, T) or file path
        try:
            with torch.no_grad():
                out = self.model(input_path=str(wav_path), online_write=False)
            stems = self._extract_stems(out)
            used_device = self.device
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            # Retry on CPU by moving inner module temporarily
            self._move_to("cpu")
            with torch.no_grad():
                out = self.model(input_path=str(wav_path), online_write=False)
            stems = self._extract_stems(out)
            used_device = "cpu_fallback"
            if torch.cuda.is_available():
                self._move_to("cuda")
        return self._fix_len(stems[0], n_samples), self._fix_len(stems[1], n_samples), used_device

    def _move_to(self, device: str) -> None:
        try:
            m = self.model.models[0]
            m.device = torch.device(device)
            if hasattr(m, "model") and m.model is not None:
                m.model.to(device)
        except Exception:
            pass

    @staticmethod
    def _extract_stems(out: Any) -> Tuple[np.ndarray, np.ndarray]:
        # ClearVoice returns list of np.ndarray (each (1, T) or (T,)) or dict or ndarray (num_spk, T)
        if isinstance(out, dict):
            vals = list(out.values())
            out = vals[0]
        if isinstance(out, list) and len(out) == 2:
            s1 = np.asarray(out[0], dtype=np.float32).squeeze()
            s2 = np.asarray(out[1], dtype=np.float32).squeeze()
        else:
            arr = np.asarray(out, dtype=np.float32)
            arr = np.squeeze(arr)
            if arr.ndim == 2 and arr.shape[0] == 2:
                s1, s2 = arr[0], arr[1]
            elif arr.ndim == 2 and arr.shape[1] == 2:
                s1, s2 = arr[:, 0], arr[:, 1]
            else:
                raise RuntimeError(f"Unexpected ClearVoice output shape: {type(out)} {getattr(arr, 'shape', None)}")

        # Normalize int16-scale or hot float outputs by a SHARED factor to preserve relative inter-stem loudness
        peak = float(max(np.max(np.abs(s1)), np.max(np.abs(s2)), 1e-8))
        if peak > 100.0:
            s1 = s1 / 32768.0
            s2 = s2 / 32768.0
        elif peak > 2.0:
            scale = 0.95 / peak
            s1 = s1 * scale
            s2 = s2 * scale
        if not (np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
            raise RuntimeError("Non-finite values in ClearVoice output stems")
        return s1, s2

    @staticmethod
    def _fix_len(arr: np.ndarray, n: int) -> np.ndarray:
        if len(arr) > n:
            return arr[:n].astype(np.float32)
        if len(arr) < n:
            return np.pad(arr, (0, n - len(arr))).astype(np.float32)
        return arr.astype(np.float32)

    def cleanup(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class SepFormerSeparator:
    def __init__(self, source: str = "speechbrain/sepformer-whamr16k"):
        from speechbrain.inference.separation import SepformerSeparation

        self.name = f"speechbrain:{source}"
        self.source = source
        self.savedir = str(EVAL_DIR / "pretrained" / "sepformer-whamr16k")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SepformerSeparation.from_hparams(
            source=source,
            savedir=self.savedir,
            run_opts={"device": self.device},
        )

    def separate(self, wav_path: Path, n_samples: int) -> Tuple[np.ndarray, np.ndarray, str]:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        tensor = torch.from_numpy(audio).unsqueeze(0)
        try:
            with torch.no_grad():
                est = self.model.separate_batch(tensor.to(self.device))
            est_np = est.squeeze(0).detach().cpu().numpy()
            used_device = self.device
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            cpu_model = self.model.to("cpu")
            with torch.no_grad():
                est = cpu_model.separate_batch(tensor)
            est_np = est.squeeze(0).detach().cpu().numpy()
            used_device = "cpu_fallback"
            if self.device == "cuda":
                self.model = self.model.to("cuda")

        # SepFormer returns (T, num_spk)
        if est_np.ndim == 2 and est_np.shape[1] == 2:
            s1, s2 = est_np[:, 0], est_np[:, 1]
        elif est_np.ndim == 2 and est_np.shape[0] == 2:
            s1, s2 = est_np[0], est_np[1]
        else:
            raise RuntimeError(f"Unexpected SepFormer output shape: {est_np.shape}")

        # Normalize peak if wildly scaled while preserving relative energy between stems
        peak = float(max(np.max(np.abs(s1)), np.max(np.abs(s2)), 1e-8))
        if peak > 1.0:
            s1 = s1 / peak * 0.95
            s2 = s2 / peak * 0.95

        return ClearVoiceSeparator._fix_len(s1, n_samples), ClearVoiceSeparator._fix_len(s2, n_samples), used_device

    def cleanup(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mix", "solo", "real"], required=True)
    parser.add_argument("--backend", choices=["auto", "clearvoice", "sepformer"], default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    items = load_items(args.mode)
    if not items:
        print(f"No items found for mode={args.mode}", file=sys.stderr)
        sys.exit(1)

    metrics_path = (EVAL_DIR / "real_overlap" / "_sep_metrics.json") if args.mode == "real" else (EVAL_DIR / "separated" / args.mode / "_sep_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if (metrics_path.exists() and not args.force) else {}

    sep: Any
    if args.backend in ("auto", "clearvoice"):
        try:
            sep = ClearVoiceSeparator("MossFormer2_SS_16K")
        except Exception as exc:
            if args.backend == "clearvoice":
                raise
            print(f"[warn] clearvoice unavailable ({exc}); falling back to sepformer-whamr16k")
            sep = SepFormerSeparator("speechbrain/sepformer-whamr16k")
    else:
        sep = SepFormerSeparator("speechbrain/sepformer-whamr16k")

    print(f"Loaded separator: {sep.name} (device={sep.device}) | mode={args.mode} | items={len(items)}")

    for idx, (item_id, wav_path, out_dir) in enumerate(items, start=1):
        out_dir.mkdir(parents=True, exist_ok=True)
        e1_path = out_dir / "est1.wav"
        e2_path = out_dir / "est2.wav"

        if not args.force and e1_path.exists() and e2_path.exists() and item_id in metrics.get("items", {}):
            print(f"  [{idx}/{len(items)}] {item_id} (cached)")
            continue

        info = sf.info(str(wav_path))
        n_samples = info.frames
        dur_s = float(info.duration)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        s1, s2, used_device = sep.separate(wav_path, n_samples)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        latency_s = float(t1 - t0)
        rtf = latency_s / dur_s if dur_s > 0 else 0.0
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

        sf.write(str(e1_path), s1, SR, subtype="FLOAT")
        sf.write(str(e2_path), s2, SR, subtype="FLOAT")

        metrics["separator"] = sep.name
        metrics.setdefault("items", {})[item_id] = {
            "duration_s": round(dur_s, 3),
            "latency_s": round(latency_s, 4),
            "rtf": round(rtf, 4),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "device": used_device,
            "est1_rms_dbfs": round(float(20 * np.log10(max(np.sqrt(np.mean(s1.astype(np.float64) ** 2)), 1e-8))), 2),
            "est2_rms_dbfs": round(float(20 * np.log10(max(np.sqrt(np.mean(s2.astype(np.float64) ** 2)), 1e-8))), 2),
        }
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        print(
            f"  [{idx}/{len(items)}] {item_id}: {latency_s:.2f}s (dur={dur_s:.2f}s | RTF={rtf:.3f} | "
            f"VRAM={peak_vram_mb:.0f}MB | dev={used_device})"
        )

        if idx % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sep.cleanup()
    print(f"Finished mode={args.mode}. Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
