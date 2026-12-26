import gc
import json
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np
import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Suppress repetitive HuggingFace generation/tokenization warnings that corrupt progress bars
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)


def setup_cuda_dll_path() -> None:
    """
    On Windows, ensures torch/lib is in the DLL search path so CTranslate2 can locate CUDA 12 DLLs (cublas64_12.dll).
    """
    if sys.platform == "win32":
        try:
            import torch
            torch_lib = Path(torch.__file__).parent / "lib"
            if torch_lib.exists() and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
        except Exception:
            pass


setup_cuda_dll_path()

from zalia_ruta.chunker import AudioChunk


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    score: Optional[float] = None

    def __repr__(self) -> str:
        return f"WordTimestamp('{self.word}', {self.start:.2f}s - {self.end:.2f}s)"


# Lithuanian diacritics mapping (single-character ASCII; used by bench/score.py for diacritic-free WER)
_LT_DIACRITICS = str.maketrans({
    "ą": "a", "Ą": "a",
    "č": "c", "Č": "c",
    "ę": "e", "Ę": "e",
    "ė": "e", "Ė": "e",
    "į": "i", "Į": "i",
    "š": "s", "Š": "s",
    "ų": "u", "Ų": "u",
    "ū": "u", "Ū": "u",
    "ž": "z", "Ž": "z",
})

# Uroman-style Lithuanian mapping for MMS_FA preserving affricates/sibilants (č->ch, š->sh, ž->zh)
_MMS_UROMAN_MAP = str.maketrans({
    "ą": "a", "Ą": "a",
    "č": "ch", "Č": "ch",
    "ę": "e", "Ę": "e",
    "ė": "e", "Ė": "e",
    "į": "i", "Į": "i",
    "š": "sh", "Š": "sh",
    "ų": "u", "Ų": "u",
    "ū": "u", "Ū": "u",
    "ž": "zh", "Ž": "zh",
})

_VALID_CHARS_RE = re.compile(r"[^a-z'\-]")


def clean_for_mms(word: str) -> str:
    """
    Normalizes a Lithuanian word into characters supported by the MMS CTC dictionary.
    Uses uroman-style mapping (č->ch, š->sh, ž->zh) and strips punctuation.
    """
    text = word.translate(_MMS_UROMAN_MAP).lower()
    return _VALID_CHARS_RE.sub("", text).strip("-'")


class MMSWordAligner:
    """
    Forced alignment using torchaudio MMS_FA pipeline.
    Aligns Lithuanian speech audio with word-level transcripts.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bundle = torchaudio.pipelines.MMS_FA
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()
        self.model = self.bundle.get_model(with_star=False).to(self.device)
        self.model.eval()

    def _compute_emissions(
        self,
        wav_tensor: torch.Tensor,
        sr: int = 16000,
        max_window_s: float = 30.0,
        context_s: float = 2.0,
    ) -> torch.Tensor:
        """
        Computes frame-level CTC emissions on CPU from a (1, num_samples) waveform tensor.
        For audio longer than `max_window_s`, runs sliding GPU windows with `context_s`
        acoustic padding on each side and stitches trimmed CPU emissions so peak VRAM
        stays bounded on <=4 GB GPUs regardless of total audio length.
        """
        num_samples = wav_tensor.size(1)
        max_window_samples = max(1, int(round(max_window_s * sr)))

        if num_samples <= max_window_samples:
            gpu_wav = wav_tensor.to(self.device)
            with torch.inference_mode():
                emission, _ = self.model(gpu_wav)
            return emission[0].cpu()

        context_samples = max(0, int(round(context_s * sr)))
        emission_parts: List[torch.Tensor] = []

        for core_start in range(0, num_samples, max_window_samples):
            core_end = min(num_samples, core_start + max_window_samples)
            win_start = max(0, core_start - context_samples)
            win_end = min(num_samples, core_end + context_samples)

            win_tensor = wav_tensor[:, win_start:win_end].to(self.device)
            with torch.inference_mode():
                win_emission, _ = self.model(win_tensor)

            win_emission_cpu = win_emission[0].cpu()
            del win_tensor, win_emission
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            win_len = win_end - win_start
            n_frames = win_emission_cpu.size(0)
            f_start = int(round((core_start - win_start) * n_frames / win_len))
            f_end = int(round((core_end - win_start) * n_frames / win_len))
            f_start = max(0, min(n_frames - 1, f_start))
            f_end = max(f_start + 1, min(n_frames, f_end))
            emission_parts.append(win_emission_cpu[f_start:f_end])

        return torch.cat(emission_parts, dim=0)

    def align(
        self,
        audio: Union[np.ndarray, torch.Tensor],
        words: Union[List[WordTimestamp], List[str]],
        sr: int = 16000,
        time_offset: float = 0.0,
        raise_on_error: Optional[bool] = None,
        max_window_s: float = 30.0,
    ) -> List[WordTimestamp]:
        """
        Aligns words onto audio and returns WordTimestamp list with precision start and end times.

        For WordTimestamp inputs (e.g. from Whisper), `raise_on_error` defaults to False so
        rare CTC errors fall back to existing Whisper timestamps.
        For plain `str` inputs (e.g. `--transcript` with no prior timestamps), `raise_on_error`
        defaults to True so OOM or alignment failures raise RuntimeError instead of silently
        returning dummy 0.0s-0.3s timestamps.
        """
        if not words:
            return []

        has_fallback_timestamps = all(isinstance(w, WordTimestamp) for w in words)
        should_raise = (not has_fallback_timestamps) if raise_on_error is None else bool(raise_on_error)

        if len(audio) == 0:
            if should_raise:
                raise RuntimeError("MMS forced alignment failed: audio is empty.")
            return [
                w if isinstance(w, WordTimestamp) else WordTimestamp(word=str(w), start=round(time_offset, 3), end=round(time_offset + 0.3, 3))
                for w in words
            ]

        # Prepare initial copy with fallback WordTimestamp objects
        results: List[WordTimestamp] = []
        for w in words:
            if isinstance(w, WordTimestamp):
                results.append(WordTimestamp(word=w.word, start=w.start, end=w.end, score=w.score))
            else:
                results.append(WordTimestamp(word=str(w), start=round(time_offset, 3), end=round(time_offset + 0.3, 3)))

        valid_indices: List[int] = []
        cleaned_words: List[str] = []
        for idx, wt in enumerate(results):
            cw = clean_for_mms(wt.word)
            if cw:
                valid_indices.append(idx)
                cleaned_words.append(cw)

        if not cleaned_words:
            if should_raise:
                raise RuntimeError("MMS forced alignment failed: no alignable characters found in transcript.")
            return results

        try:
            tokens = self.tokenizer(cleaned_words)

            if isinstance(audio, np.ndarray):
                if audio.dtype != np.float32:
                    audio = audio.astype(np.float32)
                if audio.ndim == 1:
                    wav_tensor = torch.from_numpy(audio).unsqueeze(0)
                elif audio.ndim == 2:
                    wav_tensor = torch.from_numpy(audio)
                    if wav_tensor.shape[0] > 1 and wav_tensor.shape[1] == 1:
                        wav_tensor = wav_tensor.transpose(0, 1)
                else:
                    if should_raise:
                        raise ValueError(f"Unsupported audio array shape: {audio.shape}")
                    return results
            else:
                wav_tensor = audio
                if wav_tensor.ndim == 1:
                    wav_tensor = wav_tensor.unsqueeze(0)

            emission = self._compute_emissions(wav_tensor, sr=sr, max_window_s=max_window_s)
            spans_list = self.aligner(emission, tokens)

            num_samples = wav_tensor.size(1)
            num_frames = emission.size(0)
            ratio = num_samples / num_frames

            aligned_mask = [False] * len(results)
            for orig_idx, span in zip(valid_indices, spans_list):
                if not span:
                    continue

                start_frame = span[0].start
                end_frame = span[-1].end

                start_sec = time_offset + (start_frame * ratio) / sr
                end_sec = time_offset + (end_frame * ratio) / sr

                if end_sec <= start_sec:
                    end_sec = start_sec + 0.05

                results[orig_idx].start = round(float(start_sec), 3)
                results[orig_idx].end = round(float(end_sec), 3)
                aligned_mask[orig_idx] = True

            # For plain-text inputs without prior timestamps, place unaligned tokens
            # (e.g. digits like "123") between neighboring aligned words rather than at 0.0s.
            if not has_fallback_timestamps and not all(aligned_mask):
                total_end = round(time_offset + (num_samples / sr), 3)
                n_res = len(results)
                for idx in range(n_res):
                    if aligned_mask[idx]:
                        continue
                    prev_t = next((results[j].end for j in range(idx - 1, -1, -1) if aligned_mask[j]), round(time_offset, 3))
                    next_t = next((results[j].start for j in range(idx + 1, n_res) if aligned_mask[j]), total_end)
                    if next_t <= prev_t:
                        s_val = prev_t
                        e_val = round(prev_t + 0.05, 3)
                    else:
                        s_val = round(prev_t, 3)
                        e_val = round(min(next_t, prev_t + 0.3), 3)
                        if e_val <= s_val:
                            e_val = round(s_val + 0.05, 3)
                    results[idx].start = s_val
                    results[idx].end = e_val

        except Exception as exc:
            if should_raise:
                raise RuntimeError(f"MMS forced alignment failed: {exc}") from exc
            print(f"[ASR] MMS alignment fallback triggered: {exc}")

        return results


DEFAULT_INITIAL_PROMPT = (
    "Seni, davai, davadzia, streameris. Blet, nachui, kurva, pize, pisau, jobtvaimat. "
    "Actually, fuck this, mind fucked, I guess."
)

# GPUs with <= 6 GiB VRAM automatically use two-pass inference when MMS alignment is enabled
LOW_VRAM_TWO_PASS_THRESHOLD_BYTES = 6 * (1024 ** 3)


def should_use_two_pass(
    device: str,
    use_mms_align: bool,
    two_pass: Optional[bool] = None,
) -> bool:
    """
    Determines whether to run two-pass inference (Pass 1: Whisper ASR -> unload,
    Pass 2: MMSWordAligner -> unload) so Whisper and MMS_FA are never co-resident in VRAM.
    """
    if not use_mms_align:
        return False
    if two_pass is not None:
        return bool(two_pass)
    if device == "cuda" and torch.cuda.is_available():
        try:
            total_mem = torch.cuda.get_device_properties(0).total_memory
            return total_mem <= LOW_VRAM_TWO_PASS_THRESHOLD_BYTES
        except Exception:
            return False
    return False


class LithuanianASR:
    """
    ASR transcription wrapper for Lithuanian Whisper models (default: kristijonas/paprika-whisper-lt-v3)
    supporting both 'transformers' and 'faster-whisper' (CTranslate2) backends, with MMS forced alignment.
    """

    _SENTINEL = object()

    def __init__(
        self,
        model_id: str = "kristijonas/paprika-whisper-lt-v3",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        use_mms_align: bool = True,
        backend: str = "auto",
        compute_type: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        two_pass: Optional[bool] = None,
    ):
        self.model_id = str(model_id)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.backend = backend
        self.use_mms_align = use_mms_align
        self.two_pass = should_use_two_pass(self.device, self.use_mms_align, two_pass)
        self.initial_prompt = initial_prompt.strip() if isinstance(initial_prompt, str) and initial_prompt.strip() else None
        self._init_torch_dtype = torch_dtype
        self._init_compute_type = compute_type
        self._prompt_ids_tensor: Optional[torch.Tensor] = None
        self._aligner: Optional[MMSWordAligner] = None
        self._fw_model = None
        self.model = None
        self.pipe = None
        self.processor = None

        # Resolve effective backend
        model_path = Path(self.model_id)
        is_ct2_model = (
            (model_path.exists() and (model_path / "model.bin").exists())
            or "ct2" in self.model_id.lower()
            or "robertasta/paprika-whisper" in self.model_id.lower()
        )
        if self.backend == "auto":
            self.effective_backend = "faster-whisper" if is_ct2_model else "transformers"
        else:
            self.effective_backend = self.backend

        self._load_whisper()

        if self.use_mms_align:
            if self.two_pass:
                print(
                    "[ASR] Two-pass low-VRAM mode enabled "
                    "(deferring MMS Forced Aligner until Pass 2)."
                )
            else:
                print(f"[ASR] Initializing MMS Forced Aligner on {self.device}...")
                self._aligner = MMSWordAligner(device=self.device)
                print("[ASR] MMS Forced Aligner ready.")

    def _load_whisper(self) -> None:
        """
        Loads Whisper ASR weights for the configured backend (faster-whisper or transformers).
        Safe to call again after unload_whisper() when reusing a LithuanianASR instance across clips.
        """
        if self.effective_backend == "faster-whisper":
            setup_cuda_dll_path()
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise ImportError(
                    "faster-whisper is required for backend='faster-whisper'. "
                    "Install it via `uv add faster-whisper`."
                ) from e

            compute_type = getattr(self, "_init_compute_type", None)
            if compute_type is None:
                if "float16" in self.model_id.lower() and "int8" not in self.model_id.lower():
                    self.compute_type = "float16" if self.device == "cuda" else "float32"
                else:
                    self.compute_type = "int8_float16" if self.device == "cuda" else "int8"
            else:
                self.compute_type = compute_type

            print(f"[ASR] Loading faster-whisper model '{self.model_id}' on {self.device} ({self.compute_type})...")
            self._fw_model = WhisperModel(
                self.model_id,
                device=self.device,
                compute_type=self.compute_type,
            )
            print("[ASR] faster-whisper model loaded.")
        else:
            torch_dtype = getattr(self, "_init_torch_dtype", None)
            if torch_dtype is None:
                self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            else:
                self.torch_dtype = torch_dtype

            print(f"[ASR] Loading transformers model '{self.model_id}' on {self.device} ({self.torch_dtype})...")

            if self.processor is None:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    language="lithuanian",
                    task="transcribe",
                )
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            ).to(self.device)
            self.model.eval()

            if getattr(self.model.generation_config, "no_timestamps_token_id", None) is None:
                try:
                    from transformers import GenerationConfig
                    base_name = "openai/whisper-small"
                    if "base" in self.model_id.lower():
                        base_name = "openai/whisper-base"
                    elif "medium" in self.model_id.lower():
                        base_name = "openai/whisper-medium"
                    elif "large" in self.model_id.lower():
                        base_name = "openai/whisper-large-v3"
                    self.model.generation_config = GenerationConfig.from_pretrained(base_name)
                except Exception:
                    pass

            if self.initial_prompt:
                try:
                    p_ids = self.processor.get_prompt_ids(self.initial_prompt)
                    self._prompt_ids_tensor = torch.tensor(p_ids, device=self.device)
                except Exception as e:
                    print(f"[ASR] Warning: Could not pre-tokenize initial_prompt: {e}")

            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                torch_dtype=self.torch_dtype,
                device=self.device,
            )
            print("[ASR] Whisper model loaded.")

    def _ensure_whisper_loaded(self) -> None:
        if self.effective_backend == "faster-whisper":
            if self._fw_model is None:
                self._load_whisper()
        else:
            if self.pipe is None:
                self._load_whisper()

    def unload_whisper(self) -> None:
        """
        Unloads Whisper ASR model weights (faster-whisper or transformers) and
        releases GPU VRAM before Pass 2 MMS alignment.
        """
        fw_model = getattr(self, "_fw_model", None)
        if fw_model is not None:
            inner = getattr(fw_model, "model", None)
            if inner is not None and hasattr(inner, "unload_model"):
                try:
                    inner.unload_model()
                except Exception:
                    pass
            self._fw_model = None

        if getattr(self, "pipe", None) is not None:
            self.pipe = None
        if getattr(self, "model", None) is not None:
            self.model = None
        if getattr(self, "_prompt_ids_tensor", None) is not None:
            self._prompt_ids_tensor = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_aligner(self) -> None:
        """
        Unloads the MMSWordAligner model and releases GPU VRAM.
        """
        aligner = getattr(self, "_aligner", None)
        if aligner is not None:
            if hasattr(aligner, "model"):
                aligner.model = None
            self._aligner = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def align_words(
        self,
        audio: np.ndarray,
        words: List[WordTimestamp],
        sr: int = 16000,
        time_offset: float = 0.0,
    ) -> List[WordTimestamp]:
        """
        Aligns words using MMS Forced Alignment followed by acoustic boundary refinement.
        """
        if not words:
            return words
        if self._aligner is None:
            self._aligner = MMSWordAligner(device=self.device)
        # Align in chunk-local coordinates [0, len(audio)/sr], refine acoustically, then add time_offset
        local_words = [
            WordTimestamp(
                word=w.word,
                start=max(0.0, w.start - time_offset),
                end=max(0.0, w.end - time_offset),
                score=w.score,
            )
            for w in words
        ]
        aligned_local = self._aligner.align(audio, local_words, sr=sr, time_offset=0.0)
        from zalia_ruta.acoustic_refiner import refine_word_boundaries

        refined_local = refine_word_boundaries(audio, aligned_local, sr=sr)
        return [
            WordTimestamp(
                word=w.word,
                start=round(w.start + time_offset, 3),
                end=round(w.end + time_offset, 3),
                score=w.score,
            )
            for w in refined_local
        ]

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        time_offset: float = 0.0,
        initial_prompt: Optional[Union[str, object]] = _SENTINEL,
        apply_mms_align: Optional[bool] = None,
    ) -> List[WordTimestamp]:
        """
        Transcribes a single audio chunk and returns word timestamps with global time offset added.
        If use_mms_align is True (and apply_mms_align is not False), precision forced alignment
        is applied to the chunk.
        """
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Resolve effective prompt for this chunk
        if initial_prompt is self._SENTINEL:
            effective_prompt = self.initial_prompt
        else:
            effective_prompt = initial_prompt.strip() if isinstance(initial_prompt, str) and initial_prompt.strip() else None

        words: List[WordTimestamp] = []

        self._ensure_whisper_loaded()

        if self.effective_backend == "faster-whisper":
            fw_kwargs = {
                "language": "lt",
                "task": "transcribe",
                "condition_on_previous_text": False,
                "word_timestamps": True,
            }
            if effective_prompt:
                fw_kwargs["initial_prompt"] = effective_prompt

            segments, info = self._fw_model.transcribe(
                audio,
                **fw_kwargs,
            )
            for seg in segments:
                if not seg.words:
                    continue
                for item in seg.words:
                    w_text = item.word.strip()
                    if not w_text:
                        continue
                    start_sec = time_offset + float(item.start)
                    end_sec = time_offset + float(item.end)
                    if end_sec <= start_sec:
                        end_sec = start_sec + 0.10
                    words.append(
                        WordTimestamp(
                            word=w_text,
                            start=round(start_sec, 3),
                            end=round(end_sec, 3),
                            score=getattr(item, "probability", None),
                        )
                    )
        else:
            generate_kwargs = {
                "language": "lithuanian",
                "task": "transcribe",
                "condition_on_prev_tokens": False,
                "repetition_penalty": 1.15,
                "no_repeat_ngram_size": 3,
            }
            if effective_prompt:
                if effective_prompt == self.initial_prompt and self._prompt_ids_tensor is not None:
                    generate_kwargs["prompt_ids"] = self._prompt_ids_tensor
                else:
                    try:
                        p_ids = self.processor.get_prompt_ids(effective_prompt)
                        generate_kwargs["prompt_ids"] = torch.tensor(p_ids, device=self.device)
                    except Exception as e:
                        print(f"[ASR] Warning: Failed to tokenize chunk prompt: {e}")

            # Call pipeline with word-level timestamp generation
            result = self.pipe(
                {"raw": audio, "sampling_rate": sr},
                return_timestamps="word",
                generate_kwargs=generate_kwargs,
            )

            raw_chunks = result.get("chunks", [])

            last_valid_end = time_offset
            for item in raw_chunks:
                word_str = item.get("text", "").strip()
                if not word_str:
                    continue

                ts = item.get("timestamp", (None, None))
                raw_start, raw_end = ts[0], ts[1]

                if raw_start is None:
                    start_sec = last_valid_end
                else:
                    start_sec = time_offset + float(raw_start)

                if raw_end is None:
                    end_sec = start_sec + 0.30
                else:
                    end_sec = time_offset + float(raw_end)

                if end_sec < start_sec:
                    end_sec = start_sec + 0.10

                last_valid_end = end_sec
                words.append(
                    WordTimestamp(
                        word=word_str,
                        start=round(start_sec, 3),
                        end=round(end_sec, 3),
                    )
                )

        # Align timestamps using MMS Forced Alignment if enabled
        effective_mms_align = self.use_mms_align if apply_mms_align is None else apply_mms_align
        if effective_mms_align and words:
            words = self.align_words(
                audio=audio,
                words=words,
                sr=sr,
                time_offset=time_offset,
            )

        from zalia_ruta.postprocess import postprocess_words

        return postprocess_words(words)

    @staticmethod
    def _load_checkpoint(
        ckpt_file: Path,
        chunks: List[AudioChunk],
    ) -> Tuple[Dict[int, List[WordTimestamp]], Set[int]]:
        """
        Loads per-chunk JSONL checkpoint entries, validating schema and chunk boundaries.
        Returns (completed_words_by_chunk, aligned_chunk_indices).

        Legacy entries without an 'aligned' key are treated as aligned=True for full
        backward compatibility with single-pass checkpoints.
        """
        completed: Dict[int, List[WordTimestamp]] = {}
        aligned_chunks: Set[int] = set()

        if ckpt_file.exists():
            for line_no, raw_line in enumerate(ckpt_file.read_text(encoding="utf-8").splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON in checkpoint {ckpt_file} at line {line_no}: {exc}"
                    ) from exc

                if not isinstance(entry, dict) or not {"chunk_idx", "start_sec", "end_sec", "words"}.issubset(entry):
                    raise ValueError(
                        f"Invalid checkpoint entry in {ckpt_file} at line {line_no}: missing required keys."
                    )

                c_idx = entry["chunk_idx"]
                if not isinstance(c_idx, int) or isinstance(c_idx, bool) or c_idx < 0 or c_idx >= len(chunks):
                    raise ValueError(
                        f"Checkpoint chunk_idx {c_idx} in {ckpt_file} is out of range for {len(chunks)} chunk(s)."
                    )

                expected_chunk = chunks[c_idx]
                ckpt_start = float(entry["start_sec"])
                ckpt_end = float(entry["end_sec"])
                if (
                    abs(ckpt_start - float(expected_chunk.start_sec)) > 0.05
                    or abs(ckpt_end - float(expected_chunk.end_sec)) > 0.05
                ):
                    raise ValueError(
                        f"Checkpoint mismatch at chunk {c_idx}: checkpoint has "
                        f"[{ckpt_start:.3f}s, {ckpt_end:.3f}s] but current audio chunk has "
                        f"[{expected_chunk.start_sec:.3f}s, {expected_chunk.end_sec:.3f}s]."
                    )

                completed[c_idx] = [
                    WordTimestamp(
                        word=str(w["word"]),
                        start=float(w["start"]),
                        end=float(w["end"]),
                        score=float(w["score"]) if w.get("score") is not None else None,
                    )
                    for w in entry["words"]
                ]
                if bool(entry.get("aligned", True)):
                    aligned_chunks.add(c_idx)
                else:
                    aligned_chunks.discard(c_idx)
        else:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)

        return completed, aligned_chunks

    @staticmethod
    def _write_checkpoint_record(
        ckpt_handle,
        chunk_idx: int,
        chunk: AudioChunk,
        chunk_words: List[WordTimestamp],
        aligned: Optional[bool] = None,
    ) -> None:
        record = {
            "chunk_idx": chunk_idx,
            "start_sec": round(float(chunk.start_sec), 3),
            "end_sec": round(float(chunk.end_sec), 3),
            "words": [
                {
                    "word": w.word,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "score": round(float(w.score), 3) if w.score is not None else None,
                }
                for w in chunk_words
            ],
        }
        if aligned is not None:
            record["aligned"] = bool(aligned)
        ckpt_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        ckpt_handle.flush()

    def _run_chunk_with_loop_recovery(
        self,
        chunk_idx: int,
        chunk: AudioChunk,
        sr: int,
        initial_prompt: Optional[Union[str, object]],
        logger: logging.Logger,
        apply_mms_align: Optional[bool] = None,
    ) -> List[WordTimestamp]:
        call_kwargs = {
            "sr": sr,
            "time_offset": chunk.start_sec,
            "initial_prompt": initial_prompt,
        }
        retry_kwargs = {
            "sr": sr,
            "time_offset": chunk.start_sec,
            "initial_prompt": "",
        }
        if apply_mms_align is not None:
            call_kwargs["apply_mms_align"] = apply_mms_align
            retry_kwargs["apply_mms_align"] = apply_mms_align

        chunk_words = self.transcribe_chunk(chunk.audio, **call_kwargs)

        loop_info = detect_repetition_loop(chunk_words)
        if loop_info["is_loop"]:
            warn_msg = (
                f"[ASR] Warning: Repetition loop detected in chunk {chunk_idx} "
                f"[{chunk.start_sec:.2f}s, {chunk.end_sec:.2f}s] ({loop_info['reason']}). "
                f"Retrying once without initial prompt..."
            )
            logger.warning(warn_msg)
            print(warn_msg)

            retry_words = self.transcribe_chunk(chunk.audio, **retry_kwargs)
            retry_loop = detect_repetition_loop(retry_words)
            if retry_loop["is_loop"]:
                drop_msg = (
                    f"[ASR] Warning: Retry still triggered repetition loop in chunk {chunk_idx} "
                    f"[{chunk.start_sec:.2f}s, {chunk.end_sec:.2f}s] ({retry_loop['reason']}). "
                    f"Skipping hallucinated chunk words."
                )
                logger.warning(drop_msg)
                print(drop_msg)
                chunk_words = []
            else:
                chunk_words = retry_words

        return chunk_words

    def transcribe_chunks(
        self,
        chunks: List[AudioChunk],
        sr: int = 16000,
        initial_prompt: Optional[Union[str, object]] = _SENTINEL,
        checkpoint_path: Optional[Path] = None,
        two_pass: Optional[bool] = None,
    ) -> List[WordTimestamp]:
        """
        Transcribes a sequence of pause-aligned chunks and reconciles them into
        a single contiguous global word timeline with a live tqdm progress bar.

        Supports per-chunk JSONL checkpointing (resume on restart), automatic
        repetition-loop detection/recovery, periodic CUDA cache cleanup, and
        two-pass low-VRAM GPU inference (Pass 1: Whisper ASR -> unload ->
        Pass 2: MMSWordAligner + acoustic refinement -> unload).
        """
        logger = logging.getLogger(__name__)
        ckpt_file: Optional[Path] = Path(checkpoint_path) if checkpoint_path is not None else None
        completed: Dict[int, List[WordTimestamp]] = {}
        aligned_chunks: Set[int] = set()

        if ckpt_file is not None:
            completed, aligned_chunks = self._load_checkpoint(ckpt_file, chunks)

        effective_use_mms = bool(getattr(self, "use_mms_align", False))
        if two_pass is None:
            use_two_pass = bool(getattr(self, "two_pass", False)) and effective_use_mms
        else:
            use_two_pass = bool(two_pass) and effective_use_mms

        total = len(chunks)
        from zalia_ruta.postprocess import postprocess_words

        if not use_two_pass:
            total_words_so_far = sum(len(wlist) for wlist in completed.values())
            processed_chunks = 0

            ckpt_handle = open(ckpt_file, "a", encoding="utf-8") if ckpt_file is not None else None
            try:
                with tqdm(
                    total=total,
                    desc="[ASR] Transcribing",
                    unit="chunk",
                    dynamic_ncols=True,
                    file=sys.stdout,
                ) as pbar:
                    for chunk_idx, chunk in enumerate(chunks):
                        if chunk_idx in completed:
                            pbar.set_postfix({
                                "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                                "words": total_words_so_far,
                                "status": "cached",
                            })
                            pbar.update(1)
                            continue

                        pbar.set_postfix({
                            "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                            "words": total_words_so_far,
                        })
                        chunk_words = self._run_chunk_with_loop_recovery(
                            chunk_idx=chunk_idx,
                            chunk=chunk,
                            sr=sr,
                            initial_prompt=initial_prompt,
                            logger=logger,
                        )

                        completed[chunk_idx] = chunk_words
                        total_words_so_far += len(chunk_words)

                        if ckpt_handle is not None:
                            self._write_checkpoint_record(ckpt_handle, chunk_idx, chunk, chunk_words)

                        processed_chunks += 1
                        if processed_chunks % 25 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        pbar.update(1)
            finally:
                if ckpt_handle is not None:
                    ckpt_handle.close()

            all_words: List[WordTimestamp] = []
            for idx in range(total):
                all_words.extend(completed.get(idx, []))

            return postprocess_words(all_words)

        # --- Two-Pass Low-VRAM Inference ---
        # Pass 1: Run Whisper ASR across all un-transcribed chunks (without MMS alignment)
        total_words_so_far = sum(len(wlist) for wlist in completed.values())
        processed_chunks = 0
        pending_asr = [idx for idx in range(total) if idx not in completed]

        if pending_asr:
            ckpt_handle = open(ckpt_file, "a", encoding="utf-8") if ckpt_file is not None else None
            try:
                with tqdm(
                    total=total,
                    desc="[ASR] Pass 1/2 Whisper",
                    unit="chunk",
                    dynamic_ncols=True,
                    file=sys.stdout,
                ) as pbar:
                    for chunk_idx, chunk in enumerate(chunks):
                        if chunk_idx in completed:
                            pbar.set_postfix({
                                "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                                "words": total_words_so_far,
                                "status": "cached",
                            })
                            pbar.update(1)
                            continue

                        pbar.set_postfix({
                            "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                            "words": total_words_so_far,
                        })
                        chunk_words = self._run_chunk_with_loop_recovery(
                            chunk_idx=chunk_idx,
                            chunk=chunk,
                            sr=sr,
                            initial_prompt=initial_prompt,
                            logger=logger,
                            apply_mms_align=False,
                        )

                        completed[chunk_idx] = chunk_words
                        is_empty = len(chunk_words) == 0
                        if is_empty:
                            aligned_chunks.add(chunk_idx)
                        total_words_so_far += len(chunk_words)

                        if ckpt_handle is not None:
                            self._write_checkpoint_record(
                                ckpt_handle,
                                chunk_idx,
                                chunk,
                                chunk_words,
                                aligned=is_empty,
                            )

                        processed_chunks += 1
                        if processed_chunks % 25 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        pbar.update(1)
            finally:
                if ckpt_handle is not None:
                    ckpt_handle.close()

        # Unload Whisper before loading MMSWordAligner so both are never co-resident
        print("[ASR] Pass 1 complete. Unloading Whisper and releasing VRAM...")
        self.unload_whisper()

        # Mark any empty chunks as trivially aligned
        for idx in range(total):
            if not completed.get(idx):
                aligned_chunks.add(idx)

        pending_align = [idx for idx in range(total) if idx not in aligned_chunks]

        # Pass 2: Load MMSWordAligner once, align + acoustically refine all pending chunks, then unload
        if pending_align:
            if getattr(self, "_aligner", None) is None:
                print(f"[ASR] Pass 2/2: Loading MMS Forced Aligner on {self.device}...")
                self._aligner = MMSWordAligner(device=self.device)
                print("[ASR] MMS Forced Aligner ready.")

            ckpt_handle = open(ckpt_file, "a", encoding="utf-8") if ckpt_file is not None else None
            try:
                with tqdm(
                    total=total,
                    desc="[ASR] Pass 2/2 MMS Align",
                    unit="chunk",
                    dynamic_ncols=True,
                    file=sys.stdout,
                ) as pbar:
                    for chunk_idx, chunk in enumerate(chunks):
                        if chunk_idx in aligned_chunks:
                            pbar.set_postfix({
                                "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                                "status": "cached",
                            })
                            pbar.update(1)
                            continue

                        pbar.set_postfix({
                            "time": f"{chunk.start_sec:.1f}s-{chunk.end_sec:.1f}s",
                            "words": len(completed[chunk_idx]),
                        })
                        aligned_words = self.align_words(
                            audio=chunk.audio,
                            words=completed[chunk_idx],
                            sr=sr,
                            time_offset=chunk.start_sec,
                        )
                        aligned_words = postprocess_words(aligned_words)
                        completed[chunk_idx] = aligned_words
                        aligned_chunks.add(chunk_idx)

                        if ckpt_handle is not None:
                            self._write_checkpoint_record(
                                ckpt_handle,
                                chunk_idx,
                                chunk,
                                aligned_words,
                                aligned=True,
                            )

                        # Flush PyTorch caching allocator after each variable-length chunk in Pass 2
                        # to prevent multi-size activation block fragmentation on <=6 GB GPUs.
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        pbar.update(1)
            finally:
                if ckpt_handle is not None:
                    ckpt_handle.close()
                print("[ASR] Pass 2 complete. Unloading MMS Forced Aligner and releasing VRAM...")
                self.unload_aligner()
        elif getattr(self, "_aligner", None) is not None:
            self.unload_aligner()

        all_words = []
        for idx in range(total):
            all_words.extend(completed.get(idx, []))

        return postprocess_words(all_words)


_LOOP_TOKEN_STRIP_RE = re.compile(r"[^\w]+", re.UNICODE)


def detect_repetition_loop(words: List[WordTimestamp], min_words: int = 8) -> dict:
    """
    Detects Whisper repetition/hallucination loops in a single chunk's word output.

    Returns:
        {
            "is_loop": bool,
            "dup_ratio": float,
            "max_consecutive_run": int,
            "reason": str,
        }
    """
    tokens = [
        norm
        for w in words
        if (norm := _LOOP_TOKEN_STRIP_RE.sub("", w.word.lower().strip()))
    ]
    if not tokens:
        return {
            "is_loop": False,
            "dup_ratio": 0.0,
            "max_consecutive_run": 0,
            "reason": "",
        }

    # 1. Longest consecutive run of the same normalized token
    max_consecutive_run = 1
    current_run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            current_run += 1
            if current_run > max_consecutive_run:
                max_consecutive_run = current_run
        else:
            current_run = 1

    # 2. Duplicate ratio: 1 - (unique_tokens / total_tokens)
    dup_ratio = round(1.0 - (len(set(tokens)) / len(tokens)), 4)

    if max_consecutive_run >= 5:
        return {
            "is_loop": True,
            "dup_ratio": dup_ratio,
            "max_consecutive_run": max_consecutive_run,
            "reason": f"consecutive single-token repetition ({max_consecutive_run}x)",
        }

    # 3. Consecutive 2-word / 3-word phrase repetition (>= 4x)
    if len(words) >= min_words:
        max_phrase_run = 1
        matched_n = 0
        for n in (2, 3):
            if len(tokens) < n * 4:
                continue
            for i in range(len(tokens) - n * 4 + 1):
                phrase = tuple(tokens[i : i + n])
                run = 1
                j = i + n
                while j + n <= len(tokens) and tuple(tokens[j : j + n]) == phrase:
                    run += 1
                    j += n
                if run > max_phrase_run:
                    max_phrase_run = run
                    matched_n = n
        if max_phrase_run >= 4:
            return {
                "is_loop": True,
                "dup_ratio": dup_ratio,
                "max_consecutive_run": max_consecutive_run,
                "reason": f"consecutive {matched_n}-word phrase repetition ({max_phrase_run}x)",
            }

    # 4. High duplicate token ratio on longer chunks
    if len(words) >= max(min_words, 12) and dup_ratio >= 0.70:
        return {
            "is_loop": True,
            "dup_ratio": dup_ratio,
            "max_consecutive_run": max_consecutive_run,
            "reason": f"high duplicate ratio ({dup_ratio:.2f})",
        }

    return {
        "is_loop": False,
        "dup_ratio": dup_ratio,
        "max_consecutive_run": max_consecutive_run,
        "reason": "",
    }


def acoustic_refine_words(
    words: List[WordTimestamp],
    audio: np.ndarray,
    sr: int = 16000,
    time_offset: float = 0.0,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    min_word_duration_s: float = 0.10,
    margin_s: float = 0.03,
) -> List[WordTimestamp]:
    """
    [DEPRECATED] Trims unvoiced silence/breath periods from raw Whisper timestamps using RMS energy analysis.
    Superceded by MMSWordAligner.
    """
    if not words or len(audio) == 0:
        return words

    frame_len = int((frame_ms / 1000.0) * sr)
    hop_len = int((hop_ms / 1000.0) * sr)
    refined: List[WordTimestamp] = []

    for wt in words:
        rel_start_s = max(0.0, wt.start - time_offset)
        rel_end_s = max(rel_start_s, wt.end - time_offset)

        start_samp = int(rel_start_s * sr)
        end_samp = min(len(audio), int(rel_end_s * sr))

        word_audio = audio[start_samp:end_samp]
        if len(word_audio) < frame_len:
            refined.append(wt)
            continue

        w_frames = [
            np.sqrt(np.mean(word_audio[i : i + frame_len] ** 2))
            for i in range(0, len(word_audio) - frame_len + 1, hop_len)
        ]
        if not w_frames:
            refined.append(wt)
            continue

        w_frames = np.array(w_frames)
        max_rms = float(np.max(w_frames))

        # Dynamic threshold: 12% of peak RMS or absolute floor of 0.030
        thresh = max(0.030, max_rms * 0.12)
        speech_idx = np.where(w_frames >= thresh)[0]

        if len(speech_idx) == 0:
            refined.append(wt)
            continue

        first_idx = speech_idx[0]
        last_idx = speech_idx[-1]

        rel_speech_start = (first_idx * hop_len) / sr
        rel_speech_end = (last_idx * hop_len + frame_len) / sr

        # Apply safety margin so soft consonant onsets/decays are preserved
        refined_start = max(wt.start, wt.start + rel_speech_start - margin_s)
        refined_end = min(wt.end, wt.start + rel_speech_end + margin_s)

        # Enforce minimum word duration
        if refined_end - refined_start < min_word_duration_s:
            refined_end = min(wt.end, refined_start + min_word_duration_s)

        refined.append(
            WordTimestamp(
                word=wt.word,
                start=round(refined_start, 3),
                end=round(refined_end, 3),
                score=wt.score,
            )
        )

    return refined
