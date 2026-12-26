import json
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union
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

    def align(
        self,
        audio: Union[np.ndarray, torch.Tensor],
        words: Union[List[WordTimestamp], List[str]],
        sr: int = 16000,
        time_offset: float = 0.0,
    ) -> List[WordTimestamp]:
        """
        Aligns words onto audio and returns WordTimestamp list with precision start and end times.
        If alignment fails or tokens cannot be extracted, falls back to original timestamps.
        """
        if not words or len(audio) == 0:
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
                    return results
            else:
                wav_tensor = audio
                if wav_tensor.ndim == 1:
                    wav_tensor = wav_tensor.unsqueeze(0)

            wav_tensor = wav_tensor.to(self.device)

            with torch.inference_mode():
                emission, _ = self.model(wav_tensor)

            emission = emission[0].cpu()  # (T, num_tokens)
            spans_list = self.aligner(emission, tokens)

            num_samples = wav_tensor.size(1)
            num_frames = emission.size(0)
            ratio = num_samples / num_frames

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

        except Exception as exc:
            print(f"[ASR] MMS alignment fallback triggered: {exc}")

        return results


DEFAULT_INITIAL_PROMPT = (
    "Seni, davai, davadzia, streameris. Blet, nachui, kurva, pize, pisau, jobtvaimat. "
    "Actually, fuck this, mind fucked, I guess."
)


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
        initial_prompt: Optional[str] = DEFAULT_INITIAL_PROMPT,
    ):
        self.model_id = str(model_id)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.backend = backend
        self.use_mms_align = use_mms_align
        self.initial_prompt = initial_prompt.strip() if isinstance(initial_prompt, str) and initial_prompt.strip() else None
        self._prompt_ids_tensor: Optional[torch.Tensor] = None
        self._aligner: Optional[MMSWordAligner] = None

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

        if self.effective_backend == "faster-whisper":
            setup_cuda_dll_path()
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise ImportError(
                    "faster-whisper is required for backend='faster-whisper'. "
                    "Install it via `uv add faster-whisper`."
                ) from e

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
            if torch_dtype is None:
                self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            else:
                self.torch_dtype = torch_dtype

            print(f"[ASR] Loading transformers model '{self.model_id}' on {self.device} ({self.torch_dtype})...")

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

        if self.use_mms_align:
            print(f"[ASR] Initializing MMS Forced Aligner on {self.device}...")
            self._aligner = MMSWordAligner(device=self.device)
            print("[ASR] MMS Forced Aligner ready.")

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
    ) -> List[WordTimestamp]:
        """
        Transcribes a single audio chunk and returns word timestamps with global time offset added.
        If use_mms_align is True, precision forced alignment is applied to the chunk.
        """
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Resolve effective prompt for this chunk
        if initial_prompt is self._SENTINEL:
            effective_prompt = self.initial_prompt
        else:
            effective_prompt = initial_prompt.strip() if isinstance(initial_prompt, str) and initial_prompt.strip() else None

        words: List[WordTimestamp] = []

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
        if self.use_mms_align and words:
            words = self.align_words(
                audio=audio,
                words=words,
                sr=sr,
                time_offset=time_offset,
            )

        from zalia_ruta.postprocess import postprocess_words

        return postprocess_words(words)

    def transcribe_chunks(
        self,
        chunks: List[AudioChunk],
        sr: int = 16000,
        initial_prompt: Optional[Union[str, object]] = _SENTINEL,
        checkpoint_path: Optional[Path] = None,
    ) -> List[WordTimestamp]:
        """
        Transcribes a sequence of pause-aligned chunks and reconciles them into
        a single contiguous global word timeline with a live tqdm progress bar.

        Supports per-chunk JSONL checkpointing (resume on restart), automatic
        repetition-loop detection/recovery, and periodic CUDA cache cleanup.
        """
        logger = logging.getLogger(__name__)
        completed: Dict[int, List[WordTimestamp]] = {}
        ckpt_file: Optional[Path] = Path(checkpoint_path) if checkpoint_path is not None else None

        if ckpt_file is not None:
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
            else:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)

        total = len(chunks)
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
                    chunk_words = self.transcribe_chunk(
                        chunk.audio,
                        sr=sr,
                        time_offset=chunk.start_sec,
                        initial_prompt=initial_prompt,
                    )

                    loop_info = detect_repetition_loop(chunk_words)
                    if loop_info["is_loop"]:
                        warn_msg = (
                            f"[ASR] Warning: Repetition loop detected in chunk {chunk_idx} "
                            f"[{chunk.start_sec:.2f}s, {chunk.end_sec:.2f}s] ({loop_info['reason']}). "
                            f"Retrying once without initial prompt..."
                        )
                        logger.warning(warn_msg)
                        print(warn_msg)

                        retry_words = self.transcribe_chunk(
                            chunk.audio,
                            sr=sr,
                            time_offset=chunk.start_sec,
                            initial_prompt="",
                        )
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

                    completed[chunk_idx] = chunk_words
                    total_words_so_far += len(chunk_words)

                    if ckpt_handle is not None:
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
                        ckpt_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        ckpt_handle.flush()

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

        from zalia_ruta.postprocess import postprocess_words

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
