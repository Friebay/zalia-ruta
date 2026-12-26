import json
import os
import sys
from pathlib import Path

from zalia_ruta.asr import setup_cuda_dll_path
setup_cuda_dll_path()

from faster_whisper import WhisperModel

AUDIO_DIR = Path("incoming_clips/audio")
DRAFTS_DIR = Path("incoming_clips/drafts")
DRAFTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = Path("models/paprika-whisper-lt-v3-ct2-int8_float16")
MODEL_ID = str(MODEL_DIR) if MODEL_DIR.exists() else "RobertasTa/paprika-whisper-lt-v3-ct2-int8"

def format_timestamp(seconds: float) -> str:
    millis = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"

def main():
    print(f"Loading faster-whisper model: {MODEL_ID} on CUDA...")
    model = WhisperModel(MODEL_ID, device="cuda", compute_type="int8_float16")

    wav_files = sorted(list(AUDIO_DIR.glob("*.wav")))
    print(f"Found {len(wav_files)} WAV files to transcribe.")

    results = []

    for wav_p in wav_files:
        cid = wav_p.stem
        srt_p = DRAFTS_DIR / f"{cid}.srt"
        print(f"[{cid}] Transcribing {wav_p.name}...")

        segments, info = model.transcribe(
            str(wav_p),
            language="lt",
            word_timestamps=True,
            vad_filter=True,
            beam_size=5
        )

        all_words = []
        for seg in segments:
            if seg.words:
                for w in seg.words:
                    word_clean = w.word.strip()
                    if word_clean:
                        all_words.append((word_clean, w.start, w.end))

        # Write word-level draft SRT
        lines = []
        for idx, (w, start, end) in enumerate(all_words, start=1):
            lines.append(f"{idx}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{w}\n")

        full_text = " ".join([w[0] for w in all_words])
        srt_p.write_text("\n".join(lines), encoding="utf-8")

        print(f"[{cid}] ({info.duration:.1f}s): {full_text[:80]}...")
        results.append({
            "id": cid,
            "duration": round(info.duration, 2),
            "text": full_text,
            "srt_path": str(srt_p)
        })

    report_p = DRAFTS_DIR / "summary.json"
    report_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {len(results)} drafts to {DRAFTS_DIR}")

if __name__ == "__main__":
    main()
