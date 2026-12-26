import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from download_and_prep_incoming import CLIPS

INCOMING_DIR = Path("incoming_clips")
RAW_DIR = INCOMING_DIR / "raw"
AUDIO_DIR = INCOMING_DIR / "audio"
DRAFTS_DIR = INCOMING_DIR / "drafts"
REVIEW_DIR = INCOMING_DIR / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Also include ragnaras_01
ALL_CLIPS = list(CLIPS)
if not any(c["id"] == "ragnaras_01" for c in ALL_CLIPS):
    ALL_CLIPS.append({
        "id": "ragnaras_01",
        "url": "https://www.tiktok.com/@ragnaraslt/video/7681312161813024022",
        "start": None,
        "end": None,
        "notes": "Full clip"
    })

def main():
    print(f"Preparing {len(ALL_CLIPS)} clips in {REVIEW_DIR}...")
    success_count = 0

    for c in ALL_CLIPS:
        cid = c["id"]
        wav_src = AUDIO_DIR / f"{cid}.wav"
        srt_src = DRAFTS_DIR / f"{cid}.srt"

        if not wav_src.exists() or not srt_src.exists():
            print(f"[{cid}] Missing wav or srt, skipping.")
            continue

        # 1. Copy WAV and SRT to review dir
        wav_dst = REVIEW_DIR / f"{cid}.wav"
        srt_dst = REVIEW_DIR / f"{cid}.srt"
        shutil.copy2(wav_src, wav_dst)
        shutil.copy2(srt_src, srt_dst)

        # 2. Generate trimmed MP4 with video if possible
        mp4_dst = REVIEW_DIR / f"{cid}.mp4"
        raw_matches = list(RAW_DIR.glob(f"{cid}.*"))
        if raw_matches and not mp4_dst.exists():
            raw_vid = raw_matches[0]
            start = c.get("start")
            end = c.get("end")

            cmd = ["ffmpeg", "-y"]
            if start is not None:
                cmd += ["-ss", str(start)]
            cmd += ["-i", str(raw_vid)]
            if end is not None:
                dur = end - (start or 0.0)
                cmd += ["-t", str(dur)]
            # Re-encode fast for reliable Subtitle Edit playback
            cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-c:a", "aac", "-b:a", "128k", str(mp4_dst)]
            
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[{cid}] Warning: could not make mp4: {res.stderr[:100]}")
        
        success_count += 1
        print(f"[{cid}] Ready in review folder (mp4 + wav + srt)")

    print(f"\n[DONE] Prepared {success_count} / {len(ALL_CLIPS)} clips in {REVIEW_DIR}")

if __name__ == "__main__":
    main()
