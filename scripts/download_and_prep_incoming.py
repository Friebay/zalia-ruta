import json
import os
import subprocess
import sys
from pathlib import Path

# Metadata for each clip to download
CLIPS = [
    {
        "id": "wizjo_01",
        "url": "https://www.tiktok.com/@wizjo.aep/video/7439797290740616480",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "yt_mkkax",
        "url": "https://www.youtube.com/watch?v=mkkaxNx9TDk",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "lietuvameme_ai",
        "url": "https://www.tiktok.com/@lietuvameme/video/7567270196386254102",
        "start": None,
        "end": None,
        "notes": "AI generated Lithuanian meme"
    },
    {
        "id": "veltiepatys_01",
        "url": "https://www.tiktok.com/@veltiepatys/video/7008609458997808390",
        "start": 0.0,
        "end": 20.0,
        "notes": "Up to ~20s, adjust to natural pause"
    },
    {
        "id": "veltiepatys_02",
        "url": "https://www.tiktok.com/@veltiepatys/video/7296968999852592417",
        "start": 0.0,
        "end": 3.2,
        "notes": "First 3 seconds"
    },
    {
        "id": "veltiepatys_03",
        "url": "https://www.tiktok.com/@veltiepatys/video/7698052076105960726",
        "start": 0.0,
        "end": 9.5,
        "notes": "Up to speaker change at ~9-10s"
    },
    {
        "id": "veltiepatys_04",
        "url": "https://www.tiktok.com/@veltiepatys/video/7696866572564024598",
        "start": 0.0,
        "end": 25.0,
        "notes": "Single speaker with background noise"
    },
    {
        "id": "klajumas_01",
        "url": "https://www.tiktok.com/@dklajumas/video/7690504876861705494",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "ltu_clips_01",
        "url": "https://www.tiktok.com/@ltu_clips/video/7705475861356547361",
        "start": 0.0,
        "end": 3.0,
        "notes": "First 2-3 seconds"
    },
    {
        "id": "ltu_clips_02",
        "url": "https://www.tiktok.com/@ltu_clips/video/7705363658783591712",
        "start": 0.0,
        "end": 20.0,
        "notes": "Up to ~20s"
    },
    {
        "id": "yt_shorts_1ymi",
        "url": "https://www.youtube.com/shorts/1-yMI1SzNQQ",
        "start": None,
        "end": None,
        "notes": "Full short"
    },
    {
        "id": "yt_shorts_xzgd",
        "url": "https://www.youtube.com/shorts/_xzgdVy4VIM",
        "start": 0.0,
        "end": 11.0,
        "notes": "Up to ~11s"
    },
    {
        "id": "yt_shorts_dpvn",
        "url": "https://www.youtube.com/shorts/DpVNAPGd7NE",
        "start": None,
        "end": None,
        "notes": "Full short"
    },
    {
        "id": "yt_shorts_hxh",
        "url": "https://www.youtube.com/shorts/hXH-nvss-VY",
        "start": None,
        "end": None,
        "notes": "Full short"
    },
    {
        "id": "yt_shorts_wxhg",
        "url": "https://www.youtube.com/shorts/-WXHg6O-sZc",
        "start": None,
        "end": None,
        "notes": "Full short"
    },
    {
        "id": "yt_shorts_9mkc",
        "url": "https://www.youtube.com/shorts/9mKCx-8SKpA",
        "start": None,
        "end": None,
        "notes": "Full short"
    },
    {
        "id": "yt_zl7f",
        "url": "https://www.youtube.com/watch?v=z-L7f0jxhts",
        "start": 12.0,
        "end": 30.0,
        "notes": "From ~12s onwards (segment ~18s)"
    },
    {
        "id": "radwimpslover_01",
        "url": "https://www.tiktok.com/@radwimpslover69/video/7405500095069785377",
        "start": None,
        "end": None,
        "notes": "Full meme"
    },
    {
        "id": "belenkaskrc_01",
        "url": "https://www.tiktok.com/@belenkaskrc1/video/6986947936265506053",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "joku_bas_01",
        "url": "https://www.tiktok.com/@joku_bas1/video/7679087759184727318",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "dzonis_01",
        "url": "https://www.tiktok.com/@dzonis69/video/7649994303393058070",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "juokofabrikas_01",
        "url": "https://www.tiktok.com/@juokofabrikas/video/7706615364892871958",
        "start": 0.0,
        "end": 12.0,
        "notes": "Up to 12 sec"
    },
    {
        "id": "mandari_nass_01",
        "url": "https://www.tiktok.com/@mandari_nass/video/7705456711116606742",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "dominykas_01",
        "url": "https://www.tiktok.com/@dominykaskubilius1/video/7704353833807301910",
        "start": 0.0,
        "end": 14.0,
        "notes": "Up to 14 sec"
    },
    {
        "id": "lukasdaah_01",
        "url": "https://www.tiktok.com/@lukasdaah/video/7703288888478960918",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "lukasdaah_02",
        "url": "https://www.tiktok.com/@lukasdaah/video/7705424272285584662",
        "start": 0.0,
        "end": 10.0,
        "notes": "10 seconds"
    },
    {
        "id": "lukasdaah_03",
        "url": "https://www.tiktok.com/@lukasdaah/video/7706240727709125910",
        "start": 0.0,
        "end": 15.0,
        "notes": "15 seconds"
    },
    {
        "id": "lukasdaah_04",
        "url": "https://www.tiktok.com/@lukasdaah/video/7704368807048908054",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "lukasdaah_05",
        "url": "https://www.tiktok.com/@lukasdaah/video/7694967188234571030",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "dedes_garazas_01",
        "url": "https://www.tiktok.com/@dedes_garazas/video/7626089952601771286",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "crypto_lietuva_01",
        "url": "https://www.tiktok.com/@instagram_crypto_lietuva/video/7706437906730208534",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "laimissel_01",
        "url": "https://www.tiktok.com/@laimissel/video/7706895378037116182",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_01",
        "url": "https://www.tiktok.com/@driveris2/video/7706874838303935766",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_02",
        "url": "https://www.tiktok.com/@driveris2/video/7698655125635747094",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_03",
        "url": "https://www.tiktok.com/@driveris2/video/7681974595955543318",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_04",
        "url": "https://www.tiktok.com/@driveris2/video/7676920771322580246",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_05",
        "url": "https://www.tiktok.com/@driveris2/video/7666842276743679254",
        "start": None,
        "end": None,
        "notes": "Full clip"
    },
    {
        "id": "driveris_06",
        "url": "https://www.tiktok.com/@driveris2/video/7662295669327121686",
        "start": None,
        "end": None,
        "notes": "Full clip"
    }
]

INCOMING_DIR = Path("incoming_clips")
RAW_DIR = INCOMING_DIR / "raw"
AUDIO_DIR = INCOMING_DIR / "audio"
DRAFTS_DIR = INCOMING_DIR / "drafts"

for d in [RAW_DIR, AUDIO_DIR, DRAFTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def download_video(cid: str, url: str) -> Path:
    out_tmpl = str(RAW_DIR / f"{cid}.%(ext)s")
    # Check if raw video already exists
    existing = list(RAW_DIR.glob(f"{cid}.*"))
    if existing:
        print(f"[{cid}] Already downloaded: {existing[0].name}")
        return existing[0]

    print(f"[{cid}] Downloading from {url}...")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-o", out_tmpl,
        url
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(f"[{cid}] ERROR downloading: {res.stderr}")
        return None
    files = list(RAW_DIR.glob(f"{cid}.*"))
    return files[0] if files else None

def trim_and_extract_audio(cid: str, video_path: Path, start: float, end: float) -> Path:
    wav_out = AUDIO_DIR / f"{cid}.wav"
    if wav_out.exists():
        print(f"[{cid}] Audio already prepared: {wav_out.name}")
        return wav_out

    cmd = ["ffmpeg", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video_path)]
    if end is not None:
        dur = end - (start or 0.0)
        cmd += ["-t", str(dur)]
    cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_out)]

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(f"[{cid}] ffmpeg error: {res.stderr}")
        return None
    return wav_out

def main():
    print(f"Starting download and preparation of {len(CLIPS)} incoming clips...")
    downloaded_wavs = []
    
    for c in CLIPS:
        cid = c["id"]
        raw_vid = download_video(cid, c["url"])
        if not raw_vid:
            print(f"[{cid}] FAILED to download")
            continue
        wav_path = trim_and_extract_audio(cid, raw_vid, c["start"], c["end"])
        if wav_path:
            downloaded_wavs.append((c, wav_path))
            print(f"[{cid}] Successfully converted to WAV -> {wav_path.name}")

    print(f"\n[DONE] Successfully downloaded and prepared {len(downloaded_wavs)} / {len(CLIPS)} audio clips.")

if __name__ == "__main__":
    main()

