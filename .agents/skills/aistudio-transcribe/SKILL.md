---
name: aistudio-transcribe
description: >-
  End-to-end Lithuanian transcription and word-level TikTok subtitle workflow using
  Google AI Studio (gemini-helium via browser) for high-accuracy text (~8% WER)
  paired with local zalia-ruta Phase 5 MMS_FA + Acoustic Refiner v2 for tight
  word-level .srt timestamps. Use when the user asks to transcribe or subtitle a
  YouTube URL/Short or local video/audio file using AI Studio / browser.
---

# AI Studio (`gemini-helium`) + Local Phase 5 Alignment Workflow

Use this workflow whenever the user wants high-accuracy Lithuanian transcription and word-level `.srt` timestamps (especially for TikTok captions) via Google AI Studio without burning paid API credits.

## Inputs
- Either a **YouTube URL / Short** (e.g. `https://www.youtube.com/shorts/<ID>` or `https://www.youtube.com/watch?v=<ID>`)
- Or a **local video/audio file** path.
- Optional: whether the user wants **verbatim subtitles only** (default, `--transcribe-only`) or **full profanity bleeping** (omit `--transcribe-only`).

## Step-by-Step Procedure

### Step 1: Prepare Local Media
1. Determine `<stem>`:
   - For a YouTube URL: `yt_short_<ID>` (or `yt_<ID>`).
   - For a local file: the file's stem.
2. If given a YouTube URL, download to `original_videos/<stem>.mp4` via `yt-dlp`:
   ```powershell
   yt-dlp -f "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b" --merge-output-format mp4 -o "original_videos/<stem>.mp4" "<youtube_url>"
   ```
   Set `<video_path>` = `original_videos/<stem>.mp4`.
3. Create `output/<stem>/` and (if local file or as fallback for AI Studio upload) extract a compact 16 kHz mono WAV:
   ```powershell
   New-Item -ItemType Directory -Force -Path "output\<stem>" | Out-Null
   ffmpeg -y -i "<video_path>" -ar 16000 -ac 1 "output\<stem>\<stem>.wav"
   ```

### Step 2: Transcribe with `gemini-helium` in Google AI Studio (Browser Subagent)
Delegate to the `browser` subagent (`invoke_subagent`, `TypeName="browser"`) with these exact instructions:
1. Navigate to `https://aistudio.google.com/prompts/new_chat?model=gemini-helium`.
2. Attach the media:
   - **If YouTube URL:** Click `+` → `YouTube Video` and paste the exact YouTube URL first (Shorts URLs work directly; if rejected, retry with `https://www.youtube.com/watch?v=<ID>`; only if both fail, upload `output\<stem>\<stem>.wav` via `+` → `Upload File`).
   - **If local file:** Upload the absolute path of `output\<stem>\<stem>.wav` via `+` → `Upload File`.
3. Enter this exact verbatim prompt:
   ```text
   Transcribe this Lithuanian audio strictly verbatim. Preserve ALL spoken words exactly as said, including informal slang, filler words, English words, and profanities/swear words without censoring, softening, or paraphrasing. Return ONLY the transcript text, with no timestamps, labels, or explanations.
   ```
4. Click Run / Submit and wait until `gemini-helium` finishes generating completely.
5. Return the exact verbatim transcript text.

### Step 3: Save Transcript & Run Local Phase 5 Alignment (`zalia-ruta --transcript`)
1. Save the returned transcript text (UTF-8) to `output/<stem>/<stem>.txt`.
2. Run `zalia-ruta` with `--transcript` to align the words locally via `MMS_FA` (uroman `č→ch, š→sh, ž→zh`) + `refine_word_boundaries` v2 (centered RMS, >2.5 kHz sibilant/plosive detection, 90 ms pre-pause tail):
   - **Subtitles-only (default / TikTok):**
     ```powershell
     uv run zalia-ruta -i "<video_path>" --transcript "output\<stem>\<stem>.txt" --transcribe-only
     Copy-Item "<video_path>" "output\<stem>\<stem>.mp4" -Force
     ```
     *(Copying the `.mp4` into `output/<stem>/` enables instant VLC auto-pairing with `<stem>.srt`.)*
   - **Full bleeping mode (if requested):**
     ```powershell
     uv run zalia-ruta -i "<video_path>" --transcript "output\<stem>\<stem>.txt"
     ```
3. Clean up the temporary `output/<stem>/<stem>.wav` if not needed.

### Step 4: Report Outputs
Provide clickable `file:///` links to:
- `output/<stem>/<stem>.mp4` (or `_bleeped.mp4`)
- `output/<stem>/<stem>.srt` (or `_bleeped.srt`)
- `output/<stem>/<stem>.txt`
