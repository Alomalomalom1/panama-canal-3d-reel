# Panama Canal 3D Lock Explainer (9:16 Hindi Reel)

3D animated vertical explainer video (`1080×1920`, `30 fps`, `56.19s`) showing how 50,000-ton ships climb 85 feet across the Panama Canal lock system using **Gravity Flow** — zero cranes and zero pumps.

## Direct Video Download
- **[Download MP4 (`panama_canal_locks_3d_reel.mp4`, ~33 MB)](https://github.com/Alomalomalom1/panama-canal-3d-reel/raw/main/panama_canal_locks_3d_reel.mp4)**

## Specs
- **Resolution:** `1080 × 1920` (9:16 Vertical Shorts / Reels)
- **Frame Rate:** `30 fps` (`H.264 High Profile`)
- **Duration:** `56.19 seconds`
- **Audio:** `AAC 192 kbps`, `48 kHz Stereo`, `-14 LUFS` normalized (`hi-IN-MadhurNeural` Hindi voiceover + custom procedural SFX & documentary score)
- **Subtitles:** Word-synchronized Hindi Devanagari karaoke captions (`Noto Sans Devanagari`)

## Project Files
- `panama_canal_locks_3d_reel.mp4` — Final compiled 9:16 MP4 video
- `scene3d.html` — Three.js 3D canal, container ship, cutaway gravity culverts, valves, and HUD
- `generate_voiceover.py` — Hindi TTS synthesis & exact word-boundary alignment
- `generate_sfx.py` — Procedural ship horns, gate hydraulics, culvert water rush, and audio ducking
- `render_frames.py` — Parallel headless Chrome WebGL renderer + FFmpeg encoder
- `timeline.json` — Master scene & caption timings
