import asyncio
import json
import os
import subprocess
import wave
import numpy as np
import edge_tts

SCENES = [
    {
        "id": "scene1",
        "label": "हुक",
        "target_range": [0.0, 4.0],
        "clauses": [
            "बिना किसी क्रेन या मोटर के, 50 हज़ार टन के इस जहाज को पहाड़ के ऊपर कैसे चढ़ाया जाता है?"
        ],
        "screen_title": "बिना क्रेन, जहाज ऊपर कैसे चढ़ेगा?",
        "pre_pad": 0.08,
        "post_pad": 0.16,
    },
    {
        "id": "scene2",
        "label": "समस्या और पहला स्टेप",
        "target_range": [4.0, 15.0],
        "clauses": [
            "जहाज पानी में सीधी चढ़ाई नहीं कर सकता।",
            "इसलिए इंजीनियरों ने पानी की एक सीढ़ी बनाई, जिसे लॉक सिस्टम कहते हैं।",
            "सबसे पहले जहाज एक बड़े चैंबर में जाता है और पीछे का दरवाज़ा बंद हो जाता है।",
        ],
        "screen_title": "लॉक सिस्टम (LOCK SYSTEM)",
        "pre_pad": 0.08,
        "post_pad": 0.16,
    },
    {
        "id": "scene3",
        "label": "असली मैकेनिज्म",
        "target_range": [15.0, 28.0],
        "clauses": [
            "अब नीचे लगे वाल्व खोले जाते हैं।",
            "यहाँ कोई पंप नहीं है—सिर्फ ग्रैविटी से ऊपर वाली झील का पानी अंदर भरता है।",
            "जैसे-जैसे पानी बढ़ता है, यह भारी जहाज खुद-ब-खुद लिफ्ट की तरह ऊपर उठ जाता है।",
        ],
        "screen_title": "GRAVITY FLOW",
        "pre_pad": 0.08,
        "post_pad": 0.16,
    },
    {
        "id": "scene4",
        "label": "अगला स्टेप",
        "target_range": [28.0, 40.0],
        "clauses": [
            "जैसे ही पानी का लेवल ऊपर वाले रास्ते के बराबर होता है, सामने का गेट खुलता है और जहाज आराम से आगे बढ़ जाता है।",
            "यही प्रोसेस तीन बार दोहराकर जहाज को 85 फीट ऊपर पहुँचा दिया जाता है।",
        ],
        "screen_title": "3 स्टेप = 85 फीट ऊपर",
        "pre_pad": 0.08,
        "post_pad": 0.16,
    },
    {
        "id": "scene5",
        "label": "शेयर करने लायक फैक्ट",
        "target_range": [40.0, 50.0],
        "clauses": [
            "यही है दुनिया की मशहूर पनामा नहर, जो पिछले 100 साल से बिना एक भी क्रेन के, सिर्फ पानी और ग्रैविटी से बड़े-बड़े जहाजों को पार करा रही है।",
        ],
        "screen_title": "पनामा नहर • 100+ साल",
        "pre_pad": 0.08,
        "post_pad": 0.16,
    },
    {
        "id": "scene6",
        "label": "एंगेजमेंट CTA",
        "target_range": [50.0, 55.0],
        "clauses": [
            "अगर यह आइडिया कमाल का लगा, तो वीडियो को लाइक करें और कमेंट में बताएं—अगला थ्री-डी वीडियो किस मशीन पर देखना चाहेंगे?",
        ],
        "screen_title": "अगला वीडियो किस मशीन पर? 👇",
        "pre_pad": 0.08,
        "post_pad": 0.30,
    },
]

VOICE = "hi-IN-MadhurNeural"
RATE = "+26%"
PITCH = "+0Hz"
SR = 48000
OUT_DIR = "/home/antigravity/panama_canal_video/audio"

DISPLAY_REPLACEMENTS = {
    "थ्री-डी": "3D",
}


def read_wav_stereo(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == SR
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        arr = arr.reshape(-1, nch)
        if nch == 1:
            arr = np.repeat(arr, 2, axis=1)
        return arr


def write_wav_stereo(path: str, arr: np.ndarray):
    clipped = np.clip(arr, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def trim_silence_exact(arr: np.ndarray, threshold_db: float = -44.0):
    mag = np.max(np.abs(arr), axis=1)
    thresh = 10.0 ** (threshold_db / 20.0)
    idx = np.where(mag > thresh)[0]
    if len(idx) == 0:
        return arr, 0.0, 0.0
    pad_lead = int(0.025 * SR)
    pad_tail = int(0.035 * SR)
    start = max(0, int(idx[0]) - pad_lead)
    end = min(len(arr), int(idx[-1]) + pad_tail)
    trimmed = arr[start:end].copy()
    # Micro fades (10ms) to avoid clicks
    fade_n = min(int(0.01 * SR), len(trimmed) // 4)
    if fade_n > 0:
        fade_in = np.linspace(0.0, 1.0, fade_n)[:, None]
        fade_out = np.linspace(1.0, 0.0, fade_n)[:, None]
        trimmed[:fade_n] *= fade_in
        trimmed[-fade_n:] *= fade_out
    return trimmed, start / SR, (len(arr) - end) / SR


async def synth_clause(scene_id: str, idx: int, text: str):
    mp3_path = os.path.join(OUT_DIR, f"{scene_id}_c{idx}.mp3")
    wav_raw = os.path.join(OUT_DIR, f"{scene_id}_c{idx}_raw.wav")
    communicate = edge_tts.Communicate(
        text, VOICE, rate=RATE, pitch=PITCH, boundary="WordBoundary"
    )
    words = []
    with open(mp3_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                disp = DISPLAY_REPLACEMENTS.get(chunk["text"], chunk["text"])
                words.append(
                    {
                        "text": disp,
                        "offset": chunk["offset"] / 10_000_000.0,
                        "duration": chunk["duration"] / 10_000_000.0,
                    }
                )
    subprocess.run(
        ["ffmpeg", "-y", "-i", mp3_path, "-ar", str(SR), "-ac", "2", wav_raw],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    arr = read_wav_stereo(wav_raw)
    trimmed, lead_cut, _ = trim_silence_exact(arr)
    for w in words:
        w["offset"] = max(0.0, w["offset"] - lead_cut)
    return trimmed, words


async def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gap_between_clauses = np.zeros((int(0.11 * SR), 2), dtype=np.float32)

    timeline_scenes = []
    global_chunks = []
    cursor = 0.0

    for scene in SCENES:
        scene_chunks = []
        scene_words = []
        pre_n = int(scene["pre_pad"] * SR)
        post_n = int(scene["post_pad"] * SR)

        scene_chunks.append(np.zeros((pre_n, 2), dtype=np.float32))
        local_t = scene["pre_pad"]

        for i, clause_text in enumerate(scene["clauses"]):
            if i > 0:
                scene_chunks.append(gap_between_clauses)
                local_t += len(gap_between_clauses) / SR

            arr, words = await synth_clause(scene["id"], i, clause_text)
            for w in words:
                scene_words.append(
                    {
                        "text": w["text"],
                        "local_start": round(local_t + w["offset"], 4),
                        "local_end": round(local_t + w["offset"] + w["duration"], 4),
                        "global_start": round(cursor + local_t + w["offset"], 4),
                        "global_end": round(cursor + local_t + w["offset"] + w["duration"], 4),
                    }
                )
            scene_chunks.append(arr)
            local_t += len(arr) / SR

        scene_chunks.append(np.zeros((post_n, 2), dtype=np.float32))
        local_t += scene["post_pad"]

        scene_audio = np.vstack(scene_chunks)
        scene_wav = os.path.join(OUT_DIR, f"{scene['id']}.wav")
        write_wav_stereo(scene_wav, scene_audio)

        scene_start = cursor
        scene_end = cursor + len(scene_audio) / SR
        cursor = scene_end
        global_chunks.append(scene_audio)

        # Build phrase-level caption chunks (3-5 words per chunk for readable Shorts captions)
        captions = []
        chunk_words = []
        for w in scene_words:
            chunk_words.append(w)
            # Break on 4 words or long pause or punctuation-like boundaries
            if len(chunk_words) >= 4:
                captions.append(
                    {
                        "text": " ".join(x["text"] for x in chunk_words),
                        "start": chunk_words[0]["global_start"],
                        "end": chunk_words[-1]["global_end"],
                        "words": chunk_words,
                    }
                )
                chunk_words = []
        if chunk_words:
            captions.append(
                {
                    "text": " ".join(x["text"] for x in chunk_words),
                    "start": chunk_words[0]["global_start"],
                    "end": chunk_words[-1]["global_end"],
                    "words": chunk_words,
                }
            )
        # Extend each caption's end slightly to next caption's start (no flicker)
        for ci in range(len(captions) - 1):
            captions[ci]["end"] = max(captions[ci]["end"], captions[ci + 1]["start"])
        if captions:
            captions[-1]["end"] = min(scene_end - 0.05, captions[-1]["end"] + 0.18)

        timeline_scenes.append(
            {
                "id": scene["id"],
                "label": scene["label"],
                "screen_title": scene["screen_title"],
                "start": round(scene_start, 4),
                "end": round(scene_end, 4),
                "duration": round(scene_end - scene_start, 4),
                "words": scene_words,
                "captions": captions,
            }
        )
        print(
            f"{scene['id']} ({scene['label']}): {scene_start:.2f}s -> {scene_end:.2f}s "
            f"(dur={scene_end-scene_start:.2f}s, target={scene['target_range'][1]-scene['target_range'][0]:.1f}s)"
        )

    full_vo = np.vstack(global_chunks)
    full_vo_path = os.path.join(OUT_DIR, "full_vo.wav")
    write_wav_stereo(full_vo_path, full_vo)
    total_dur = len(full_vo) / SR
    print(f"TOTAL VIDEO DURATION: {total_dur:.2f}s")

    timeline = {
        "fps": 30,
        "width": 1080,
        "height": 1920,
        "total_duration": round(total_dur, 4),
        "total_frames": int(np.ceil(total_dur * 30)),
        "scenes": timeline_scenes,
    }
    with open("/home/antigravity/panama_canal_video/timeline.json", "w", encoding="utf-8") as f:
        json.dump(timeline, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
