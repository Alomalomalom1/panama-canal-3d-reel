import json
import os
import subprocess
import wave
import numpy as np
from scipy.signal import butter, filtfilt, lfilter

SR = 48000
BASE_DIR = "/home/antigravity/panama_canal_video"
AUDIO_DIR = os.path.join(BASE_DIR, "audio")


def read_wav_stereo(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == SR
        raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return arr.reshape(-1, 2)


def write_wav_stereo(path: str, arr: np.ndarray):
    clipped = np.clip(arr, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def butter_filter(data: np.ndarray, cutoff, btype="low", order=3):
    nyq = 0.5 * SR
    if isinstance(cutoff, (list, tuple)):
        norm = [c / nyq for c in cutoff]
    else:
        norm = cutoff / nyq
    b, a = butter(order, norm, btype=btype)
    out = np.zeros_like(data)
    for ch in range(data.shape[1]):
        out[:, ch] = filtfilt(b, a, data[:, ch])
    return out


def env_ad(n: int, attack_s: float, release_s: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    a = min(n, max(1, int(attack_s * SR)))
    r = min(n, max(1, int(release_s * SR)))
    env[:a] = np.linspace(0.0, 1.0, a)
    env[-r:] *= np.linspace(1.0, 0.0, r)
    return env


def add_stereo(mix: np.ndarray, start_s: float, sound: np.ndarray, gain: float = 1.0):
    idx = int(start_s * SR)
    if idx < 0:
        sound = sound[-idx:]
        idx = 0
    if idx >= len(mix):
        return
    end = min(len(mix), idx + len(sound))
    mix[idx:end] += sound[: end - idx] * gain


def synth_boom(dur: float = 1.4, f0: float = 95.0, f1: float = 34.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = f1 + (f0 - f1) * np.exp(-t * 5.0)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase) * np.exp(-t * 2.8)
    noise = np.random.randn(n).astype(np.float32)
    noise_st = np.stack([noise, noise], axis=1)
    rumble = butter_filter(noise_st, 180.0, "low", order=2) * np.exp(-t * 3.5)[:, None]
    out = np.stack([sub, sub], axis=1) * 0.75 + rumble * 0.45
    return out * env_ad(n, 0.008, 0.4)[:, None]


def synth_ship_horn(dur: float = 2.4) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    # Deep brassy maritime horn chord (F#2 + C#3 + A2)
    freqs = [92.5, 138.6, 110.0, 185.0]
    sig = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        w = 0.5 / (i + 1)
        # slight sawtooth harmonics via additive waves
        sig += w * (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.15 * np.sin(2 * np.pi * 3 * f * t))
    sig_st = np.stack([sig, np.roll(sig, 120)], axis=1)
    sig_st = butter_filter(sig_st, 420.0, "low", order=2)
    return sig_st * env_ad(n, 0.25, 0.75)[:, None] * 0.45


def synth_gate_hydraulic(dur: float = 1.8) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal((n, 2)).astype(np.float32)
    low_rumble = butter_filter(noise, [40.0, 260.0], "band", order=2)
    # Heavy mechanical hum + metallic lock clank at end
    hum = np.sin(2 * np.pi * 62.0 * t)[:, None] * 0.35
    clank_t = np.maximum(0.0, t - (dur - 0.35))
    clank_mask = (t >= dur - 0.35).astype(np.float32)
    clank = (
        np.sin(2 * np.pi * 140.0 * clank_t) * np.exp(-clank_t * 14.0)
        + 0.4 * np.sin(2 * np.pi * 310.0 * clank_t) * np.exp(-clank_t * 20.0)
    ) * clank_mask
    out = low_rumble * 0.7 + hum * env_ad(n, 0.15, 0.35)[:, None] + np.stack([clank, clank], axis=1) * 0.55
    return out * env_ad(n, 0.12, 0.35)[:, None]


def synth_water_rush(dur: float = 6.5) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(7)
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    noise = np.stack([noise_l, noise_r], axis=1)
    # Deep culvert roar + bubbly mid rush
    roar = butter_filter(noise, [65.0, 360.0], "band", order=2) * 0.65
    surf = butter_filter(noise, [420.0, 1400.0], "band", order=2) * 0.32
    # Swell modulation as chamber fills
    swell = (0.45 + 0.55 * np.sin(np.pi * np.clip(t / dur, 0, 1)))[:, None]
    # Valve clack at t=0
    clack = np.sin(2 * np.pi * 240.0 * t) * np.exp(-t * 22.0) * 0.4
    out = (roar + surf) * swell + np.stack([clack, clack], axis=1)
    return out * env_ad(n, 0.25, 0.9)[:, None]


def synth_chime(freq: float = 880.0, dur: float = 0.65) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    sig = (
        0.65 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 6.5)
        + 0.35 * np.sin(2 * np.pi * freq * 1.5 * t) * np.exp(-t * 8.5)
    )
    return np.stack([sig, np.roll(sig, 45)], axis=1) * env_ad(n, 0.005, 0.2)[:, None] * 0.4


def synth_whoosh(dur: float = 0.55) -> np.ndarray:
    n = int(dur * SR)
    rng = np.random.default_rng(19)
    noise = rng.standard_normal((n, 2)).astype(np.float32)
    filt = butter_filter(noise, [300.0, 1600.0], "band", order=2)
    t = np.linspace(0, 1, n, endpoint=False)
    bell = np.sin(np.pi * t) ** 1.6
    return filt * bell[:, None] * 0.5


def synth_documentary_bed(total_dur: float) -> np.ndarray:
    n = int(np.ceil(total_dur * SR))
    t = np.linspace(0, total_dur, n, endpoint=False)
    # Warm cinematic D minor / F major progression changing smoothly every ~7s
    # Chords: Dm9 -> Bbmaj7 -> Gm7 -> A7sus4
    chords = [
        [73.42, 146.83, 220.00, 261.63, 329.63],  # Dm9
        [58.27, 116.54, 174.61, 220.00, 293.66],  # Bbmaj7
        [98.00, 196.00, 233.08, 293.66, 349.23],  # Gm7
        [55.00, 110.00, 164.81, 220.00, 293.66],  # Asus4
    ]
    seg_len = 7.0
    bed = np.zeros((n, 2), dtype=np.float32)
    for idx, f_list in enumerate(chords):
        pass
    # Smooth interpolated chord pad + gentle pulse
    for i in range(len(chords)):
        # repeat chord cycle across duration
        pass
    cycle = len(chords) * seg_len
    for k in range(int(np.ceil(total_dur / seg_len)) + 1):
        c_idx = k % len(chords)
        start_t = k * seg_len
        end_t = min(total_dur, (k + 1) * seg_len + 1.0)
        s0 = int(start_t * SR)
        s1 = min(n, int(end_t * SR))
        if s1 <= s0:
            continue
        lt = t[s0:s1]
        pad = np.zeros(s1 - s0, dtype=np.float32)
        for fi, freq in enumerate(chords[c_idx]):
            detune = 1.0 + (0.0025 if fi % 2 == 0 else -0.002)
            pad += (0.35 / len(chords[c_idx])) * (
                np.sin(2 * np.pi * freq * lt) + 0.5 * np.sin(2 * np.pi * freq * detune * lt)
            )
        # Subtle rhythmic documentary pulse (120 BPM = 2 Hz half-pulse)
        pulse = 0.78 + 0.22 * np.sin(2 * np.pi * 1.5 * lt)
        env = env_ad(s1 - s0, 0.9, 1.0)
        bed[s0:s1, 0] += pad * pulse * env
        bed[s0:s1, 1] += np.roll(pad, 90) * pulse * env

    bed = butter_filter(bed, 680.0, "low", order=2)
    return bed * env_ad(n, 0.3, 1.5)[:, None] * 0.38


def find_word_time(scene: dict, keywords: list, fallback_frac: float) -> float:
    for w in scene["words"]:
        for kw in keywords:
            if kw in w["text"]:
                return w["global_start"]
    return scene["start"] + scene["duration"] * fallback_frac


def main():
    with open(os.path.join(BASE_DIR, "timeline.json"), "r", encoding="utf-8") as f:
        tl = json.load(f)

    vo = read_wav_stereo(os.path.join(AUDIO_DIR, "full_vo.wav"))
    total_dur = len(vo) / SR
    n = len(vo)

    # Clean high-pass on VO to remove sub rumble
    vo_clean = butter_filter(vo, 85.0, "high", order=2)

    # Build music bed with smart voiceover ducking
    bed = synth_documentary_bed(total_dur)
    # Compute smooth VO loudness envelope for ducking
    vo_abs = np.max(np.abs(vo_clean), axis=1)
    win = int(0.18 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    vo_env = np.convolve(vo_abs, kernel, mode="same")
    duck = np.clip(1.0 - np.clip(vo_env * 8.0, 0.0, 0.62), 0.35, 1.0)
    bed_ducked = bed * duck[:, None]

    # Build SFX bus synced to timeline events
    sfx = np.zeros((n, 2), dtype=np.float32)
    scenes = {s["id"]: s for s in tl["scenes"]}

    # Scene 1: Hook boom + ship horn + ocean wave
    s1 = scenes["scene1"]
    add_stereo(sfx, s1["start"] + 0.02, synth_boom(1.3, 95, 34), gain=0.55)
    add_stereo(sfx, s1["start"] + 0.45, synth_ship_horn(2.2), gain=0.22)

    # Scene 2: Lock chamber entry + rear gate closing
    s2 = scenes["scene2"]
    t_ladder = find_word_time(s2, ["सीढ़ी", "लॉक"], 0.40)
    add_stereo(sfx, t_ladder, synth_whoosh(0.55), gain=0.35)
    t_gate_close = find_word_time(s2, ["पीछे", "दरवाज़ा", "बंद"], 0.72)
    add_stereo(sfx, t_gate_close - 0.15, synth_gate_hydraulic(1.65), gain=0.45)

    # Scene 3: Valves open + Gravity water rush + ship lifting
    s3 = scenes["scene3"]
    t_valve = find_word_time(s3, ["वाल्व", "खोले"], 0.15)
    add_stereo(sfx, t_valve, synth_chime(523.25, 0.45), gain=0.28)
    rush_dur = max(4.5, s3["end"] - t_valve - 0.2)
    add_stereo(sfx, t_valve + 0.1, synth_water_rush(rush_dur), gain=0.40)

    # Scene 4: Level equalized chime + front gate opens + 3-step 85ft rise chimes
    s4 = scenes["scene4"]
    t_eq = find_word_time(s4, ["बराबर"], 0.22)
    add_stereo(sfx, t_eq, synth_chime(784.0, 0.65), gain=0.35)
    t_open = find_word_time(s4, ["गेट", "खुलता"], 0.36)
    add_stereo(sfx, t_open - 0.1, synth_gate_hydraulic(1.4), gain=0.38)
    t_three = find_word_time(s4, ["तीन", "बार"], 0.65)
    add_stereo(sfx, t_three, synth_chime(659.25, 0.4), gain=0.26)
    add_stereo(sfx, t_three + 0.55, synth_chime(783.99, 0.4), gain=0.26)
    add_stereo(sfx, t_three + 1.10, synth_chime(987.77, 0.55), gain=0.30)

    # Scene 5: Wide Panama Canal epic swell + distant ship horn
    s5 = scenes["scene5"]
    add_stereo(sfx, s5["start"] + 0.05, synth_whoosh(0.7), gain=0.32)
    add_stereo(sfx, s5["start"] + 0.8, synth_ship_horn(2.6), gain=0.20)

    # Scene 6: CTA pop + ending resolve chime
    s6 = scenes["scene6"]
    add_stereo(sfx, s6["start"] + 0.03, synth_whoosh(0.45), gain=0.35)
    add_stereo(sfx, s6["start"] + 0.15, synth_chime(1046.5, 0.6), gain=0.25)

    # Final mix: VO front and center (0.95), SFX supportive (0.55), Bed subtle (0.35)
    master_pre = vo_clean * 0.95 + sfx * 0.55 + bed_ducked * 0.38
    # Soft tanh saturation safeguard against stray peaks
    master_pre = np.tanh(master_pre * 0.92) / 0.92

    pre_path = os.path.join(AUDIO_DIR, "master_pre.wav")
    final_path = os.path.join(AUDIO_DIR, "master_final.wav")
    write_wav_stereo(pre_path, master_pre)

    # Loudness normalize to -14 LUFS for Shorts/Reels
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            pre_path,
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=9",
            "-ar",
            str(SR),
            "-ac",
            "2",
            final_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Master audio generated: {final_path} ({total_dur:.2f}s)")


if __name__ == "__main__":
    main()
