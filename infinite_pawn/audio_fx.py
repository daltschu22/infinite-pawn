"""Pure-Python synthesizer for reality-TV acoustic-blues guitar stings and cash-register chimes."""

from __future__ import annotations

import math
from pathlib import Path
import random
import struct
import wave


SAMPLE_RATE = 44100


def _karplus_strong(freq: float, duration: float, decay: float = 0.996, brightness: float = 0.5, seed: int = 1) -> list[float]:
    """Synthesize a gritty twangy plucked blues-guitar string note."""
    rng = random.Random(seed)
    n_samples = int(SAMPLE_RATE * duration)
    period = max(2, int(SAMPLE_RATE / max(40.0, freq)))
    buf = [rng.uniform(-1.0, 1.0) for _ in range(period)]
    out = [0.0] * n_samples
    for i in range(n_samples):
        idx = i % period
        nxt = (i + 1) % period
        val = buf[idx]
        out[i] = val
        # Slight overdrive/twang warmth
        buf[idx] = decay * (brightness * val + (1.0 - brightness) * buf[nxt])
    # Soft tanh saturation for bluesy amp grit
    return [math.tanh(s * 1.8) for s in out]


def _mix_into(dest: list[float], src: list[float], start_sec: float, gain: float = 1.0) -> None:
    offset = int(start_sec * SAMPLE_RATE)
    for i, sample in enumerate(src):
        pos = offset + i
        if 0 <= pos < len(dest):
            dest[pos] += sample * gain


def _kick_hit(duration: float = 0.16) -> list[float]:
    n = int(SAMPLE_RATE * duration)
    out = []
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = 125.0 * math.exp(-t * 22.0) + 42.0
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = math.exp(-t * 16.0)
        out.append(math.sin(phase) * env)
    return out


def _write_stereo_wav(path: Path, mono: list[float], target_peak: float = 0.72) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(x) for x in mono), default=1.0) or 1.0
    scale = target_peak / peak
    fade_n = min(int(0.03 * SAMPLE_RATE), len(mono) // 4)
    frames = bytearray()
    n = len(mono)
    for i, s in enumerate(mono):
        env = 1.0
        if i < fade_n:
            env = i / max(1, fade_n)
        elif i > n - fade_n:
            env = (n - i) / max(1, fade_n)
        sample = max(-1.0, min(1.0, s * scale * env))
        val = int(sample * 32767.0)
        frames.extend(struct.pack("<hh", val, val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(frames))
    return path


def ensure_audio_fx(out_dir: Path) -> dict[str, Path]:
    """Generate and cache all reality-TV transition stings in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "blues_bumper": out_dir / "blues_bumper.wav",
        "blues_short": out_dir / "blues_short.wav",
        "cash_register": out_dir / "cash_register.wav",
    }

    if not files["blues_bumper"].is_file():
        # Classic Vegas reality-TV E-minor blues-rock bumper riff (2.4s)
        dur = 2.4
        buf = [0.0] * int(SAMPLE_RATE * dur)
        # Notes: E2, G2, A2, Bb2, B2, D3, E3 (power blues walkup + strum)
        riff = [
            (0.00, 82.41, 0.45, 0.75),
            (0.18, 98.00, 0.35, 0.65),
            (0.36, 110.00, 0.35, 0.70),
            (0.54, 116.54, 0.28, 0.65),
            (0.70, 123.47, 0.55, 0.75),
            (1.00, 146.83, 0.40, 0.65),
            (1.20, 164.81, 1.10, 0.85),
            # Final E5 power chord hit
            (1.22, 82.41, 1.10, 0.80),
            (1.24, 123.47, 1.05, 0.60),
            (1.26, 246.94, 1.00, 0.45),
        ]
        for idx, (t0, f, d, g) in enumerate(riff):
            _mix_into(buf, _karplus_strong(f, d, decay=0.9965, brightness=0.58, seed=10 + idx), t0, g)
        for beat_t in (0.0, 0.6, 1.2):
            _mix_into(buf, _kick_hit(), beat_t, 0.7)
        _write_stereo_wav(files["blues_bumper"], buf, target_peak=0.68)

    # Two recorded bumpers are optional. Keep four distinct opening phrases on a fresh install too.
    opening_phrases = {
        "blues_turnaround": [
            (0.0, 196.0, 0.42), (0.0, 246.94, 0.42), (0.46, 164.81, 0.28),
            (0.77, 146.83, 0.44), (1.22, 123.47, 0.32),
            (1.56, 82.41, 0.96), (1.56, 123.47, 0.96),
        ],
        "bumper_rock": [
            (0.0, 110.0, 0.36), (0.0, 164.81, 0.36), (0.42, 110.0, 0.15),
            (0.62, 130.81, 0.27), (0.95, 146.83, 0.28), (1.30, 130.81, 0.18),
            (1.56, 110.0, 0.95), (1.56, 164.81, 0.95),
        ],
        "blues_bumper_music3": [
            (0.0, 293.66, 0.33), (0.36, 349.23, 0.23), (0.61, 392.0, 0.50),
            (1.16, 349.23, 0.20), (1.40, 293.66, 0.16), (1.62, 220.0, 0.84),
            (1.62, 146.83, 0.84),
        ],
    }
    for key, notes in opening_phrases.items():
        track = out_dir / f"{key}.wav"
        if key != "blues_turnaround" and not track.is_file():
            track = out_dir / f"{key}_synth.wav"
        files[key] = track
        if track.is_file():
            continue
        buf = [0.0] * int(SAMPLE_RATE * 2.6)
        for idx, (start, pitch, length) in enumerate(notes):
            _mix_into(buf, _karplus_strong(pitch, length, seed=80 + idx), start, 0.70)
        for start in (0.0, 0.77, 1.56):
            _mix_into(buf, _kick_hit(), start, 0.65)
        _write_stereo_wav(track, buf, target_peak=0.68)

    if not files["blues_short"].is_file():
        # Snappy 0.65s blues twang sting between cuts
        dur = 0.65
        buf = [0.0] * int(SAMPLE_RATE * dur)
        notes = [
            (0.00, 146.83, 0.25, 0.70),
            (0.11, 164.81, 0.50, 0.85),
            (0.13, 82.41, 0.48, 0.70),
            (0.15, 246.94, 0.42, 0.45),
        ]
        for idx, (t0, f, d, g) in enumerate(notes):
            _mix_into(buf, _karplus_strong(f, d, decay=0.9955, brightness=0.62, seed=40 + idx), t0, g)
        _mix_into(buf, _kick_hit(0.12), 0.11, 0.55)
        _write_stereo_wav(files["blues_short"], buf, target_peak=0.55)

    if not files["cash_register"].is_file():
        # Mechanical click + bright metallic ka-ching bell (0.85s)
        dur = 0.85
        n = int(SAMPLE_RATE * dur)
        buf = [0.0] * n
        rng = random.Random(77)
        # Mechanical drawer clack at 0.02s
        for i in range(int(0.02 * SAMPLE_RATE), int(0.08 * SAMPLE_RATE)):
            t = (i - int(0.02 * SAMPLE_RATE)) / SAMPLE_RATE
            buf[i] += rng.uniform(-1.0, 1.0) * math.exp(-t * 55.0) * 0.5
        # Metallic bell partials at 0.10s
        bell_start = int(0.10 * SAMPLE_RATE)
        partials = [(2093.0, 1.0, 5.5), (4186.0, 0.6, 8.0), (5410.0, 0.35, 11.0), (6279.0, 0.25, 13.0)]
        for i in range(bell_start, n):
            t = (i - bell_start) / SAMPLE_RATE
            val = sum(amp * math.sin(2.0 * math.pi * freq * t) * math.exp(-t * damp) for freq, amp, damp in partials)
            buf[i] += val * 0.65
        _write_stereo_wav(files["cash_register"], buf, target_peak=0.62)

    return files
