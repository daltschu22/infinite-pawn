"""Offline, unprompted recognition of the actual take before it can enter the edit."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CHECK_VERSION = "small.en-1"


class SpeechMismatch(ValueError):
    """The performance differs from the script after all available checks."""


def check_installation(data: Path) -> Path:
    root = data / "speech-check"
    if not all((root / f).is_file() for f in ("venv/bin/python", "small.en/model.bin",
                                              "small.en/config.json", "small.en/tokenizer.json",
                                              "small.en/vocabulary.txt")):
        raise RuntimeError("Missing offline dialogue verifier. Run scripts/setup-speech-check.sh on the producer.")
    return root


def verify_speech(data: Path, clip: Path, line: str) -> dict:
    """Validate a staged file and replace it only with an independently checked cut."""
    from .media_checks import FPS

    root = check_installation(data)
    # Keep the CPU inference dependencies out of the web app and release model
    # memory before the next render. Never send a script prompt to the recognizer.
    proc = subprocess.run(
        [str(root / "venv/bin/python"), "-IB", str(Path(__file__).resolve()), str(root / "small.en"), str(clip), str(FPS)],
        input=line, text=True, capture_output=True, timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(f"Speech verifier failed for {clip.name}: {proc.stderr[-500:]}")
    report = json.loads(proc.stdout)
    if report["problem"]:
        raise SpeechMismatch(f'{report["problem"]}. Expected {line!r}, heard {report["heard"]!r}')
    return report


def different(expected: str, heard: str) -> bool:
    """Compare normalized spoken words. Never let a matching suffix hide a false start."""
    # Normalize common alternative spellings of the same sounds.
    def tokens(text: str) -> list[str]:
        text = re.sub(r"\byou are\b", "your", text)
        return re.sub(r"\b(\w+) is\b", r"\1s", text).split()

    wanted, got = tokens(expected), tokens(heard)
    if not wanted or not got:
        return True
    if wanted == got:
        return False
    if re.findall(r"\d+", expected) != re.findall(r"\d+", heard):
        return True
    # Allow one similarly spelled substitution in a longer utterance.
    # Extra words, particularly before/after the scripted line, must fail.
    if len(wanted) < 7 or len(wanted) != len(got):
        return True
    changes = [(a, b) for a, b in zip(wanted, got) if a != b]
    return len(changes) != 1 or SequenceMatcher(None, *changes[0]).ratio() < 0.5


def isolated_line(words, normalize, line: str, pcm, fps: int) -> tuple[int, int] | None:
    """Find a verbatim line separated from extra speech by a measurable quiet gap."""
    import numpy as np

    expected = normalize(line).replace("$", "")
    if not expected or len(words) > 60:
        return None
    # Split only well inside a quiet pause, never at an ASR word timestamp alone.
    threshold = 0.05 * float(np.max(np.abs(pcm)))

    def gap(left, right):
        if right - left < 0.25:
            return None
        middle = (left + right) / 2
        sound = pcm[round((middle - 0.08) * 16000):round((middle + 0.08) * 16000)]
        if len(sound) != 2560 or np.sqrt(np.mean(sound ** 2)) > threshold:
            return None
        return round(middle * fps)

    boundaries = [(0, 0)]
    for i in range(1, len(words)):
        frame = gap(words[i - 1].end, words[i].start)
        if frame is not None:
            boundaries.append((i, frame))
    boundaries.append((len(words), round(len(pcm) * fps / 16000)))
    for pos, (i, start) in enumerate(boundaries):
        for j, end in boundaries[pos + 1:]:
            if (i == 0 and j == len(words)) or end - start < fps:
                continue
            phrase = " ".join(w.word.strip() for w in words[i:j])
            if normalize(phrase).replace("$", "") == expected:
                return start, end
    return None


def inspect(model, normalize, clip: Path, line: str, fps: int = 24) -> dict:
    import numpy as np

    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(clip),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ], timeout=30)
    pcm = np.frombuffer(raw, dtype=np.float32)
    if len(pcm) < 320 or not np.isfinite(pcm).all():
        return {"heard": "", "problem": "Invalid speech samples"}
    segments, _ = model.transcribe(pcm, language="en", temperature=0, beam_size=3,
                                   condition_on_previous_text=False, word_timestamps=True)
    words = [word for segment in segments for word in segment.words]
    heard = " ".join(w.word.strip() for w in words)
    reason = ""
    if different(normalize(line).replace("$", ""), normalize(heard).replace("$", "")):
        reason = "Dialogue mismatch"
    elif not words or words[-1].end - words[0].start < 0.08 * len(words):
        reason = "Incomplete speech alignment"
    else:
        # Whisper sometimes discards an unintelligible lead-in or suffix. Look
        # for substantial sound beyond its boundaries, allowing normal breaths.
        rms = np.sqrt(np.mean(pcm[:len(pcm) // 320 * 320].reshape(-1, 320) ** 2, axis=1))
        active = rms > max(float(rms.max()) * 0.12, 0.0005)
        before = max(0, round((words[0].start - 0.30) * 50))
        # A spoken price may have just one token covering several syllables.
        tail = 0.70 if any(c.isdigit() for c in words[-1].word) else 0.30
        after = round((words[-1].end + tail) * 50)
        if active[:before].sum() >= 8 or active[after:].sum() >= 8:
            reason = "Audio outside recognized line"
        elif len(words) <= 5 and (np.mean([w.probability for w in words]) < 0.40
                                  or any(w.end <= w.start for w in words)):
            reason = "Uncertain short reply"
    result = {"heard": heard, "problem": reason}
    if reason == "Dialogue mismatch":
        result["window"] = isolated_line(words, normalize, line, pcm, fps)
    return result


def check_take(model, normalize, clip: Path, line: str, fps: int) -> dict:
    """Operate on a staged take only. Verify any shorter edit independently."""
    result = inspect(model, normalize, clip, line, fps)
    if not result.get("window"):
        return result
    start, end = result["window"]
    with tempfile.TemporaryDirectory(dir=clip.parent) as tmp:
        edited = Path(tmp) / clip.name
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(clip),
            "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
            "-af", f"atrim=start={start/fps}:end={end/fps},asetpts=PTS-STARTPTS",
            "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-c:a", "alac", str(edited),
        ], check=True, timeout=30)
        checked = inspect(model, normalize, edited, line, fps)
        if checked["problem"]:
            return result
        edited.replace(clip)
        return dict(checked, frames=end - start)


if __name__ == "__main__":
    from faster_whisper import WhisperModel
    from whisper_normalizer.english import EnglishTextNormalizer

    recognizer = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=2,
                              local_files_only=True)
    outcome = check_take(recognizer, EnglishTextNormalizer(), Path(sys.argv[2]), sys.stdin.read(), int(sys.argv[3]))
    print(json.dumps(outcome))
