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

# EnglishTextNormalizer turns "one two hundred dollars" into "$1200".
# Catch dropped scales before normalization can turn a misread bid into a match.
_UNIT = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|\d)"
_BROKEN_AMOUNT = re.compile(rf"\b{_UNIT}\s+{_UNIT}\s+(?:hundred|thousand|million|billion)\b", re.I)


def malformed_price(line: str, heard: str) -> bool:
    return "$" in line and bool(_BROKEN_AMOUNT.search(heard))


class SpeechMismatch(ValueError):
    """The performance differs from the script after all available checks."""

    def __init__(self, message: str, *, extra_speech: bool = False, pronunciation: str = ""):
        super().__init__(message)
        self.extra_speech = extra_speech
        self.pronunciation = pronunciation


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
        raise SpeechMismatch(f'{report["problem"]}. Expected {line!r}, heard {report["heard"]!r}',
                             extra_speech=report.get("extra_speech", False),
                             pronunciation=report.get("pronunciation", ""))
    return report


def _normalized(normalize, line: str) -> str:
    # Word timestamps can separate the thousands token, e.g. "$1" and ",200".
    line = re.sub(r"(?<=\d)\s+,(?=\d{3}\b)", ",", line)
    # Whisper can transcribe the same contraction as "em" or "them".
    return re.sub(r"\bem\b", "them", normalize(line).replace("$", ""))


def _pronunciation(line: str, expected: str, recognized: str) -> str:
    """If the first part of a compound was clear, cue that boundary on the next take."""
    wanted, heard = expected.split(), recognized.split()
    for op, i, j, start, end in SequenceMatcher(None, wanted, heard).get_opcodes():
        if op != "replace" or j != i + 1 or end - start < 2:
            continue
        word, prefix = wanted[i], heard[start]
        if (word.isalpha() and len(word) >= 8 and word.startswith(prefix)
                and 3 <= len(prefix) <= len(word) - 3):
            # Only insert a space in the original line. Never feed ASR text to the generator.
            match = re.search(rf"\b{re.escape(word)}\b", line, re.I)
            if match:
                split = match.start() + len(prefix)
                return line[:split] + " " + line[split:]
    return ""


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
    # A compound can be heard as two words. Require the same letters and
    # unchanged surrounding tokens, without forgiving extra spoken syllables.
    if abs(len(wanted) - len(got)) == 1:
        short, long = sorted((wanted, got), key=len)
        return not any(word.isalpha() and len(word) >= 8 and word == long[i] + long[i + 1]
                       and short[:i] == long[:i] and short[i + 1:] == long[i + 2:]
                       for i, word in enumerate(short))
    # Allow one similarly spelled substitution in a longer utterance.
    # Extra words, particularly before/after the scripted line, must fail.
    if len(wanted) < 7 or len(wanted) != len(got):
        return True
    changes = [(a, b) for a, b in zip(wanted, got) if a != b]
    if len(changes) != 1:
        return True
    a, b = changes[0]
    # Keep short changes like "them" to "him" and "can" to "can't" out
    # of the spelling allowance. A retake can say the full word instead.
    return min(len(a), len(b)) < 4 or SequenceMatcher(None, a, b).ratio() < 0.6


def isolated_line(words, normalize, line: str, pcm, fps: int) -> tuple[int, int] | None:
    """Find a verbatim line separated from extra speech by a measurable quiet gap."""
    import numpy as np

    expected = _normalized(normalize, line)
    if not expected or len(words) > 60:
        return None
    # Split only well inside a quiet pause, never at an ASR word timestamp alone.
    threshold = 0.05 * float(np.max(np.abs(pcm)))

    def gap(left, right):
        if right - left < 0.20:
            return None
        # Test the actual frame boundary. A short consonant can disappear in
        # an average over the whole gap, so require every 10 ms block to be quiet.
        frame = round((left + right) * fps / 2)
        center = round(frame * 16000 / fps)
        sound = pcm[center - 1120:center + 1120]
        if len(sound) != 2240 or np.max(np.sqrt(np.mean(sound.reshape(-1, 160) ** 2, axis=1))) > threshold:
            return None
        return frame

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
            if _normalized(normalize, phrase) == expected:
                return start, end
    return None


def _opening_cut(rms, fps: int) -> int:
    """Locate a short burst at the very start separated from speech by silence."""
    import numpy as np

    peak = float(rms.max())
    if peak <= 0 or not np.any(rms[:6] > 0.12 * peak):
        return 0
    # 20 ms blocks. Only consider a burst ending in the first quarter second,
    # then at least 220 ms of quiet before the next sound.
    audible = np.flatnonzero(rms > 0.02 * peak)
    for left, right in zip(audible, audible[1:]):
        if left >= 12:
            break
        if right - left >= 12:
            return round((left + 1 + right) * fps / 100)
    return 0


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
    expected, recognized = _normalized(normalize, line), _normalized(normalize, heard)
    if malformed_price(line, heard):
        reason = "Malformed spoken price"
    elif different(expected, recognized):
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
    if reason:
        result["pronunciation"] = _pronunciation(line, expected, recognized)
        result["extra_speech"] = (reason == "Audio outside recognized line"
                                  or (not result["pronunciation"] and len(recognized.split()) > len(expected.split())))
    if reason == "Dialogue mismatch":
        result["window"] = isolated_line(words, normalize, line, pcm, fps)
    elif reason in ("", "Audio outside recognized line"):
        # A clipped syllable can be audible yet absent from the transcript.
        # Only use this optional trim if a fresh read preserves every word.
        start = _opening_cut(rms, fps)
        end = round(len(pcm) * fps / 16000)
        if start and end - start >= fps:
            result["window"] = (start, end)
    return result


def check_take(model, normalize, clip: Path, line: str, fps: int) -> dict:
    """Operate on a staged take only. Verify any shorter edit independently."""
    result = inspect(model, normalize, clip, line, fps)
    if not result.get("window"):
        return result
    start, end = result["window"]
    # AAC padding can round the decoded sample count up by a video frame.
    # Cap both trims at the actual picture boundary before saving the length.
    video_frames = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "default=nk=1:nw=1", str(clip),
    ], timeout=30, text=True).strip()
    if not video_frames.isdigit():
        return result
    end = min(end, int(video_frames))
    if end - start < fps:
        return result
    with tempfile.TemporaryDirectory(dir=clip.parent) as tmp:
        edited = Path(tmp) / clip.name
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(clip),
            "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
            "-af", f"atrim=start={start/fps}:end={end/fps},asetpts=PTS-STARTPTS",
            "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-c:a", "alac", str(edited),
        ], check=True, timeout=30)
        checked = inspect(model, normalize, edited, line, fps)
        if checked["problem"] or _normalized(normalize, line) != _normalized(normalize, checked["heard"]):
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
