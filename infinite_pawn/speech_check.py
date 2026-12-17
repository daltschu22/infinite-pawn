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
_SPOKEN_ONE = re.compile(r"\ba\s+(hundred|thousand)(?=\s+dollars\b)", re.I)
_PAST_QUESTION = re.compile(r"\b(what|where|when|why|how)['’]d\b", re.I)
_MAITRE_D = re.compile(r"\bma[iî]tre d['’]s\b", re.I)


def malformed_price(line: str, heard: str) -> bool:
    return "$" in line and bool(_BROKEN_AMOUNT.search(_SPOKEN_ONE.sub(r"one \1", heard)))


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
    # Whisper otherwise leaves an extra article in "a hundred dollars".
    # Expand only the spoken unit, keeping every other word and amount.
    line = _SPOKEN_ONE.sub(r"one \1", line)
    # The normalizer otherwise expands "what'd I" to "what would I".
    line = _PAST_QUESTION.sub(r"\1 did", line)
    text = normalize(line.replace("’", "'")).replace("$", "")
    text = re.sub(r"\b(?:maitre|may truh) (?:ds|dees)\b", "maitre ds", text)
    # Whisper can transcribe the same contraction as "em" or "them".
    return re.sub(r"\bem\b", "them", text)


def _pronunciation(line: str, expected: str, recognized: str) -> str:
    """Cue articulation on the next take using only the approved words."""
    if f" {expected} " in f" {recognized} ":
        # Extra speech around an intact line gets a timing adjustment instead.
        return ""
    wanted, heard = expected.split(), recognized.split()
    cue = line
    if wanted.count("did") > heard.count("did"):
        cue = _PAST_QUESTION.sub(r"\1 did", cue)
    # Split a lost "will" or a name swallowed by its contraction ("Nina'll").
    if (wanted.count("will") > heard.count("will")
            or any(w.lower() not in heard for w in re.findall(r"\b(\w+)['’]ll\b", line, re.I))):
        cue = re.sub(r"(?<=\w)['’]ll\b", " will", cue, flags=re.I)
    if "maitre ds" not in recognized:
        cue = _MAITRE_D.sub("may-truh dee's", cue)
    for op, i, j, start, end in SequenceMatcher(None, wanted, heard).get_opcodes():
        if op != "replace" or j != i + 1:
            continue
        word, prefix = wanted[i], heard[start]
        if end == start + 1 and {word, prefix} == {"him", "them"}:
            # Both reduce to a weak syllable. Stress the scripted pronoun,
            # never silently treat a change of recipient as a match.
            pattern = r"\bhim\b" if word == "him" else r"(?:\bthem|(?<!\w)['’]em)\b"
            cue = re.sub(pattern, word.upper(), cue, flags=re.I)
        if end - start < 2:
            continue
        if (word.isalpha() and len(word) >= 8 and word.startswith(prefix)
                and 3 <= len(prefix) <= len(word) - 3):
            match = re.search(rf"\b{re.escape(word)}\b", cue, re.I)
            if match:
                split = match.start() + len(prefix)
                cue = cue[:split] + " " + cue[split:]
    return cue if cue != line else ""


# Unstressed articles and helping verbs often disappear in conversation.
_WEAK_WORDS = frozenset("the am is are was were do does did have has had will would".split())
_LEAD_IN = re.compile(r"^(?:well|so|now|hey|okay|ok|yeah|alright|all right) ")


def different(expected: str, heard: str) -> bool:
    """Allow natural variations within a line without ignoring stray speech."""
    if not expected or not heard or re.findall(r"\d+", expected) != re.findall(r"\d+", heard):
        return True

    # A casual pickup is fine when the entire scripted line follows it.
    # Match only on the heard side so a missing scripted reply still counts.
    if _LEAD_IN.sub("", heard) == expected:
        return False

    def tokens(text: str) -> list[str]:
        text = re.sub(r"\bhaas\b", "hoss", text)
        return re.sub(r"\b(?:a|an)\b", "the", text).split()

    if not _words_differ(tokens(expected), tokens(heard)):
        return False

    # Whisper sometimes expands a contraction on just one side.
    def contractions(text: str) -> str:
        text = re.sub(r"\byou are\b", "your", text)
        return re.sub(r"\b(\w+) is\b", r"\1s", text)

    return _words_differ(tokens(contractions(expected)), tokens(contractions(heard)))


def _words_differ(wanted: list[str], got: list[str]) -> bool:
    if wanted == got:
        return False
    # Compare the changed passages so a long matching suffix cannot hide stray speech.
    spelling_changes = 0
    for op, i, j, k, end in SequenceMatcher(None, wanted, got, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        left, right = wanted[i:j], got[k:end]
        if op != "replace":
            words = left or right
            if i and j < len(wanted) and len(words) == 1 and words[0] in _WEAK_WORDS:
                continue
            return True

        # Compounds may change spelling slightly when joined ("all right").
        a, b = "".join(left), "".join(right)
        if a == b:
            continue
        if min(len(left), len(right)) != 1 or min(len(a), len(b)) < 4:
            return True
        spelling_changes += 1
        threshold = 0.9 if len(left) != len(right) or len(wanted) < 7 else 0.6
        if spelling_changes > 1 or SequenceMatcher(None, a, b).ratio() < threshold:
            return True
    return False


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
