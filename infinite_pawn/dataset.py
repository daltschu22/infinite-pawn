"""Extract clean unbroken 24fps training clips, captions, and voice/frame references from real Pawn Stars episodes."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import subprocess
from typing import Any

import requests

from .config import Settings


log = logging.getLogger(__name__)

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)
SPEAKER_TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9 .'-]{1,24})\]")
SCENE_PTS_RE = re.compile(r"pts_time:([0-9.]+)")


@dataclass
class CaptionCue:
    start: float
    end: float
    text: str
    speaker: str


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def extract_srt(video_path: Path) -> list[CaptionCue]:
    """Extract embedded SRT closed captions from an MKV/MP4 episode."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-map", "0:s:0", "-f", "srt", "pipe:1"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    cues: list[CaptionCue] = []
    blocks = re.split(r"\r?\n\r?\n+", proc.stdout.strip())
    last_speaker = ""
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        text_start = 1
        for i, ln in enumerate(lines[:2]):
            m = SRT_TIME_RE.search(ln)
            if m:
                text_start = i + 1
                break
        if not m:
            continue
        t0 = _hms_to_sec(*m.groups()[:4])
        t1 = _hms_to_sec(*m.groups()[4:])
        raw_text = " ".join(lines[text_start:])
        # Ignore music/SFX-only cues
        if raw_text.startswith("♪") or re.fullmatch(r"[\[\(][^\]\)]+[\]\)]", raw_text):
            continue
        speaker = last_speaker
        sp_match = SPEAKER_TAG_RE.search(raw_text)
        if sp_match:
            tag = sp_match.group(1).strip()
            if tag.lower() not in ("music", "laughing", "laughter", "applause", "sighs", "chuckles", "beep", "horn"):
                speaker = tag
                last_speaker = tag
        clean_text = SPEAKER_TAG_RE.sub("", raw_text)
        clean_text = re.sub(r"<[^>]+>", "", clean_text)
        clean_text = re.sub(r"^\s*[-–—]+\s*", "", clean_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if clean_text:
            cues.append(CaptionCue(start=t0, end=t1, text=clean_text, speaker=speaker))
    return cues


def detect_scene_cuts(video_path: Path, threshold: float = 0.28) -> tuple[float, list[float]]:
    """Return (duration_sec, sorted list of scene cut timestamps) using FFmpeg scene detection."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = float(probe.stdout.strip() or 0.0)

    # Fast downscaled scene-cut scan (very quick on 720p MKVs)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(video_path),
            "-vf",
            f"scale=320:-2,select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    cuts = [0.0]
    for m in SCENE_PTS_RE.finditer(proc.stderr):
        cuts.append(float(m.group(1)))
    cuts.append(duration)
    cuts = sorted(set(cuts))
    return duration, cuts


def _normalize_speaker(raw: str) -> str:
    low = raw.lower().strip()
    if "rick" in low:
        return "rick"
    if "chum" in low:
        return "chumlee"
    if "corey" in low or "hoss" in low:
        return "corey"
    if "old man" in low or "richard" in low:
        return "old_man"
    if "voiceover" in low or "narrator" in low:
        return "voiceover"
    return "guest"


def _dialogue_in_window(cues: list[CaptionCue], start: float, end: float) -> tuple[str, str]:
    """Return (dominant_speaker, spoken_text) overlapping [start, end]."""
    matched = [c for c in cues if c.end > start + 0.2 and c.start < end - 0.2]
    if not matched:
        return "", ""
    counts: dict[str, int] = {}
    parts: list[str] = []
    for c in matched:
        sp = _normalize_speaker(c.speaker)
        counts[sp] = counts.get(sp, 0) + 1
        parts.append(c.text)
    dominant = max(counts.items(), key=lambda kv: kv[1])[0]
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return dominant, text


def extract_training_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    trigger: str = "pawnstars_tv",
    max_clips: int = 64,
    clip_seconds: float = 5.4,
    width: int = 928,
    height: int = 512,
    scene_threshold: float = 0.28,
) -> dict[str, Any]:
    """Mine real Pawn Stars MKVs/MP4s into clean unbroken 24fps training clips + middle frames + CC transcripts."""
    episodes = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mkv", ".mp4", ".mov")
    )
    if not episodes:
        raise FileNotFoundError(f"No video episodes found under {source_dir}")

    media_dir = output_dir / "media"
    frames_dir = output_dir / "frames"
    media_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Scan episodes for clean unbroken single-camera segments >= clip_seconds + 0.5s margin
    candidates: list[dict[str, Any]] = []
    for ep in episodes:
        log.info("Scanning episode for clean unbroken shots: %s", ep.name)
        cues = extract_srt(ep)
        duration, cuts = detect_scene_cuts(ep, threshold=scene_threshold)
        if duration < 180:
            continue
        # Skip cold-open montage (first 75s) and closing credits (last 45s)
        safe_start, safe_end = 75.0, max(90.0, duration - 45.0)
        for a, b in zip(cuts, cuts[1:]):
            seg_start = max(a + 0.25, safe_start)
            seg_end = min(b - 0.25, safe_end)
            if seg_end - seg_start < clip_seconds:
                continue
            # Center the 5.4s window inside the clean unbroken shot
            mid = (seg_start + seg_end) / 2.0
            win_start = max(seg_start, mid - clip_seconds / 2.0)
            win_end = win_start + clip_seconds
            speaker, dialogue = _dialogue_in_window(cues, win_start, win_end)
            if speaker == "voiceover" or len(dialogue.split()) < 4 or len(dialogue.split()) > 26:
                continue
            candidates.append(
                {
                    "episode": ep,
                    "start": round(win_start, 3),
                    "duration": clip_seconds,
                    "shot_length": round(seg_end - seg_start, 2),
                    "speaker": speaker,
                    "dialogue": dialogue,
                }
            )

    if not candidates:
        raise RuntimeError("No clean unbroken dialogue shots found; try lowering scene_threshold")

    # Balance across speakers (rick, chumlee, corey, old_man, guest) and episodes
    buckets: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        buckets.setdefault(cand["speaker"], []).append(cand)
    for items in buckets.values():
        items.sort(key=lambda c: (-c["shot_length"], c["episode"].name, c["start"]))

    selected: list[dict[str, Any]] = []
    order = ["rick", "chumlee", "guest", "corey", "old_man"]
    # Round-robin across speakers so the dataset has balanced broadcast coverage
    idx_map = {k: 0 for k in buckets}
    while len(selected) < max_clips:
        progressed = False
        for sp in order + [k for k in buckets if k not in order]:
            items = buckets.get(sp) or []
            i = idx_map.get(sp, 0)
            if i < len(items):
                selected.append(items[i])
                idx_map[sp] = i + 1
                progressed = True
                if len(selected) >= max_clips:
                    break
        if not progressed:
            break

    log.info(
        "Selected %d clean unbroken %.1fs clips from %d candidates across %d episodes",
        len(selected),
        clip_seconds,
        len(candidates),
        len(episodes),
    )

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, start=1):
        clip_name = f"{idx:03d}.mp4"
        clip_path = media_dir / clip_name
        frame_path = frames_dir / f"{idx:03d}.jpg"

        # Clean 24fps H.264 + 32kHz stereo AAC clip (matches MiniMax H3 / musubi-tuner native rate)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{item['start']:.3f}",
                "-i",
                str(item["episode"]),
                "-t",
                f"{clip_seconds:.3f}",
                "-vf",
                f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps=24,setsar=1",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "32000",
                "-ac",
                "2",
                "-b:a",
                "192k",
                str(clip_path),
            ],
            check=True,
        )
        # Extract representative mid-frame for VLM visual captioning & visual QA
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{clip_seconds / 2.0:.2f}",
                "-i",
                str(clip_path),
                "-vframes",
                "1",
                "-q:v",
                "2",
                str(frame_path),
            ],
            check=True,
        )

        sp_label = {
            "rick": "Rick Harrison",
            "chumlee": "Chumlee",
            "corey": "Corey Harrison",
            "old_man": "The Old Man",
            "guest": "a customer or appraiser",
        }.get(item["speaker"], "a speaker")

        base_caption = (
            f"{trigger}, candid 2010s cable reality TV footage inside Gold & Silver Pawn Shop in Las Vegas. "
            f"{sp_label} speaks clearly on camera saying: \"{item['dialogue']}\""
        )
        records.append(
            {
                "index": idx,
                "file": f"media/{clip_name}",
                "frame": f"frames/{idx:03d}.jpg",
                "kind": "video",
                "seconds": clip_seconds,
                "speaker": item["speaker"],
                "dialogue": item["dialogue"],
                "source_episode": item["episode"].name,
                "source_start": item["start"],
                "caption": base_caption,
                "captioned_by_vlm": False,
            }
        )

    manifest = {
        "id": output_dir.name,
        "name": f"Pawn Stars ({output_dir.name})",
        "trigger": trigger,
        "kind": "look",
        "captions": "auto",
        "width": width,
        "height": height,
        "items": records,
    }
    _write_musubi_files(output_dir, manifest)
    return manifest


def _write_musubi_files(output_dir: Path, manifest: dict[str, Any], remote_root: str | None = None) -> None:
    """Write dataset.json, metadata.jsonl, videos.jsonl, and dataset.toml."""
    base = remote_root.rstrip("/") if remote_root else str(output_dir.resolve())
    rows = []
    for item in manifest["items"]:
        rows.append({"video_path": f"{base}/{item['file']}", "caption": item["caption"]})
    jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (output_dir / "metadata.jsonl").write_text(jsonl, encoding="utf-8")
    (output_dir / "videos.jsonl").write_text(jsonl, encoding="utf-8")
    (output_dir / "dataset.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    w, h = int(manifest.get("width", 928)), int(manifest.get("height", 512))
    toml = "\n".join(
        [
            "[general]",
            f"resolution = [{w}, {h}]",
            "batch_size = 1",
            "enable_bucket = true",
            "bucket_no_upscale = false",
            "",
            "[[datasets]]",
            f'video_jsonl_file = "{base}/videos.jsonl"',
            f'cache_directory = "{base}/cache/video"',
            "target_frames = [124]",
            'frame_extraction = "uniform"',
            "frame_sample = 2",
            "",
        ]
    )
    (output_dir / "dataset.toml").write_text(toml, encoding="utf-8")


def caption_dataset_with_vlm(dataset_dir: Path, settings: Settings) -> dict[str, Any]:
    """Use the configured vision-capable LLM (e.g. Qwen4-35B-FP8 on Spark) to write detailed t2va training captions."""
    manifest_path = dataset_dir / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trigger = manifest["trigger"]

    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    for item in manifest["items"]:
        if item.get("captioned_by_vlm"):
            continue
        frame_path = dataset_dir / item["frame"]
        if not frame_path.is_file():
            continue
        b64 = base64.b64encode(frame_path.read_bytes()).decode("ascii")
        dialogue = item.get("dialogue", "")
        speaker = item.get("speaker", "guest")

        prompt = (
            "Write ONE concise 2-sentence training caption for a video+audio AI model (MiniMax H3) based on this "
            "real Pawn Stars TV broadcast frame. Describe: (1) exact camera framing & angle (e.g., 3/4 medium shot "
            "over glass pawn counter, blurred-shelf confessional talking head, or outdoor Vegas parking lot), "
            "(2) the visible person's appearance/clothing, lighting, and any item on the counter, and "
            f"(3) include that they speak clearly in a natural reality-TV voice saying: \"{dialogue}\". "
            f"Hint: speaker role is '{speaker}'. "
            "Be strictly factual about what is visible. Do NOT include TV logo/chyron text or timestamps. "
            "Return ONLY the caption text."
        )

        payload = {
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "temperature": 0.3,
            "max_tokens": 220,
            "reasoning_effort": "low",
        }
        try:
            resp = requests.post(
                f"{settings.llm_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=90,
            )
            resp.raise_for_status()
            text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip().strip('"')
            if text:
                if not text.lower().startswith(trigger.lower()):
                    text = f"{trigger}, {text}"
                item["caption"] = text
                item["captioned_by_vlm"] = True
                log.info("Captioned [%03d]: %s", item["index"], text[:110])
                _write_musubi_files(dataset_dir, manifest)
        except Exception as exc:
            log.warning("VLM caption failed for clip %03d: %s", item["index"], exc)

    return manifest


def extract_voice_and_frame_refs(
    source_dir: Path,
    refs_dir: Path,
    *,
    per_speaker: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Extract clean solo 6-second voice WAVs + HD reference frames for Rick, Chumlee, Corey, and Old Man."""
    episodes = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mkv", ".mp4", ".mov")
    )
    if not episodes:
        raise FileNotFoundError(f"No episodes found in {source_dir}")

    voices_dir = refs_dir / "voices"
    stills_dir = refs_dir / "stills"
    voices_dir.mkdir(parents=True, exist_ok=True)
    stills_dir.mkdir(parents=True, exist_ok=True)

    targets = {"rick", "chumlee", "corey", "old_man"}
    found: dict[str, list[dict[str, Any]]] = {t: [] for t in targets}

    for ep in episodes:
        if all(len(v) >= per_speaker for v in found.values()):
            break
        cues = extract_srt(ep)
        if not cues:
            continue
        # Find contiguous runs of 5-9 seconds spoken solely by one target character
        i = 0
        while i < len(cues):
            sp = _normalize_speaker(cues[i].speaker)
            if sp not in targets or len(found[sp]) >= per_speaker or cues[i].start < 75.0:
                i += 1
                continue
            run_start = cues[i].start
            run_end = cues[i].end
            texts = [cues[i].text]
            j = i + 1
            while j < len(cues) and _normalize_speaker(cues[j].speaker) == sp and cues[j].start - run_end < 1.2:
                run_end = cues[j].end
                texts.append(cues[j].text)
                if run_end - run_start >= 6.0:
                    break
                j += 1
            dur = run_end - run_start
            if 4.5 <= dur <= 10.0:
                idx = len(found[sp]) + 1
                wav_path = voices_dir / f"{sp}_{idx}.wav"
                jpg_path = stills_dir / f"{sp}_{idx}.jpg"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        f"{run_start:.3f}",
                        "-i",
                        str(ep),
                        "-t",
                        f"{min(8.0, dur):.3f}",
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        "32000",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        f"{run_start + dur / 2.0:.3f}",
                        "-i",
                        str(ep),
                        "-vframes",
                        "1",
                        "-q:v",
                        "2",
                        str(jpg_path),
                    ],
                    check=True,
                )
                # Also write canonical primary ref (<speaker>.wav / <speaker>.jpg) for index 1
                if idx == 1:
                    (voices_dir / f"{sp}.wav").write_bytes(wav_path.read_bytes())
                    (stills_dir / f"{sp}.jpg").write_bytes(jpg_path.read_bytes())
                found[sp].append(
                    {
                        "episode": ep.name,
                        "start": round(run_start, 2),
                        "duration": round(min(8.0, dur), 2),
                        "transcript": " ".join(texts),
                        "wav": str(wav_path),
                        "still": str(jpg_path),
                    }
                )
                i = j + 8  # jump ahead so we get diverse moments
            else:
                i = j

    (refs_dir / "refs_manifest.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
    return found
