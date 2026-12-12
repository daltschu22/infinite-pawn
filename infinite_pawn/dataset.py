"""Extract clean unbroken 24fps training clips, VLM-verified captions, and voice/frame references from real Pawn Stars episodes."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from itertools import islice
from hashlib import sha256
import logging
from pathlib import Path
import re
import subprocess
from typing import Any

from PIL import Image, ImageChops, ImageStat
import requests

from .config import Settings
from .training_data import episode_key, is_validation, round_robin


log = logging.getLogger(__name__)

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)
SPEAKER_TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9 .'-]{1,24})\]")
COLON_SPEAKER_RE = re.compile(r"^\s*(?:[-–—]+\s*)?([A-Z][A-Z0-9 .'-]{1,22}):\s*")
SCENE_PTS_RE = re.compile(r"pts_time:([0-9.]+)")
NON_SPEAKER_TAGS = {
    "music", "laughing", "laughter", "applause", "sighs", "chuckles", "beep", "horn",
    "dramatic music", "rock music", "blues music", "bell chimes", "bell rings", "clears throat",
    "crosstalk", "indistinct", "inaudible", "grunts", "groans", "snickers", "scoffs",
}


@dataclass
class CaptionCue:
    start: float
    end: float
    text: str
    speaker: str
    explicit_speaker: bool


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def extract_srt(video_path: Path) -> list[CaptionCue]:
    """Extract embedded SRT closed captions from an MKV/MP4 episode without bleeding speakers across turns."""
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
    last_end = 0.0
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
        if raw_text.startswith("♪") or re.fullmatch(r"[\[\(][^\]\)]+[\]\)]", raw_text):
            continue

        starts_new_turn = bool(re.match(r"^\s*[-–—]", raw_text))
        explicit_speaker = False
        speaker = ""
        for sp_match in SPEAKER_TAG_RE.finditer(raw_text):
            tag = sp_match.group(1).strip()
            if tag.lower() not in NON_SPEAKER_TAGS:
                speaker = tag
                last_speaker = tag
                explicit_speaker = True
                break

        if not explicit_speaker:
            cm = COLON_SPEAKER_RE.match(raw_text)
            if cm:
                tag = cm.group(1).strip()
                if tag.lower() not in NON_SPEAKER_TAGS:
                    speaker = tag
                    last_speaker = tag
                    explicit_speaker = True

        if not explicit_speaker:
            if starts_new_turn or (t0 - last_end) > 2.5:
                # A hyphen turn without a [Name] tag is a different speaker (usually customer/expert)
                speaker = ""
                last_speaker = ""
            else:
                speaker = last_speaker

        last_end = t1
        clean_text = SPEAKER_TAG_RE.sub("", raw_text)
        clean_text = COLON_SPEAKER_RE.sub("", clean_text)
        clean_text = re.sub(r"<[^>]+>", "", clean_text)
        clean_text = re.sub(r"^\s*[-–—]+\s*", "", clean_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if clean_text:
            cues.append(CaptionCue(start=t0, end=t1, text=clean_text, speaker=speaker, explicit_speaker=explicit_speaker))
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

    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(video_path),
            "-vf",
            f"scale=256:-2,select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    proc.check_returncode()
    cuts = [0.0]
    for m in SCENE_PTS_RE.finditer(proc.stderr):
        cuts.append(float(m.group(1)))
    cuts.append(duration)
    cuts = sorted(set(cuts))
    return duration, cuts


def _normalize_speaker(raw: str) -> str:
    low = raw.lower().strip()
    if not low:
        return "guest"
    if "rick" in low:
        return "rick"
    if "chum" in low:
        return "chumlee"
    if "corey" in low or "hoss" in low:
        return "corey"
    if "old man" in low or "richard" in low or "grandpa" in low or "dad" in low:
        return "old_man"
    if "voiceover" in low or "narrator" in low or "announcer" in low:
        return "voiceover"
    return "guest"


def _dialogue_in_window(cues: list[CaptionCue], start: float, end: float) -> tuple[str, str]:
    """Return (single_speaker, spoken_text) overlapping [start, end], rejecting multi-speaker exchanges."""
    matched = [c for c in cues if c.end > start + 0.2 and c.start < end - 0.2]
    if not matched:
        return "", ""
    distinct_speakers: set[str] = set()
    parts: list[str] = []
    for c in matched:
        # Reject inline turn switches inside a caption cue (e.g., "Yes. - No way.")
        if " - " in c.text or c.text.startswith("- "):
            return "", ""
        sp = _normalize_speaker(c.speaker)
        if sp == "voiceover":
            return "voiceover", ""
        distinct_speakers.add(sp)
        parts.append(c.text)
    # Reject any 2+ speaker exchange so we never flatten a conversation into one person's caption
    if len(distinct_speakers) != 1:
        return "", ""
    # Also reject consecutive explicit-speaker turns where speaker tags reset mid-window
    explicit_tags = {c.speaker.lower().strip() for c in matched if c.explicit_speaker and c.speaker.strip()}
    if len(explicit_tags) > 1:
        return "", ""
    dominant = next(iter(distinct_speakers))
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return dominant, text


def _scan_one_episode(ep: Path, clip_seconds: float, scene_threshold: float) -> list[dict[str, Any]]:
    log.info("Scanning episode: %s", ep.name)
    cues = extract_srt(ep)
    if not cues:
        return []
    duration, cuts = detect_scene_cuts(ep, threshold=scene_threshold)
    if duration < 180:
        return []
    safe_start, safe_end = 75.0, max(90.0, duration - 45.0)
    found: list[dict[str, Any]] = []
    for a, b in zip(cuts, cuts[1:]):
        seg_start = max(a + 0.25, safe_start)
        seg_end = min(b - 0.25, safe_end)
        seg_len = seg_end - seg_start
        # Live-action talking shots in Pawn Stars are typically 5.4s-9.5s; longer static segments are usually trivia popup cards
        if seg_len < clip_seconds or seg_len > 11.0:
            continue
        mid = (seg_start + seg_end) / 2.0
        win_start = max(seg_start, mid - clip_seconds / 2.0)
        win_end = win_start + clip_seconds
        speaker, dialogue = _dialogue_in_window(cues, win_start, win_end)
        words = len(dialogue.split())
        if speaker == "voiceover" or words < 5 or words > 26:
            continue
        found.append(
            {
                "episode": ep,
                "start": round(win_start, 3),
                "duration": clip_seconds,
                "shot_length": round(seg_len, 2),
                "speaker": speaker,
                "dialogue": dialogue,
            }
        )
    return found


def _sample_episodes(episodes: list[Path], max_episodes: int) -> list[Path]:
    if max_episodes <= 0 or len(episodes) <= max_episodes:
        return episodes
    step = len(episodes) / float(max_episodes)
    return [episodes[int(i * step)] for i in range(max_episodes)]


def extract_training_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    trigger: str = "pawnstars_tv",
    max_clips: int = 80,
    max_episodes: int = 16,
    workers: int = 6,
    clip_seconds: float = 5.4,
    width: int = 928,
    height: int = 512,
    scene_threshold: float = 0.28,
) -> dict[str, Any]:
    """Parallel-scan real Pawn Stars MKVs/MP4s into clean unbroken 24fps training clips + frames + CC transcripts."""
    all_episodes = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mkv", ".mp4", ".mov")
    )
    if not all_episodes:
        raise FileNotFoundError(f"No video episodes found under {source_dir}")

    if (output_dir / "dataset.json").exists():
        raise FileExistsError(f"Dataset already exists in {output_dir}. Use a new --name to keep reviewed clips.")
    if max_clips < 1:
        raise ValueError("max_clips must be positive")
    episodes = _sample_episodes(all_episodes, max_episodes)
    log.info("Sampling %d of %d total episodes with %d parallel workers", len(episodes), len(all_episodes), workers)

    media_dir = output_dir / "media"
    frames_dir = output_dir / "frames"
    media_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    # Full-library scene detection is the expensive CPU stage. Reuse only unchanged scans.
    scan_dir = output_dir.parent / ".shot-scans"
    scan_dir.mkdir(exist_ok=True)

    def scan(ep: Path) -> list[dict[str, Any]]:
        stat = ep.stat()
        key = (1, str(ep.resolve()), stat.st_size, stat.st_mtime_ns, clip_seconds, scene_threshold)
        cache = scan_dir / (sha256(repr(key).encode()).hexdigest() + ".json")
        if cache.is_file():
            try:
                return [dict(c, episode=ep) for c in json.loads(cache.read_text(encoding="utf-8"))]
            except json.JSONDecodeError:
                log.warning("Rescanning %s after incomplete cache write", ep.name)
        shots = _scan_one_episode(ep, clip_seconds, scene_threshold)
        if shots:
            cache.write_text(json.dumps(shots, default=str), encoding="utf-8")
        return shots

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(scan, ep) for ep in episodes]
        for fut in as_completed(futs):
            try:
                candidates.extend(fut.result())
            except Exception as exc:
                log.warning("Episode scan failed: %s", exc)

    if not candidates:
        raise RuntimeError("No clean unbroken dialogue shots found; try lowering scene_threshold")

    # Speaker tags are often missing. Cover the library before repeating the same episodes.
    candidates.sort(key=lambda c: (abs(c["shot_length"] - 6.8), str(c["episode"]), c["start"]))
    by_speaker = round_robin(candidates, lambda c: c["speaker"])
    selected = list(islice(round_robin(by_speaker, lambda c: episode_key(c["episode"].name)), max_clips))

    log.info(
        "Selected %d clean unbroken %.1fs clips from %d candidates (distribution: %s)",
        len(selected),
        clip_seconds,
        len(candidates),
        {k: sum(1 for x in selected if x["speaker"] == k) for k in set(x["speaker"] for x in selected)},
    )

    def _export_clip(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, item = idx_item
        clip_name = f"{idx:03d}.mp4"
        clip_path = media_dir / clip_name
        frame_path = frames_dir / f"{idx:03d}.jpg"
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
        # Decode once for motion screening and a temporal contact sheet. A single middle
        # frame misses lower thirds and cutaways that appear partway through a shot.
        images = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(clip_path), "-an",
            "-vf", f"fps={3/clip_seconds:.8f},scale=512:288", "-frames:v", "3",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        sheet = Image.frombytes("RGB", (512, 3 * 288), images)
        sheet.save(frame_path, quality=90)
        early = sheet.crop((0, 0, 512, 288)).convert("L").resize((160, 90))
        late = sheet.crop((0, 576, 512, 864)).convert("L").resize((160, 90))
        diff = ImageChops.difference(early, late).crop((32, 18, 128, 72))
        motion_score = float(ImageStat.Stat(diff).mean[0])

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
        return {
            "index": idx,
            "file": f"media/{clip_name}",
            "frame": f"frames/{idx:03d}.jpg",
            "kind": "video",
            "preview_frames": 3,
            "seconds": clip_seconds,
            "speaker": item["speaker"],
            "dialogue": item["dialogue"],
            "source_episode": item["episode"].name,
            "source_start": item["start"],
            "motion_score": round(motion_score, 2),
            "caption": base_caption,
            "captioned_by_vlm": False,
            "keep": motion_score >= 3.2,
            "shot_type": "static_card" if motion_score < 3.2 else "unknown",
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rec in pool.map(_export_clip, enumerate(selected, start=1)):
            records.append(rec)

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


def video_partitions(manifest: dict[str, Any]) -> tuple[list[dict], list[dict], int]:
    train, validation = [], []
    pending = 0
    seen = set()
    for item in manifest["items"]:
        if item.get("keep") is False:
            continue
        if (item.get("keep") is not True or item.get("captioned_by_vlm") is not True
                or not str(item.get("caption") or "").strip()):
            pending += 1
            continue
        if item.get("shot_type") in {"static_card", "broll"}:
            continue
        source = item["source_episode"]
        key = (episode_key(source), item["source_start"])
        if key in seen:
            continue
        seen.add(key)
        (validation if is_validation(source) else train).append(item)
    return train, validation, pending


def _write_musubi_files(output_dir: Path, manifest: dict[str, Any], remote_root: str | None = None) -> None:
    """Write dataset.json, metadata.jsonl, videos.jsonl, and dataset.toml (excluding rejected B-roll/graphics)."""
    base = remote_root.rstrip("/") if remote_root else str(output_dir.resolve())
    train, validation, _ = video_partitions(manifest)

    def metadata(items: list[dict]) -> str:
        rows = ({"video_path": f"{base}/{item['file']}", "caption": item["caption"]} for item in items)
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    jsonl = metadata(train)
    if not remote_root:
        (output_dir / "validation.jsonl").write_text(metadata(validation), encoding="utf-8")
    (output_dir / "metadata.jsonl").write_text(jsonl, encoding="utf-8")
    (output_dir / "videos.jsonl").write_text(jsonl, encoding="utf-8")
    temp = output_dir / "dataset.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(output_dir / "dataset.json")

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
            "frame_sample = 1",
            "",
        ]
    )
    (output_dir / "dataset.toml").write_text(toml, encoding="utf-8")


def caption_dataset_with_vlm(dataset_dir: Path, settings: Settings, *, workers: int = 6) -> dict[str, Any]:
    """Use the vision LLM (e.g. Qwen4-35B-FP8 on Spark) in parallel to filter out B-roll/graphics and write clean t2va captions."""
    import threading

    manifest_path = dataset_dir / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trigger = manifest["trigger"]

    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    todo = [
        item for item in manifest["items"]
        if not item.get("captioned_by_vlm") and item.get("keep") is not False and (dataset_dir / item["frame"]).is_file()
    ]
    if not todo:
        _write_musubi_files(dataset_dir, manifest)
        return manifest

    lock = threading.Lock()
    done_count = 0

    def _caption_one(item: dict[str, Any]) -> None:
        nonlocal done_count
        frame_path = dataset_dir / item["frame"]
        b64 = base64.b64encode(frame_path.read_bytes()).decode("ascii")
        preview = ("Three frames from a single video, top to bottom in time. Check ALL three. "
                   "Reject scene changes or graphics in any frame. Describe motion only where visible."
                   if item.get("preview_frames") == 3 else "A single frame from a video.")
        prompt = (
            f"{preview} Return ONLY JSON:\n"
            "{\n"
            '  "keep": true/false (STRICTLY FALSE if ANY TV text graphic, lower-third name chyron, gold price banner like "$1,000"/"now $500", trivia box, or clipboard overlay appears anywhere in the frame; FALSE if historical B-roll, illustration, archival/black-and-white footage, hands-only closeup, desert shooting range, barbershop, or auto/hardware restoration shop; TRUE ONLY if a clean, graphic-free real person is clearly visible inside the Gold & Silver Pawn Shop counter/backroom, confessional room, or Vegas pawn shop parking lot),\n'
            '  "shot_type": "counter" | "confessional" | "parking_lot" | "broll" | "other",\n'
            '  "caption": "2 factual visual sentences for video LoRA training: describe exact camera framing (3/4 counter angle, confessional, or parking lot), the visible person(s) by physical appearance and clothing (NEVER use character names like Rick/Chumlee/Corey), shop lighting, glass display cases, background customers, and any item on the counter. Do NOT quote spoken dialogue or mention TV logos/overlays."\n'
            "}"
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
            "temperature": 0.2,
            "max_tokens": 600,
        }
        if settings.llm_model == "spark":
            payload.update(chat_template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"})
        else:
            payload["reasoning_effort"] = "none"
        try:
            resp = requests.post(
                f"{settings.llm_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Truncated caption response")
            raw = (choice["message"].get("content") or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            start, end = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[start : end + 1])
            keep = parsed.get("keep")
            shot_type = parsed.get("shot_type")
            cap = parsed.get("caption") or ""
            if not isinstance(keep, bool) or not isinstance(cap, str):
                raise ValueError("Expected a boolean keep decision and text caption")
            cap = cap.strip()
            if keep and (not cap or shot_type not in {"counter", "confessional", "parking_lot", "other"}):
                raise ValueError("Missing caption or unsupported shot type")
            if cap:
                cap = re.sub(rf"^{re.escape(trigger)}\s*,\s*", "", cap, flags=re.I).strip()
                if not cap:
                    raise ValueError("Empty caption")
                if not cap.endswith("."):
                    cap += "."
                cap = (
                    f"{trigger}, candid 2010s cable reality TV broadcast footage. {cap}"
                )
            with lock:
                item["keep"] = keep
                item["shot_type"] = shot_type
                if cap:
                    item["caption"] = cap
                item["captioned_by_vlm"] = True
                done_count += 1
                if done_count % 10 == 0 or done_count == len(todo):
                    log.info("VLM captioned %d/%d clips (latest [%03d] keep=%s type=%s)", done_count, len(todo), item["index"], keep, shot_type)
                    _write_musubi_files(dataset_dir, manifest)
        except Exception as exc:
            log.warning("VLM caption failed for clip %03d: %s", item["index"], exc)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_caption_one, todo))
    _write_musubi_files(dataset_dir, manifest)
    return manifest


def extract_voice_and_frame_refs(
    source_dir: Path,
    refs_dir: Path,
    *,
    per_speaker: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Extract clean solo 5-8s voice WAVs + stills from explicitly tagged speaker turns across episodes."""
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
        i = 0
        while i < len(cues):
            sp = _normalize_speaker(cues[i].speaker)
            # Require an EXPLICIT [Speaker] tag at the start of the run so we never misattribute!
            if not cues[i].explicit_speaker or sp not in targets or len(found[sp]) >= per_speaker or cues[i].start < 75.0:
                i += 1
                continue
            run_start = cues[i].start
            run_end = cues[i].end
            texts = [cues[i].text]
            j = i + 1
            while j < len(cues) and _normalize_speaker(cues[j].speaker) == sp and cues[j].start - run_end < 0.8:
                run_end = cues[j].end
                texts.append(cues[j].text)
                if run_end - run_start >= 6.0:
                    break
                j += 1
            dur = run_end - run_start
            transcript = " ".join(texts).strip()
            # Reject segments with inline "- " turn switches so every ref WAV is 100% pure solo speech
            if 4.5 <= dur <= 9.0 and " - " not in transcript and not transcript.startswith("- "):
                idx = len(found[sp]) + 1
                wav_path = voices_dir / f"{sp}_{idx}.wav"
                jpg_path = stills_dir / f"{sp}_{idx}.jpg"
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-y",
                        "-ss", f"{run_start:.3f}", "-i", str(ep), "-t", f"{min(7.5, dur):.3f}",
                        "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(wav_path),
                    ],
                    check=True,
                )
                extra_stills: list[str] = []
                for f_idx, offset in enumerate((min(1.0, dur * 0.2), dur * 0.5, max(0.5, dur - 1.0))):
                    out_j = jpg_path if f_idx == 1 else (stills_dir / f"{sp}_{idx}_{chr(ord('a') + f_idx)}.jpg")
                    subprocess.run(
                        [
                            "ffmpeg", "-v", "error", "-y",
                            "-ss", f"{run_start + offset:.3f}", "-i", str(ep),
                            "-vframes", "1", "-q:v", "2", str(out_j),
                        ],
                        check=True,
                    )
                    extra_stills.append(str(out_j))
                txt_path = voices_dir / f"{sp}_{idx}.txt"
                txt_path.write_text(transcript + "\n", encoding="utf-8")
                if idx == 1:
                    (voices_dir / f"{sp}.wav").write_bytes(wav_path.read_bytes())
                    (voices_dir / f"{sp}.txt").write_text(transcript + "\n", encoding="utf-8")
                    if not (stills_dir / f"{sp}.jpg").is_file():
                        (stills_dir / f"{sp}.jpg").write_bytes(jpg_path.read_bytes())
                found[sp].append(
                    {
                        "episode": ep.name,
                        "start": round(run_start, 2),
                        "duration": round(min(7.5, dur), 2),
                        "transcript": transcript,
                        "wav": str(wav_path),
                        "txt": str(txt_path),
                        "still": str(jpg_path),
                        "stills": extra_stills,
                    }
                )
                i = j + 10
            else:
                i = j

    (refs_dir / "refs_manifest.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
    return found


def verify_cast_refs_with_vlm(refs_dir: Path, settings: Settings) -> dict[str, str]:
    """Use the vision LLM to pick the clearest on-camera face portrait for each cast member from extracted stills."""
    stills_dir = refs_dir / "stills"
    manifest_path = refs_dir / "refs_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run extract-refs first; missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    descriptions = {
        "rick": (
            "Rick Harrison (stocky bald/shaved-head middle-aged man with small goatee wearing a black Gold & Silver "
            "Pawn polo shirt behind the pawn shop counter or in confessional)"
        ),
        "chumlee": (
            "Chumlee / Austin Russell (heavyset young man in his 30s with long dark hair or ponytail and full beard/goatee, "
            "wearing a black Gold & Silver Pawn shirt or hoodie)"
        ),
        "corey": (
            "Corey Harrison (heavyset younger man with short brown hair, goatee/stubble, full sleeve tattoos on his arms, "
            "wearing a black Gold & Silver Pawn shirt)"
        ),
        "old_man": (
            "Richard 'The Old Man' Harrison (grumpy elderly man in his 70s with slicked-back white hair, weathered face, "
            "usually wearing tinted glasses and a dark short-sleeve button-up shirt behind a pawn counter or office desk — "
            "NOT a smiling guest or antique expert in a blazer/suit)"
        ),
    }

    chosen: dict[str, str] = {}
    for sp, desc in descriptions.items():
        candidates: list[Path] = []
        seen: set[Path] = set()
        for entry in manifest.get(sp, []):
            for still_str in entry.get("stills") or [entry["still"]]:
                p = Path(still_str)
                if p.is_file() and p not in seen:
                    candidates.append(p)
                    seen.add(p)
        # Also scan dataset frames (preferring newest dataset dir like pawn_stars_v2) for crisp on-camera shots
        ds_root = settings.data_dir / "datasets"
        ds_dirs = sorted((d for d in ds_root.iterdir() if d.is_dir()), reverse=True) if ds_root.is_dir() else []
        for ds_d in ds_dirs:
            for p in sorted((ds_d / "frames").glob("*.jpg"))[:120]:
                if p not in seen:
                    candidates.append(p)
                    seen.add(p)

        best_path: Path | None = None
        best_score = -1
        best_reason = ""
        for cand in candidates:
            b64 = base64.b64encode(cand.read_bytes()).decode("ascii")
            prompt = (
                f"Inspect this Pawn Stars TV frame. Does it clearly show {desc}?\n"
                "Rate ONLY as a high-quality reference portrait for AI video/talking-head generation:\n"
                "- match MUST be FALSE if the person is someone else (customer, expert, bystander), an item closeup, "
                "a trivia card, or far away in a doorway.\n"
                "- Give score 9-10 ONLY if the target cast member is sharply focused in the foreground (medium closeup "
                "or 3/4 counter shot), face clearly visible and well-lit, NO lens flare, NO motion blur, NO bright doorway glare.\n"
                "- Give score 5-7 if it's the right person but wide/blurry/dark/partially turned away.\n"
                'Return ONLY JSON: {"match": true/false, "sharp_foreground": true/false, "score": 0-10, "reason": "short 8-word reason"}'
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
                "temperature": 0.1,
                "max_tokens": 400,
                "reasoning_effort": "none",
            }
            try:
                resp = requests.post(f"{settings.llm_url}/chat/completions", headers=headers, json=payload, timeout=60)
                resp.raise_for_status()
                raw = re.sub(r"<think>.*?</think>", "", resp.json()["choices"][0]["message"].get("content") or "", flags=re.DOTALL)
                s, e = raw.find("{"), raw.rfind("}")
                parsed = json.loads(raw[s : e + 1])
                score = int(parsed.get("score", 0))
                sharp = bool(parsed.get("sharp_foreground", False))
                reason = str(parsed.get("reason", ""))
                if parsed.get("match") and score > best_score:
                    best_score = score
                    best_path = cand
                    best_reason = reason
                    if best_score >= 9 and sharp:
                        break
            except Exception as exc:
                log.warning("VLM ref check failed for %s: %s", cand.name, exc)

        canonical = stills_dir / f"{sp}.jpg"
        if best_path and best_score >= 7:
            canonical.write_bytes(best_path.read_bytes())
            chosen[sp] = str(canonical)
            log.info(
                "Verified best portrait for %s (score=%d, %s): %s -> %s",
                sp,
                best_score,
                best_reason,
                best_path.name,
                canonical,
            )
        else:
            # Remove any stale unverified portrait so rejected candidates are never used for rendering
            canonical.unlink(missing_ok=True)
            log.warning("No crisp >=7 portrait found for %s (best=%d: %s); removed unverified %s", sp, best_score, best_reason, canonical)
    return chosen
