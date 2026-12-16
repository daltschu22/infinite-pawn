"""Batched episode renderer: Show Bible -> Episode refs -> Shot keyframes -> Synchronized talking videos."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .backends import cast_refinement_enabled
from .backends.base import MediaBackend
from .backends.comfyui import ComfyUIBackend
from .backends.spark_studio import SparkStudioBackend
from .compositor import probe_duration
from .config import Settings, nearest_valid_frames
from .db import Store
from .media_checks import check_media, file_hash
from .media_library import write_metadata
from .models import EpisodeScript, ShotSpec
from .negotiation import spoken_dialogue
from .shot_timing import frames_for_dialogue_ref2va, uses_ref2va
from .spark_mode import SparkModeClient
from .speech_check import CHECK_VERSION, SpeechMismatch, check_installation, malformed_price, verify_speech


log = logging.getLogger(__name__)


def _fingerprint(*inputs: Any) -> str:
    return hashlib.sha256(json.dumps(inputs, default=file_hash, sort_keys=True).encode()).hexdigest()


def _matches(path: Path, signature: str) -> bool:
    try:
        record = json.loads(path.with_suffix(".inputs.json").read_text())
        return record["inputs"] == signature and record["output"] == file_hash(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _record(path: Path, signature: str, **metadata: Any) -> None:
    write_metadata(path.with_suffix(".inputs.json"), {"inputs": signature, "output": file_hash(path), **metadata})


def reusable_clip(path: Path, width: int, height: int, frames: int, mode: str) -> bool:
    """Check the actual saved packets before skipping GPU work on resume."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-count_packets", "-show_entries",
             "stream=codec_type,width,height,duration,nb_frames,nb_read_packets", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        tracks = {s["codec_type"]: s for s in json.loads(result.stdout)["streams"]}
        video, audio = tracks["video"], tracks["audio"]
        packets = int(video["nb_read_packets"])
        if result.stderr or packets != int(video["nb_frames"]) or int(audio["nb_read_packets"]) != int(audio["nb_frames"]):
            return False
        if mode == "ltx25":
            frames = 1 + 8 * math.ceil((frames - 1) / 8)
        grid = 32 if mode == "ltx25" else 16 if mode.startswith("infinitetalk") else 1
        if grid > 1:
            width, height = (max(256, v // grid * grid) for v in (width, height))
        if (video["width"], video["height"]) != (width, height):
            return False
        # InfiniteTalk's driving audio determines the actual length up to the requested cap.
        if mode.startswith("infinitetalk"):
            if not 1 <= packets <= max(frames, 125) + 4:
                return False
        elif abs(packets - frames) > 1:
            return False
        fps = 25 if mode.startswith("infinitetalk") else 24
        return (abs(float(video["duration"]) - packets / fps) < 0.15
                and float(audio["duration"]) > 0
                and abs(float(audio["duration"]) - float(video["duration"])) < (1.7 if grid > 1 else 0.8))
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return False


def frames_for_audio_duration(audio_s: float, *, min_frames: int = 90, max_frames: int = 362) -> int:
    """Compute a valid 17n+5 frame count that is NEVER shorter than the spoken audio take (+0.55s room)."""
    wanted = max(min_frames, min(max_frames, math.ceil((max(0.5, audio_s) + 0.55) * 24.0)))
    frames = nearest_valid_frames(wanted)
    while frames < wanted and frames + 17 <= max_frames:
        frames += 17
    return min(max_frames, frames)


def _guest_group(appearance: str, voice: str) -> str | None:
    # Match whole words so "female" never also matches "male".
    for description in (voice, appearance):
        for group, words in (("female", r"female|woman|lady|she|herself|alto|soprano"),
                             ("male", r"male|man|guy|he|himself|baritone|tenor")):
            if re.search(rf"\b(?:{words})\b", description, re.IGNORECASE):
                return group
    return None


def cast_guest_voices(script: EpisodeScript, bible: dict, store: Store) -> dict[str, tuple[Path, str]]:
    bank = Path(__file__).with_name("bible") / "guest_voices"
    catalog = json.loads((bank / "voices.json").read_text(encoding="utf-8"))
    experts = bible.get("returning_experts", {})
    regulars = {name: expert["voice_ref"] for name, expert in experts.items() if expert.get("voice_ref")}
    if len(set(regulars.values())) != len(regulars) or not set(regulars.values()) <= catalog.keys():
        raise ValueError("Returning appraisers must have distinct voice_ref entries from the guest catalog")
    for name in sorted(experts.keys() - regulars.keys()):
        expert = experts[name]
        group = _guest_group(expert.get("appearance", ""), expert.get("voice", ""))
        choices = [key for key, ref in catalog.items()
                   if key not in regulars.values() and (group is None or ref["group"] == group)]
        if not choices:
            raise ValueError(f"No matching voice available for returning appraiser {name}")
        regulars[name] = max(choices, key=lambda key: _stable_seed(f"regular:{name}:{key}"))
    roles = {shot.speaker for shot in script.shots}
    pools = {}
    for role, appearance, voice in (("expert", script.expert_visual_prompt, script.expert_voice),
                                    ("customer", script.customer_visual_prompt, script.customer_voice)):
        if role not in roles:
            continue
        if role == "expert" and script.expert_name in regulars:
            pools[role] = [regulars[script.expert_name]]
        else:
            group = _guest_group(appearance, voice)
            pools[role] = [key for key, ref in catalog.items() if key not in regulars.values()
                           and (group is None or ref["group"] == group)]
    refs = {}
    for role, key in store.guest_voices(script.episode_id, pools).items():
        path = bank / f"{key}.flac"
        if not path.is_file():
            raise FileNotFoundError(f"Missing guest voice reference for {role}: {path}")
        refs[role] = (path, catalog[key]["transcript"])
        log.info("[%s] Cast %s voice %s", script.episode_id, role, key)
    return refs


def _stable_seed(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_000_000_000


def build_video_prompt(
    shot: ShotSpec,
    script: EpisodeScript,
    bible: dict[str, Any],
    *,
    lora_trigger: str = "",
    has_ref_audio: bool = False,
    ref_image_count: int = 0,
    is_two_shot: bool = False,
) -> str:
    """Build a crisp audio-visual talking prompt for a single broadcast reality-TV shot."""
    background = (
        "Background shoppers move slowly at the distant cases."
        if shot.set_name == "counter_wide" else ""
    )

    dialogue_clean = shot.dialogue.replace('"', "'").strip()
    trigger_prefix = f"{lora_trigger}, " if lora_trigger else ""

    if shot.set_name == "counter_wide":
        if is_two_shot:
            if shot.speaker == "expert":
                gaze = (
                    "Inside Gold & Silver Pawn Shop two-shot: the expert on the right inspects the item on the glass "
                    "counter and speaks to the bald pawn shop owner on the left; ONLY the expert on the right speaks "
                    "while the pawn shop owner listens silently and nods."
                )
            elif shot.speaker == "customer":
                gaze = (
                    "Inside Gold & Silver Pawn Shop counter shot: the customer on the right speaks across the glass "
                    "counter; ONLY the customer speaks."
                )
            else:
                gaze = (
                    "Inside Gold & Silver Pawn Shop two-shot: the shop staff member on the left behind the glass "
                    "counter speaks across to the customer on the right; ONLY the person on the left speaks "
                    "while the customer on the right listens and reacts silently without speaking."
                )
        else:
            gaze = "Facing the listener across the glass counter, eyes off camera."
    elif shot.set_name == "confessional":
        gaze = "Seated/standing in a tight confessional interview, looking slightly 15 degrees off-camera toward an unseen producer."
    else:
        gaze = "Standing outdoors in bright Las Vegas sunlight outside the pawn shop parking lot, talking to an off-camera field producer slightly to the side of the lens."

    ref_prefix = ""
    if ref_image_count == 1:
        ref_prefix = "Using <Picture 1> as the exact scene, people, item on the counter, and setting, "
    elif ref_image_count >= 2:
        ref_prefix = "Using <Picture 1> as the exact person and setting and <Picture 2> as the exact item on the glass counter, "

    voice_clause = (
        f"speaks in the exact voice of <Audio 1>, a {shot.voice_description}"
        if has_ref_audio
        else f"speaks clearly in a {shot.voice_description}"
    )

    motion = (
        "Steady documentary camera, consistent framing, crisp short exposure. "
        "Natural blinks and small changes of expression. "
    )
    if shot.set_name == "counter_wide":
        # Don't turn a glance into a reach, or tell an actor to keep still while pointing.
        gesture = re.search(
            r"\b(?:gestur|point|indicat|reach|tap|touch|wav|trac)\w*\b"
            r"|\b(?:rais|lift|open|show|turn)\w*\b.*\b(?:hands?|palms?|fingers?|thumbs?|arms?)\b",
            shot.action, re.IGNORECASE,
        )
        if gesture:
            motion += "One slow, small gesture close to the counter. Hands settle between movements. "
        else:
            motion += (
                "The people hold their starting poses, hands resting on the glass throughout the conversation. "
                "All the expression is in their faces and eyes. "
            )
    if has_ref_audio and frames_for_dialogue_ref2va(dialogue_clean) < 90:
        return (
            f"{trigger_prefix}{ref_prefix}{shot.camera}. {gaze} {shot.action} "
            f'{shot.speaker_display} speaks in the voice of <Audio 1> and says only: "{dialogue_clean}" '
            "One brief, clear utterance, then lips closed in silence. Dry close microphone. "
            f"Natural synchronized lip movement. {motion}"
        )

    return (
        f"{trigger_prefix}{ref_prefix}"
        f"Candid 2010s History Channel cable reality TV broadcast footage. {motion}"
        f"{shot.camera}. {gaze} {shot.action} "
        f"{shot.speaker_display} {voice_clause}, immediately saying with zero preamble or mumbling: \"{dialogue_clean}\" "
        f"Smooth natural conversational speech pace with no word repetitions, no nervous giggles, and no static. "
        f"Natural lip movement matching every word ONLY on the active speaker, realistic blinks. "
        "Isolated, close lavalier microphone on the speaker. Dry centered dialogue, clear consonants and "
        "natural changes in volume. Quiet background, no music or other voices. "
        f"{background}"
    )


def _retake_prompt(shot: ShotSpec, *, two_shot: bool, images: int, voice: bool, concise: bool,
                   pronunciation: str) -> str:
    """Keep names, acting notes and scene descriptions out of the retake's spoken context."""
    speaker = "The speaker"
    if two_shot:
        side = "right" if shot.speaker in ("customer", "expert") else "left"
        speaker = f"The person on the {side}"
    scene = "<Picture 1>. " if images else f"{shot.camera}. "
    if images > 1:
        scene += "The item in <Picture 2> rests on the counter. "
    sound = "in the voice of <Audio 1>" if voice else "in a clear conversational voice"
    line = spoken_dialogue(pronunciation or shot.dialogue).replace('"', "'").strip()
    if concise:
        return (f'{scene}{speaker} says only {sound}: "{line}" '
                "One clear utterance, then silence. Everyone else listens silently. Steady camera.")
    return (f'{scene}{speaker} immediately says {sound}: "{line}" '
            "Single uninterrupted line of natural speech. Dry close microphone. "
            "Only the speaker moves their lips. Steady camera, relaxed hands, subtle expression.")


class EpisodeRenderer:
    """Renders Show Bible assets and full episodes, batching all images before all videos to avoid VRAM reloads."""

    def __init__(
        self,
        settings: Settings,
        bible: dict[str, Any],
        backend: MediaBackend,
        *,
        store: Store | None = None,
        comfy_backend: ComfyUIBackend | None = None,
        spark_mode: SparkModeClient | None = None,
    ):
        self.settings = settings
        self.bible = bible
        self.backend = backend
        self.store = store
        self.comfy_backend = comfy_backend
        self.spark_mode = spark_mode

    def ensure_show_bible(self, force: bool = False) -> dict[str, Path]:
        """Generate persistent reusable set plates and cast reference portraits once."""
        self.settings.ensure_dirs()
        assets: dict[str, Path] = {}
        w, h = self.settings.video_width, self.settings.video_height

        for set_key, set_cfg in self.bible["sets"].items():
            out = self.settings.bible_assets_dir / "sets" / f"{set_key}.png"
            assets[f"set:{set_key}"] = out
            if force or not out.is_file():
                log.info("Generating Show Bible set: %s -> %s", set_key, out)
                self.backend.generate_image(
                    set_cfg["prompt"],
                    out,
                    width=w,
                    height=h,
                    seed=_stable_seed(f"bible:set:{set_key}"),
                )

        for cast_key, cast_cfg in self.bible["cast"].items():
            out = self.settings.bible_assets_dir / "cast" / f"{cast_key}.png"
            assets[f"cast:{cast_key}"] = out
            if force or not out.is_file():
                log.info("Generating Show Bible cast portrait: %s -> %s", cast_key, out)
                self.backend.generate_image(
                    cast_cfg["portrait_prompt"],
                    out,
                    width=w,
                    height=h,
                    seed=_stable_seed(f"bible:cast:{cast_key}"),
                )
        return assets

    def render_episode_assets(
        self,
        script: EpisodeScript,
        *,
        skip_existing: bool = True,
        episode_dir: Path | None = None,
        repair_shot: int | None = None,
    ) -> tuple[Path, list[Path]]:
        """Render voices (Drama 3), images (FLUX3-K/Qwen), and talking video+audio clips (Ref2VA/FastH3), batched by model.

        With repair_shot, stage only that Ref2VA shot for a later full resume.
        Returns (episode_dir, list_of_shot_mp4_paths).
        """
        # Only generate Show Bible fallback sets/cast plates if we actually need them (skip in pure ref/stills mode when stills exist)
        use_comfy_video = self.settings.video_mode in ("infinitetalk", "infinitetalk_multi", "ltx25")
        use_ref2va = uses_ref2va(self.settings)
        if repair_shot is not None and (not use_ref2va or not any(
                s.index == repair_shot and s.dialogue.strip() for s in script.shots)):
            raise ValueError("Repair requires a Ref2VA dialogue shot")
        if use_ref2va:
            check_installation(self.settings.data_dir)
        uses_external_voice = use_ref2va or use_comfy_video
        real_plates_dir = self.settings.bible_assets_dir / "real_plates"
        has_real_plates = (
            (real_plates_dir / "counter_two_shot.jpg").is_file()
            and (real_plates_dir / "confessional_backroom.jpg").is_file()
            and (real_plates_dir / "parking_lot_sign.jpg").is_file()
        )
        # Compose real-set multi-ref keyframes whenever real Pawn Stars plates exist (prevents mismatched stills/empty AI malls!)
        skip_keyframe_edit = (use_ref2va or use_comfy_video) and not has_real_plates
        stills_dir = self.settings.bible_assets_dir / "stills"
        cast_aliases = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}
        cast_in_episode = {ref for shot in script.shots for ref in shot.cast_refs if ref in self.bible["cast"]}
        has_cast_stills = all((stills_dir / f"{cast_aliases.get(ref, ref)}.jpg").is_file() for ref in cast_in_episode)
        bible_assets = {} if (use_ref2va or use_comfy_video) and has_cast_stills else self.ensure_show_bible(force=False)
        ep_dir = episode_dir or self.settings.episodes_dir / script.episode_id
        refs_dir = ep_dir / "refs"
        kf_dir = ep_dir / "keyframes"
        voices_out_dir = ep_dir / "voices"
        clips_dir = ep_dir / "clips"
        for d in (refs_dir, kf_dir, voices_out_dir, clips_dir):
            d.mkdir(parents=True, exist_ok=True)

        w, h = self.settings.video_width, self.settings.video_height
        style = self.bible["show"]["visual_style"]
        voices_dir = self.settings.bible_assets_dir / "voices"
        returning_guest = script.expert_name in self.bible.get("returning_experts", {})
        expert_identity = f"regular:{script.expert_name}" if returning_guest else script.episode_id

        # --- PHASE 0: VOICE REFS (SINGLE-HOP FOR REF2VA vs BATCH DRAMA 3 FOR INFINITETALK/LTX-2.5) ---
        # MiniMax H3 Ref2VA clones voice timbre directly from <Audio 1> while generating speech from text.
        # Feeding our Demucs-isolated single-hop reference WAVs avoids double-generation loss (Real -> Drama 3 -> Ref2VA)
        # AND eliminates excess padding dead air that causes Ref2VA word-stutter repeats!
        # For audio-driven lip-sync engines (InfiniteTalk / LTX-2.5), Drama 3 synthesizes exact spoken takes.
        shot_voice_wavs: dict[int, Path] = {}
        shot_frame_counts: dict[int, int] = {s.index: s.frames for s in script.shots}
        use_drama = (use_comfy_video and self.settings.voice_engine == "drama3"
                     and isinstance(self.backend, SparkStudioBackend))
        guest_refs = {}
        if use_ref2va or use_drama:
            guest_refs = cast_guest_voices(script, self.bible, self.store or Store(self.settings.db_path))
        voice_refs = dict(guest_refs)
        for role in {shot.speaker for shot in script.shots} - guest_refs.keys():
            path = voices_dir / f"{role}.wav"
            if not path.is_file():
                path = voices_dir / f"{cast_aliases.get(role, role)}.wav"
            if path.is_file():
                transcript = path.with_suffix(".txt")
                voice_refs[role] = (path, transcript.read_text().strip() if transcript.is_file() else "")

        if use_ref2va:
            for shot in script.shots:
                shot_frame_counts[shot.index] = frames_for_dialogue_ref2va(shot.dialogue)
                if shot.speaker in voice_refs:
                    shot_voice_wavs[shot.index] = voice_refs[shot.speaker][0]
        elif use_drama:
            drama_takes: list[dict[str, Any]] = []
            take_shot_indices: list[int] = []
            voice_keys: dict[int, str] = {}
            for shot in script.shots:
                guest = guest_refs.get(shot.speaker)
                suffix = f"_{guest[0].stem}" if guest else ""
                wav_out = voices_out_dir / f"shot_{shot.index:02d}_{shot.speaker}{suffix}.wav"
                voice_keys[shot.index] = _fingerprint(shot.dialogue, voice_refs.get(shot.speaker), self.settings.voice_engine)
                if skip_existing and _matches(wav_out, voice_keys[shot.index]) and wav_out.stat().st_size > 8_000:
                    shot_voice_wavs[shot.index] = wav_out
                    existing_dur = probe_duration(wav_out)
                    if existing_dur > 0.5:
                        shot_frame_counts[shot.index] = frames_for_audio_duration(existing_dur)
                    continue
                ref_wav, ref_text = voice_refs.get(shot.speaker, (None, ""))
                drama_takes.append(
                    {
                        "text": shot.dialogue,
                        "output_path": wav_out,
                        "seed": _stable_seed(f"{script.episode_id}:voice:{shot.index}"),
                        "speaker_key": shot.speaker,
                        "ref_audio": ref_wav,
                        "ref_text": ref_text,
                    }
                )
                take_shot_indices.append(shot.index)

            if drama_takes:
                log.info("[%s] Synthesizing %d character voice takes via Fish Audio Drama 3", script.episode_id, len(drama_takes))
                results = self.backend.synthesize_voices_batch(drama_takes)
                for s_idx, res in zip(take_shot_indices, results):
                    shot_voice_wavs[s_idx] = res["output_path"]
                    _record(Path(res["output_path"]), voice_keys[s_idx])
                    # Fit clip length cleanly to full spoken take duration (never truncating >8s takes!)
                    shot_frame_counts[s_idx] = frames_for_audio_duration(res["audio_s"])

        # --- PHASE 1: ALL IMAGES WHILE FLUX3-K / QWEN-IMAGE IS WARM IN VRAM ---
        item_ref = refs_dir / "item.png"
        customer_ref = refs_dir / "customer.png"
        expert_ref = refs_dir / "expert.png"

        image_settings = (self.settings.image_model, w, h, style, script.episode_id)
        item_key = _fingerprint(image_settings, script.item_visual_prompt)
        customer_key = _fingerprint(image_settings, script.customer_visual_prompt)
        expert_key = _fingerprint(image_settings, expert_identity, script.expert_visual_prompt, script.expert_credential)
        if not (skip_existing and _matches(item_ref, item_key)):
            log.info("[%s] Generating episode item reference", script.episode_id)
            self.backend.generate_image(
                f"{script.item_visual_prompt} Resting centered on a black velvet appraisal mat, studio clarity, {style}",
                item_ref,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:item"),
            )
            _record(item_ref, item_key)

        if not (skip_existing and _matches(customer_ref, customer_key)):
            log.info("[%s] Generating customer portrait: %s", script.episode_id, script.customer_name)
            self.backend.generate_image(
                f"{script.customer_visual_prompt} Medium close-up portrait inside a Las Vegas pawn shop. {style}",
                customer_ref,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:customer"),
            )
            _record(customer_ref, customer_key)

        uses_expert = any("expert" in s.cast_refs for s in script.shots)
        if uses_expert and not (skip_existing and _matches(expert_ref, expert_key)):
            cached_ref = self.settings.bible_assets_dir / "experts" / f"{_stable_seed(expert_identity)}.png"
            if returning_guest and cached_ref.is_file():
                shutil.copyfile(cached_ref, expert_ref)
            else:
                log.info("[%s] Generating expert portrait: %s", script.episode_id, script.expert_name)
                self.backend.generate_image(
                    f"{script.expert_visual_prompt or script.expert_credential} Medium close-up portrait inside a Las Vegas pawn shop. {style}",
                    expert_ref, width=w, height=h, seed=_stable_seed(f"{expert_identity}:expert"),
                )
                if returning_guest:
                    cached_ref.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=cached_ref.parent) as tmp:
                        portrait = Path(tmp) / "portrait.png"
                        shutil.copyfile(expert_ref, portrait)
                        portrait.replace(cached_ref)

            _record(expert_ref, expert_key)

        role_image_map: dict[str, Path] = {"customer": customer_ref}
        for key in self.bible["cast"]:
            still = stills_dir / f"{cast_aliases.get(key, key)}.jpg"
            role_image_map[key] = still if still.is_file() else bible_assets.get(f"cast:{key}", still)
        if uses_expert and expert_ref.is_file():
            role_image_map["expert"] = expert_ref

        keyframes: list[Path] = []
        shot_is_two_shot: dict[int, bool] = {}
        reused_keyframes: dict[tuple[str, str], Path] = {}
        caller = next((s.speaker for s in script.shots if s.beat == "call_buddy"), None)
        for shot in script.shots:
            kf_path = kf_dir / f"shot_{shot.index:02d}_{shot.beat}.png"
            keyframes.append(kf_path)
            if skip_keyframe_edit:
                continue

            # Solo regular-cast confessionals use their authentic verified History-Channel confessional stills directly!
            if has_real_plates and shot.set_name == "confessional" and shot.speaker in self.bible["cast"]:
                cast_still = role_image_map.get(shot.speaker)
                if cast_still and cast_still.is_file():
                    keyframes[-1] = cast_still
                    continue

            plate_kind = shot.set_name if shot.set_name in ("confessional", "parking_lot") else "counter"
            reuse_key = (plate_kind, shot.speaker)
            if has_real_plates and plate_kind == "counter" and shot.speaker != "customer" and (shot.speaker != "expert" or caller == "brick"):
                shot_is_two_shot[shot.index] = True

            # Reuse already-composed real-set keyframe for the same (set, speaker) in this episode:
            # cuts 16-shot keyframe generation from ~8m to ~2.5m AND improves visual continuity across cutbacks!
            if has_real_plates and reuse_key in reused_keyframes and reused_keyframes[reuse_key].is_file():
                keyframes[-1] = reused_keyframes[reuse_key]
                log.info(
                    "[%s] Reusing composed keyframe %s for shot %d/%d (%s, speaker=%s)",
                    script.episode_id,
                    reused_keyframes[reuse_key].name,
                    shot.index,
                    len(script.shots),
                    shot.beat,
                    shot.speaker,
                )
                continue

            if has_real_plates:
                plate_two = real_plates_dir / "counter_two_shot.jpg"
                plate_cust = (
                    real_plates_dir / "counter_customer_busy.jpg"
                    if (real_plates_dir / "counter_customer_busy.jpg").is_file()
                    else real_plates_dir / "counter_customer_cu.jpg"
                )
                plate_conf = real_plates_dir / "confessional_backroom.jpg"
                plate_lot = real_plates_dir / "parking_lot_sign.jpg"

                person_ref = expert_ref if (shot.speaker == "expert" and expert_ref.is_file()) else customer_ref
                person_desc = script.expert_visual_prompt if shot.speaker == "expert" else script.customer_visual_prompt
                # The same counter still anchors several cuts. Stage a resting pose
                # here and leave each shot's specific action to the video prompt.
                counter_details = (
                    "Hands relaxed at the counter edge, clear of the item. Show the object's true scale. "
                    "CRITICAL BACKGROUND REALISM: Keep and include 4 to 6 casual Las Vegas tourists and random shoppers "
                    "in t-shirts and everyday clothes browsing the distant glass display cases and shop floor softly out "
                    "of focus in the background so the pawn shop looks lively and busy like real Pawn Stars (NEVER an empty closed store)."
                )
                tv_look = (
                    "Keep the EXACT flat 2010s History Channel cable reality TV ENG camcorder lighting, slight broadcast "
                    "grain, authentic skin texture, and unposed documentary look of image 1. Zero studio glamour lighting, "
                    "zero text overlays, zero chyrons or price graphics."
                )

                if shot.set_name == "confessional":
                    ref_list = [plate_conf, person_ref]
                    edit_prompt = (
                        f"Edit the real reality TV confessional interview from image 1: replace the seated person with "
                        f"the exact person from image 2 ({person_desc}) seated in the exact same position looking 15 degrees "
                        f"off-camera speaking naturally. Keep the EXACT dark blue-lit metal warehouse shelves out-of-focus "
                        f"backroom background of image 1. {tv_look}"
                    )
                elif shot.set_name == "parking_lot":
                    ref_list = [plate_lot, person_ref]
                    prop_note = (
                        "holding a small folded stack of US dollar bills in their hands, smiling proudly"
                        if script.deal_closed
                        else f"holding their {script.item_name} tucked under their arm with a wry expression"
                    )
                    if not script.deal_closed and item_ref.is_file():
                        ref_list.append(item_ref)
                        prop_note = f"holding the exact {script.item_name} from image 3 with a wry expression"
                    edit_prompt = (
                        f"Edit the real daytime Las Vegas parking lot interview from image 1: replace the foreground man "
                        f"with the exact person from image 2 ({person_desc}) standing outdoors in bright harsh Vegas sunlight "
                        f"{prop_note}, looking slightly off-camera. Keep the EXACT white stucco building with the red "
                        f"PAWN SHOP OPEN 24 HRS sign, palm trees, and parked cars of image 1. {tv_look}"
                    )
                elif shot.speaker == "customer" or (shot.speaker == "expert" and caller != "brick"):
                    ref_list = [plate_cust, person_ref, item_ref]
                    edit_prompt = (
                        f"Edit the real Gold & Silver Pawn Shop counter shot from image 1: replace the foreground "
                        f"person(s) at the counter with ONLY the exact {shot.speaker} from image 2 ({person_desc}) "
                        f"standing at the glass display counter looking 3/4 across toward the pawn shop staff off-camera, and "
                        f"place the exact item from image 3 ({script.item_name}) sitting naturally on the glass display "
                        f"counter right in front of them. {counter_details} {tv_look}"
                    )
                elif shot.speaker == "brick":
                    shot_is_two_shot[shot.index] = True
                    ref_list = [plate_two, customer_ref, item_ref]
                    edit_prompt = (
                        f"Edit the real Pawn Stars counter two-shot from image 1: keep the bald man in the black Gold & Silver "
                        f"polo shirt on the left behind the glass counter IDENTICAL, replace the foreground customer(s) on the "
                        f"right side of the counter with the exact customer from image 2 ({script.customer_visual_prompt}) "
                        f"standing across from him, and replace the small items on the glass counter with the exact "
                        f"{script.item_name} from image 3 resting naturally on the glass counter directly between them. "
                        f"{counter_details} {tv_look}"
                    )
                elif shot.speaker == "expert" and expert_ref.is_file():
                    shot_is_two_shot[shot.index] = True
                    ref_list = [plate_two, expert_ref, item_ref]
                    edit_prompt = (
                        f"Edit the real Pawn Stars counter two-shot from image 1: keep the bald man in the black Gold & Silver "
                        f"polo shirt on the left behind the glass counter IDENTICAL, replace the foreground people on the "
                        f"right side of the counter with the exact appraisal expert from image 2 ({script.expert_visual_prompt}) "
                        f"leaning in to inspect the exact {script.item_name} from image 3 resting naturally on the glass counter "
                        f"directly between them. {counter_details} {tv_look}"
                    )
                else:
                    # Chumlee (chumbo) or Old Man (pops) behind the real Gold & Silver counter with customer + item!
                    shot_is_two_shot[shot.index] = True
                    cast_ref = role_image_map.get(shot.speaker, stills_dir / "chumlee.jpg")
                    cast_desc = self.bible["cast"][shot.speaker]["appearance"].strip()
                    ref_list = [plate_two, cast_ref, customer_ref, item_ref]
                    edit_prompt = (
                        f"Edit the real Pawn Stars counter two-shot from image 1: replace the bald man on the left behind the "
                        f"glass counter with {cast_desc} from image 2 standing behind the glass counter, replace the foreground "
                        f"customer(s) on the right with the exact customer from image 3 ({script.customer_visual_prompt}), and "
                        f"replace the small items on the glass counter with the exact {script.item_name} from image 4 resting "
                        f"naturally on the glass counter directly between them. "
                        f"{counter_details} {tv_look}"
                    )

                log.info(
                    "[%s] Composing real-set keyframe %d/%d (%s, speaker=%s) with %d refs",
                    script.episode_id,
                    shot.index,
                    len(script.shots),
                    shot.beat,
                    shot.speaker,
                    len(ref_list),
                )
                image_key = _fingerprint(image_settings, edit_prompt, ref_list, shot.index)
                if skip_existing and _matches(kf_path, image_key):
                    reused_keyframes[reuse_key] = kf_path
                    continue
                self.backend.edit_image(
                    ref_list,
                    edit_prompt,
                    kf_path,
                    width=w,
                    height=h,
                    seed=_stable_seed(f"{script.episode_id}:kf:{shot.index}"),
                )
                _record(kf_path, image_key)
                reused_keyframes[reuse_key] = kf_path
                continue

            set_img = bible_assets.get(f"set:{shot.set_name}", bible_assets["set:counter_wide"])
            ref_list = [set_img]
            for role_key in shot.cast_refs:
                if role_key in role_image_map:
                    ref_list.append(role_image_map[role_key])
            if shot.include_item:
                ref_list.append(item_ref)

            log.info("[%s] Composing keyframe %d/%d (%s) with %d refs", script.episode_id, shot.index, len(script.shots), shot.beat, len(ref_list))
            image_key = _fingerprint(image_settings, shot.keyframe_prompt, ref_list, shot.index)
            if skip_existing and _matches(kf_path, image_key):
                continue
            self.backend.edit_image(
                ref_list,
                shot.keyframe_prompt,
                kf_path,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:kf:{shot.index}"),
            )

            _record(kf_path, image_key)

        # --- PHASE 2: ALL VIDEO+AUDIO CLIPS WHILE VIDEO MODEL IS WARM IN VRAM ---
        video_backend: MediaBackend = self.backend
        if use_comfy_video:
            if self.spark_mode and self.spark_mode.configured and self.settings.spark_auto_switch:
                log.info("[%s] Switching Spark to ComfyUI mode for %s batch rendering", script.episode_id, self.settings.video_mode)
                self.spark_mode.switch_to("comfy")
            video_backend = self.comfy_backend or ComfyUIBackend(self.settings)

        clip_paths: list[Path] = []
        cast_record = clips_dir / "guest-voices.json"
        recorded = json.loads(cast_record.read_text()) if cast_record.is_file() else {}
        rendered_ref2va_in_batch = repair_shot is not None
        for shot, kf_path in zip(script.shots, keyframes):
            if repair_shot is not None and shot.index != repair_shot:
                continue
            clip_path = clips_dir / f"shot_{shot.index:02d}_{shot.beat}.mp4"
            clip_paths.append(clip_path)
            frames = shot_frame_counts.get(shot.index, shot.frames)
            guest = guest_refs.get(shot.speaker)
            voice_id = guest[0].stem if guest else None

            # Prefer the exact Drama 3 synthesized spoken take as <Audio 1> / driving audio
            spoken_wav = shot_voice_wavs.get(shot.index)
            if not spoken_wav and shot.speaker in voice_refs:
                spoken_wav = voice_refs[shot.speaker][0]
            has_voice = uses_external_voice and spoken_wav is not None and spoken_wav.is_file()

            ref_imgs: list[Path] | None = None
            if has_real_plates and kf_path.is_file():
                ref_imgs = [kf_path]
            elif skip_keyframe_edit:
                ref_imgs = []
                # Prefer set-specific real cast still (e.g. rick_counter_wide.jpg vs rick_confessional.jpg) when available
                sp_alias = cast_aliases.get(shot.speaker, shot.speaker)
                set_still = stills_dir / f"{sp_alias}_{shot.set_name}.jpg"
                lead = set_still if set_still.is_file() else role_image_map.get(shot.speaker)
                if lead and lead.is_file():
                    ref_imgs.append(lead)
                if shot.include_item and item_ref.is_file() and use_ref2va:
                    ref_imgs.append(item_ref)
                if not ref_imgs and kf_path.is_file():
                    ref_imgs = [kf_path]

            vprompt = build_video_prompt(
                shot,
                script,
                self.bible,
                lora_trigger=self.settings.lora_trigger if use_ref2va else "",
                has_ref_audio=has_voice and use_ref2va,
                ref_image_count=len(ref_imgs) if (ref_imgs and use_ref2va) else 0,
                is_two_shot=shot_is_two_shot.get(shot.index, False),
            )
            gen_kwargs: dict[str, Any] = {
                "first_frame": (ref_imgs[0] if ref_imgs else kf_path) if use_comfy_video else (None if use_ref2va else kf_path),
                "ref_images": ref_imgs,
                "ref_audio": spoken_wav if has_voice else None,
                "width": w,
                "height": h,
                "frames": frames,
                "steps": self.settings.video_steps,
                "seed": _stable_seed(f"{script.episode_id}:vid:{shot.index}"),
            }
            # Only change the cache key for dialogue that actually gets the second pass.
            if cast_refinement_enabled(self.settings) and shot.dialogue.strip():
                if not isinstance(video_backend, SparkStudioBackend) or not has_voice or not ref_imgs:
                    raise ValueError(f"Shot {shot.index} lacks the backend or references required for refined dialogue")
                if shot.speaker in self.bible["cast"]:
                    if guest:
                        raise ValueError(f"Shot {shot.index} assigned a guest voice to a cast member")
                    gen_kwargs["refine_audio"] = True
            verify = use_ref2va and bool(shot.dialogue.strip())
            signature = _fingerprint(vprompt, gen_kwargs, self.settings.video_mode,
                                     self.settings.video_backend, self.settings.video_lora)
            if verify:
                signature = _fingerprint(signature, CHECK_VERSION, shot.dialogue)
            bad_price = False
            if skip_existing and _matches(clip_path, signature):
                saved = json.loads(clip_path.with_suffix(".inputs.json").read_text())
                bad_price = verify and malformed_price(shot.dialogue, saved.get("speech", ""))
                length = saved.get("frames", frames)
                if (not bad_price and isinstance(length, int) and 0 < length <= frames
                        and reusable_clip(clip_path, w, h, length, self.settings.video_mode)):
                    continue
            attempts = 3 if verify else 1
            # A retry from Studio must not replay a known bad deterministic take.
            rejected = clip_path.with_suffix(".retry.json")
            previous = {}
            if verify and skip_existing and rejected.is_file():
                previous = json.loads(rejected.read_text())
            retry = bad_price or previous.get("inputs") == signature
            extra_speech = retry and previous.get("extra_speech", False)
            pronunciation = ""
            for attempt in range(1, attempts + 1):
                prompt = vprompt
                take_frames = frames
                if retry or attempt > 1 or repair_shot is not None:
                    # A new seed alone can reproduce the same mispronunciation or
                    # spoken stage directions. Keep the image, identity and adapter.
                    gen_kwargs["seed"] = secrets.randbelow(2_000_000_000)
                    prompt = _retake_prompt(
                        shot, two_shot=shot_is_two_shot.get(shot.index, False),
                        images=len(ref_imgs or []), voice=has_voice, concise=attempt == attempts,
                        pronunciation=pronunciation,
                    )
                    if extra_speech and frames >= 73:
                        take_frames -= 17
                    gen_kwargs["frames"] = take_frames
                if isinstance(video_backend, SparkStudioBackend) and use_ref2va:
                    gen_kwargs["keep_server_warm"] = rendered_ref2va_in_batch
                log.info(
                    "[%s] Rendering video+audio %d/%d (%s, mode=%s, %df): %s",
                    script.episode_id, shot.index, len(script.shots), shot.beat,
                    self.settings.video_mode, take_frames, shot.dialogue,
                )
                # Never expose a rejected or partially downloaded take to the compositor.
                with tempfile.TemporaryDirectory(dir=clips_dir) as stage:
                    candidate = Path(stage) / clip_path.name
                    video_backend.generate_video(prompt, candidate, **gen_kwargs)
                    rendered_ref2va_in_batch = use_ref2va
                    if not reusable_clip(candidate, w, h, take_frames, self.settings.video_mode):
                        raise ValueError(f"{clip_path.name}: frame count, dimensions or A/V packets failed validation")
                    metadata = {}
                    if verify:
                        try:
                            report = verify_speech(self.settings.data_dir, candidate, shot.dialogue)
                        except SpeechMismatch as exc:
                            extra_speech = exc.extra_speech
                            pronunciation = exc.pronunciation
                            write_metadata(rejected, dict(inputs=signature, extra_speech=extra_speech))
                            log.warning("[%s] Shot %d take %d/%d rejected: %s",
                                        script.episode_id, shot.index, attempt, attempts, exc)
                            if attempt == attempts:
                                raise SpeechMismatch(f"{clip_path.name}: {attempts} failed takes. {exc}") from exc
                            continue
                        length = report.get("frames", take_frames)
                        if length != take_frames and not reusable_clip(candidate, w, h, length, self.settings.video_mode):
                            raise ValueError(f"Invalid verified cut for {clip_path.name}")
                        metadata = dict(frames=length, seed=gen_kwargs["seed"], speech=report["heard"],
                                        verifier=CHECK_VERSION)
                        if prompt != vprompt:
                            metadata.update(retake_prompt=prompt, generated_frames=take_frames)
                        log.info("[%s] Shot %d passed speech check on take %d (%df): %s",
                                 script.episode_id, shot.index, attempt, length, report["heard"])
                    check_media(candidate)
                    candidate.replace(clip_path)
                    _record(clip_path, signature, **metadata)
                    rejected.unlink(missing_ok=True)
                    break
            if guest:
                recorded[clip_path.name] = voice_id
                write_metadata(cast_record, recorded)

        return ep_dir, clip_paths
