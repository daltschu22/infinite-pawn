"""Batched episode renderer: Show Bible -> Episode refs -> Shot keyframes -> Synchronized talking videos."""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any

from .backends.base import MediaBackend
from .backends.comfyui import ComfyUIBackend
from .backends.spark_studio import SparkStudioBackend
from .compositor import probe_duration
from .config import Settings, nearest_valid_frames
from .models import EpisodeScript, ShotSpec
from .spark_mode import SparkModeClient


log = logging.getLogger(__name__)


def frames_for_audio_duration(audio_s: float, *, min_frames: int = 90, max_frames: int = 362) -> int:
    """Compute a valid 17n+5 frame count that is NEVER shorter than the spoken audio take (+0.55s room)."""
    wanted = max(min_frames, min(max_frames, math.ceil((max(0.5, audio_s) + 0.55) * 24.0)))
    frames = nearest_valid_frames(wanted)
    while frames < wanted and frames + 17 <= max_frames:
        frames += 17
    return min(max_frames, frames)


def _pick_guest_voice(
    voices_dir: Path,
    episode_id: str,
    role: str,
    visual_prompt: str,
    voice_desc: str,
    display_name: str,
) -> tuple[Path | None, str]:
    """Select a clean gender-matched guest reference WAV from data/bible/voices/guests/ when available."""
    guests_dir = voices_dir / "guests"
    if not guests_dir.is_dir():
        return None, ""
    blob = f" {display_name} {visual_prompt} {voice_desc} ".lower()
    female_markers = (
        " woman", " female", " lady", " girl", " she ", " her ", " hers ", " alto", " soprano",
        " mezzo", " latina", " mother", " mom", " grandma", " sister", " aunt", " actress",
        " carmen", " maria", " linda", " sarah", " susan", " brenda", " diane", " elena", " jessica",
    )
    male_markers = (
        " man", " male", " guy", " dude", " he ", " him ", " his ", " baritone", " bass", " tenor",
        " beard", " mustache", " goatee", " father", " dad", " grandpa", " brother", " uncle",
    )
    f_score = sum(1 for m in female_markers if m in blob)
    m_score = sum(1 for m in male_markers if m in blob)
    prefix = "female" if f_score > m_score else "male"
    cands = sorted(guests_dir.glob(f"{prefix}_*.wav"))
    if not cands:
        cands = sorted(guests_dir.glob("*.wav"))
    if not cands:
        return None, ""
    chosen = cands[_stable_seed(f"{episode_id}:guest_voice:{role}") % len(cands)]
    txt_path = chosen.with_suffix(".txt")
    txt = txt_path.read_text(encoding="utf-8").strip() if txt_path.is_file() else ""
    return chosen, txt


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
) -> str:
    """Build a crisp FastH3 / MiniMax-H3 audio-visual talking prompt for a single 5-second broadcast shot."""
    ambient = {
        "counter_wide": "Natural indoor Las Vegas pawn shop room tone, faint distant customer murmur, no background music.",
        "confessional": "Clean indoor lapel-mic reality TV interview audio, quiet room acoustics, no background music.",
        "parking_lot": "Outdoor Las Vegas parking lot daytime ambience, faint distant street traffic and breeze, no music.",
    }.get(shot.set_name, "Clean reality TV documentary audio, no music.")

    dialogue_clean = shot.dialogue.replace('"', "'").strip()
    trigger_prefix = f"{lora_trigger}, " if lora_trigger else ""

    if shot.set_name == "counter_wide":
        gaze = "Looking across the glass counter toward the other person off-frame (NOT staring straight into the camera lens)."
    elif shot.set_name == "confessional":
        gaze = "Seated/standing in a tight confessional interview, looking slightly 15 degrees off-camera toward an unseen producer."
    else:
        gaze = "Standing outdoors in bright Las Vegas sunlight, talking to an off-camera field producer slightly to the side of the lens."

    ref_prefix = ""
    if ref_image_count == 1:
        ref_prefix = "Using <Picture 1> as the exact person and setting, "
    elif ref_image_count >= 2:
        ref_prefix = "Using <Picture 1> as the exact person and <Picture 2> as the exact item on the glass counter, "

    voice_clause = (
        f"speaks in the voice of <Audio 1>, a {shot.voice_description}"
        if has_ref_audio
        else f"speaks clearly in a {shot.voice_description}"
    )

    return (
        f"{trigger_prefix}{ref_prefix}"
        f"Candid 2010s cable reality TV broadcast footage, handheld 85mm ENG camera with soft shallow depth-of-field bokeh. "
        f"{shot.camera}. {gaze} {shot.action} "
        f"{shot.speaker_display} {voice_clause}, saying: \"{dialogue_clean}\" "
        f"Natural lip movement matching every word, realistic blinks, authentic casual posture. "
        f"{ambient}"
    )


class EpisodeRenderer:
    """Renders Show Bible assets and full episodes, batching all images before all videos to avoid VRAM reloads."""

    def __init__(
        self,
        settings: Settings,
        bible: dict[str, Any],
        backend: MediaBackend,
        *,
        comfy_backend: ComfyUIBackend | None = None,
        spark_mode: SparkModeClient | None = None,
    ):
        self.settings = settings
        self.bible = bible
        self.backend = backend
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
    ) -> tuple[Path, list[Path]]:
        """Render voices (Drama 3), images (FLUX3-K/Qwen), and talking video+audio clips (Ref2VA/FastH3), batched by model.

        Returns (episode_dir, list_of_shot_mp4_paths).
        """
        # Only generate Show Bible fallback sets/cast plates if we actually need them (skip in pure ref/stills mode when stills exist)
        use_comfy_video = self.settings.video_mode in ("infinitetalk", "infinitetalk_multi", "ltx25")
        use_ref2va = self.settings.video_mode in ("ref2va_turbo", "ref2va_full") or (
            self.settings.video_backend == "comfyui" and not use_comfy_video
        )
        uses_external_voice = use_ref2va or use_comfy_video
        skip_keyframe_edit = use_ref2va or use_comfy_video
        stills_dir = self.settings.bible_assets_dir / "stills"
        has_all_stills = all((stills_dir / f"{sp}.jpg").is_file() for sp in ("rick", "chumlee", "old_man"))
        bible_assets = {} if (skip_keyframe_edit and has_all_stills) else self.ensure_show_bible(force=False)
        ep_dir = self.settings.episodes_dir / script.episode_id
        refs_dir = ep_dir / "refs"
        kf_dir = ep_dir / "keyframes"
        voices_out_dir = ep_dir / "voices"
        clips_dir = ep_dir / "clips"
        for d in (refs_dir, kf_dir, voices_out_dir, clips_dir):
            d.mkdir(parents=True, exist_ok=True)

        w, h = self.settings.video_width, self.settings.video_height
        style = self.bible["show"]["visual_style"]
        voices_dir = self.settings.bible_assets_dir / "voices"

        # --- PHASE 0: BATCH VOICE ACTING WITH FISH AUDIO DRAMA 3 (SINGLE MODEL LOAD!) ---
        # Skip Drama 3 in native fasth3 mode where Ref2VA/audio-driven lip-sync is NOT used.
        shot_voice_wavs: dict[int, Path] = {}
        shot_frame_counts: dict[int, int] = {s.index: s.frames for s in script.shots}
        if uses_external_voice and self.settings.voice_engine == "drama3" and isinstance(self.backend, SparkStudioBackend):
            drama_takes: list[dict[str, Any]] = []
            take_shot_indices: list[int] = []
            for shot in script.shots:
                wav_out = voices_out_dir / f"shot_{shot.index:02d}_{shot.speaker}.wav"
                if skip_existing and wav_out.is_file() and wav_out.stat().st_size > 8_000:
                    shot_voice_wavs[shot.index] = wav_out
                    existing_dur = probe_duration(wav_out)
                    if existing_dur > 0.5:
                        shot_frame_counts[shot.index] = frames_for_audio_duration(existing_dur)
                    continue
                voice_alias = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}.get(shot.speaker, shot.speaker)
                ref_wav = voices_dir / f"{shot.speaker}.wav"
                ref_txt_path = voices_dir / f"{shot.speaker}.txt"
                if not ref_wav.is_file():
                    ref_wav = voices_dir / f"{voice_alias}.wav"
                    ref_txt_path = voices_dir / f"{voice_alias}.txt"
                ref_text = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else ""
                if not ref_wav.is_file() and shot.speaker in ("customer", "expert"):
                    vis = script.customer_visual_prompt if shot.speaker == "customer" else script.expert_visual_prompt
                    vdesc = script.customer_voice if shot.speaker == "customer" else script.expert_voice
                    dname = script.customer_name if shot.speaker == "customer" else script.expert_name
                    g_wav, g_txt = _pick_guest_voice(voices_dir, script.episode_id, shot.speaker, vis, vdesc, dname)
                    if g_wav is not None:
                        ref_wav, ref_text = g_wav, g_txt
                drama_takes.append(
                    {
                        "text": shot.dialogue,
                        "output_path": wav_out,
                        "seed": _stable_seed(f"{script.episode_id}:voice:{shot.index}"),
                        "speaker_key": shot.speaker,
                        "ref_audio": ref_wav if ref_wav.is_file() else None,
                        "ref_text": ref_text,
                    }
                )
                take_shot_indices.append(shot.index)

            if drama_takes:
                log.info("[%s] Synthesizing %d character voice takes via Fish Audio Drama 3", script.episode_id, len(drama_takes))
                results = self.backend.synthesize_voices_batch(drama_takes)
                for s_idx, res in zip(take_shot_indices, results):
                    shot_voice_wavs[s_idx] = res["output_path"]
                    # Fit clip length cleanly to full spoken take duration (never truncating >8s takes!)
                    shot_frame_counts[s_idx] = frames_for_audio_duration(res["audio_s"])

        # --- PHASE 1: ALL IMAGES WHILE FLUX3-K / QWEN-IMAGE IS WARM IN VRAM ---
        item_ref = refs_dir / "item.png"
        customer_ref = refs_dir / "customer.png"
        expert_ref = refs_dir / "expert.png"

        if not (skip_existing and item_ref.is_file()):
            log.info("[%s] Generating episode item reference", script.episode_id)
            self.backend.generate_image(
                f"{script.item_visual_prompt} Resting centered on a black velvet appraisal mat, studio clarity, {style}",
                item_ref,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:item"),
            )

        if not (skip_existing and customer_ref.is_file()):
            log.info("[%s] Generating customer portrait: %s", script.episode_id, script.customer_name)
            self.backend.generate_image(
                f"{script.customer_visual_prompt} Medium close-up portrait inside a Las Vegas pawn shop. {style}",
                customer_ref,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:customer"),
            )

        uses_expert = any("expert" in s.cast_refs for s in script.shots) and bool(script.expert_visual_prompt)
        if uses_expert and not (skip_existing and expert_ref.is_file()):
            log.info("[%s] Generating expert portrait: %s", script.episode_id, script.expert_name)
            self.backend.generate_image(
                f"{script.expert_visual_prompt} Medium close-up portrait inside a Las Vegas pawn shop. {style}",
                expert_ref,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:expert"),
            )

        role_image_map: dict[str, Path] = {
            "brick": stills_dir / "rick.jpg" if (stills_dir / "rick.jpg").is_file() else bible_assets.get("cast:brick", stills_dir / "rick.jpg"),
            "chumbo": stills_dir / "chumlee.jpg" if (stills_dir / "chumlee.jpg").is_file() else bible_assets.get("cast:chumbo", stills_dir / "chumlee.jpg"),
            "pops": stills_dir / "old_man.jpg" if (stills_dir / "old_man.jpg").is_file() else bible_assets.get("cast:pops", stills_dir / "old_man.jpg"),
            "customer": customer_ref,
        }
        if uses_expert and expert_ref.is_file():
            role_image_map["expert"] = expert_ref

        keyframes: list[Path] = []
        for shot in script.shots:
            kf_path = kf_dir / f"shot_{shot.index:02d}_{shot.beat}.png"
            keyframes.append(kf_path)
            # In Ref2VA / InfiniteTalk / LTX-2.5 modes we drive directly from clean character + item refs (no pasted cutouts!)
            if skip_keyframe_edit:
                continue
            if skip_existing and kf_path.is_file():
                continue

            set_img = bible_assets.get(f"set:{shot.set_name}", bible_assets["set:counter_wide"])
            ref_list: list[Path] = [set_img]
            for role_key in shot.cast_refs:
                if role_key in role_image_map:
                    ref_list.append(role_image_map[role_key])
            if shot.include_item:
                ref_list.append(item_ref)

            log.info("[%s] Composing keyframe %d/%d (%s) with %d refs", script.episode_id, shot.index, len(script.shots), shot.beat, len(ref_list))
            self.backend.edit_image(
                ref_list,
                shot.keyframe_prompt,
                kf_path,
                width=w,
                height=h,
                seed=_stable_seed(f"{script.episode_id}:kf:{shot.index}"),
            )

        # --- PHASE 2: ALL VIDEO+AUDIO CLIPS WHILE VIDEO MODEL IS WARM IN VRAM ---
        video_backend: MediaBackend = self.backend
        if use_comfy_video:
            if self.spark_mode and self.spark_mode.configured and self.settings.spark_auto_switch:
                log.info("[%s] Switching Spark to ComfyUI mode for %s batch rendering", script.episode_id, self.settings.video_mode)
                self.spark_mode.switch_to("comfy")
            video_backend = self.comfy_backend or ComfyUIBackend(self.settings)

        clip_paths: list[Path] = []
        for shot, kf_path in zip(script.shots, keyframes):
            clip_path = clips_dir / f"shot_{shot.index:02d}_{shot.beat}.mp4"
            clip_paths.append(clip_path)
            if skip_existing and clip_path.is_file() and clip_path.stat().st_size > 10_000:
                continue

            # Prefer the exact Drama 3 synthesized spoken take as <Audio 1> / driving audio
            spoken_wav = shot_voice_wavs.get(shot.index)
            if not spoken_wav:
                voice_alias = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}.get(shot.speaker, shot.speaker)
                cand = voices_dir / f"{shot.speaker}.wav"
                if not cand.is_file():
                    cand = voices_dir / f"{voice_alias}.wav"
                spoken_wav = cand if cand.is_file() else None
            has_voice = uses_external_voice and spoken_wav is not None and spoken_wav.is_file()

            ref_imgs: list[Path] | None = None
            if skip_keyframe_edit:
                ref_imgs = []
                # Prefer set-specific real cast still (e.g. rick_counter_wide.jpg vs rick_confessional.jpg) when available
                sp_alias = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}.get(shot.speaker, shot.speaker)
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
            )
            frames = shot_frame_counts.get(shot.index, shot.frames)
            log.info(
                "[%s] Rendering video+audio %d/%d (%s, mode=%s, %df): %s",
                script.episode_id,
                shot.index,
                len(script.shots),
                shot.beat,
                self.settings.video_mode,
                frames,
                shot.dialogue,
            )
            video_backend.generate_video(
                vprompt,
                clip_path,
                first_frame=(ref_imgs[0] if ref_imgs else kf_path) if use_comfy_video else (None if use_ref2va else kf_path),
                ref_images=ref_imgs,
                ref_audio=spoken_wav if has_voice else None,
                width=w,
                height=h,
                frames=frames,
                steps=self.settings.video_steps,
                seed=_stable_seed(f"{script.episode_id}:vid:{shot.index}"),
            )

        return ep_dir, clip_paths
