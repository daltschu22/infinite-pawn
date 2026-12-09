"""Batched episode renderer: Show Bible -> Episode refs -> Shot keyframes -> Synchronized talking videos."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from .backends.base import MediaBackend
from .config import Settings
from .models import EpisodeScript, ShotSpec


log = logging.getLogger(__name__)


def _stable_seed(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_000_000_000


def build_video_prompt(shot: ShotSpec, script: EpisodeScript, bible: dict[str, Any]) -> str:
    """Build a crisp FastH3 / MiniMax-H3 audio-visual talking prompt for a single 5-second shot."""
    ambient = {
        "counter_wide": "Subtle indoor Las Vegas pawn shop fluorescent room tone, quiet murmur of distant shop ambience, no background music.",
        "confessional": "Clean indoor lapel-mic reality TV interview audio, quiet room acoustics, no background music.",
        "parking_lot": "Outdoor Las Vegas parking lot daytime ambience, faint distant desert street traffic and soft breeze, no music.",
    }.get(shot.set_name, "Clean reality TV documentary audio, no music.")

    dialogue_clean = shot.dialogue.replace('"', "'").strip()
    return (
        f"Candid 2010s cable reality TV footage. {shot.camera}. "
        f"{shot.action} "
        f"{shot.speaker_display} speaks clearly on camera in a {shot.voice_description}, saying: "
        f'"{dialogue_clean}" '
        f"Natural lip movement matching every word, realistic blinks and subtle hand gestures. "
        f"{ambient}"
    )


class EpisodeRenderer:
    """Renders Show Bible assets and full episodes, batching all images before all videos to avoid VRAM reloads."""

    def __init__(self, settings: Settings, bible: dict[str, Any], backend: MediaBackend):
        self.settings = settings
        self.bible = bible
        self.backend = backend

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
        """Render all images (batched) then all talking video+audio clips (batched) for one episode.

        Returns (episode_dir, list_of_shot_mp4_paths).
        """
        bible_assets = self.ensure_show_bible(force=False)
        ep_dir = self.settings.episodes_dir / script.episode_id
        refs_dir = ep_dir / "refs"
        kf_dir = ep_dir / "keyframes"
        clips_dir = ep_dir / "clips"
        for d in (refs_dir, kf_dir, clips_dir):
            d.mkdir(parents=True, exist_ok=True)

        w, h = self.settings.video_width, self.settings.video_height
        style = self.bible["show"]["visual_style"]

        # --- PHASE 1: ALL IMAGES WHILE QWEN-IMAGE-2.1-TURBO IS WARM IN VRAM ---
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
            "brick": bible_assets["cast:brick"],
            "chumbo": bible_assets["cast:chumbo"],
            "pops": bible_assets["cast:pops"],
            "customer": customer_ref,
        }
        if uses_expert and expert_ref.is_file():
            role_image_map["expert"] = expert_ref

        keyframes: list[Path] = []
        for shot in script.shots:
            kf_path = kf_dir / f"shot_{shot.index:02d}_{shot.beat}.png"
            keyframes.append(kf_path)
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

        # --- PHASE 2: ALL VIDEO+AUDIO CLIPS WHILE FASTH3 IS WARM IN VRAM ---
        clip_paths: list[Path] = []
        voices_dir = self.settings.bible_assets_dir / "voices"
        for shot, kf_path in zip(script.shots, keyframes):
            clip_path = clips_dir / f"shot_{shot.index:02d}_{shot.beat}.mp4"
            clip_paths.append(clip_path)
            if skip_existing and clip_path.is_file() and clip_path.stat().st_size > 10_000:
                continue

            vprompt = build_video_prompt(shot, script, self.bible)
            optional_voice = voices_dir / f"{shot.speaker}.wav"
            log.info("[%s] Rendering video+audio %d/%d (%s): %s", script.episode_id, shot.index, len(script.shots), shot.beat, shot.dialogue)
            self.backend.generate_video(
                vprompt,
                clip_path,
                first_frame=kf_path,
                ref_audio=optional_voice if optional_voice.is_file() and self.settings.video_backend == "comfyui" else None,
                width=w,
                height=h,
                frames=shot.frames,
                steps=self.settings.video_steps,
                seed=_stable_seed(f"{script.episode_id}:vid:{shot.index}"),
            )

        return ep_dir, clip_paths
