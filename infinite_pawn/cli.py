"""Command-line interface for Infinite Pawn."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import uvicorn

from .backends import create_backend
from .backends.spark_studio import SparkStudioBackend
from .config import Settings, load_show_bible
from .dataset import (
    caption_dataset_with_vlm,
    extract_training_dataset,
    extract_voice_and_frame_refs,
    verify_cast_refs_with_vlm,
    video_partitions,
)
from .db import Store
from .media_library import archive_episode
from .producer import EndlessProducer, publish_catalog
from .renderer import EpisodeRenderer
from .script_corpus import build_structured_writer_sft, extract_script_corpus
from .server import create_app
from .studio_jobs import StudioQueue, producer_lock
from .studio_server import create_studio_app
from .trainer import plan_lora, sync_and_train_lora
from .writer import OPENAI_EFFORT, OPENAI_MODEL, EpisodeWriter, WriterAPIError
from .writer_runtime import openai_writer_settings


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="infinite-pawn",
        description="Endless AI-generated Pawn Stars deals on DGX Spark.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bible = sub.add_parser("init-bible", help="Generate reusable Show Bible set & cast reference images.")
    p_bible.add_argument("--force", action="store_true", help="Regenerate existing Bible assets.")

    p_write = sub.add_parser("write", help="Generate one or more episode scripts via the LLM.")
    p_write.add_argument("-n", "--count", type=int, default=1, help="Number of scripts to write.")
    p_write.add_argument("--item", default="", help="Optional specific absurd item premise.")
    p_write.add_argument("--asking", type=int, default=0, help="Optional asking price for --item.")
    p_write.add_argument("--by", default="", help="Submitted-by credit.")
    p_write.add_argument("--length", choices=("full", "short", "mixed"), default="", help="Override PAWN_EPISODE_LENGTH (full targets 90–120s on Ref2VA, short or mixed).")
    p_write.add_argument("--no-fallback", action="store_true", help="Fail instead of falling back if LLM is unreachable.")

    preview = sub.add_parser("preview-openai", help="Generate one reviewed script via OpenAI, without queuing or rendering.")
    preview.add_argument("--model", default=OPENAI_MODEL)
    preview.add_argument("--effort", choices=("low", "medium", "high"), default=OPENAI_EFFORT,
                         help="Reasoning effort for every OpenAI writing and review call (default: %(default)s).")
    preview.add_argument("--comedy", action="store_true")
    preview.add_argument("--item", default="", help="Optional item to use in the preview.")
    preview.add_argument("--length", choices=("full", "short", "mixed"), default="full")

    p_render = sub.add_parser("render", help="Render one scripted episode (or the next queued one) into broadcast MP4.")
    p_render.add_argument("episode_id", nargs="?", default="", help="Episode ID (omit to render next queued script).")
    p_render.add_argument("--force", action="store_true", help="Re-render existing keyframes and clips.")

    p_prod = sub.add_parser("produce", help="Run the continuous endless episode generator loop.")
    p_prod.add_argument("--buffer", type=int, default=5, help="Target scripted episode backlog.")
    p_prod.add_argument("--sleep", type=float, default=20.0, help="Idle poll interval in seconds.")
    p_prod.add_argument("--max", type=int, default=0, help="Stop after N episodes (0 = infinite).")
    p_prod.add_argument("--length", choices=("full", "short", "mixed"), default="", help="Override PAWN_EPISODE_LENGTH (full targets 90–120s on Ref2VA, short or mixed).")

    p_serve = sub.add_parser("serve", help="Start the 24/7 Web TV channel, submission UI, and MPEG-TS stream.")
    p_serve.add_argument("--host", default="", help="Bind host (defaults to PAWN_HOST).")
    p_serve.add_argument("--port", type=int, default=0, help="Bind port (defaults to PAWN_PORT).")

    p_studio = sub.add_parser("studio", help="Start the strictly-local render queue & producer monitor dashboard.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1; use LAN IP for Caddy proxy).")
    p_studio.add_argument("--port", type=int, default=8096, help="Bind port (default 8096).")
    p_studio.add_argument("--public-url", default="https://besticandois.com", help="Public broadcast URL for the live status card (empty for local data only).")

    p_studio.add_argument("--control-origin", default="", help="Exact local browser origin allowed to queue batches.")
    sub.add_parser("archive-ready", help="Verify and move finished episode directories to the configured library.")
    sub.add_parser("studio-work", help="Process the next queued Studio batch when the producer is idle.")

    p_sub = sub.add_parser("submit", help="Queue a custom 'Bring Your Own Junk' item.")
    p_sub.add_argument("item_name", help="Absurd item to pitch to Brick.")
    p_sub.add_argument("--asking", type=int, default=25000, help="Asking price in USD.")
    p_sub.add_argument("--by", default="CLI Walk-In", help="Your name.")
    p_sub.add_argument("--notes", default="", help="Optional ridiculous backstory.")

    sub.add_parser("status", help="Show database counts, shop ledger, and Spark mode status.")

    p_ds = sub.add_parser("extract-dataset", help="Slice clean unbroken 24fps training clips + CC dialogue from real TV episodes.")
    p_ds.add_argument("source_dir", help="Folder containing source MKV/MP4 episodes.")
    p_ds.add_argument("--name", default="pawn_stars_v1", help="Dataset directory name under data/datasets/.")
    p_ds.add_argument("--trigger", default="pawnstars_tv", help="LoRA trigger token.")
    p_ds.add_argument("--max-clips", type=int, default=80, help="Maximum training clips to extract.")
    p_ds.add_argument("--max-episodes", type=int, default=16, help="Max episodes to sample evenly across seasons.")
    p_ds.add_argument("--workers", type=int, default=6, help="Parallel FFmpeg scan/export workers.")
    p_ds.add_argument("--width", type=int, default=928)
    p_ds.add_argument("--height", type=int, default=512)

    p_cap = sub.add_parser("caption-dataset", help="Auto-caption extracted dataset clips with the vision LLM (e.g. Qwen4).")
    p_cap.add_argument("--name", default="pawn_stars_v1", help="Dataset directory name under data/datasets/.")

    p_refs = sub.add_parser("extract-refs", help="Extract clean solo voice WAVs and broadcast stills from real TV episodes.")
    p_refs.add_argument("source_dir", help="Folder containing source MKV/MP4 episodes.")
    p_refs.add_argument("--per-speaker", type=int, default=3)

    sub.add_parser("verify-refs", help="Use the vision LLM to select the cleanest on-camera cast portraits for Ref2VA.")
    sub.add_parser("clean-refs", help="Vocal-isolate cast & guest voice refs with Demucs and verify transcripts with Whisper.")

    p_tshot = sub.add_parser("test-shot", help="Render one quick reproducible Drama 3 -> Ref2VA Turbo voice+video test clip.")
    p_tshot.add_argument("--speaker", default="chumbo", help="Cast speaker key (brick, chumbo, pops, rick, chumlee, corey, old_man).")
    p_tshot.add_argument("--line", required=True, help="Exact dialogue line to synthesize and lip-sync.")
    p_tshot.add_argument("-o", "--output", default="", help="Output MP4 path (defaults to data/test_shot.mp4).")

    p_shoot = sub.add_parser("shootout", help="Reproducible side-by-side benchmark of InfiniteTalk Single/Multi and LTX-2.5 A2V via ComfyUI.")
    p_shoot.add_argument("--speaker", default="chumlee", help="Primary speaker (chumlee or rick).")
    p_shoot.add_argument("--audio", required=True, help="Path to synthesized Drama 3 WAV for primary speaker.")
    p_shoot.add_argument("--line", default="", help="Exact spoken dialogue (improves LTX-2.5 speaker lip-sync).")
    p_shoot.add_argument("--image", default="", help="Optional override portrait image path.")
    p_shoot.add_argument("--audio2", default="", help="Optional second WAV for InfiniteTalk Multi two-person counter haggle.")
    p_shoot.add_argument("--models", default="ltx25,infinitetalk", help="Comma-separated engines to benchmark: ltx25,infinitetalk,infinitetalk_multi")
    p_shoot.add_argument("--out-dir", default="", help="Output directory (defaults to data/shootout).")

    p_train = sub.add_parser("train-lora", help="Sync dataset to DGX Spark and train a MiniMax H3 t2va LoRA via musubi-tuner.")
    p_train.add_argument("--name", default="pawn_stars_v1", help="Dataset/LoRA ID.")
    p_train.add_argument("--trigger", default="pawnstars_tv")
    budget = p_train.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Optimizer steps (default 400).")
    budget.add_argument("--passes", type=int, help="Compute steps from reviewed training windows at batch size one.")
    p_train.add_argument("--plan", action="store_true", help="Check local files and estimate cost without using Spark.")
    p_train.add_argument("--rank", type=int, default=16)
    p_train.add_argument("--size", choices=("small", "standard"), default="small")
    p_train.add_argument("--save-every", type=int, default=100)
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--with-audio", action="store_true", help="Supervise audio loss too (default is --video_only to avoid baking TV music into the LoRA).")
    p_train.add_argument("--frame-sample", type=int, default=1, help="Number of 124-frame windows sampled per clip (default 1 avoids 95%% overlapping duplicates).")

    p_escr = sub.add_parser("extract-scripts", help="Extract complete Closed-Caption scripts and real deal segments from every episode.")
    p_escr.add_argument("source_dir", help="Folder containing source MKV/MP4 episodes.")
    p_escr.add_argument("--workers", type=int, default=8, help="Parallel subtitle extraction workers.")
    p_escr.add_argument("--reuse", action="store_true", help="Reuse captioned episodes by filename, season and modification time.")

    p_bsft = sub.add_parser("build-writer-sft", help="Distill extracted real deals into structured JSON + dialogue SFT dataset for LLM LoRA training.")
    p_bsft.add_argument("--prepare-only", action="store_true", help="Rebuild splits from cached scripts without calling a model.")
    p_bsft.add_argument("--max-deals", type=int, default=250, help="Max real deals to distill into structured JSON SFT pairs.")
    p_bsft.add_argument("--workers", type=int, default=6, help="Concurrent vLLM distillation requests.")

    p_twr = sub.add_parser("train-writer", help="Fine-tune a dedicated Pawn Stars scriptwriter LLM LoRA on DGX Spark.")
    p_twr.add_argument("--base-model", default="Qwen/Qwen3-14B", help="HuggingFace base model for bf16 LoRA training.")
    p_twr.add_argument("--run-name", default="pawn_stars_writer_v1")
    p_twr.add_argument("--epochs", type=int, default=3)
    p_twr.add_argument("--rank", type=int, default=32)

    for cmd in (p_escr, p_bsft, p_twr):
        cmd.add_argument("--corpus-dir", type=Path, help="Use a separate corpus without replacing live writer examples.")

    p_tstwr = sub.add_parser("test-writer", help="Run 3 unseen open-ended prompts against the trained Pawn Stars Writer LoRA on Spark.")
    p_tstwr.add_argument("--base-model", default="Qwen/Qwen3-14B")
    p_tstwr.add_argument("--run-name", help="Defaults to the configured script adapter.")

    music = sub.add_parser("gen-music", help="Generate instrumental opening cues and dialogue beds on Spark.")
    music.add_argument("--missing-only", action="store_true", help="Keep existing soundtrack recordings.")
    sync = sub.add_parser("sync-coolify", help="Push ready episodes to Coolify and import viewer submissions.")
    sync.add_argument("--pending-only", action="store_true", help="Only publish unacknowledged revisions.")
    sub.add_parser("backup-catalog", help="Save and verify an online SQLite snapshot in the NAS catalog folder.")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    settings = Settings.from_env()
    if args.cmd == "preview-openai":
        # This path never constructs a producer, switches GPU mode or consumes a submission.
        try:
            cfg = openai_writer_settings(settings, args.model)
            cfg.episode_length = args.length
            writer = EpisodeWriter(cfg, load_show_bible(cfg.bible_path), openai_effort=args.effort)
            recent = Store(cfg.db_path, read_only=True).recent_scripts(150) if cfg.db_path.is_file() else []
            script = writer.write_episode(
                requested_item=args.item.strip(), comedic=args.comedy, allow_fallback=False,
                recent_items=[r["item_name"] for r in recent], recent_scripts=recent,
            )
        except WriterAPIError as exc:
            parser.error(str(exc))
        print(json.dumps({"requests": writer.openai_usage, "script": script.to_dict()}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "train-lora" and args.plan:
        _, report = plan_lora(settings.data_dir / "datasets" / args.name, size=args.size,
                              frame_sample=args.frame_sample, steps=args.steps, passes=args.passes)
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "build-writer-sft" and args.prepare_only:
        result = build_structured_writer_sft(args.corpus_dir or settings.data_dir / "script_corpus", settings,
                                             prepare_only=True, max_deals=args.max_deals)
        print(json.dumps(result, indent=2))
        return 0
    if args.cmd in {
        "write", "render", "produce", "studio-work", "gen-music", "init-bible", "caption-dataset",
        "verify-refs", "clean-refs", "shootout", "test-shot", "train-lora", "build-writer-sft",
        "train-writer", "test-writer",
    }:
        settings.ensure_dirs()
        if args.cmd == "studio-work" and StudioQueue(settings.db_path).pending() is None:
            return 0
        with producer_lock(settings.data_dir) as acquired:
            if not acquired:
                if args.cmd == "studio-work":
                    return 0
                print("Spark is busy with another job. Wait for it to finish before starting this command.", file=sys.stderr)
                return 1
            return _run(args, settings)
    return _run(args, settings)


def _run(args: argparse.Namespace, settings: Settings) -> int:
    if args.cmd == "studio":
        app = create_studio_app(settings, public_url=args.public_url, control_origin=args.control_origin)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    settings.ensure_dirs()
    bible = load_show_bible(settings.bible_path)
    store = Store(settings.db_path)

    if args.cmd == "archive-ready":
        if settings.library_dir is None:
            raise ValueError("Set PAWN_LIBRARY_DIR to an existing archive directory")
        for ep in store.list_ready_episodes_chronological():
            archive_episode(settings.episodes_dir / ep.episode_id, settings.library_dir)
            print(f"{ep.title}: {settings.library_dir / ep.episode_id}")
        return 0

    if args.cmd == "studio-work":
        if settings.writer_provider == "openai":
            logging.info("Studio scriptwriter configured for OpenAI %s (effort=%s)", OPENAI_MODEL, OPENAI_EFFORT)
        # The independent publisher timer picks up ready revisions, even during GPU work.
        StudioQueue(settings.db_path).process(EndlessProducer(settings, bible, store, publish_inline=False))
        return 0

    if args.cmd == "init-bible":
        backend = create_backend(settings)
        renderer = EpisodeRenderer(settings, bible, backend)
        assets = renderer.ensure_show_bible(force=args.force)
        print(json.dumps({k: str(v) for k, v in assets.items()}, indent=2))
        return 0

    if args.cmd == "write":
        if args.length:
            settings.episode_length = args.length
        producer = EndlessProducer(settings, bible, store)
        priority_sub_id: int | None = None
        if args.item:
            sub = store.add_submission(args.item, args.asking or 25000, submitted_by=args.by or "Director")
            priority_sub_id = sub.id
        written = producer.write_batch(
            count=args.count,
            allow_fallback=not args.no_fallback,
            priority_submission_id=priority_sub_id,
        )
        for ep in written:
            print(f"{ep.episode_id} | {ep.title} | ask=${ep.asking_price:,} offer=${ep.final_offer:,} closed={ep.deal_closed}")
            for s in ep.shots:
                print(f"  [{s.index}] ({s.beat}) {s.speaker_display}: {s.dialogue}")
        return 0

    if args.cmd == "render":
        producer = EndlessProducer(settings, bible, store)
        ep_id = args.episode_id
        if not ep_id:
            nxt = store.next_unrendered_episode()
            if not nxt:
                print("No unrendered scripted episodes in queue. Run `infinite-pawn write` first.", file=sys.stderr)
                return 1
            ep_id = nxt.episode_id
        video_path, dur = producer.render_episode(ep_id, skip_existing=not args.force)
        print(json.dumps({"episode_id": ep_id, "video_path": video_path, "duration_sec": round(dur, 2)}, indent=2))
        return 0

    if args.cmd == "produce":
        if args.length:
            settings.episode_length = args.length
        producer = EndlessProducer(settings, bible, store)
        producer.run_forever(script_buffer=args.buffer, idle_sleep_sec=args.sleep, max_episodes=args.max)
        return 0

    if args.cmd == "serve":
        app = create_app(settings)
        uvicorn.run(app, host=args.host or settings.host, port=args.port or settings.port)
        return 0

    if args.cmd == "submit":
        rec = store.add_submission(args.item_name, args.asking, submitted_by=args.by, notes=args.notes)
        print(json.dumps(rec.__dict__, indent=2))
        return 0

    if args.cmd == "status":
        producer = EndlessProducer(settings, bible, store)
        try:
            mode = producer.spark_mode.status()
        except Exception as exc:
            mode = {"error": str(exc)}
        print(
            json.dumps(
                {
                    "counts": store.count_by_status(),
                    "ledger": store.shop_ledger(),
                    "spark_mode": mode,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "extract-dataset":
        out_dir = settings.data_dir / "datasets" / args.name
        manifest = extract_training_dataset(
            Path(args.source_dir),
            out_dir,
            trigger=args.trigger,
            max_clips=args.max_clips,
            max_episodes=args.max_episodes,
            workers=args.workers,
            width=args.width,
            height=args.height,
        )
        print(json.dumps({"dataset_dir": str(out_dir), "clips": len(manifest["items"])}, indent=2))
        return 0

    if args.cmd == "caption-dataset":
        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to(settings.spark_llm_mode)
        ds_dir = settings.data_dir / "datasets" / args.name
        manifest = caption_dataset_with_vlm(ds_dir, settings)
        train, validation, pending = video_partitions(manifest)
        print(json.dumps({"dataset_dir": str(ds_dir), "train_clips": len(train), "validation_clips": len(validation),
                          "pending_review": pending, "total": len(manifest["items"])}, indent=2))
        return int(bool(pending) or not train)

    if args.cmd == "extract-refs":
        refs_dir = settings.bible_assets_dir
        found = extract_voice_and_frame_refs(Path(args.source_dir), refs_dir, per_speaker=args.per_speaker)
        print(json.dumps({k: len(v) for k, v in found.items()}, indent=2))
        return 0

    if args.cmd == "verify-refs":
        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to(settings.spark_llm_mode)
        chosen = verify_cast_refs_with_vlm(settings.bible_assets_dir, settings)
        print(json.dumps(chosen, indent=2))
        return 0

    if args.cmd == "clean-refs":
        import os as _os
        import subprocess as _sp

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "clean-voice-refs.sh"
        env = dict(_os.environ)
        if settings.spark_ssh:
            env["PAWN_SPARK_SSH"] = settings.spark_ssh
        _sp.run(["bash", str(script_path), str(settings.bible_assets_dir / "voices")], env=env, check=True)
        return 0

    if args.cmd == "test-shot":
        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to(settings.spark_video_mode)
        backend = create_backend(settings)
        if not isinstance(backend, SparkStudioBackend):
            print("test-shot requires PAWN_VIDEO_BACKEND=spark_studio", file=sys.stderr)
            return 1
        alias = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}.get(args.speaker.lower(), args.speaker.lower())
        voices_dir = settings.bible_assets_dir / "voices"
        stills_dir = settings.bible_assets_dir / "stills"
        ref_wav = voices_dir / f"{alias}.wav"
        ref_txt_path = voices_dir / f"{alias}.txt"
        ref_img = stills_dir / f"{alias}.jpg"
        if not ref_img.is_file():
            ref_img = settings.bible_assets_dir / "cast" / f"{args.speaker.lower()}.png"
        if not ref_img.is_file():
            print(f"No reference portrait found for {args.speaker} in {stills_dir} or cast/", file=sys.stderr)
            return 1
        out_mp4 = (Path(args.output) if args.output else (settings.data_dir / f"test_shot_{alias}.mp4")).resolve()
        voice_wav = out_mp4.with_suffix(".voice.wav")
        ref_text = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else ""
        audio_s = 5.2
        if settings.voice_engine == "drama3":
            res = backend.synthesize_voices_batch(
                [
                    {
                        "text": args.line,
                        "output_path": voice_wav,
                        "seed": 42,
                        "ref_audio": ref_wav if ref_wav.is_file() else None,
                        "ref_text": ref_text,
                    }
                ]
            )
            audio_s = res[0]["audio_s"]
        else:
            voice_wav = ref_wav
        from .renderer import frames_for_audio_duration

        frames = frames_for_audio_duration(audio_s)
        prompt = (
            f"{(settings.lora_trigger + ', ') if settings.lora_trigger else ''}"
            "Using <Picture 1> as the exact person and Las Vegas pawn shop setting, candid 2010s cable reality TV "
            "broadcast footage. Standing behind the pawn counter angled 3/4 toward a customer off-camera, nodding "
            f'naturally and speaking in the exact voice of <Audio 1>, saying: "{args.line}" '
            "Natural lip movement matching every syllable, subtle handheld broadcast camera motion, quiet indoor pawn shop room tone."
        )
        backend.generate_video(
            prompt,
            out_mp4,
            ref_images=[ref_img],
            ref_audio=voice_wav if voice_wav.is_file() else None,
            width=settings.video_width,
            height=settings.video_height,
            frames=frames,
            seed=42,
        )
        print(json.dumps({"output": str(out_mp4), "voice_wav": str(voice_wav), "audio_s": round(audio_s, 2), "frames": frames}, indent=2))
        return 0

    if args.cmd == "shootout":
        import time as _time
        from .backends.comfyui import ComfyUIBackend
        from .compositor import probe_duration

        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to("comfy")
        comfy = ComfyUIBackend(settings)
        alias = {"brick": "rick", "chumbo": "chumlee", "pops": "old_man"}.get(args.speaker.lower(), args.speaker.lower())
        img_path = Path(args.image).resolve() if args.image else (settings.bible_assets_dir / "stills" / f"{alias}.jpg")
        audio1 = Path(args.audio).resolve()
        audio2 = Path(args.audio2).resolve() if args.audio2 else None
        out_dir = (Path(args.out_dir) if args.out_dir else (settings.data_dir / "shootout")).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        aud_dur = probe_duration(audio1)
        speaker_desc = {
            "rick": "The bald man in the black polo shirt standing behind the glass pawn counter on the left",
            "chumlee": "The heavyset man with long dark hair and a beard wearing a black shirt",
            "corey": "The tattooed man in the black pawn shop shirt standing behind the counter",
            "old_man": "The older silver-haired man sitting inside the shop",
        }.get(alias, "The person in the foreground")
        line_clause = f' saying: "{args.line.strip()}"' if args.line.strip() else ""
        prompt = (
            "Candid 2010s cable reality TV broadcast footage inside a Las Vegas pawn shop, warm wood shelves and "
            f"glass display counters softly out of focus behind. {speaker_desc} speaks clearly and naturally{line_clause} "
            "with accurate lip movement matching every spoken syllable, subtle nods, natural eye blinks, and light handheld broadcast camera motion."
        )
        summary: dict[str, Any] = {}
        wanted = [m.strip().lower() for m in args.models.split(",") if m.strip()]
        for engine in wanted:
            t0 = _time.monotonic()
            out_mp4 = out_dir / f"{alias}_{engine}.mp4"
            try:
                if engine == "ltx25":
                    ltx_frames = max(97, min(289, int((aud_dur + 0.4) * 24)))
                    comfy.generate_video_ltx25(
                        prompt,
                        out_mp4,
                        image=img_path,
                        audio=audio1,
                        width=960,
                        height=544,
                        frames=ltx_frames,
                        seed=42,
                    )
                elif engine == "infinitetalk":
                    max_f = max(81, min(320, int((aud_dur + 0.5) * 25)))
                    comfy.generate_video_infinitetalk(
                        prompt,
                        out_mp4,
                        image=img_path,
                        audio_1=audio1,
                        width=832,
                        height=480,
                        max_frames=max_f,
                        steps=4,
                        seed=42,
                    )
                elif engine == "infinitetalk_multi":
                    if not audio2 or not audio2.is_file():
                        raise ValueError("--audio2 is required for infinitetalk_multi")
                    tot_dur = aud_dur + probe_duration(audio2)
                    max_f = max(121, min(400, int((tot_dur + 0.6) * 25)))
                    comfy.generate_video_infinitetalk(
                        prompt + " Two people standing across the glass pawn counter conversing naturally back and forth.",
                        out_mp4,
                        image=img_path,
                        audio_1=audio1,
                        audio_2=audio2,
                        width=832,
                        height=480,
                        max_frames=max_f,
                        steps=6,
                        seed=42,
                    )
                else:
                    raise ValueError(f"Unknown shootout engine: {engine}")
                elapsed = round(_time.monotonic() - t0, 1)
                summary[engine] = {"ok": True, "output": str(out_mp4), "elapsed_s": elapsed}
            except Exception as exc:
                elapsed = round(_time.monotonic() - t0, 1)
                summary[engine] = {"ok": False, "error": str(exc), "elapsed_s": elapsed}
        print(json.dumps(summary, indent=2))
        return 0 if all(v.get("ok") for v in summary.values()) else 1

    if args.cmd == "train-lora":
        ds_dir = settings.data_dir / "datasets" / args.name
        lora_path = sync_and_train_lora(
            settings,
            ds_dir,
            lora_id=args.name,
            name=f"Infinite Pawn ({args.name})",
            trigger=args.trigger,
            steps=args.steps,
            passes=args.passes,
            rank=args.rank,
            size=args.size,
            save_every=args.save_every,
            resume=args.resume,
            video_only=not args.with_audio,
            frame_sample=args.frame_sample,
        )
        print(json.dumps({"lora_path_on_spark": str(lora_path)}, indent=2))
        return 0

    if args.cmd == "extract-scripts":
        corpus_dir = args.corpus_dir or settings.data_dir / "script_corpus"
        stats = extract_script_corpus(Path(args.source_dir), corpus_dir, workers=args.workers, reuse=args.reuse)
        print(json.dumps(stats, indent=2))
        return 0

    if args.cmd == "build-writer-sft":
        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to(settings.spark_llm_mode)
        corpus_dir = args.corpus_dir or settings.data_dir / "script_corpus"
        res = build_structured_writer_sft(corpus_dir, settings, max_deals=args.max_deals, workers=args.workers)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "train-writer":
        import os as _os
        import subprocess as _sp

        corpus_dir = args.corpus_dir or settings.data_dir / "script_corpus"
        sft_path = corpus_dir / "writer_sft.jsonl"
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "train-writer-lora.sh"
        env = dict(_os.environ)
        if settings.spark_ssh:
            env["PAWN_SPARK_SSH"] = settings.spark_ssh
        env["PAWN_SPARK_MODE_URL"] = settings.spark_mode_url if settings.spark_auto_switch else ""
        env["PAWN_PRODUCER_LOCKED"] = "1"
        env["WRITER_BASE_MODEL"] = args.base_model
        env["WRITER_RUN_NAME"] = args.run_name
        env["WRITER_EPOCHS"] = str(args.epochs)
        env["WRITER_LORA_RANK"] = str(args.rank)
        _sp.run(["bash", str(script_path), str(sft_path)], env=env, check=True)
        return 0

    if args.cmd == "test-writer":
        import os as _os
        import subprocess as _sp

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "test-writer-lora.sh"
        env = dict(_os.environ)
        if settings.spark_ssh:
            env["PAWN_SPARK_SSH"] = settings.spark_ssh
        env["PAWN_SPARK_MODE_URL"] = settings.spark_mode_url if settings.spark_auto_switch else ""
        env["PAWN_PRODUCER_LOCKED"] = "1"
        env["WRITER_BASE_MODEL"] = args.base_model
        env["WRITER_RUN_NAME"] = args.run_name or settings.writer_lora or "pawn_stars_writer_v1"
        _sp.run(["bash", str(script_path)], env=env, check=True)
        return 0

    if args.cmd == "gen-music":
        producer = EndlessProducer(settings, bible, store)
        if producer.spark_mode.configured and settings.spark_auto_switch:
            producer.spark_mode.switch_to(settings.spark_video_mode)
        backend = create_backend(settings)
        if not isinstance(backend, SparkStudioBackend):
            print("gen-music requires PAWN_VIDEO_BACKEND=spark_studio", file=sys.stderr)
            return 1
        tracks = [
            (
                "bumper_rock.wav",
                16.0,
                303,
                "Pure instrumental modern garage blues-rock guitar riff, crunchy overdriven Gibson Les Paul electric guitar "
                "playing a swaggering heavy pentatonic riff, punchy modern rock kick and snare drums, electric bass guitar, "
                "The Black Keys meets Jack White cable reality TV show bumper energy, tight modern rock production, strictly instrumental, zero vocals, no singing, no shouting",
            ),
            (
                "trivia_riff.wav",
                14.0,
                404,
                "Pure instrumental cool modern blues-rock electric guitar transition cue, crisp overdriven Fender Telecaster "
                "guitar riff with snappy snare drum hit and electric bass groove, History Channel reality TV commercial bumper feel, "
                "strictly instrumental, zero vocals, no singing, no voices",
            ),
            (
                "bed_shop_groove.wav",
                65.0,
                505,
                "Pure instrumental understated modern reality TV background music underscore bed, cool laid-back Las Vegas "
                "blues-rock groove at 96 BPM, warm rhythmic palm-muted electric guitar vamp, smooth electric bassline, light steady "
                "kick and hi-hat drum pocket, unobtrusive television documentary underscore meant to sit quietly behind dialogue, "
                "no lead solo, strictly instrumental, zero vocals, no singing",
            ),
            (
                "bed_haggle_tension.wav",
                55.0,
                606,
                "Pure instrumental modern reality TV negotiation tension underscore bed, steady driving 100 BPM muted bass guitar "
                "pulse, subtle gritty low electric guitar rhythm chords, crisp light rimshot and hi-hat drums, cool suspenseful "
                "appraisal television background music meant to sit under conversation, strictly instrumental, zero vocals, no singing",
            ),
            (
                "blues_bumper_music3.wav", 12.0, 307,
                "Instrumental electric blues-rock TV intro, full band hits the downbeat immediately. "
                "Deep overdriven electric guitar chord, bass and dry kit. Short confident ending, no vocals.",
            ),
            (
                "bumper_backbeat.wav", 12.0, 711,
                "Instrumental 1970s American garage soul TV title sting. Immediate punchy downbeat, "
                "dry kick, fat snare flam, warm round electric bass in unison with a short floor tom fill. "
                "Two bars, strong button ending. Only bass and acoustic drum kit. No voice, guitar or keys.",
            ),
            (
                "bumper_organ.wav", 12.0, 729,
                "Short instrumental Southern soul band TV bumper. Start straight on the downbeat with "
                "a sustained warm Hammond organ chord through a slow Leslie, fat electric bass slide, "
                "snare backbeat and a tight band stop. Low register, smoky rehearsal room, no guitar or vocals.",
            ),
            (
                "bed_neon_detour.wav", 64.0, 107,
                "Instrumental 83 BPM laid-back Memphis soul. Dry rim clicks and round fingerstyle electric bass, "
                "quiet swells of warm organ and little muted guitar chords. Leave space for dialogue. No piano or vocals.",
            ),
            (
                "bed_loose_change.wav", 52.0, 129,
                "Instrumental 117 BPM western swing shuffle. Upright bass, brushed snare, warm low archtop "
                "rhythm guitar on the backbeat. Playful and understated. No piano, lead solo or vocals.",
            ),
            (
                "bed_dry_lake.wav", 68.0, 151,
                "Instrumental 78 BPM desert blues. Deep muted baritone guitar with slow tremolo, a little slide, "
                "a sparse floor tom and shaker over a lazy bass groove. No keyboards, lead solo or singing.",
            ),
            (
                "bed_under_glass.wav", 58.0, 177,
                "Instrumental 99 BPM vintage funk. Muted electric bass, dry congas, close hi-hat and an occasional "
                "short rhythm guitar scratch. Curious and light under dialogue. No keys or vocals.",
            ),
            (
                "bed_double_down.wav", 56.0, 201,
                "Instrumental 104 BPM swamp rock. Low electric bass and lightly overdriven guitar double a short "
                "blues figure over a dry live kit. Easy steady groove. No keyboard, vocals or guitar solos.",
            ),
            (
                "bed_last_look.wav", 62.0, 237,
                "Instrumental appraisal tension at 92 BPM. Low bowed string swells, ticking shaker, dry floor toms, "
                "short electric bass pulse. Quiet and restrained, no climax, piano or vocals.",
            ),
        ]
        generated: dict[str, str] = {}
        for fname, secs, seed, caption in tracks:
            out_wav = settings.audio_fx_dir / fname
            if args.missing_only and out_wav.is_file():
                continue
            logging.info("Generating soundtrack cue %s", out_wav.name)
            backend.generate_music(caption, out_wav, lyrics="", seconds=secs, seed=seed)
            generated[fname] = str(out_wav)
        print(json.dumps(generated, indent=2))
        return 0

    if args.cmd == "sync-coolify":
        if not args.pending_only or settings.coolify_auto_sync:
            publish_catalog(settings, store, pending_only=args.pending_only)
        return 0

    if args.cmd == "backup-catalog":
        from .media_library import backup_catalog
        if settings.library_dir is None:
            raise ValueError("Configure the episode library first")
        backup_catalog(settings.db_path, settings.library_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
