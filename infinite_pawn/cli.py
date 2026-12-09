"""Command-line interface for Infinite Pawn."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import uvicorn

from .backends import create_backend
from .config import Settings, load_show_bible
from .db import Store
from .producer import EndlessProducer
from .renderer import EpisodeRenderer
from .server import create_app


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
    p_write.add_argument("--no-fallback", action="store_true", help="Fail instead of falling back if LLM is unreachable.")

    p_render = sub.add_parser("render", help="Render one scripted episode (or the next queued one) into broadcast MP4.")
    p_render.add_argument("episode_id", nargs="?", default="", help="Episode ID (omit to render next queued script).")
    p_render.add_argument("--force", action="store_true", help="Re-render existing keyframes and clips.")

    p_prod = sub.add_parser("produce", help="Run the continuous endless episode generator loop.")
    p_prod.add_argument("--buffer", type=int, default=5, help="Target scripted episode backlog.")
    p_prod.add_argument("--sleep", type=float, default=20.0, help="Idle poll interval in seconds.")
    p_prod.add_argument("--max", type=int, default=0, help="Stop after N episodes (0 = infinite).")

    p_serve = sub.add_parser("serve", help="Start the 24/7 Web TV channel, submission UI, and MPEG-TS stream.")
    p_serve.add_argument("--host", default="", help="Bind host (defaults to PAWN_HOST).")
    p_serve.add_argument("--port", type=int, default=0, help="Bind port (defaults to PAWN_PORT).")

    p_sub = sub.add_parser("submit", help="Queue a custom 'Bring Your Own Junk' item.")
    p_sub.add_argument("item_name", help="Absurd item to pitch to Brick.")
    p_sub.add_argument("--asking", type=int, default=25000, help="Asking price in USD.")
    p_sub.add_argument("--by", default="CLI Walk-In", help="Your name.")
    p_sub.add_argument("--notes", default="", help="Optional ridiculous backstory.")

    sub.add_parser("status", help="Show database counts, shop ledger, and Spark mode status.")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    settings = Settings.from_env()
    settings.ensure_dirs()
    bible = load_show_bible(settings.bible_path)
    store = Store(settings.db_path)

    if args.cmd == "init-bible":
        backend = create_backend(settings)
        renderer = EpisodeRenderer(settings, bible, backend)
        assets = renderer.ensure_show_bible(force=args.force)
        print(json.dumps({k: str(v) for k, v in assets.items()}, indent=2))
        return 0

    if args.cmd == "write":
        producer = EndlessProducer(settings, bible, store)
        if args.item:
            store.add_submission(args.item, args.asking or 25000, submitted_by=args.by or "Director")
        written = producer.write_batch(count=args.count, allow_fallback=not args.no_fallback)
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
