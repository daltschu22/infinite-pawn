"""Smoke tests for Infinite Pawn models, SQLite queue/ledger, audio FX synth, and Pillow chyrons."""

from __future__ import annotations

from pathlib import Path

from infinite_pawn.audio_fx import ensure_audio_fx
from infinite_pawn.compositor import render_bumper_card, render_chyron_overlay
from infinite_pawn.config import Settings, load_show_bible, nearest_valid_frames
from infinite_pawn.db import Store
from infinite_pawn.writer import EpisodeWriter


def test_nearest_valid_frames():
    assert nearest_valid_frames(124) == 124
    assert nearest_valid_frames(120) == 124
    assert (nearest_valid_frames(150) - 5) % 17 == 0


def test_fallback_script_store_and_ledger(tmp_path: Path):
    settings = Settings(data_dir=tmp_path)
    bible = load_show_bible(settings.bible_path)
    store = Store(settings.db_path)
    writer = EpisodeWriter(settings, bible)

    sub = store.add_submission("1999 Haunted Waffle Iron", 50000, "Dave", "Found in Reno")
    assert sub.status == "pending"

    script = writer.fallback_episode(
        requested_item=sub.item_name,
        requested_price=sub.asking_price,
        submitted_by=sub.submitted_by,
    )
    assert len(script.shots) == 7
    assert script.item_name == "1999 Haunted Waffle Iron"
    assert script.asking_price == 50000

    rec = store.save_script(script)
    store.mark_submission_scripted(sub.id, rec.episode_id)
    assert store.next_pending_submission() is None
    assert store.next_unrendered_episode().episode_id == rec.episode_id

    store.set_episode_status(script.episode_id, "ready")
    ledger = store.shop_ledger()
    assert ledger["deals_closed"] == 1
    assert ledger["total_cash_spent"] == script.final_offer


def test_audio_fx_and_overlays(tmp_path: Path):
    settings = Settings(data_dir=tmp_path)
    bible = load_show_bible(settings.bible_path)
    writer = EpisodeWriter(settings, bible)
    script = writer.fallback_episode()

    fx = ensure_audio_fx(tmp_path / "fx")
    for key in ("blues_bumper", "blues_short", "cash_register"):
        assert fx[key].is_file()
        assert fx[key].stat().st_size > 10_000

    bumper = render_bumper_card(script, bible, item_image=None, width=864, height=480, output_path=tmp_path / "bumper.png")
    assert bumper.is_file()

    overlay = render_chyron_overlay(script.shots[0], bible, width=864, height=480, output_path=tmp_path / "overlay.png")
    assert overlay.is_file()
