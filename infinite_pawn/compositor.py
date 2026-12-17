"""FFmpeg + Pillow broadcast compositor: History-Channel chyrons, Vegas bumper cards, blues stings, and episode stitching."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import subprocess
import tempfile
import textwrap
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import cast_denoise
from .audio_fx import ensure_audio_fx, opening_tracks
from .config import Settings
from .db import Store
from .media_checks import FPS, SEGMENT_FRAMES, check_media, picture_frames, streams
from .media_library import write_metadata
from .models import EpisodeScript, ShotSpec
from .shot_timing import BUMPER_FRAMES, CARD_FRAMES


log = logging.getLogger(__name__)

FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REG_CANDIDATES
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


# Keep the voice centered. The source may be mono or a generated stereo room recording.
_DIALOGUE_INPUT = (
    "aresample=44100,aformat=channel_layouts=stereo,"
    "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,highpass=f=65"
)


def dialogue_filter(clip: Path) -> str:
    """Measure a cut once and apply fixed gain, preserving dynamics within each line."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(clip), "-map", "0:a:0",
         "-af", _DIALOGUE_INPUT + ",loudnorm=print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    stats, _ = json.JSONDecoder().raw_decode(result.stderr[result.stderr.rindex("{"):])
    loudness, peak = float(stats["input_i"]), float(stats["input_tp"])
    gain = min(-17 - loudness, -2 - peak, 9) if math.isfinite(loudness) and math.isfinite(peak) else 0
    return f"{_DIALOGUE_INPUT},volume={gain:.3f}dB"


def probe_duration(video_path: Path) -> float:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    return float(data.get("format", {}).get("duration") or 0.0)


def probe_stream_durations(video_path: Path) -> tuple[float, float]:
    """Return (video_duration_sec, audio_duration_sec) from ffprobe stream headers."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    fmt_dur = float(data.get("format", {}).get("duration") or 0.0)
    v_dur = 0.0
    a_dur = 0.0
    for st in data.get("streams") or []:
        ctype = st.get("codec_type")
        try:
            sdur = float(st.get("duration") or 0.0)
        except (TypeError, ValueError):
            sdur = 0.0
        if ctype == "video":
            v_dur = max(v_dur, sdur or fmt_dur)
        elif ctype == "audio":
            a_dur = max(a_dur, sdur or fmt_dur)
    return v_dur, a_dur


def _draw_channel_bug(draw: ImageDraw.ImageDraw, bible: dict[str, Any], width: int) -> None:
    """Draw the persistent top-right LIVE channel bug onto an RGBA overlay."""
    scale = width / 864.0
    bug_font = _load_font(max(11, int(13 * scale)), bold=True)
    bug_label = str(bible["show"].get("domain") or bible["show"]["title"]).upper()
    lb = draw.textbbox((0, 0), bug_label, font=bug_font)
    bug_w = (lb[2] - lb[0]) + int(36 * scale)
    bug_h = int(30 * scale)
    bug_x = width - bug_w - int(18 * scale)
    bug_y = int(14 * scale)
    draw.rounded_rectangle(
        [bug_x, bug_y, bug_x + bug_w, bug_y + bug_h],
        radius=int(4 * scale),
        fill=(14, 12, 10, 185),
        outline=(212, 168, 67, 235),
        width=max(1, int(2 * scale)),
    )
    dot_r = int(4.5 * scale)
    dot_cx = bug_x + int(14 * scale)
    dot_cy = bug_y + bug_h // 2
    draw.ellipse([dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r], fill=(225, 45, 45, 255))
    draw.text((dot_cx + int(10 * scale), bug_y + int(7 * scale)), bug_label, font=bug_font, fill=(246, 224, 152, 245))


def render_channel_bug(
    bible: dict[str, Any],
    *,
    width: int,
    height: int,
    output_path: Path,
) -> Path:
    """Create a transparent RGBA PNG containing only the persistent top-right channel bug (never fades)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    _draw_channel_bug(draw, bible, width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return output_path


def render_chyron_overlay(
    shot: ShotSpec,
    bible: dict[str, Any],
    *,
    width: int,
    height: int,
    output_path: Path,
    include_bug: bool = True,
) -> Path:
    """Create a transparent RGBA PNG with reality-TV brass lower-third chyron (and optional corner channel bug)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    scale = width / 864.0

    if include_bug:
        _draw_channel_bug(draw, bible, width)

    # --- Lower-third History-Channel style brass chyron ---
    if shot.chyron_title or shot.chyron_subtitle:
        pad_x = int(24 * scale)
        bar_h = int(68 * scale)
        bar_y = height - bar_h - int(22 * scale)
        bar_w = int(width * 0.68)

        # Dark charcoal main plate with gold trim
        draw.rounded_rectangle(
            [pad_x, bar_y, pad_x + bar_w, bar_y + bar_h],
            radius=int(5 * scale),
            fill=(16, 14, 12, 215),
            outline=(206, 158, 52, 245),
            width=max(1, int(2 * scale)),
        )
        # Left solid metallic gold accent stripe
        stripe_w = int(8 * scale)
        draw.rectangle([pad_x, bar_y, pad_x + stripe_w, bar_y + bar_h], fill=(224, 176, 62, 255))
        # Subtle gold horizontal divider
        draw.line(
            [(pad_x + stripe_w + int(10 * scale), bar_y + int(39 * scale)), (pad_x + bar_w - int(12 * scale), bar_y + int(39 * scale))],
            fill=(206, 158, 52, 130),
            width=1,
        )

        title_font = _load_font(max(14, int(19 * scale)), bold=True)
        sub_font = _load_font(max(11, int(13 * scale)), bold=False)
        tx = pad_x + stripe_w + int(12 * scale)
        max_title_w = max(80, bar_w - stripe_w - int(24 * scale))

        title_text = shot.chyron_title[:56]
        while len(title_text) > 8 and draw.textbbox((0, 0), title_text, font=title_font)[2] > max_title_w:
            title_text = title_text[:-2].rstrip() + "…"
        sub_text = shot.chyron_subtitle[:70]
        while len(sub_text) > 8 and draw.textbbox((0, 0), sub_text, font=sub_font)[2] > max_title_w:
            sub_text = sub_text[:-2].rstrip() + "…"
        # Subtle drop shadow + gold/white text
        draw.text((tx + 1, bar_y + int(10 * scale) + 1), title_text, font=title_font, fill=(0, 0, 0, 220))
        draw.text((tx, bar_y + int(10 * scale)), title_text, font=title_font, fill=(252, 223, 132, 255))
        if sub_text:
            draw.text((tx, bar_y + int(44 * scale)), sub_text, font=sub_font, fill=(235, 232, 224, 240))

        # Optional price / verdict badge to the right of the lower-third
        if shot.chyron_badge:
            badge_font = _load_font(max(12, int(15 * scale)), bold=True)
            bbox = draw.textbbox((0, 0), shot.chyron_badge, font=badge_font)
            text_w = bbox[2] - bbox[0]
            badge_w = text_w + int(24 * scale)
            badge_h = int(34 * scale)
            badge_x = min(width - badge_w - int(18 * scale), pad_x + bar_w + int(10 * scale))
            badge_y = bar_y + (bar_h - badge_h) // 2

            badge_upper = shot.chyron_badge.upper()
            if "NO DEAL" in badge_upper or "REJECT" in badge_upper:
                bg_fill = (165, 32, 32, 235)
                border_col = (245, 160, 140, 255)
            elif "DEAL!" in badge_upper or "CASH PAID" in badge_upper:
                bg_fill = (28, 118, 54, 235)
                border_col = (195, 245, 165, 255)
            else:
                bg_fill = (182, 132, 28, 240)
                border_col = (255, 235, 165, 255)

            draw.rounded_rectangle(
                [badge_x, badge_y, badge_x + badge_w, badge_y + badge_h],
                radius=int(4 * scale),
                fill=bg_fill,
                outline=border_col,
                width=max(1, int(2 * scale)),
            )
            draw.text(
                (badge_x + int(12 * scale), badge_y + int(7 * scale)),
                shot.chyron_badge,
                font=badge_font,
                fill=(255, 255, 255, 255),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return output_path


def render_bumper_card(
    script: EpisodeScript,
    bible: dict[str, Any],
    *,
    item_image: Path | None,
    width: int,
    height: int,
    output_path: Path,
) -> Path:
    """Create a 16:9 Vegas Pawn Stars 'UP NEXT' opening title card."""
    scale = width / 864.0
    if item_image and item_image.is_file():
        bg = Image.open(item_image).convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(2, int(4 * scale))))
        veil = Image.new("RGBA", (width, height), (12, 9, 6, 178))
        canvas = Image.alpha_composite(bg, veil)
    else:
        canvas = Image.new("RGBA", (width, height), (18, 14, 10, 255))

    draw = ImageDraw.Draw(canvas)

    # Outer Vegas brass double border
    m = int(18 * scale)
    draw.rectangle([m, m, width - m, height - m], outline=(218, 170, 58, 240), width=max(2, int(3 * scale)))
    m2 = int(26 * scale)
    draw.rectangle([m2, m2, width - m2, height - m2], outline=(160, 120, 38, 150), width=1)

    # Top show banner pill
    shop_name = f"{bible['show']['shop_name']}  •  {bible['show']['city']}"
    pill_font = _load_font(max(12, int(15 * scale)), bold=True)
    pb = draw.textbbox((0, 0), shop_name, font=pill_font)
    pw = (pb[2] - pb[0]) + int(34 * scale)
    ph = int(32 * scale)
    px = (width - pw) // 2
    py = int(48 * scale)
    draw.rounded_rectangle([px, py, px + pw, py + ph], radius=int(4 * scale), fill=(196, 146, 36, 240))
    draw.text((px + int(17 * scale), py + int(7 * scale)), shop_name, font=pill_font, fill=(18, 13, 6, 255))

    # Main item title (wrapped nicely)
    title_font = _load_font(max(22, int(32 * scale)), bold=True)
    lines = textwrap.wrap(script.item_name.upper(), width=28)[:3]
    y_cursor = int(122 * scale)
    for line in lines:
        lb = draw.textbbox((0, 0), line, font=title_font)
        lw = lb[2] - lb[0]
        lx = (width - lw) // 2
        draw.text((lx + 2, y_cursor + 2), line, font=title_font, fill=(0, 0, 0, 220))
        draw.text((lx, y_cursor), line, font=title_font, fill=(255, 232, 154, 255))
        y_cursor += int(42 * scale)

    # Asking price callout
    ask_text = f"ASKING PRICE: ${script.asking_price:,}"
    ask_font = _load_font(max(18, int(24 * scale)), bold=True)
    ab = draw.textbbox((0, 0), ask_text, font=ask_font)
    aw = ab[2] - ab[0]
    ay = max(y_cursor + int(16 * scale), int(272 * scale))
    draw.rounded_rectangle(
        [(width - aw) // 2 - int(18 * scale), ay - int(8 * scale), (width + aw) // 2 + int(18 * scale), ay + int(36 * scale)],
        radius=int(5 * scale),
        fill=(145, 26, 26, 230),
        outline=(255, 200, 110, 240),
        width=max(1, int(2 * scale)),
    )
    draw.text(((width - aw) // 2, ay), ask_text, font=ask_font, fill=(255, 255, 255, 255))

    # Bottom teaser tagline
    tag_font = _load_font(max(12, int(15 * scale)), bold=False)
    tag = script.bumper_tagline[:74]
    tb = draw.textbbox((0, 0), tag, font=tag_font)
    tw = tb[2] - tb[0]
    draw.text(((width - tw) // 2, height - int(76 * scale)), tag, font=tag_font, fill=(236, 228, 210, 240))

    if script.submitted_by:
        sub_font = _load_font(max(11, int(13 * scale)), bold=True)
        sub_txt = f"VIEWER WALK-IN SUBMITTED BY {script.submitted_by.upper()}"
        sb = draw.textbbox((0, 0), sub_txt, font=sub_font)
        draw.text(((width - (sb[2] - sb[0])) // 2, height - int(48 * scale)), sub_txt, font=sub_font, fill=(242, 198, 86, 235))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, quality=95)
    return output_path


def render_history_fact_card(
    script: EpisodeScript,
    *,
    item_image: Path | None,
    width: int,
    height: int,
    output_path: Path,
) -> Path:
    """Render an iconic Pawn-Stars-style black-and-gold beveled historical trivia popup card over the item closeup."""
    scale = width / 864.0
    if item_image and item_image.is_file():
        bg = Image.open(item_image).convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        veil = Image.new("RGBA", (width, height), (8, 6, 4, 82))
        canvas = Image.alpha_composite(bg, veil)
    else:
        canvas = Image.new("RGBA", (width, height), (20, 16, 12, 255))

    draw = ImageDraw.Draw(canvas)

    # Centered beveled dark-charcoal card with double metallic gold trim (modeled on classic cable trivia cards)
    box_w = int(width * 0.62)
    box_h = int(height * 0.56)
    bx0 = (width - box_w) // 2
    by0 = (height - box_h) // 2
    bx1 = bx0 + box_w
    by1 = by0 + box_h

    # Soft drop shadow
    draw.rounded_rectangle(
        [bx0 + int(6 * scale), by0 + int(6 * scale), bx1 + int(6 * scale), by1 + int(6 * scale)],
        radius=int(10 * scale),
        fill=(0, 0, 0, 145),
    )
    draw.rounded_rectangle(
        [bx0, by0, bx1, by1],
        radius=int(10 * scale),
        fill=(22, 18, 12, 232),
        outline=(222, 178, 72, 250),
        width=max(2, int(3 * scale)),
    )
    draw.rounded_rectangle(
        [bx0 + int(6 * scale), by0 + int(6 * scale), bx1 - int(6 * scale), by1 - int(6 * scale)],
        radius=int(7 * scale),
        outline=(152, 118, 42, 190),
        width=max(1, int(1.5 * scale)),
    )

    pad = int(26 * scale)
    title_font = _load_font(max(16, int(21 * scale)), bold=True)
    body_font = _load_font(max(12, int(14 * scale)), bold=False)

    # Title in warm gold
    title_lines = textwrap.wrap(script.item_name, width=34)[:2]
    y = by0 + int(22 * scale)
    for ln in title_lines:
        draw.text((bx0 + pad, y), ln, font=title_font, fill=(248, 212, 114, 255))
        y += int(26 * scale)

    # Subtle gold rule under title
    y += int(6 * scale)
    draw.line([(bx0 + pad, y), (bx1 - pad, y)], fill=(214, 168, 62, 160), width=1)
    y += int(14 * scale)

    facts = script.history_facts or [
        f"Asking price at Gold & Aluminum Pawn: ${script.asking_price:,}.",
        "Authenticity, provenance, and condition make or break every deal.",
    ]
    for fact in facts[:2]:
        wrapped = textwrap.wrap(fact, width=44)[:3]
        for i, line in enumerate(wrapped):
            prefix = "▸ " if i == 0 else "   "
            draw.text((bx0 + pad, y), prefix + line, font=body_font, fill=(242, 236, 224, 245))
            y += int(20 * scale)
        y += int(10 * scale)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, quality=95)
    return output_path


BUMPER_DURATION = BUMPER_FRAMES / FPS


def _video_options(start: int) -> list[str]:
    # Each cut starts with an IDR. Also force IDRs on the episode-wide HLS
    # grid so a stream copy can split on exact boundaries across edit points.
    first = (-start) % SEGMENT_FRAMES
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", str(FPS),
            "-g", str(SEGMENT_FRAMES), "-keyint_min", "1", "-sc_threshold", "0",
            "-flags", "+cgop", "-force_key_frames", f"expr:gte(n,{first}+n_forced*{SEGMENT_FRAMES})"]



class EpisodeCompositor:
    """Stitches rendered talking clips with chyrons, Pawn-Stars fact cards, Vegas bumpers, and blues stings."""

    def __init__(self, settings: Settings, bible: dict[str, Any], *, store: Store | None = None):
        self.settings = settings
        self.bible = bible
        self.store = store or Store(settings.db_path)

    def compose_episode(
        self,
        script: EpisodeScript,
        ep_dir: Path,
        shot_clips: list[Path],
    ) -> tuple[Path, Path, float]:
        """Compose final broadcast MP4 + thumbnail JPG and return (video_path, thumb_path, duration_sec)."""
        w, h = self.settings.video_width, self.settings.video_height
        fx = ensure_audio_fx(self.settings.audio_fx_dir)
        bumper_rock = self.settings.audio_fx_dir / "bumper_rock.wav"
        trivia_riff = self.settings.audio_fx_dir / "trivia_riff.wav"
        trivia_audio = (
            trivia_riff
            if trivia_riff.is_file()
            else (bumper_rock if bumper_rock.is_file() else fx["blues_short"])
        )
        has_real_music = bumper_rock.is_file() or trivia_riff.is_file() or any(self.settings.audio_fx_dir.glob("bed_*.wav"))

        comp_dir = ep_dir / "composed"
        comp_dir.mkdir(parents=True, exist_ok=True)

        if not shot_clips or len(shot_clips) != len(script.shots):
            raise ValueError("Incomplete shot list")
        segments: list[tuple[Path, int]] = []
        cursor = BUMPER_FRAMES
        cut_frames = [picture_frames(streams(clip)[0]) for clip in shot_clips]
        middle = max(2, len(script.shots) // 2)

        # Persistent top-right channel bug (stays rock-steady across bumper, trivia card, and every cut; never fades)
        bug_png = comp_dir / "channel_bug.png"
        render_channel_bug(self.bible, width=w, height=h, output_path=bug_png)

        # The dry title has silent audio. Every cut uses 24-bit ALAC so they can be concatenated losslessly.
        bumper_dur = BUMPER_DURATION
        item_ref = ep_dir / "refs" / "item.png"
        bumper_png = comp_dir / "bumper.png"
        render_bumper_card(script, self.bible, item_image=item_ref, width=w, height=h, output_path=bumper_png)
        bumper_mp4 = comp_dir / "00_bumper.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-framerate", str(FPS), "-loop",
                "1",
                "-t",
                f"{bumper_dur:.8f}",
                "-i",
                str(bumper_png),
                "-framerate", str(FPS), "-loop",
                "1",
                "-t",
                f"{bumper_dur:.8f}",
                "-i",
                str(bug_png),
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-filter_complex",
                f"[0:v]scale={w}:{h},fps=24,fade=t=in:st=0:d=0.2,fade=t=out:st={bumper_dur - 0.25:.2f}:d=0.25[base];"
                f"[1:v]format=rgba[bug];[base][bug]overlay=0:0:shortest=1,format=yuv420p[vout];"
                f"[2:a]atrim=duration={bumper_dur}[aout]",
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *_video_options(0),
                "-c:a",
                "alac",
                "-sample_fmt",
                "s32p",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{bumper_dur:.8f}",
                str(bumper_mp4),
            ],
            check=True,
        )
        segments.append((bumper_mp4, BUMPER_FRAMES))

        # Optional mid-deal Pawn Stars black-and-gold History Trivia Card (inserted after beat 2 or 3!)
        transition = None
        fact_card_mp4: Path | None = None
        if script.history_facts:
            fact_png = comp_dir / "history_fact_card.png"
            render_history_fact_card(script, item_image=item_ref, width=w, height=h, output_path=fact_png)
            fact_card_mp4 = comp_dir / "03b_fact_card.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-framerate", str(FPS), "-loop",
                    "1",
                    "-t",
                    "3.0",
                    "-i",
                    str(fact_png),
                    "-framerate", str(FPS), "-loop",
                    "1",
                    "-t",
                    "3.0",
                    "-i",
                    str(bug_png),
                    "-i",
                    str(trivia_audio),
                    "-filter_complex",
                    f"[0:v]scale={w}:{h},fps=24,fade=t=in:st=0:d=0.2,fade=t=out:st=2.75:d=0.25[base];"
                    f"[1:v]format=rgba[bug];[base][bug]overlay=0:0:shortest=1,format=yuv420p[vout];"
                    " [2:a]atrim=0:3.0,loudnorm=I=-18:TP=-1.5:LRA=9,afade=t=in:st=0:d=0.1,afade=t=out:st=2.6:d=0.4,"
                    "aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    "apad=whole_dur=3.000,atrim=0:3.000[aout]",
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    *_video_options(BUMPER_FRAMES + sum(cut_frames[:middle])),
                    "-c:a",
                    "alac",
                    "-sample_fmt",
                    "s32p",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-t",
                    "3.000",
                    str(fact_card_mp4),
                ],
                check=True,
            )

        speech_filters = [dialogue_filter(clip) for clip in shot_clips]
        cleaned = {}
        if cast_denoise.enabled(self.settings):
            cleaned = cast_denoise.clean_lines(self.settings.data_dir, {
                n: (clip, speech, frames * cast_denoise.RATE // FPS)
                for n, (shot, clip, speech, frames) in enumerate(
                    zip(script.shots, shot_clips, speech_filters, cut_frames, strict=True), 1
                )
                if shot.speaker in self.bible["cast"] and shot.dialogue.strip()
            })

        # 2. Compose each shot with persistent static channel bug + optional fading lower-third chyron
        for position, (shot, raw_clip, frames) in enumerate(zip(script.shots, shot_clips, cut_frames), 1):
            overlay_png = comp_dir / f"overlay_{shot.index:02d}.png"
            render_chyron_overlay(shot, self.bible, width=w, height=h, output_path=overlay_png, include_bug=False)
            out_seg = comp_dir / f"{shot.index:02d}_{shot.beat}.mp4"

            dur = frames / FPS
            sting_key = shot.sting_before
            # Drop the synthetic Karplus-Strong `blues_short` plink over dialogue when real broadcast music is active!
            if sting_key == "blues_short" and has_real_music:
                sting_key = ""
            sting_path = fx.get(sting_key) if sting_key else None

            vfilter = (
                f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1[base];"
                f"[1:v]format=rgba,fade=t=in:st=0.25:d=0.25:alpha=1[ovr];"
                f"[2:v]format=rgba[bug];"
                f"[base][ovr]overlay=0:0:shortest=1[withovr];"
                f"[withovr][bug]overlay=0:0:shortest=1,format=yuv420p[vout]"
            )

            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw_clip),
                "-framerate", str(FPS), "-loop",
                "1",
                "-t",
                f"{dur:.8f}",
                "-i",
                str(overlay_png),
                "-framerate", str(FPS), "-loop",
                "1",
                "-t",
                f"{dur:.8f}",
                "-i",
                str(bug_png),
            ]

            # Keep each audio stream the exact length of its picture before concatenation.
            audio_tail = (
                f"aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"apad=whole_dur={dur:.8f},atrim=0:{dur:.8f}"
            )
            pcm = cleaned.get(position)
            speech = f"[0:a]{speech_filters[position - 1]}"
            if pcm is not None:
                cmd += ["-f", "f32le", "-ar", str(cast_denoise.RATE), "-ac", "1", "-i", "pipe:0"]
                speech = "[3:a]pan=stereo|c0=c0|c1=c0,aresample=44100"
            if sting_path and sting_path.is_file():
                cmd += ["-i", str(sting_path)]
                sting_input = 4 if pcm is not None else 3
                afilter = (
                    f"{speech}[speech];"
                    f"[{sting_input}:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.38[sting];"
                    f"[speech][sting]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,{audio_tail}[aout]"
                )
            else:
                afilter = f"{speech},{audio_tail}[aout]"

            cmd += [
                "-filter_complex",
                f"{vfilter};{afilter}",
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *_video_options(cursor),
                "-c:a",
                "alac",
                "-sample_fmt",
                "s32p",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{dur:.8f}",
                str(out_seg),
            ]
            subprocess.run(cmd, input=pcm, check=True)
            segments.append((out_seg, frames))
            cursor += frames
            if position == middle:
                if fact_card_mp4:
                    segments.append((fact_card_mp4, CARD_FRAMES))
                    cursor += CARD_FRAMES
                transition = (cursor - BUMPER_FRAMES) / FPS

        # Keep the exact score transition for future remixes without individual cuts.
        write_metadata(comp_dir / "timing.json", {
            "intro": bumper_dur, "transition": transition,
            "card_duration": 3.0 if fact_card_mp4 and transition is not None else 0.0,
        })

        # 3. Concatenate bumper + all shots into assembled broadcast MP4
        concat_list = comp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{seg.name}'\nduration {count / FPS:.9f}" for seg, count in segments) + "\n",
            encoding="utf-8",
        )
        final_mp4 = ep_dir / "episode.mp4"
        assembled_mp4 = comp_dir / "assembled_no_bed.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(assembled_mp4),
            ],
            check=True,
        )

        v_dur, a_dur = self.mix_episode_music(script, comp_dir, final_mp4)

        check_media(final_mp4, master_frames=cursor)

        # 4. Crisp thumbnail (use bumper or first shot keyframe)
        thumb_jpg = ep_dir / "thumbnail.jpg"
        Image.open(bumper_png).convert("RGB").save(thumb_jpg, quality=90)

        total_dur = max(v_dur, a_dur)
        log.info("[%s] Composed broadcast episode: %s (v=%.2fs, a=%.2fs)", script.episode_id, final_mp4, v_dur, a_dur)
        return final_mp4, thumb_jpg, total_dur

    def mix_episode_music(self, script: EpisodeScript, comp_dir: Path, output: Path) -> tuple[float, float]:
        """Score a dry assembly, including older assemblies that already contain an opening sting."""
        directory = self.settings.audio_fx_dir
        openings = opening_tracks(directory)
        opening = self.store.opening_cue(script.episode_id, tuple(openings))
        pool = tuple(sorted(p.stem for p in directory.glob("bed_*.wav") if p.is_file()))
        beds = self.store.background_cues(script.episode_id, pool)
        log.info("[%s] Opening: %s; background: %s", script.episode_id, opening, " → ".join(beds) or "none")

        dry = comp_dir / "assembled_no_bed.mp4"
        total = probe_duration(dry)
        timing = comp_dir / "timing.json"
        edit = json.loads(timing.read_text()) if timing.is_file() else {}
        intro = edit.get("intro", 2.6)
        body = total - intro
        if body <= 0:
            raise ValueError(f"Missing episode body in {dry}")
        args = ["ffmpeg", "-v", "error", "-xerror", "-y", "-i", str(dry), "-i", str(openings[opening])]
        fmt = "aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
        filters = [
            f"[1:a]atrim=duration={intro},loudnorm=I=-16:TP=-1.5:LRA=9,{fmt},apad,atrim=duration={intro},"
            f"afade=t=in:d=0.03,afade=t=out:st={intro - 0.35}:d=0.35[theme]",
            f"[0:a]{fmt},atrim=start={intro},asetpts=PTS-STARTPTS[body]",
        ]
        body_label = "[body]"
        if beds:
            # The dry assembly already contains the trivia guitar. The saved transition
            # is the first frame after that card, measured from the end of the intro.
            transition = edit.get("transition")
            card_duration = edit.get("card_duration", 3.0 if script.history_facts else 0.0)
            if transition is None:
                # Legacy assemblies kept the cut files instead of the edit timings.
                middle = max(2, len(script.shots) // 2)
                cuts = [comp_dir / f"{shot.index:02d}_{shot.beat}.mp4" for shot in script.shots[:middle]]
                card = comp_dir / "03b_fact_card.mp4"
                card_duration = probe_duration(card) if script.history_facts and card.is_file() else 0.0
                if cuts and all(p.is_file() for p in cuts):
                    transition = sum(probe_duration(p) for p in cuts) + card_duration

            has_card = transition is not None and 0 < card_duration < transition < body
            tracks = beds * 2 if has_card and len(beds) == 1 else beds
            for cue in tracks:
                args.extend(["-stream_loop", "-1", "-i", str(directory / f"{cue}.wav")])
            bed_label = "[2:a]"
            if has_card:
                before = transition - card_duration
                fade = min(0.4, before, body - transition)
                filters.extend([
                    f"[2:a]{fmt},atrim=duration={before:.8f},afade=t=out:st={before - fade:.8f}:d={fade:.8f},"
                    f"apad=pad_dur={card_duration:.8f}[first]",
                    f"[3:a]{fmt},atrim=duration={body - transition:.8f},afade=t=in:d={fade:.8f}[second]",
                    "[first][second]concat=n=2:v=0:a=1[beds]",
                ])
                bed_label = "[beds]"
            elif len(beds) == 2:
                transition = transition or body / 2
                overlap = min(1.0, body / 4)
                if not overlap <= transition <= body - overlap:
                    transition = body / 2
                filters.extend([
                    f"[2:a]{fmt},atrim=duration={transition + overlap / 2:.6f}[first]",
                    f"[3:a]{fmt},atrim=duration={body - transition + overlap / 2:.6f}[second]",
                    f"[first][second]acrossfade=d={overlap:.6f}[beds]",
                ])
                bed_label = "[beds]"
            filters.extend([
                f"{bed_label}{fmt},atrim=duration={body:.6f},afade=t=in:d=0.6,"
                f"afade=t=out:st={max(0, body - 1.2):.6f}:d=1.2,volume=0.16[score]",
                "[body]asplit=2[dialogue][sidechain]",
                "[score][sidechain]sidechaincompress=threshold=0.03:ratio=4.5:attack=35:release=380[ducked]",
                "[dialogue][ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]",
            ])
            body_label = "[mix]"
        filters.append(f"[theme]{body_label}concat=n=2:v=0:a=1,alimiter=limit=0.95:level=0:latency=1,"
                       f"{fmt},apad,atrim=duration={total:.6f}[aout]")
        # Finish the audio before muxing. Older AAC assemblies can block FFmpeg's video
        # copy queue while the audio filter is waiting for the intro or the next bed.
        with tempfile.TemporaryDirectory(prefix="pawn-score-") as tmp:
            soundtrack = Path(tmp) / "soundtrack.m4a"
            subprocess.run(args + ["-filter_complex", ";".join(filters), "-map", "[aout]",
                                   "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "256k",
                                   str(soundtrack)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-y", "-i", str(dry), "-i", str(soundtrack),
                            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart",
                            str(output)], check=True)
        video, audio = probe_stream_durations(output)
        if min(video, audio) <= 1 or abs(video - audio) > 0.6 or abs(audio - total) > 0.6:
            raise RuntimeError(f"Soundtrack duration mismatch for {output}: video={video}, audio={audio}, source={total}")
        return video, audio
