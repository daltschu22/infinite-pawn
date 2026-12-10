"""Extract the full Pawn Stars Closed-Caption script corpus, segment real deals, and build LLM fine-tuning (SFT) datasets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
from pathlib import Path
import random
import re
import threading
from typing import Any

import requests

from .config import Settings
from .dataset import CaptionCue, extract_srt


log = logging.getLogger(__name__)


INTRO_PHRASES = (
    "i'm rick harrison and this is my pawn shop",
    "this is my pawn shop",
    "everything in here has a story and a price",
    "you never know what is gonna come through that door",
    "you never know what's gonna come through that door",
    "21 years, i've learned one thing",
)


def _clean_line(cue: CaptionCue) -> str:
    txt = re.sub(r"\s+", " ", cue.text).strip()
    if not txt:
        return ""
    if cue.explicit_speaker and cue.speaker:
        return f"[{cue.speaker}] {txt}"
    return txt


def _extract_one_episode_script(ep: Path) -> dict[str, Any] | None:
    cues = extract_srt(ep)
    if len(cues) < 40:
        return None

    # Drop the cold-open title monologue ("I'm Rick Harrison, and this is my pawn shop...")
    filtered: list[CaptionCue] = []
    for c in cues:
        low = c.text.lower()
        if c.start < 65.0 and any(p in low for p in INTRO_PHRASES):
            continue
        if len(c.text.strip()) < 2:
            continue
        filtered.append(c)

    if len(filtered) < 35:
        return None

    # Segment episode into individual deals/acts using natural commercial/scene gaps (>= 8.5s silence)
    # or walk-in boundary phrases ("What do you got", "How can I help you", "Welcome to", "I brought in")
    walkin_re = re.compile(
        r"\b(how can i help you|what do you got|what have you got|what can i do for you|"
        r"what did you bring|i brought in|today i brought|brought in a)\b",
        re.IGNORECASE,
    )

    acts: list[list[CaptionCue]] = []
    current: list[CaptionCue] = []
    for c in filtered:
        if current:
            gap = c.start - current[-1].end
            cur_dur = current[-1].end - current[0].start
            is_new_walkin = cur_dur >= 95.0 and bool(walkin_re.search(c.text))
            if gap >= 8.5 or (cur_dur >= 260.0 and gap >= 3.5) or is_new_walkin:
                if len(current) >= 18:
                    acts.append(current)
                current = []
        current.append(c)
    if len(current) >= 18:
        acts.append(current)

    deals: list[dict[str, Any]] = []
    for act_idx, act in enumerate(acts, start=1):
        lines = [ln for ln in (_clean_line(c) for c in act) if ln]
        full_text = "\n".join(lines)
        words = len(full_text.split())
        if words < 90 or words > 1600:
            continue
        # Count price mentions ($X) so we can prioritize real negotiation deals
        money_mentions = re.findall(r"\$[\d,]+(?:\s*(?:bucks|dollars|grand|thousand|hundred))?", full_text, re.I)
        has_negotiation = len(money_mentions) >= 2 or bool(
            re.search(r"\b(best i can do|how much|give you|take for it|make a deal|call a buddy|expert)\b", full_text, re.I)
        )
        deals.append(
            {
                "deal_id": f"{ep.stem}__act{act_idx:02d}",
                "episode": ep.name,
                "season": ep.parent.name,
                "start_sec": round(act[0].start, 1),
                "end_sec": round(act[-1].end, 1),
                "line_count": len(lines),
                "word_count": words,
                "money_mentions": money_mentions[:10],
                "has_negotiation": has_negotiation,
                "transcript": full_text,
            }
        )

    all_lines = [ln for ln in (_clean_line(c) for c in filtered) if ln]
    return {
        "episode": ep.name,
        "season": ep.parent.name,
        "line_count": len(all_lines),
        "word_count": sum(len(ln.split()) for ln in all_lines),
        "deal_count": len(deals),
        "transcript": "\n".join(all_lines),
        "deals": deals,
    }


def extract_script_corpus(
    source_dir: Path,
    output_dir: Path,
    *,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract every episode's full Closed-Caption script & individual deal segments from source_dir."""
    episodes = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mkv", ".mp4", ".mov")
    )
    if not episodes:
        raise FileNotFoundError(f"No video episodes found in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Extracting full scripts from %d episodes using %d workers...", len(episodes), workers)

    ep_records: list[dict[str, Any]] = []
    all_deals: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_extract_one_episode_script, ep): ep for ep in episodes}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
                if rec:
                    all_deals.extend(rec["deals"])
                    ep_records.append({k: v for k, v in rec.items() if k != "deals"})
            except Exception as exc:
                log.warning("Script extraction failed for %s: %s", futs[fut].name, exc)

    ep_records.sort(key=lambda r: r["episode"])
    all_deals.sort(key=lambda d: d["deal_id"])

    ep_path = output_dir / "episodes.jsonl"
    deals_path = output_dir / "deals.jsonl"
    raw_sft_path = output_dir / "dialogue_sft.jsonl"

    ep_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ep_records),
        encoding="utf-8",
    )
    deals_path.write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in all_deals),
        encoding="utf-8",
    )

    # Also build raw real-dialogue continuation SFT examples immediately (zero LLM cost!)
    raw_sft_rows: list[dict[str, Any]] = []
    for d in all_deals:
        if not d.get("has_negotiation"):
            continue
        lines = d["transcript"].splitlines()
        if len(lines) < 16:
            continue
        split_at = min(6, max(3, len(lines) // 5))
        opening = "\n".join(lines[:split_at])
        continuation = "\n".join(lines[split_at:])
        raw_sft_rows.append(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a staff writer for Pawn Stars in Las Vegas. Write authentic, sharp, funny "
                            "pawn-counter dialogue, historical trivia, appraisals, and realistic haggling."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Continue this Las Vegas pawn shop deal from the opening lines below, keeping exact "
                            "show pacing, dry wit, history details, and haggling rhythm:\n\n" + opening
                        ),
                    },
                    {"role": "assistant", "content": continuation},
                ]
            }
        )

    raw_sft_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_sft_rows),
        encoding="utf-8",
    )

    stats = {
        "episodes_scanned": len(episodes),
        "episodes_with_captions": len(ep_records),
        "total_lines": sum(r["line_count"] for r in ep_records),
        "total_words": sum(r["word_count"] for r in ep_records),
        "total_deals": len(all_deals),
        "negotiation_deals": sum(1 for d in all_deals if d.get("has_negotiation")),
        "raw_dialogue_sft_examples": len(raw_sft_rows),
        "seasons": sorted({r["season"] for r in ep_records}),
        "files": {
            "episodes": str(ep_path),
            "deals": str(deals_path),
            "dialogue_sft": str(raw_sft_path),
        },
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info(
        "Extracted %d episodes (%d words, %d real deals, %d negotiation deals) -> %s",
        stats["episodes_with_captions"],
        stats["total_words"],
        stats["total_deals"],
        stats["negotiation_deals"],
        output_dir,
    )
    return stats


def sample_real_deal_excerpts(
    corpus_dir: Path,
    *,
    count: int = 2,
    max_chars: int = 900,
) -> list[str]:
    """Sample real Pawn Stars negotiation excerpts from deals.jsonl to ground EpisodeWriter's voice & pacing."""
    deals_path = corpus_dir / "deals.jsonl"
    if not deals_path.is_file():
        return []
    candidates: list[dict[str, Any]] = []
    for line in deals_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            if d.get("has_negotiation") and 140 <= int(d.get("word_count", 0)) <= 700:
                candidates.append(d)
        except json.JSONDecodeError:
            continue
    if not candidates:
        return []
    picks = random.sample(candidates, k=min(count, len(candidates)))
    out: list[str] = []
    for p in picks:
        txt = str(p.get("transcript", "")).strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars].rsplit("\n", 1)[0] + "\n..."
        out.append(txt)
    return out


def build_structured_writer_sft(
    corpus_dir: Path,
    settings: Settings,
    *,
    max_deals: int = 250,
    workers: int = 6,
) -> dict[str, Any]:
    """Distill real Pawn Stars deal transcripts into Infinite Pawn structured EpisodeScript JSON SFT pairs via LLM.

    Combines structured JSON deal pairs + raw dialogue continuation pairs into `writer_sft.jsonl` ready for
    LoRA fine-tuning on DGX Spark.
    """
    deals_path = corpus_dir / "deals.jsonl"
    if not deals_path.is_file():
        raise FileNotFoundError(f"Run extract-scripts first; missing {deals_path}")

    deals = [json.loads(ln) for ln in deals_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    neg_deals = [d for d in deals if d.get("has_negotiation") and 150 <= d.get("word_count", 0) <= 950]
    random.Random(42).shuffle(neg_deals)
    selected = neg_deals[:max_deals]

    out_path = corpus_dir / "structured_sft.jsonl"
    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("deal_id"):
                    done_ids.add(obj["deal_id"])
            except json.JSONDecodeError:
                pass

    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    sys_distill = (
        "You convert real Pawn Stars episode transcripts into tight, broadcast-ready 5-to-7-shot JSON scripts "
        "for Infinite Pawn (Gold & Aluminum Pawn; speaker keys brick, corey, chumbo, pops, customer, expert). "
        "Preserve the authentic item, real history trivia, real verbal cadence, dry Vegas humor, and real haggle numbers, "
        "adapting cast names (Rick->Brick, Corey->Hoss, Chumlee->Chumbo, Old Man->Pops) and tightening each shot's dialogue to 10-20 crisp words. "
        "Return ONLY valid JSON."
    )

    schema_hint = (
        '{"archetype": "quick_counter_haggle|classic_expert|chumbo_solo_chaos|test_drive_demo|instant_fake_pass|pops_vintage_spotlight", '
        '"title": "...", "item_name": "...", "item_visual_prompt": "...", '
        '"asking_price": 1000, "appraised_value": 600, "final_offer": 300, "deal_closed": true, '
        '"bumper_tagline": "...", "history_facts": ["fact 1", "fact 2"], '
        '"customer_name": "...", "customer_occupation": "...", "customer_visual_prompt": "...", "customer_voice": "...", '
        '"expert_name": "", "expert_credential": "", "expert_visual_prompt": "", "expert_voice": "", '
        '"shots": [{"index": 1, "beat": "walk_in", "speaker": "customer", "dialogue": "...", "action": "...", "camera": "..."}]}'
    )

    todo = [d for d in selected if d["deal_id"] not in done_ids]
    log.info("Distilling %d remaining deals (%d already done) with %d parallel workers...", len(todo), len(done_ids), workers)
    created = 0
    write_lock = threading.Lock()

    def _distill_one(deal: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        did = deal["deal_id"]
        prompt = (
            f"Convert this real Pawn Stars deal transcript into our exact Infinite Pawn JSON schema:\n{schema_hint}\n\n"
            f"REAL TRANSCRIPT ({deal['episode']}):\n{deal['transcript'][:3200]}"
        )
        payload = {
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": sys_distill},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 2200,
            "reasoning_effort": "none",
        }
        try:
            resp = requests.post(f"{settings.llm_url}/chat/completions", headers=headers, json=payload, timeout=180)
            resp.raise_for_status()
            raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            s, e = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[s : e + 1])
            if not parsed.get("item_name") or len(parsed.get("shots") or []) < 4:
                return did, None

            item_name = str(parsed["item_name"]).strip()
            asking = int(parsed.get("asking_price") or 1000)
            arch = str(parsed.get("archetype") or "quick_counter_haggle")
            train_row = {
                "deal_id": did,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the head writer for INFINITE PAWN (besticandois.com), a sharp, authentic "
                            "Las Vegas pawn-shop reality TV show trained on hundreds of real episodes. "
                            "Return ONLY valid episode JSON with crisp 10-20 word dialogue per shot."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f'Write a complete INFINITE PAWN episode using archetype "{arch}" for item: '
                            f'"{item_name}" (asking ${asking:,}).'
                        ),
                    },
                    {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)},
                ],
            }
            return item_name, train_row
        except Exception as exc:
            log.warning("Skipping deal %s: %s", did, exc)
            return did, None

    with out_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for label, train_row in pool.map(_distill_one, todo):
                if train_row is None:
                    continue
                with write_lock:
                    fh.write(json.dumps(train_row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done_ids.add(train_row["deal_id"])
                    created += 1
                    if created % 10 == 0:
                        log.info("Distilled %d/%d structured SFT deals (latest: %s)", len(done_ids), len(selected), label)

    # Merge structured JSON SFT + raw dialogue SFT into unified `writer_sft.jsonl`.
    # Critically: ~65% of structured examples use OPEN-ENDED category-invention prompts (matching
    # production endless generation) and ~35% use specific viewer walk-in prompts so the LoRA learns
    # infinite original episode creation + Pawn Stars voice/pacing rather than memorizing a fixed item list!
    def _infer_open_category(parsed_ep: dict[str, Any]) -> str:
        blob = f"{parsed_ep.get('item_name', '')} {' '.join(parsed_ep.get('history_facts') or [])}".lower()
        rules = [
            (("guitar", "piano", "horn", "violin", "amp", "record", "vinyl", "band", "jukebox", "elvis"), "vintage musical instrument, studio gear, or music memorabilia"),
            (("gun", "rifle", "pistol", "sword", "dagger", "helmet", "military", "war", "cannon", "navy", "army", "medal"), "historic military, wartime, or antique arms memorabilia"),
            (("car", "truck", "motorcycle", "harley", "drag", "racing", "bike", "engine", "hot rod", "nascar"), "classic motorsport, vintage vehicle, or mechanical garage artifact"),
            (("coin", "gold", "silver", "watch", "rolex", "ring", "jewelry", "diamond", "bullion", "dollar"), "rare coin, antique timepiece, jewelry, or precious-metal collectible"),
            (("book", "letter", "signed", "autograph", "map", "document", "bible", "newspaper", "comic", "poster"), "rare historic document, signed first edition, comic, or print artifact"),
            (("movie", "film", "prop", "hollywood", "tv", "star", "casino", "vegas", "neon", "arcade", "pinball", "toy"), "classic Hollywood prop, Las Vegas memorabilia, or retro pop-culture collectible"),
            (("baseball", "football", "boxing", "jersey", "trophy", "olympic", "championship", "ball", "ring"), "rare sports memorabilia with colorful provenance"),
            (("space", "nasa", "apollo", "flight", "radio", "computer", "camera", "clock", "brass", "compass", "telegraph"), "vintage engineering gadget, scientific instrument, or mechanical curiosity"),
        ]
        for kws, label in rules:
            if any(k in blob for k in kws):
                return label
        return "rare historical artifact, vintage Americana, or quirky collectible"

    combined_path = corpus_dir / "writer_sft.jsonl"
    combined_lines: list[str] = []
    open_ended_count = 0
    walkin_count = 0
    if out_path.is_file():
        struct_rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng_prompt = random.Random(1337)
        for idx, obj in enumerate(struct_rows):
            msgs = obj.get("messages") or []
            if len(msgs) < 3:
                continue
            try:
                parsed_ep = json.loads(msgs[2]["content"])
            except Exception:
                parsed_ep = {}
            arch = str(parsed_ep.get("archetype") or "quick_counter_haggle")
            item_name = str(parsed_ep.get("item_name") or "").strip()
            asking = int(parsed_ep.get("asking_price") or 1000)
            deal_closed = bool(parsed_ep.get("deal_closed", True))
            outcome_str = "closes the deal" if deal_closed else "walks out with no deal"

            # 2 out of every 3 structured examples train open-ended infinite invention from broad category;
            # 1 out of every 3 trains viewer "Bring Your Own Item" exact-premise adaptation.
            if idx % 3 != 0 and parsed_ep:
                cat = _infer_open_category(parsed_ep)
                user_prompt = (
                    f'Invent a brand-new, historically interesting or quirky item in the broad category "{cat}" '
                    f'and write a complete INFINITE PAWN episode using archetype "{arch}" where the customer '
                    f'{outcome_str}. Keep every shot to 10-20 crisp spoken words.'
                )
                open_ended_count += 1
            else:
                user_prompt = (
                    f'Write a complete INFINITE PAWN episode using archetype "{arch}" for viewer walk-in item: '
                    f'"{item_name}" (exact asking price ${asking:,}). Keep every shot to 10-20 crisp spoken words.'
                )
                walkin_count += 1
            sys_msg = (
                "You are the head writer for INFINITE PAWN (besticandois.com), an endless Las Vegas "
                "pawn-shop reality TV show. Invent endlessly fresh, authentic deals grounded in real "
                "Pawn Stars pacing, historical trivia, dry Vegas wit, and realistic haggling. "
                "Return ONLY valid episode JSON."
            )
            combined_lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": msgs[2]["content"]},
                        ]
                    },
                    ensure_ascii=False,
                )
            )
            _ = rng_prompt  # deterministic split
    raw_sft_path = corpus_dir / "dialogue_sft.jsonl"
    raw_added = 0
    if raw_sft_path.is_file():
        raw_lines = [ln for ln in raw_sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        random.Random(42).shuffle(raw_lines)
        # Mix ~35% raw real-show dialogue continuations for authentic cadence alongside structured JSON
        cap = max(100, int(len(combined_lines) * 0.55))
        selected_raw = raw_lines[:cap]
        raw_added = len(selected_raw)
        combined_lines.extend(selected_raw)

    random.Random(42).shuffle(combined_lines)
    combined_path.write_text("\n".join(combined_lines) + ("\n" if combined_lines else ""), encoding="utf-8")
    return {
        "structured_deals_total": len(done_ids),
        "structured_newly_created": created,
        "open_ended_examples": open_ended_count,
        "viewer_walkin_examples": walkin_count,
        "raw_dialogue_examples": raw_added,
        "combined_sft_examples": len(combined_lines),
        "writer_sft_path": str(combined_path),
    }
