"""Extract the full Pawn Stars Closed-Caption script corpus, segment real deals, and build LLM fine-tuning (SFT) datasets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import logging
from pathlib import Path
import random
import re
from typing import Any

import requests

from .config import Settings
from .dataset import CaptionCue, extract_srt
from .dialogue import MAX_SPOKEN_WORDS
from .training_data import episode_key, is_validation, round_robin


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


def _dialogue_row(d: dict[str, Any]) -> dict[str, Any] | None:
    if not d.get("has_negotiation"):
        return None
    lines = d["transcript"].splitlines()
    if len(lines) < 16:
        return None
    split_at = min(6, max(3, len(lines) // 5))
    opening = "\n".join(lines[:split_at])
    continuation = "\n".join(lines[split_at:])
    return {
        "deal_id": d["deal_id"],
        "episode": d["episode"],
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


def extract_script_corpus(
    source_dir: Path,
    output_dir: Path,
    *,
    workers: int = 8,
    reuse: bool = False,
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
    ep_path = output_dir / "episodes.jsonl"
    deals_path = output_dir / "deals.jsonl"
    cached = set()
    if reuse and ep_path.exists() and deals_path.exists():
        by_name = {ep.name: ep for ep in episodes}
        for rec in map(json.loads, ep_path.read_text(encoding="utf-8").splitlines()):
            ep = by_name.get(rec["episode"])
            if ep and ep.parent.name == rec["season"] and ep.stat().st_mtime_ns <= ep_path.stat().st_mtime_ns:
                ep_records.append(rec)
                cached.add(ep.name)
        all_deals.extend(d for d in map(json.loads, deals_path.read_text(encoding="utf-8").splitlines())
                         if d["episode"] in cached)
        if len(all_deals) != sum(rec["deal_count"] for rec in ep_records):
            raise ValueError("Inconsistent episode and deal cache. Rebuild without --reuse.")
        log.info("Reusing %d captioned episodes", len(cached))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_extract_one_episode_script, ep): ep for ep in episodes if ep.name not in cached}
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
    raw_sft_rows = [row for d in all_deals if (row := _dialogue_row(d))]

    raw_sft_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_sft_rows),
        encoding="utf-8",
    )

    stats = {
        "episodes_scanned": len(episodes),
        "episodes_reused": len(cached),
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


def sample_show_references(
    corpus_dir: Path, *, item: str, expert: bool, sold: bool, comedic: bool,
) -> list[str]:
    """Choose whole visits from separate episodes. Never trim a closing exchange."""
    path = corpus_dir / "references.json"
    if not path.exists():
        return sample_real_deal_excerpts(corpus_dir, count=2, max_chars=750)
    pool = json.loads(path.read_text(encoding="utf-8"))
    words = set(re.findall(r"[a-z]{4,}", item.lower()))

    def score(row):
        overlap = words.intersection(re.findall(r"[a-z]{4,}", row["item"].lower()))
        return (random.random() + 0.5 * bool(overlap) + 0.3 * (row["expert"] == expert)
                + 0.15 * (row["sold"] == sold) + 0.4 * (comedic and row["banter"]))

    budget = 28000
    selected = []
    episodes = set()
    for row in sorted(pool, key=score, reverse=True):
        if row["episode"] in episodes or is_validation(row["episode"]):
            continue
        if row["item"].casefold() == item.casefold():
            continue
        text = row["transcript"]
        if len(text) > budget - 2600 * max(0, 5 - len(selected)):
            continue
        selected.append(text)
        budget -= len(text)
        episodes.add(row["episode"])
        if len(selected) == 8:
            break
    return selected


def _validate_script(script: dict[str, Any]) -> None:
    if not isinstance(script.get("item_name"), str) or not script["item_name"].strip():
        raise ValueError("Missing item")
    if not isinstance(script.get("history_facts"), list) or not all(isinstance(f, str) for f in script["history_facts"]):
        raise ValueError("Missing history facts")
    if not isinstance(script.get("deal_closed"), bool):
        raise ValueError("Expected a boolean outcome")
    for key in ("asking_price", "final_offer", "appraised_value"):
        if type(script.get(key)) is not int or script[key] < 0:
            raise ValueError(f"Invalid {key}")
    if not script["asking_price"] or (script["deal_closed"] and not script["final_offer"]):
        raise ValueError("Missing ask or agreed price")
    shots = script.get("shots")
    if not isinstance(shots, list) or len(shots) < 4:
        raise ValueError("Incomplete deal")
    shop = {"brick", "chumbo", "corey", "pops"}
    speakers = set()
    for shot in shots:
        speakers.add(shot["speaker"])
        if not isinstance(shot["dialogue"], str) or not shot["dialogue"].strip():
            raise ValueError("Missing dialogue")
    if not speakers & shop or "customer" not in speakers or speakers - shop - {"customer", "expert"}:
        raise ValueError("Invalid speaker lineup")


def _transcript_hash(deal: dict) -> str:
    return sha256(deal["transcript"].encode()).hexdigest()


def build_structured_writer_sft(
    corpus_dir: Path,
    settings: Settings,
    *,
    max_deals: int = 250,
    prepare_only: bool = False,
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
    if max_deals < 1:
        raise ValueError("max_deals must be positive")
    # Keep duplicate transcripts (reruns) on one side of the split.
    deals = list({_transcript_hash(d): d for d in deals}.values())
    by_id = {d["deal_id"]: d for d in deals}
    # An appraisal and a closing offer often straddle a commercial break. Use the
    # closing act as the anchor and recover the setup from that same episode only.
    episodes_path = corpus_dir / "episodes.jsonl"
    episodes = {}
    if episodes_path.is_file():
        with episodes_path.open(encoding="utf-8") as stream:
            episodes = {(r["season"], r["episode"]): r["transcript"] for r in map(json.loads, stream)}

    def earlier_dialogue(deal: dict) -> str:
        full = episodes.get((deal.get("season"), deal["episode"]), "")
        start = full.find(deal["transcript"])
        if start <= 0:
            return ""
        return full[max(0, start - 18000):start].strip()

    def context_hash(deal: dict) -> str:
        return sha256(earlier_dialogue(deal).encode()).hexdigest()

    neg_deals = [d for d in deals if d.get("has_negotiation")]
    random.Random(42).shuffle(neg_deals)
    # Prefer sections with actual prices without excluding verbal offers or walkaways.
    neg_deals.sort(key=lambda d: min(3, len(d.get("money_mentions", []))), reverse=True)

    out_path = corpus_dir / "structured_sft.jsonl"
    scripts: dict[str, dict] = {}
    skipped = set()
    stale = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(ln)
                did = obj["deal_id"]
                if did not in by_id:
                    continue
                deal = by_id[did]
                # Legacy rows saw at most 3,200 characters. Rebuild truncated or changed ones.
                digest = obj.get("transcript_sha256")
                truncated = not digest and len(deal["transcript"]) > 3200
                if truncated or (digest and digest != _transcript_hash(deal)):
                    stale.add(did)
                    continue
                if obj.get("context_sha256") and obj["context_sha256"] != context_hash(deal):
                    stale.add(did)
                    continue
                if obj.get("skip") is True:
                    if obj.get("context_sha256") or not earlier_dialogue(deal):
                        skipped.add(did)
                    continue
                parsed = json.loads(obj["messages"][2]["content"])
                _validate_script(parsed)
                scripts[did] = parsed
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                continue

    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    sys_distill = (
        "Convert each deal transcript into a complete Infinite Pawn JSON script. Use the speaker keys "
        "brick, corey, chumbo, pops, customer and expert. Let the negotiation determine the length, "
        "from 5 to 16 shots. "
        "Preserve the authentic item, real history trivia, real verbal cadence, dry Vegas humor, and real haggle numbers, "
        "adapting cast names (Rick->Brick, Corey->Hoss, Chumlee->Chumbo, Old Man->Pops). "
        f"Keep complete answers together up to {MAX_SPOKEN_WORDS} spoken words. Keep brief questions short. "
        "Use counter_question for the shop asking about the item, walk_in for the seller's introduction "
        "and customer_ask for the seller's original asking price. Preserve how the seller got the item. "
        "Transcripts can switch items, recap a visit, or break for commercials. Pick the first deal that "
        "ends in the TARGET section with a sale, rejection or walkaway. Use EARLIER dialogue only to "
        "recover that item's backstory, original ask and appraisal. Ignore other visits and any deal "
        "already concluded before TARGET. Preserve real prices and the actual outcome. Never invent "
        'a resolution. If none can be recovered, return {"skip":true}. Return ONLY valid JSON.'
    )

    schema_hint = (
        '{"archetype": "quick_counter_haggle|classic_expert|chumbo_solo_chaos|test_drive_demo|instant_fake_pass|pops_vintage_spotlight", '
        '"title": "...", "item_name": "...", "item_visual_prompt": "...", '
        '"asking_price": 1000, "appraised_value": 600, "final_offer": 300, "deal_closed": true, '
        '"bumper_tagline": "...", "history_facts": ["fact 1", "fact 2"], '
        '"customer_name": "...", "customer_occupation": "...", "customer_visual_prompt": "...", "customer_voice": "...", '
        '"expert_name": "", "expert_credential": "", "expert_visual_prompt": "", "expert_voice": "", '
        '"shots": [{"index": 1, "beat": "counter_question", "speaker": "brick", "dialogue": "...", "action": "...", "camera": "..."}]}'
    )

    remaining = [d for d in neg_deals if d["deal_id"] not in scripts and d["deal_id"] not in skipped]
    todo = list(round_robin(remaining, lambda d: episode_key(d["episode"])))
    todo = [] if prepare_only else todo[:max(0, max_deals - len(scripts))]
    if todo:
        log.info("Distilling %d remaining deals (%d usable already)", len(todo), len(scripts))
    created = 0

    def _distill_one(deal: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        did = deal["deal_id"]
        prompt = (
            f"Convert this real Pawn Stars deal transcript into our exact Infinite Pawn JSON schema:\n{schema_hint}\n\n"
            f"EARLIER dialogue (context only):\n{earlier_dialogue(deal)}\n\n"
            f"TARGET (use the first deal concluded here):\n{deal['transcript']}"
        )
        payload = {
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": sys_distill},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 3600,
        }
        if settings.llm_model == "spark":
            payload.update(chat_template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"})
        else:
            payload["reasoning_effort"] = "none"
        try:
            resp = requests.post(f"{settings.llm_url}/chat/completions", headers=headers, json=payload, timeout=360)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Truncated model response")
            raw = (choice["message"].get("content") or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            s, e = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[s : e + 1])
            if parsed.get("skip") is True:
                return did, {"deal_id": did, "transcript_sha256": _transcript_hash(deal),
                             "context_sha256": context_hash(deal), "skip": True}
            _validate_script(parsed)

            item_name = str(parsed["item_name"]).strip()
            asking = int(parsed.get("asking_price") or 1000)
            arch = str(parsed.get("archetype") or "quick_counter_haggle")
            train_row = {
                "deal_id": did,
                "episode": deal["episode"],
                "transcript_sha256": _transcript_hash(deal),
                "context_sha256": context_hash(deal),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the head writer for INFINITE PAWN (besticandois.com), a sharp, authentic "
                            "Las Vegas pawn-shop reality TV show trained on hundreds of real episodes. "
                            "Return ONLY valid episode JSON with natural, varied speaking turns."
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

    if todo:
        with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for label, train_row in pool.map(_distill_one, todo):
                if train_row is None:
                    continue
                fh.write(json.dumps(train_row, ensure_ascii=False) + "\n")
                fh.flush()
                if train_row.get("skip"):
                    skipped.add(train_row["deal_id"])
                    continue
                scripts[train_row["deal_id"]] = json.loads(train_row["messages"][2]["content"])
                created += 1
                if created % 10 == 0:
                    log.info("Distilled %d structured SFT deals (latest: %s)", len(scripts), label)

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
            if any(re.search(rf"\b{re.escape(k)}s?\b", blob) for k in kws):
                return label
        return "rare historical artifact, vintage Americana, or quirky collectible"

    def assemble(validation: bool) -> dict[str, Any]:
        combined_lines = []
        open_ended_count = walkin_count = 0
        examples = [(did, ep) for did, ep in sorted(scripts.items())
                    if is_validation(by_id[did]["episode"]) == validation]
        random.Random(1337).shuffle(examples)
        for idx, (did, parsed_ep) in enumerate(examples):
            arch = str(parsed_ep.get("archetype") or "quick_counter_haggle")
            item_name = str(parsed_ep.get("item_name") or "").strip()
            asking = int(parsed_ep.get("asking_price") or 1000)
            deal_closed = bool(parsed_ep.get("deal_closed", True))
            outcome_str = "closes the deal" if deal_closed else "walks out with no deal"

            # 2 out of every 3 structured examples train open-ended infinite invention from broad category;
            # 1 out of every 3 trains viewer "Bring Your Own Item" exact-premise adaptation.
            if idx % 3 != 0:
                cat = _infer_open_category(parsed_ep)
                user_prompt = (
                    f'Invent a brand-new, historically interesting or quirky item in the broad category "{cat}" '
                    f'and write a complete INFINITE PAWN episode using archetype "{arch}" where the customer '
                    f'{outcome_str}.'
                )
                open_ended_count += 1
            else:
                user_prompt = (
                    f'Write a complete INFINITE PAWN episode using archetype "{arch}" for viewer walk-in item: '
                    f'"{item_name}" (exact asking price ${asking:,}).'
                )
                walkin_count += 1
            sys_msg = (
                "You are the head writer for INFINITE PAWN (besticandois.com), an endless Las Vegas "
                "pawn-shop reality TV show. Invent endlessly fresh, authentic deals grounded in real "
                "Pawn Stars pacing, historical trivia, dry Vegas wit, and realistic haggling. "
                "Introduce the object and its story before bargaining. Vary the length of each turn. "
                "Return ONLY valid episode JSON."
            )
            combined_lines.append(
                json.dumps(
                    {
                        "deal_id": did,
                        "episode": by_id[did]["episode"],
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": json.dumps(parsed_ep, ensure_ascii=False)},
                        ]
                    },
                    ensure_ascii=False,
                )
            )
        raw = [row for d in deals if is_validation(d["episode"]) == validation and (row := _dialogue_row(d))]
        random.Random(42).shuffle(raw)
        # Keep the dialogue share near 35% even during partial rebuilds.
        cap = int(len(examples) * 0.55)
        selected_raw = list(round_robin(raw, lambda row: episode_key(row["episode"])))[:cap]
        combined_lines.extend(json.dumps(row, ensure_ascii=False) for row in selected_raw)
        random.Random(42).shuffle(combined_lines)
        path = corpus_dir / ("writer_validation.jsonl" if validation else "writer_sft.jsonl")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(line + "\n" for line in combined_lines), encoding="utf-8")
        tmp.replace(path)
        return {
            "open_ended_examples": open_ended_count,
            "viewer_walkin_examples": walkin_count,
            "raw_dialogue_examples": len(selected_raw),
            "combined_sft_examples": len(combined_lines),
            "writer_sft_path": str(path),
        }

    if not scripts:
        raise ValueError("No usable structured scripts. Run build-writer-sft with the writer available.")
    return {
        "structured_deals_total": len(scripts),
        "structured_newly_created": created,
        "structured_needing_full_transcript": len(stale - scripts.keys() - skipped),
        "skipped_incomplete_deals": len(skipped),
        "eligible_deals": len(neg_deals),
        **assemble(False),
        "validation": assemble(True),
    }
