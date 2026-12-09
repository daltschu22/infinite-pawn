"""LLM-powered multi-archetype comedy scriptwriter for Infinite Pawn (besticandois.com)."""

from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any

import requests

from .config import Settings, nearest_valid_frames
from .models import EpisodeScript, ShotSpec
from .script_corpus import sample_real_deal_excerpts


SYSTEM_PROMPT = """You are the head writer for "INFINITE PAWN" (besticandois.com), a sharp, deadpan American cable reality TV show inspired by Pawn Stars, set at "Gold & Aluminum Pawn" in Las Vegas, Nevada.

STYLE & TONE:
- Study real Pawn Stars: it is NOT just absurd/cursed memes. Half the charm is genuinely fascinating, rare, cool, or oddly specific historical/vintage items — mixed with sharp pawn-shop economics, colorful Las Vegas characters, real back-and-forth haggling, dry humor, and occasional surprises.
- Draw from rich variety: Cold War & Space Race artifacts, golden-era Las Vegas casino memorabilia, Victorian/1800s brass tools & maritime instruments, rare 1970s–90s prototype electronics/arcade gear, Hollywood stunt/movie props, antique musical instruments, sports & motorsport history, obscure Americana, rare first editions, AND occasional wildly bizarre oddities.
- Vary the outcomes: sometimes it's a genuinely rare authentic find worth thousands (and Brick still negotiates hard on margin); sometimes a customer gets a pleasant surprise worth MORE than they asked; sometimes a subtle tell exposes a modern reproduction; sometimes the customer wants a PAWN LOAN instead of selling; sometimes Brick buys it, sometimes the seller walks out!
- Vary the cast spotlight: Brick (sharp bald boss who loves dropping real historical trivia and negotiating), Chumbo (goofy lovable associate who misunderstands history or wants to test-drive/play with the item), and Pops (grumpy silver-haired founder who hates parting with cash and delivers dry one-liners).

CRITICAL TIMING RULE FOR AI VIDEO+AUDIO GENERATION:
Each shot will be rendered as a ~5.2 second video clip with synchronized spoken dialogue.
Therefore, EVERY shot's `dialogue` MUST be **10 to 20 words maximum** (1 or 2 crisp, natural spoken sentences that fit comfortably inside 4.2 seconds!). Never write long monologues.

VISUAL CONTINUITY RULE:
Describe concrete, filmable visual details (facial expressions, hand gestures, the object resting on the black velvet mat on the glass counter). Avoid text on screens or impossible physics.

Return ONLY valid JSON matching the exact schema requested. No markdown fences, no commentary."""


# Six distinct real-Pawn-Stars episode structures so deals never feel formulaic
EPISODE_ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "quick_counter_haggle",
        "weight": 26,
        "uses_expert": False,
        "description": "NO EXPERT. Brick already knows this item's history cold, drops genuine historical trivia himself, and engages in sharp back-and-forth haggling directly at the counter.",
        "beats": [
            ("walk_in", "customer", "Customer sets the item on the counter, introduces it, and names their asking price (or asks for a pawn loan)."),
            ("customer_confessional", "customer", "Customer explains how they got the item and why they're hoping to cash out today."),
            ("brick_history", "brick", "Brick inspects the item closely on the counter and drops a cool, genuinely specific historical fact about it himself."),
            ("haggle_open", "brick", "Brick makes his lowball opening offer explaining margin, overhead, or condition."),
            ("customer_counter", "customer", "Customer pushes back hard with a counter-offer right across the counter."),
            ("haggle_close", "brick", "Brick delivers his final 'meet me here or walk' number (or seals the deal with a handshake)."),
            ("exit_interview", "customer", "Customer in the sunny Las Vegas parking lot reflects on taking the cash or walking out."),
        ],
    },
    {
        "id": "classic_expert",
        "weight": 26,
        "uses_expert": True,
        "description": "CLASSIC BUDDY CALL-IN. Brick isn't 100% sure on authenticity or market value, so he calls in a hyper-specific expert who drops rich history and an appraisal before the haggle.",
        "beats": [
            ("walk_in", "customer", "Customer introduces the intriguing object and states their optimistic asking price."),
            ("customer_confessional", "customer", "Customer shares the family story or wild estate-sale origin of the piece."),
            ("call_buddy", "brick", "Brick squints skeptically and says he's calling a buddy who's an expert in this exact niche."),
            ("expert_appraisal", "expert", "Expert inspects the object closely, drops a fascinating historical detail, and announces the real appraised value."),
            ("brick_confessional", "brick", "Brick confessional explaining shop overhead, niche buyers, or why he still has to buy low."),
            ("haggle_close", "brick", "Brick makes his sharp 'Best I can do is...' offer at the counter (Chumbo chimes in or reacts beside him)."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot sums up the final outcome."),
        ],
    },
    {
        "id": "chumbo_solo_chaos",
        "weight": 16,
        "uses_expert": False,
        "description": "NO EXPERT. Chumbo is working the counter solo, gets wildly excited about the item, and nearly overpays until Brick or Pops steps in to rescue the deal.",
        "beats": [
            ("walk_in", "customer", "Customer brings the cool/quirky item up to Chumbo at the counter and names a high price."),
            ("chumbo_hype", "chumbo", "Chumbo geeks out over the item, misunderstands its history slightly, and wants to buy it immediately."),
            ("pops_intervenes", "pops", "Pops (or Brick) walks over behind the counter, glares at Chumbo, and shuts down Chumbo's excitement bluntly."),
            ("chumbo_confessional", "chumbo", "Chumbo talking-head confessional defending his hilariously terrible business logic."),
            ("haggle_close", "brick", "Brick steps in with a realistic 'Best I can do is...' counter-offer while Chumbo nods sheepishly."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot reacts to dealing with Chumbo and Brick."),
        ],
    },
    {
        "id": "test_drive_demo",
        "weight": 14,
        "uses_expert": False,
        "description": "NO EXPERT. It's a functional vintage gadget, instrument, mechanical curiosity, or novelty piece — Brick insists on testing it live before making an offer.",
        "beats": [
            ("walk_in", "customer", "Customer sets the vintage mechanical/electronic/musical item on the counter and pitches what it does + asking price."),
            ("customer_confessional", "customer", "Customer confessional bragging about its rarity and insisting it still works like new."),
            ("brick_test_call", "brick", "Brick refuses to talk numbers until they actually test it out right now."),
            ("live_demo", "chumbo", "Chumbo eagerly tests or operates the vintage gadget/instrument at the counter with funny chaotic enthusiasm."),
            ("brick_confessional", "brick", "Brick confessional reacting to how the test went and calculating what he can actually sell it for."),
            ("haggle_close", "brick", "Brick hits the customer with a firm 'Best I can do...' offer and closes or passes."),
            ("exit_interview", "customer", "Customer in the Vegas parking lot reflects on the test and the deal."),
        ],
    },
    {
        "id": "instant_fake_pass",
        "weight": 10,
        "uses_expert": False,
        "description": "NO EXPERT, SHORT & PUNCHY (5 shots). Customer brings a bold historical claim, and Brick or Pops spots a glaring physical tell within seconds and passes completely.",
        "beats": [
            ("walk_in", "customer", "Customer confidently presents a supposed high-value historical treasure and asks a huge price."),
            ("customer_confessional", "customer", "Customer explains why they are 100% certain this piece is museum-grade authentic."),
            ("spot_the_fake", "brick", "Brick points out a hilarious, concrete physical giveaway (modern screws, wrong stamp, reproduction casting) with dry wit."),
            ("hard_pass", "pops", "Pops (or Brick) bluntly says they can't put a reproduction in the case and passes with zero offer."),
            ("exit_interview", "customer", "Stunned customer in the sunny parking lot holding their item, still mildly in denial."),
        ],
    },
    {
        "id": "pops_vintage_spotlight",
        "weight": 8,
        "uses_expert": False,
        "description": "NO EXPERT. Pops (the grumpy Old Man) actually loves this old-school piece from his own era and takes over the negotiation while grumbling at Brick.",
        "beats": [
            ("walk_in", "customer", "Customer brings in a classic mid-century, military, maritime, or old-Vegas artifact and asks a steep price."),
            ("pops_nostalgia", "pops", "Pops lights up slightly behind the counter, reminiscing deadpan about using one back in the day."),
            ("pops_confessional", "pops", "Pops talking-head confessional grumbling that nobody makes real craftsmanship anymore, unlike the kids running his shop."),
            ("customer_counter", "customer", "Customer sees Pops likes it and tries to hold firm on a high counter-offer."),
            ("haggle_close", "pops", "Pops gruffly drops a take-it-or-leave-it cash offer — no nonsense, no games."),
            ("exit_interview", "customer", "Customer in the parking lot reacts to haggling with the Old Man."),
        ],
    },
]

ITEM_CATEGORIES = [
    "rare Cold War or Space Race engineering gadget, flight instrument, or scientific tool",
    "golden-era 1950s–1980s Las Vegas casino, lounge, neon, or Rat Pack memorabilia",
    "1800s / Victorian brass mechanical curiosity, pocket timepiece, or maritime navigation tool",
    "obscure 1970s–1990s prototype consumer electronics, retro computer, or vintage arcade gear",
    "classic Hollywood movie/TV prop, stunt gear, or behind-the-scenes studio artifact",
    "unusual antique musical instrument, vintage amplifier, or analog recording gear",
    "rare sports, boxing, rodeo, or motorsport memorabilia with colorful provenance",
    "quirky mid-century Americana, World's Fair collectible, or vintage advertising sign",
    "historic coin, gold bullion oddity, or eccentric antique document/first-edition book",
    "hilariously specific pop-culture or novelty oddity that the owner thinks is worth a fortune",
]


def _format_money(amount: int) -> str:
    return f"${amount:,}"


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM output did not contain a JSON object: {cleaned[:300]}")
    return json.loads(cleaned[start : end + 1])


def _choose_archetype(archetype_id: str | None = None) -> dict[str, Any]:
    if archetype_id:
        for arch in EPISODE_ARCHETYPES:
            if arch["id"] == archetype_id:
                return arch
    weights = [a["weight"] for a in EPISODE_ARCHETYPES]
    return random.choices(EPISODE_ARCHETYPES, weights=weights, k=1)[0]


class EpisodeWriter:
    def __init__(self, settings: Settings, bible: dict[str, Any]):
        self.settings = settings
        self.bible = bible

    def _build_user_prompt(
        self,
        *,
        archetype: dict[str, Any],
        recent_items: list[str],
        ledger_items: list[str],
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
        notes: str = "",
    ) -> str:
        cast = self.bible["cast"]
        category_pick = random.choice(ITEM_CATEGORIES)
        expert_arch = random.choice(self.bible.get("expert_archetypes", ["eccentric museum curator"]))
        recent_block = "\n".join(f"- {name}" for name in recent_items[:25]) or "(none yet)"
        ledger_block = "\n".join(f"- {name}" for name in ledger_items[:8]) or "(shelf is empty)"

        is_instant_pass = archetype["id"] == "instant_fake_pass"
        is_pawn_loan = (not is_instant_pass) and random.random() < 0.15
        authentic_find = (not is_instant_pass) and random.random() < 0.55
        deal_closes = False if is_instant_pass else (random.random() < 0.68)

        forced_ask = int(requested_price) if requested_price and int(requested_price) > 0 else None
        if is_instant_pass:
            sample_ask = forced_ask or random.choice([4500, 12000, 28000, 65000])
            sample_appraised = min(sample_ask, random.choice([20, 35, 50]))
            sample_offer = 0
            outcome_hint = "INSTANT PASS: Brick/Pops exposes an unmistakable tell proving it's a modern reproduction. Offer is $0, deal_closed is false."
        elif authentic_find:
            sample_ask = forced_ask or random.choice([1200, 3500, 6500, 14000, 25000, 48000])
            if random.random() < 0.2:
                sample_appraised = max(1, int(sample_ask * random.uniform(1.15, 1.8)))
            else:
                sample_appraised = max(1, int(sample_ask * random.uniform(0.5, 0.95)))
            sample_offer = max(1, int(sample_appraised * random.uniform(0.35, 0.6)))
            loan_note = " The customer is asking for a short-term PAWN LOAN rather than selling outright." if is_pawn_loan else ""
            outcome_hint = (
                f"GENUINE RARE FIND: The item IS authentic and historically fascinating (real value around ${_format_money(sample_appraised)[1:]}).{loan_note} "
                f"Brick negotiates realistically for shop margin around ${_format_money(sample_offer)[1:]}. "
                + ("The deal CLOSES after tough haggling." if deal_closes else "The customer WALKS OUT holding firm on their price.")
            )
        else:
            sample_ask = forced_ask or random.choice([900, 2500, 8000, 19000, 42000])
            sample_appraised = min(sample_ask, random.choice([30, 65, 120, 240, 450]))
            sample_offer = max(1, int(sample_appraised * random.uniform(0.25, 0.55)))
            outcome_hint = (
                f"REALITY CHECK: Interesting backstory, but condition/rarity/market reality puts true value around ${_format_money(sample_appraised)[1:]}. "
                f"Brick lowballs around ${_format_money(sample_offer)[1:]}. "
                + ("The deal CLOSES." if deal_closes else "The seller WALKS OUT offended.")
            )

        if requested_item:
            price_hint = (
                f" with an EXACT asking_price of {_format_money(forced_ask)} (you MUST set asking_price to {forced_ask})"
                if forced_ask
                else ""
            )
            note_hint = f" Viewer backstory hint: {notes}" if notes else ""
            premise_instruction = (
                f"\nVIEWER SUBMISSION (REQUIRED PREMISE): The customer MUST bring in: "
                f'"{requested_item}"{price_hint}. Submitted by {submitted_by or "a viewer"}.{note_hint}\n'
            )
        else:
            premise_instruction = (
                f"\nCategory inspiration: **{category_pick}**.\n"
                "Invent a brand-new, visually striking, genuinely intriguing or uniquely quirky historical/vintage item. "
                "Do NOT overuse 'cursed' or 'haunted' clichés, and do NOT repeat anything from the recent items list.\n"
            )

        exit_vibes = random.choice([
            "grabbing a steak dinner downtown",
            "putting the cash toward fixing their truck",
            "trying their luck at blackjack on Fremont Street",
            "putting it back in the garage for another ten years",
            "listing it online for collectors instead",
            "treating their spouse to a Vegas show tonight",
            "heading straight to the craps table",
            "buying a giant yard-long drink on the Strip",
        ])

        shots_schema = []
        for idx, (beat, default_speaker, guidance) in enumerate(archetype["beats"], start=1):
            shots_schema.append(
                {
                    "index": idx,
                    "beat": beat,
                    "speaker": default_speaker,
                    "dialogue": f"10-20 words: {guidance}",
                    "action": "Concrete physical gesture/expression while speaking.",
                    "camera": "Broadcast reality-TV shot framing.",
                }
            )

        expert_fields = (
            f'  "expert_name": "Full name with title",\n'
            f'  "expert_credential": "Hyper-specific 4-7 word credential in ALL CAPS",\n'
            f'  "expert_visual_prompt": "Photorealistic candid reality-TV portrait of the expert ({expert_arch})",\n'
            f'  "expert_voice": "Concise voice description (pitch, cadence, personality)",\n'
            if archetype["uses_expert"]
            else '  "expert_name": "",\n  "expert_credential": "",\n  "expert_visual_prompt": "",\n  "expert_voice": "",\n'
        )

        corpus_dir = self.settings.data_dir / "script_corpus"
        real_excerpts = sample_real_deal_excerpts(corpus_dir, count=2, max_chars=750)
        style_reference_block = ""
        if real_excerpts:
            joined = "\n\n---\n\n".join(real_excerpts)
            style_reference_block = (
                "\nAUTHENTIC SHOW VOICE & HAGGLING RHYTHM REFERENCE (real Pawn Stars transcript excerpts — "
                "study the dry humor, short punchy sentences, Vegas cadence, and negotiation phrasing; "
                "DO NOT copy the specific items below, invent your own fresh item):\n"
                f"{joined}\n"
            )

        return f"""Write one complete episode of INFINITE PAWN using archetype: **{archetype['id']}**
Archetype rule: {archetype['description']}
{premise_instruction}
Outcome requirement: {outcome_hint}
Suggested exit-interview vibe (vary freely): {exit_vibes}
{style_reference_block}
Fixed Regular Cast:
- Brick ({cast['brick']['chyron_title']}): {cast['brick']['role']}
- Chumbo ({cast['chumbo']['chyron_title']}): {cast['chumbo']['role']}
- Pops ({cast['pops']['chyron_title']}): {cast['pops']['role']}

Recent items already used (DO NOT repeat):
{recent_block}

Items currently sitting in the shop (optional brief callback):
{ledger_block}

Return ONE JSON object with this EXACT structure ({len(shots_schema)} shots matching the exact beats below):
{{
  "archetype": "{archetype['id']}",
  "title": "Short punchy episode title (3-6 words)",
  "item_name": "Full item name (under 65 chars)",
  "item_visual_prompt": "Detailed photorealistic studio description of the physical object alone on a black velvet mat, concrete shapes, patina, colors, materials, no text overlays",
  "asking_price": {sample_ask},
  "appraised_value": {sample_appraised},
  "final_offer": {sample_offer},
  "deal_closed": {str(deal_closes).lower()},
  "bumper_tagline": "Short dramatic cable-TV teaser under 70 chars",
  "history_facts": [
    "Short punchy Pawn-Stars-style historical trivia bullet #1 about this item (12-20 words)",
    "Short punchy historical trivia bullet #2 about its rarity, maker, or era (12-20 words)"
  ],
  "customer_name": "Distinct first name (vary gender, age, background)",
  "customer_occupation": "Realistic or quirky 2-4 word occupation",
  "customer_visual_prompt": "Photorealistic candid reality-TV portrait description of the customer (age, clothing, hair, expression, Las Vegas casual vibe)",
  "customer_voice": "Concise voice description (pitch, accent, energy)",
{expert_fields}  "shots": {json.dumps(shots_schema, indent=2)}
}}

Double-check that EVERY `dialogue` string is crisp and natural (10-20 words max) so it finishes cleanly inside a 5-second video clip!"""

    def _hydrate_episode(
        self,
        raw: dict[str, Any],
        *,
        submitted_by: str = "",
        requested_price: int | None = None,
        episode_id: str | None = None,
    ) -> EpisodeScript:
        cast = self.bible["cast"]
        ep_id = episode_id or f"ep_{uuid.uuid4().hex[:8]}"
        if requested_price and int(requested_price) > 0:
            asking = int(requested_price)
        else:
            asking = max(1, int(raw.get("asking_price", 5000)))
        appraised = max(0, int(raw.get("appraised_value", 0)))
        final_offer = max(0, int(raw.get("final_offer", 0)))
        deal_closed = bool(raw.get("deal_closed", final_offer > 0))

        item_name = str(raw["item_name"]).strip()
        customer_name = str(raw.get("customer_name", "Gary")).strip()
        customer_occ = str(raw.get("customer_occupation", "Las Vegas Collector")).strip()
        customer_voice = str(raw.get("customer_voice", "earnest everyday American voice")).strip()
        expert_name = str(raw.get("expert_name", "")).strip()
        expert_cred = str(raw.get("expert_credential", "")).strip()
        expert_voice = str(raw.get("expert_voice", "dry scholarly voice")).strip()

        default_frames = nearest_valid_frames(self.settings.video_frames)
        style = self.bible["show"]["visual_style"]

        beat_table: dict[str, dict[str, Any]] = {
            "walk_in": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": item_name.upper()[:54],
                "chyron_subtitle": f"{customer_name.upper()} • {customer_occ.upper()}",
                "chyron_badge": f"ASKING: {_format_money(asking)}",
                "sting_before": "",
            },
            "customer_confessional": {
                "set_name": "confessional",
                "cast_refs": ["customer"],
                "include_item": False,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": customer_occ.upper(),
                "chyron_badge": "",
                "sting_before": "blues_short",
            },
            "brick_history": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": cast["brick"]["chyron_title"],
                "chyron_badge": "INSPECTION",
                "sting_before": "",
            },
            "call_buddy": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": cast["brick"]["chyron_title"],
                "chyron_badge": "CALLING A BUDDY",
                "sting_before": "",
            },
            "expert_appraisal": {
                "set_name": "counter_wide",
                "cast_refs": ["expert"],
                "include_item": True,
                "chyron_title": (expert_name or "SPECIALIST APPRAISER").upper(),
                "chyron_subtitle": (expert_cred or "INDEPENDENT HISTORIAN").upper()[:62],
                "chyron_badge": f"APPRAISAL: {_format_money(appraised)}",
                "sting_before": "blues_short",
            },
            "brick_confessional": {
                "set_name": "confessional",
                "cast_refs": ["brick"],
                "include_item": False,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": cast["brick"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "",
            },
            "chumbo_hype": {
                "set_name": "counter_wide",
                "cast_refs": ["chumbo"],
                "include_item": True,
                "chyron_title": cast["chumbo"]["name"].upper(),
                "chyron_subtitle": cast["chumbo"]["chyron_title"],
                "chyron_badge": "SOLO AT COUNTER",
                "sting_before": "blues_short",
            },
            "chumbo_confessional": {
                "set_name": "confessional",
                "cast_refs": ["chumbo"],
                "include_item": False,
                "chyron_title": cast["chumbo"]["name"].upper(),
                "chyron_subtitle": cast["chumbo"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "",
            },
            "pops_intervenes": {
                "set_name": "counter_wide",
                "cast_refs": ["pops", "chumbo"],
                "include_item": True,
                "chyron_title": cast["pops"]["name"].upper(),
                "chyron_subtitle": cast["pops"]["chyron_title"],
                "chyron_badge": "NOT SO FAST",
                "sting_before": "blues_short",
            },
            "pops_nostalgia": {
                "set_name": "counter_wide",
                "cast_refs": ["pops"],
                "include_item": True,
                "chyron_title": cast["pops"]["name"].upper(),
                "chyron_subtitle": cast["pops"]["chyron_title"],
                "chyron_badge": "OLD SCHOOL",
                "sting_before": "",
            },
            "pops_confessional": {
                "set_name": "confessional",
                "cast_refs": ["pops"],
                "include_item": False,
                "chyron_title": cast["pops"]["name"].upper(),
                "chyron_subtitle": cast["pops"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "blues_short",
            },
            "brick_test_call": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": "LET'S SEE IF IT WORKS",
                "chyron_badge": "TEST TIME",
                "sting_before": "",
            },
            "live_demo": {
                "set_name": "counter_wide",
                "cast_refs": ["chumbo", "brick"],
                "include_item": True,
                "chyron_title": "LIVE COUNTER TEST",
                "chyron_subtitle": item_name.upper()[:60],
                "chyron_badge": "TESTING",
                "sting_before": "blues_short",
            },
            "spot_the_fake": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": "AUTHENTICITY CHECK",
                "chyron_subtitle": f"{cast['brick']['name'].upper()} SPOTS A TELL",
                "chyron_badge": "RED FLAG",
                "sting_before": "blues_short",
            },
            "hard_pass": {
                "set_name": "counter_wide",
                "cast_refs": ["pops", "brick"],
                "include_item": True,
                "chyron_title": "HARD PASS",
                "chyron_subtitle": f"ASKING {_format_money(asking)}  •  NO OFFER",
                "chyron_badge": "NO DEAL",
                "sting_before": "",
            },
            "haggle_open": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": f"OPENING OFFER: {_format_money(max(1, int(final_offer * 0.7)) if final_offer else 10)}",
                "chyron_subtitle": f"ASKING {_format_money(asking)}",
                "chyron_badge": "NEGOTIATING",
                "sting_before": "blues_short",
            },
            "customer_counter": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": "HOLDING FIRM ON PRICE",
                "chyron_badge": "COUNTER-OFFER",
                "sting_before": "",
            },
            "haggle": {
                "set_name": "counter_wide",
                "cast_refs": ["brick", "chumbo"],
                "include_item": True,
                "chyron_title": f"BEST I CAN DO: {_format_money(final_offer)}" if final_offer else "PASSING ON THIS ONE",
                "chyron_subtitle": f"ASKING {_format_money(asking)}" + (f"  •  APPRAISED {_format_money(appraised)}" if appraised else ""),
                "chyron_badge": "DEAL!" if deal_closed else "NO DEAL",
                "sting_before": "blues_short",
            },
            "haggle_close": {
                "set_name": "counter_wide",
                "cast_refs": ["brick", "chumbo"],
                "include_item": True,
                "chyron_title": f"BEST I CAN DO: {_format_money(final_offer)}" if final_offer else "NO OFFER",
                "chyron_subtitle": f"ASKING {_format_money(asking)}" + (f"  •  VALUE {_format_money(appraised)}" if appraised else ""),
                "chyron_badge": "DEAL!" if deal_closed else "NO DEAL",
                "sting_before": "blues_short",
            },
            "exit_interview": {
                "set_name": "parking_lot",
                "cast_refs": ["customer"],
                "include_item": not deal_closed,
                "chyron_title": (
                    f"SOLD FOR {_format_money(final_offer)}"
                    if deal_closed
                    else "WALKED OUT • NO DEAL"
                ),
                "chyron_subtitle": f"{customer_name.upper()} • OUTSIDE {self.bible['show']['shop_name']}",
                "chyron_badge": "CASH PAID" if deal_closed else "NO DEAL",
                "sting_before": "cash_register" if deal_closed else "blues_short",
            },
        }

        hydrated_shots: list[ShotSpec] = []
        raw_shots = raw.get("shots") or []
        for idx, rs in enumerate(raw_shots, start=1):
            beat = str(rs.get("beat", "walk_in"))
            cfg = beat_table.get(beat, beat_table["walk_in"])
            speaker = str(rs.get("speaker", "brick")).lower()
            if speaker in cast:
                speaker_display = cast[speaker]["name"]
                voice_desc = cast[speaker]["voice"]
            elif speaker == "expert" and expert_name:
                speaker_display = expert_name
                voice_desc = expert_voice
            else:
                speaker = "customer"
                speaker_display = customer_name
                voice_desc = customer_voice

            cast_refs = list(cfg["cast_refs"])
            if speaker not in cast_refs:
                cast_refs.insert(0, speaker)
            cast_refs = cast_refs[:2]

            action = str(rs.get("action", "")).strip()
            camera = str(rs.get("camera", "medium shot, subtle handheld broadcast camera")).strip()
            dialogue = str(rs.get("dialogue", "")).strip().strip('"')

            ref_parts = []
            img_num = 2
            for role_key in cast_refs:
                if role_key == "brick":
                    ref_parts.append(f"the bald pawn shop owner from image {img_num}")
                elif role_key == "chumbo":
                    ref_parts.append(f"the goofy heavyset associate in a backwards cap from image {img_num}")
                elif role_key == "pops":
                    ref_parts.append(f"the grumpy silver-haired elderly founder from image {img_num}")
                elif role_key == "expert":
                    ref_parts.append(f"the specialist appraiser from image {img_num}")
                else:
                    ref_parts.append(f"the walk-in customer from image {img_num}")
                img_num += 1

            item_clause = ""
            if cfg["include_item"]:
                if beat == "exit_interview":
                    item_clause = f" casually holding the exact object from image {img_num} ({item_name})"
                else:
                    item_clause = (
                        f" with the exact object from image {img_num} ({item_name}) resting naturally "
                        f"on the narrow glass display counter between them"
                    )

            if cfg["set_name"] == "confessional":
                scene_clause = (
                    f"Candid broadcast television confessional interview frame of {ref_parts[0]} "
                    f"from chest up against the softly blurred pawn shop bokeh background from image 1, "
                    f"angled slightly 15 degrees off-camera speaking naturally to an unseen producer."
                )
            elif cfg["set_name"] == "parking_lot":
                scene_clause = (
                    f"Tight waist-up handheld broadcast television outdoor interview of {ref_parts[0]} "
                    f"in the bright Las Vegas parking lot from image 1{item_clause}, building and palm trees "
                    f"heavily blurred out of focus behind them, talking slightly off-camera."
                )
            elif len(ref_parts) >= 2:
                scene_clause = (
                    f"Candid three-quarter broadcast reality-TV shot inside the pawn shop from image 1 "
                    f"showing {ref_parts[0]} and {ref_parts[1]} standing together behind the narrow glass "
                    f"jewelry counter{item_clause}, looking angled toward the customer off-frame (not into the lens). {action}"
                )
            else:
                position = (
                    "behind the narrow glass display counter angled 3/4 toward the customer off-frame"
                    if speaker in ("brick", "chumbo", "pops")
                    else "on the customer side of the narrow glass counter angled 3/4 toward the pawn owner off-frame"
                )
                scene_clause = (
                    f"Candid three-quarter broadcast reality-TV shot inside the pawn shop from image 1 "
                    f"showing {ref_parts[0]} standing {position}{item_clause}, looking across the counter (not at the camera). {action}"
                )

            keyframe_prompt = f"{scene_clause} {camera}. {style}"

            hydrated_shots.append(
                ShotSpec(
                    index=idx,
                    beat=beat,
                    set_name=cfg["set_name"],
                    speaker=speaker,
                    speaker_display=speaker_display,
                    voice_description=voice_desc,
                    dialogue=dialogue,
                    action=action,
                    camera=camera,
                    keyframe_prompt=keyframe_prompt,
                    include_item=bool(cfg["include_item"]),
                    cast_refs=cast_refs,
                    chyron_title=cfg["chyron_title"],
                    chyron_subtitle=cfg["chyron_subtitle"],
                    chyron_badge=cfg["chyron_badge"],
                    frames=default_frames,
                    sting_before=cfg["sting_before"],
                )
            )

        return EpisodeScript(
            episode_id=ep_id,
            title=str(raw.get("title") or item_name[:48]).strip(),
            item_name=item_name,
            item_visual_prompt=str(raw.get("item_visual_prompt") or f"Photorealistic photo of {item_name}").strip(),
            asking_price=asking,
            appraised_value=appraised,
            final_offer=final_offer,
            deal_closed=deal_closed,
            customer_name=customer_name,
            customer_occupation=customer_occ,
            customer_visual_prompt=str(
                raw.get("customer_visual_prompt")
                or f"Candid reality TV portrait of {customer_name}, an everyday Las Vegas pawn shop customer"
            ).strip(),
            customer_voice=customer_voice,
            expert_name=expert_name,
            expert_credential=expert_cred,
            expert_visual_prompt=str(raw.get("expert_visual_prompt") or "").strip(),
            expert_voice=expert_voice,
            bumper_tagline=str(
                raw.get("bumper_tagline")
                or f"WILL BRICK MAKE A DEAL AT {_format_money(asking)}?"
            ).strip().upper(),
            history_facts=[str(x).strip() for x in (raw.get("history_facts") or []) if str(x).strip()][:2],
            submitted_by=submitted_by,
            shots=hydrated_shots,
        )

    def write_episode(
        self,
        *,
        recent_items: list[str] | None = None,
        ledger_items: list[str] | None = None,
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
        notes: str = "",
        archetype_id: str | None = None,
        allow_fallback: bool = True,
    ) -> EpisodeScript:
        """Generate a full structured episode script via the configured OpenAI-compatible LLM."""
        archetype = _choose_archetype(archetype_id)
        user_prompt = self._build_user_prompt(
            archetype=archetype,
            recent_items=recent_items or [],
            ledger_items=ledger_items or [],
            requested_item=requested_item,
            requested_price=requested_price,
            submitted_by=submitted_by,
            notes=notes,
        )
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.92,
            "max_tokens": 3000,
            "reasoning_effort": "low",
        }

        try:
            resp = requests.post(
                f"{self.settings.llm_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=180,
            )
            if resp.status_code == 400 and "reasoning_effort" in resp.text:
                payload.pop("reasoning_effort", None)
                resp = requests.post(
                    f"{self.settings.llm_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=180,
                )
            resp.raise_for_status()
            body = resp.json()
            message = body["choices"][0]["message"]
            content = message.get("content") or ""
            raw = _extract_json(content)
            if len(raw.get("shots") or []) < 4:
                raise ValueError(f"Expected >=4 shots, got {len(raw.get('shots') or [])}")
            return self._hydrate_episode(raw, submitted_by=submitted_by, requested_price=requested_price)
        except Exception:
            if not allow_fallback:
                raise
            return self.fallback_episode(
                requested_item=requested_item,
                requested_price=requested_price,
                submitted_by=submitted_by,
            )

    def fallback_episode(
        self,
        *,
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
    ) -> EpisodeScript:
        """Deterministic seed fallback when the LLM endpoint is offline."""
        seed = random.choice(self.bible["seed_premises"])
        item = requested_item or seed["item"]
        asking = requested_price or int(seed["asking_price"])
        appraised = max(150, int(asking * 0.55))
        offer = max(50, int(appraised * 0.45))
        cust = seed["customer_name"]
        occ = seed["customer_occupation"]
        raw = {
            "archetype": "quick_counter_haggle",
            "title": item[:42],
            "item_name": item,
            "item_visual_prompt": (
                f"Photorealistic macro broadcast photo of {item} resting on a black velvet appraisal mat, "
                "authentic vintage patina, fluorescent pawn shop lighting, crisp detail."
            ),
            "asking_price": asking,
            "appraised_value": appraised,
            "final_offer": offer,
            "deal_closed": True,
            "bumper_tagline": f"RARE HISTORY AT {_format_money(asking)} — WILL THEY SHAKE ON IT?",
            "customer_name": cust,
            "customer_occupation": occ,
            "customer_visual_prompt": (
                f"Candid broadcast reality TV portrait of {cust}, a hopeful 45-year-old collector "
                "wearing a casual collared shirt inside a Las Vegas pawn shop."
            ),
            "customer_voice": "earnest everyday American voice with hopeful inflection",
            "expert_name": "",
            "expert_credential": "",
            "expert_visual_prompt": "",
            "expert_voice": "",
            "shots": [
                {
                    "index": 1,
                    "beat": "walk_in",
                    "speaker": "customer",
                    "dialogue": f"I brought in this {item[:40]}. I'm hoping to get {_format_money(asking)} for it today.",
                    "action": "Sets the object carefully onto the black velvet mat and looks hopeful.",
                    "camera": "Medium shot across glass pawn counter, handheld broadcast camera",
                },
                {
                    "index": 2,
                    "beat": "customer_confessional",
                    "speaker": "customer",
                    "dialogue": "It sat in my grandfather's cedar chest for forty years, so I figured Vegas was the right place.",
                    "action": "Nods earnestly while speaking slightly off-camera.",
                    "camera": "Medium close-up talking-head confessional shot",
                },
                {
                    "index": 3,
                    "beat": "brick_history",
                    "speaker": "brick",
                    "dialogue": "You don't see original patina like this often. Collectors love the serial stamp right on the base.",
                    "action": "Brick turns the item over thoughtfully under the fluorescent lights.",
                    "camera": "Medium reverse shot behind the glass pawn counter",
                },
                {
                    "index": 4,
                    "beat": "haggle_open",
                    "speaker": "brick",
                    "dialogue": f"It's a niche piece and it'll sit in my case for months. I can start at {_format_money(int(offer * 0.7))}.",
                    "action": "Brick leans on the counter with a wry smile.",
                    "camera": "Medium shot behind the glass pawn counter",
                },
                {
                    "index": 5,
                    "beat": "customer_counter",
                    "speaker": "customer",
                    "dialogue": f"That's way too low for something this rare. Meet me closer to {_format_money(int(asking * 0.75))}.",
                    "action": "Crosses arms and shakes head politely across the counter.",
                    "camera": "Medium shot across the counter toward customer",
                },
                {
                    "index": 6,
                    "beat": "haggle_close",
                    "speaker": "brick",
                    "dialogue": f"Best I can do is {_format_money(offer)} cash right now, take it or leave it. We got a deal?",
                    "action": "Brick extends a hand across the counter while Chumbo watches from the side.",
                    "camera": "Medium counter shot showing Brick behind the glass counter",
                },
                {
                    "index": 7,
                    "beat": "exit_interview",
                    "speaker": "customer",
                    "dialogue": f"Didn't hit {_format_money(asking)}, but {_format_money(offer)} cash is solid. Time for a good steak dinner downtown.",
                    "action": "Squints in harsh Las Vegas sunlight holding a folded stack of bills.",
                    "camera": "Outdoor handheld medium shot in bright Las Vegas parking lot",
                },
            ],
        }
        return self._hydrate_episode(raw, submitted_by=submitted_by)
