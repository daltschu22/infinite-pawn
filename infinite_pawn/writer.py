"""LLM-powered comedy scriptwriter for Infinite Pawn episodes."""

from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any

import requests

from .config import Settings, nearest_valid_frames
from .models import EpisodeScript, ShotSpec


SYSTEM_PROMPT = """You are the head comedy writer for "INFINITE PAWN", a surreal, deadpan American cable reality TV parody of Pawn Stars set at "Gold & Aluminum Pawn" in Las Vegas, Nevada.

Every episode is ONE complete, absurd pawn shop deal with:
- A bizarrely specific, funny, visually distinctive object with completely ridiculous "historical" provenance.
- A delusional walk-in customer with an absurdly inflated asking price (usually $10,000 to $250,000) and a funny mundane occupation.
- Brick (the skeptical bald pawn shop owner) who always says some variation of "Let me call a buddy of mine who's an expert in [absurdly hyper-specific niche]".
- A hyper-serious, overqualified buddy/expert who examines the item with deadpan fake history and drops a hilarious appraisal.
- Brick's confessional explaining why taking the item is a massive risk ("it's gonna sit in my shop forever, I gotta pay overhead, frame it, dust it...").
- A brutal lowball haggle ("Best I can do is...") with Chumbo (goofy lovable associate) chiming in with a hilariously oblivious remark or terrible idea.
- A sun-baked Las Vegas parking-lot exit interview where the customer rationalizes walking away with pocket change (or refusing and going to the buffet).

CRITICAL TIMING RULE FOR AI VIDEO+AUDIO GENERATION:
Each shot will be rendered as a ~5.2 second video clip with synchronized spoken dialogue.
Therefore, EVERY shot's `dialogue` MUST be **10 to 20 words maximum** (1 or 2 punchy, natural spoken sentences that fit comfortably inside 4.2 seconds!). NEVER write long monologues. Make every word land like a joke.

VISUAL CONTINUITY RULE:
Describe concrete, filmable visual details (facial expression, hand gestures, object sitting on the black velvet mat on the glass counter). Avoid text on screens or impossible physics.

Return ONLY valid JSON matching the exact schema requested. No markdown fences, no commentary."""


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


class EpisodeWriter:
    def __init__(self, settings: Settings, bible: dict[str, Any]):
        self.settings = settings
        self.bible = bible

    def _build_user_prompt(
        self,
        *,
        recent_items: list[str],
        ledger_items: list[str],
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
        notes: str = "",
    ) -> str:
        cast = self.bible["cast"]
        expert_arch = random.choice(self.bible.get("expert_archetypes", ["eccentric museum curator"]))
        deal_closes = random.random() < 0.72
        recent_block = "\n".join(f"- {name}" for name in recent_items[:20]) or "(none yet)"
        ledger_block = "\n".join(f"- {name}" for name in ledger_items[:8]) or "(shelf is empty)"

        premise_instruction = ""
        if requested_item:
            price_hint = f" (asking around ${_format_money(requested_price)[1:]})" if requested_price else ""
            note_hint = f" Viewer backstory hint: {notes}" if notes else ""
            premise_instruction = (
                f"\nVIEWER SUBMISSION (REQUIRED PREMISE): The customer MUST bring in: "
                f'"{requested_item}"{price_hint}. Submitted by {submitted_by or "a viewer"}.{note_hint}\n'
            )
        else:
            premise_instruction = (
                "\nInvent a brand-new, hilariously specific, completely original absurd object "
                "(e.g., bizarrely cursed 1980s/90s consumer object, dubious Vegas/regional historical artifact, "
                "botched celebrity prop, fake military/sports relic, or absurd novelty gadget). "
                "Do NOT reuse any item from the recent list.\n"
            )

        outcome_hint = (
            "The deal MUST CLOSE at a hilariously tiny lowball price (e.g., $7 to $85, or ~1-5% of asking)."
            if deal_closes
            else "The customer MUST WALK OUT offended by Brick's absurdly tiny offer (NO DEAL)."
        )

        return f"""Write one complete 7-shot episode of INFINITE PAWN.
{premise_instruction}
Outcome requirement: {outcome_hint}
Suggested expert archetype: {expert_arch}

Fixed Regular Cast:
- Brick ({cast['brick']['chyron_title']}): {cast['brick']['role']}
- Chumbo ({cast['chumbo']['chyron_title']}): {cast['chumbo']['role']}
- Pops ({cast['pops']['chyron_title']}): {cast['pops']['role']}

Recent items already used (DO NOT repeat):
{recent_block}

Cursed items currently sitting on the shop shelf (optional funny reference):
{ledger_block}

Return ONE JSON object with this EXACT structure:
{{
  "title": "Short punchy episode title (3-6 words, e.g. 'The Haunted Umpire Tamagotchi')",
  "item_name": "Full absurd item name (under 65 chars)",
  "item_visual_prompt": "Detailed photorealistic studio description of the physical object alone on a black velvet mat, concrete shapes, colors, materials, wear and tear, no text overlays",
  "asking_price": 45000,
  "appraised_value": 18,
  "final_offer": 14,
  "deal_closed": {str(deal_closes).lower()},
  "bumper_tagline": "Short dramatic cable-TV teaser under 70 chars (e.g. 'WILL BRICK PAY $45,000 FOR CURSED 90s PLASTIC?')",
  "customer_name": "First name only",
  "customer_occupation": "Funny 2-4 word mundane/weird occupation",
  "customer_visual_prompt": "Photorealistic candid reality-TV portrait description of the customer (age, clothing, hair, expression, Las Vegas casual vibe)",
  "customer_voice": "Concise voice description (pitch, accent, energy, e.g. 'earnest nasally Midwestern male voice')",
  "expert_name": "Full name with title (e.g. 'Dr. Melvin Krantz')",
  "expert_credential": "Absurdly hyper-specific 4-7 word credential in ALL CAPS",
  "expert_visual_prompt": "Photorealistic candid reality-TV portrait description of the expert wearing distinctive attire/glasses/gloves",
  "expert_voice": "Concise voice description (e.g. 'pompous dry academic male voice with crisp enunciation')",
  "shots": [
    {{
      "index": 1,
      "beat": "walk_in",
      "speaker": "customer",
      "dialogue": "10-20 words: Customer introduces the absurd item and their delusional asking price.",
      "action": "Concrete physical gesture at the pawn counter while speaking.",
      "camera": "Medium shot across glass pawn counter, subtle handheld reality TV camera"
    }},
    {{
      "index": 2,
      "beat": "customer_confessional",
      "speaker": "customer",
      "dialogue": "10-20 words: Customer deadpan-explains the ridiculous fake backstory/provenance.",
      "action": "Looking slightly off-camera, earnest confident nods and hand gestures.",
      "camera": "Medium close-up talking-head confessional shot, shallow depth of field"
    }},
    {{
      "index": 3,
      "beat": "call_buddy",
      "speaker": "brick",
      "dialogue": "10-20 words: Brick squints skeptically and says he's calling a buddy who's an expert in this hyper-specific niche.",
      "action": "Brick leans over the glass counter, gently taps the item with one finger, smirks skeptically.",
      "camera": "Medium reverse shot behind pawn counter, handheld broadcast framing"
    }},
    {{
      "index": 4,
      "beat": "expert_appraisal",
      "speaker": "expert",
      "dialogue": "10-20 words: Expert delivers hilarious deadpan fake historical fact AND announces the real appraised value.",
      "action": "Expert inspects the item closely with a jeweler's loupe and white gloves, looks up seriously.",
      "camera": "Medium two-shot at the glass counter focusing on the expert holding the item"
    }},
    {{
      "index": 5,
      "beat": "brick_confessional",
      "speaker": "brick",
      "dialogue": "10-20 words: Brick explains why he can't pay retail because it'll sit in his shop forever.",
      "action": "Brick shrugs knowingly toward the off-camera interviewer with a dry chuckle.",
      "camera": "Medium close-up talking-head confessional shot against blurred pawn shelves"
    }},
    {{
      "index": 6,
      "beat": "haggle",
      "speaker": "brick",
      "dialogue": "10-20 words: Brick makes his humiliating 'Best I can do is...' offer (can include quick jab at Chumbo).",
      "action": "Brick leans on the counter holding out fingers for his lowball offer while Chumbo leans in grinning awkwardly beside him.",
      "camera": "Medium counter shot showing Brick and Chumbo behind the counter with the item in front"
    }},
    {{
      "index": 7,
      "beat": "exit_interview",
      "speaker": "customer",
      "dialogue": "10-20 words: Customer in blinding parking lot sun sums up taking the tiny cash or walking out to hit a Vegas buffet.",
      "action": "Customer squints in harsh desert sunlight outside the shop holding a crumpled dollar bill or their item.",
      "camera": "Medium outdoor handheld shot in sun-bleached Las Vegas parking lot"
    }}
  ]
}}

Double-check that EVERY `dialogue` string is concise (10-20 words) so it fits cleanly in 5 seconds of speech!"""

    def _hydrate_episode(
        self,
        raw: dict[str, Any],
        *,
        submitted_by: str = "",
        episode_id: str | None = None,
    ) -> EpisodeScript:
        cast = self.bible["cast"]
        ep_id = episode_id or f"ep_{uuid.uuid4().hex[:8]}"
        asking = max(1, int(raw.get("asking_price", 25000)))
        appraised = max(0, int(raw.get("appraised_value", 25)))
        final_offer = max(1, int(raw.get("final_offer", 12)))
        deal_closed = bool(raw.get("deal_closed", True))

        item_name = str(raw["item_name"]).strip()
        customer_name = str(raw.get("customer_name", "Gary")).strip()
        customer_occ = str(raw.get("customer_occupation", "Las Vegas Walk-In")).strip()
        customer_voice = str(raw.get("customer_voice", "earnest everyday American voice")).strip()
        expert_name = str(raw.get("expert_name", "Dr. Melvin Krantz")).strip()
        expert_cred = str(raw.get("expert_credential", "INDEPENDENT ODDITIES AUTHENTICATOR")).strip()
        expert_voice = str(raw.get("expert_voice", "dry deadpan academic male voice")).strip()

        default_frames = nearest_valid_frames(self.settings.video_frames)
        style = self.bible["show"]["visual_style"]

        beat_defaults: dict[str, dict[str, Any]] = {
            "walk_in": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": item_name.upper()[:56],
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
            "call_buddy": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": cast["brick"]["chyron_title"],
                "chyron_badge": "CALLING AN EXPERT",
                "sting_before": "",
            },
            "expert_appraisal": {
                "set_name": "counter_wide",
                "cast_refs": ["expert"],
                "include_item": True,
                "chyron_title": expert_name.upper(),
                "chyron_subtitle": expert_cred.upper()[:64],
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
            "haggle": {
                "set_name": "counter_wide",
                "cast_refs": ["brick", "chumbo"],
                "include_item": True,
                "chyron_title": f"BEST I CAN DO: {_format_money(final_offer)}",
                "chyron_subtitle": f"ASKING {_format_money(asking)}  •  APPRAISED {_format_money(appraised)}",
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
                "chyron_badge": "CASH PAID" if deal_closed else "REJECTED",
                "sting_before": "cash_register" if deal_closed else "blues_short",
            },
        }

        hydrated_shots: list[ShotSpec] = []
        raw_shots = raw.get("shots") or []
        for idx, rs in enumerate(raw_shots, start=1):
            beat = str(rs.get("beat", "walk_in"))
            cfg = beat_defaults.get(beat, beat_defaults["walk_in"])
            speaker = str(rs.get("speaker", "brick")).lower()
            if speaker in cast:
                speaker_display = cast[speaker]["name"]
                voice_desc = cast[speaker]["voice"]
            elif speaker == "expert":
                speaker_display = expert_name
                voice_desc = expert_voice
            else:
                speaker = "customer"
                speaker_display = customer_name
                voice_desc = customer_voice

            action = str(rs.get("action", "")).strip()
            camera = str(rs.get("camera", "medium shot, subtle handheld broadcast camera")).strip()
            dialogue = str(rs.get("dialogue", "")).strip().strip('"')

            # Build clear composition prompt for Qwen-Image-2.1-Turbo multi-reference editing
            # image 1 is always the set, subsequent images are cast_refs and optionally item
            ref_parts = []
            img_num = 2
            cast_refs = list(cfg["cast_refs"])
            for role_key in cast_refs:
                if role_key == "brick":
                    ref_parts.append(f"the bald pawn shop owner from image {img_num}")
                elif role_key == "chumbo":
                    ref_parts.append(f"the goofy heavyset associate in a backwards cap from image {img_num}")
                elif role_key == "pops":
                    ref_parts.append(f"the grumpy elderly founder from image {img_num}")
                elif role_key == "expert":
                    ref_parts.append(f"the specialist appraiser from image {img_num}")
                else:
                    ref_parts.append(f"the walk-in customer from image {img_num}")
                img_num += 1

            item_clause = ""
            if cfg["include_item"]:
                if beat == "exit_interview":
                    item_clause = f" carrying the exact object from image {img_num} ({item_name}) in their hands"
                else:
                    item_clause = (
                        f" with the exact object from image {img_num} ({item_name}) placed prominently "
                        f"on the black velvet appraisal mat on the glass counter in the foreground"
                    )

            if cfg["set_name"] == "confessional":
                scene_clause = (
                    f"Place {ref_parts[0]} in a medium close-up talking-head confessional interview "
                    f"in front of the blurred pawn shop shelves from image 1, facing slightly off-camera "
                    f"speaking earnestly."
                )
            elif cfg["set_name"] == "parking_lot":
                scene_clause = (
                    f"Place {ref_parts[0]} standing outdoors in the bright sun-bleached Las Vegas "
                    f"parking lot from image 1{item_clause}, squinting slightly in harsh desert sunlight "
                    f"while talking to an off-camera reality-TV interviewer."
                )
            elif len(ref_parts) >= 2:
                scene_clause = (
                    f"Place {ref_parts[0]} and {ref_parts[1]} standing together behind the glass pawn shop "
                    f"counter from image 1{item_clause}. {action}"
                )
            else:
                position = "standing behind the glass counter" if speaker in ("brick", "chumbo", "pops") else "standing at the glass counter"
                scene_clause = (
                    f"Place {ref_parts[0]} {position} in the Las Vegas pawn shop from image 1"
                    f"{item_clause}. {action}"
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
            expert_visual_prompt=str(
                raw.get("expert_visual_prompt")
                or f"Candid reality TV portrait of {expert_name}, an eccentric antique appraiser wearing glasses and white gloves"
            ).strip(),
            expert_voice=expert_voice,
            bumper_tagline=str(
                raw.get("bumper_tagline")
                or f"WILL BRICK BUY THIS {_format_money(asking)} ITEM?"
            ).strip().upper(),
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
        allow_fallback: bool = True,
    ) -> EpisodeScript:
        """Generate a full structured episode script via the configured OpenAI-compatible LLM."""
        user_prompt = self._build_user_prompt(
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
            "temperature": 0.9,
            "max_tokens": 3000,
        }
        # Hint low reasoning effort for thinking models like Qwen4 so responses stay snappy
        payload["reasoning_effort"] = "low"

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
            if len(raw.get("shots") or []) < 5:
                raise ValueError(f"Expected >=5 shots, got {len(raw.get('shots') or [])}")
            return self._hydrate_episode(raw, submitted_by=submitted_by)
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
        offer = random.choice([9, 12, 14, 17, 22, 35])
        appraised = random.choice([15, 25, 40, 65])
        cust = seed["customer_name"]
        occ = seed["customer_occupation"]
        spec = seed["expert_specialty"]
        raw = {
            "title": item[:42],
            "item_name": item,
            "item_visual_prompt": (
                f"Photorealistic macro broadcast photo of {item} resting on a black velvet appraisal mat, "
                "scuffed vintage texture, fluorescent pawn shop lighting, sharp detail."
            ),
            "asking_price": asking,
            "appraised_value": appraised,
            "final_offer": offer,
            "deal_closed": True,
            "bumper_tagline": f"IS THIS WORTH {_format_money(asking)} OR PURE JUNK?",
            "customer_name": cust,
            "customer_occupation": occ,
            "customer_visual_prompt": (
                f"Candid broadcast reality TV portrait of {cust}, a hopeful 40-year-old Las Vegas tourist "
                "wearing a faded souvenir polo shirt and sunglasses tucked into the collar."
            ),
            "customer_voice": "earnest upbeat Midwestern voice with hopeful inflection",
            "expert_name": "Dr. Melvin Krantz",
            "expert_credential": f"CURATOR OF {spec.upper()}",
            "expert_visual_prompt": (
                "Candid reality TV portrait of an intensely serious 58-year-old appraiser in a tweed vest, "
                "round spectacles with a jeweler's loupe, and white archival cotton gloves."
            ),
            "expert_voice": "dry, nasal, intensely scholarly deadpan male voice",
            "shots": [
                {
                    "index": 1,
                    "beat": "walk_in",
                    "speaker": "customer",
                    "dialogue": f"I brought in this {item[:35]}. I'm looking to get {_format_money(asking)} cash today.",
                    "action": "Sets the object proudly onto the black velvet mat and smiles confidently.",
                    "camera": "Medium shot across glass pawn counter, handheld broadcast camera",
                },
                {
                    "index": 2,
                    "beat": "customer_confessional",
                    "speaker": "customer",
                    "dialogue": "My uncle won this in a Reno parking lot in ninety-four, so honestly it's basically museum history.",
                    "action": "Nods earnestly while gesturing off-camera in the confessional.",
                    "camera": "Medium close-up talking-head confessional shot",
                },
                {
                    "index": 3,
                    "beat": "call_buddy",
                    "speaker": "brick",
                    "dialogue": f"Look, I got a buddy who's an expert in {spec[:36]}. Mind if I call him down?",
                    "action": "Brick squints skeptically, taps the object once, and smirks.",
                    "camera": "Medium reverse shot behind the glass pawn counter",
                },
                {
                    "index": 4,
                    "beat": "expert_appraisal",
                    "speaker": "expert",
                    "dialogue": f"The molding seam proves it's a two-thousand-three mall kiosk knockoff. Retail value is maybe {_format_money(appraised)}.",
                    "action": "Inspects the object gravely through a jeweler's loupe wearing white gloves, then looks up.",
                    "camera": "Medium counter shot focused on the expert holding the object",
                },
                {
                    "index": 5,
                    "beat": "brick_confessional",
                    "speaker": "brick",
                    "dialogue": "It's gonna sit in my shop for five years taking up space. I gotta make a profit here.",
                    "action": "Shrugs toward the camera with a dry raspy laugh.",
                    "camera": "Medium close-up talking-head confessional shot",
                },
                {
                    "index": 6,
                    "beat": "haggle",
                    "speaker": "brick",
                    "dialogue": f"Best I can do is {_format_money(offer)} bucks and Chumbo won't try to eat it. We got a deal?",
                    "action": "Brick holds up fingers across the counter while Chumbo grins goofily beside him.",
                    "camera": "Medium counter shot showing Brick and Chumbo behind the glass counter",
                },
                {
                    "index": 7,
                    "beat": "exit_interview",
                    "speaker": "customer",
                    "dialogue": f"Didn't get the {_format_money(asking)} I wanted, walked out with {_format_money(offer)} bucks. Gonna go hit the shrimp buffet.",
                    "action": "Squints in harsh Las Vegas sunlight holding up a crumpled bill.",
                    "camera": "Outdoor handheld medium shot in bright Las Vegas parking lot",
                },
            ],
        }
        return self._hydrate_episode(raw, submitted_by=submitted_by)
