"""LLM-powered multi-archetype comedy scriptwriter for Infinite Pawn (besticandois.com)."""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from dataclasses import asdict
from typing import Any

import requests

from . import comedy, negotiation, video_review
from .config import Settings, nearest_valid_frames
from .dialogue import MAX_SPOKEN_WORDS, recent_patterns
from .models import EpisodeScript, ShotSpec
from .script_corpus import sample_show_references
from .shot_timing import frames_for_dialogue_ref2va, uses_ref2va


log = logging.getLogger(__name__)
OPENAI_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-6.3-astra"
OPENAI_EFFORT = "high"


class WriterAPIError(RuntimeError):
    """An API failure that cannot be corrected by generating a different story."""


class DraftRejected(ValueError):
    """The local writer answered, but none of its drafts passed review."""


def _openai_draft_format(item: str) -> dict:
    """Keep the approved premise intact. OpenAI strict schemas require every field."""
    def obj(fields: dict) -> dict:
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    text = {"type": "string"}
    number = {"type": "integer"}
    shot = obj({
        "index": number, "beat": text, "speaker": text, "dialogue": text, "action": text, "camera": text,
        "new_price": {**number, "description": "Intermediate bid in whole dollars. Use 0 on all other lines."},
    })
    schema = obj({
        "archetype": text, "title": text, "item_name": {**text, "enum": [item]}, "item_visual_prompt": text,
        "asking_price": number, "appraised_value": number, "final_offer": number, "deal_closed": {"type": "boolean"},
        "deal_type": {**text, "enum": ["sale", "loan"]}, "bumper_tagline": text,
        "history_facts": {"type": "array", "items": text},
        "customer_name": text, "customer_occupation": text, "customer_visual_prompt": text, "customer_voice": text,
        "expert_name": text, "expert_credential": text, "expert_visual_prompt": text, "expert_voice": text,
        "shots": {"type": "array", "items": shot},
    })
    return {"type": "json_schema", "json_schema": {"name": "pawn_episode", "schema": schema, "strict": True}}


_ORDINARY_TONE = """- Study real Pawn Stars: it is NOT just absurd/cursed memes. Half the charm is genuinely fascinating, rare, cool, or oddly specific historical/vintage items — mixed with sharp pawn-shop economics, colorful Las Vegas characters, real back-and-forth haggling, dry humor, and occasional surprises.
- Draw from rich variety: Cold War & Space Race artifacts, golden-era Las Vegas casino memorabilia, Victorian/1800s brass tools & maritime instruments, rare 1970s–90s prototype electronics/arcade gear, Hollywood stunt/movie props, antique musical instruments, sports & motorsport history, obscure Americana, rare first editions, AND occasional wildly bizarre oddities."""

_COMEDY_TONE = """- Go for a genuinely absurd deal. The seller has a perfectly good reason, at least in their mind, for bringing this thing in and asking that much.
- Play it straight. Let the shop's practical questions uncover something even funnier as they try to put a price on it."""

SYSTEM_PROMPT = """You are the head writer for "INFINITE PAWN" (besticandois.com), a sharp, deadpan American cable reality TV show inspired by Pawn Stars, set at "Gold & Aluminum Pawn" in Las Vegas, Nevada.

STYLE & TONE:
{tone}
- Vary the outcomes: sometimes it's a genuinely rare authentic find worth thousands (and the buyer still negotiates hard on margin); sometimes a customer gets a pleasant surprise worth MORE than they asked; sometimes a subtle tell exposes a modern reproduction; sometimes the customer wants a PAWN LOAN instead of selling; sometimes the shop buys it, sometimes the seller walks out!
- Let the staff sound like people who work together: Brick knows the history, Hoss knows what will sell, Chumbo gets curious, and Pops watches what they spend. An ordinary deal can stay between two people.

Let people talk like they would across the counter. Give them room to tell a story, explain what they noticed, or get sidetracked for a moment. A quick reply is fine too.

Describe concrete, filmable visual details (facial expressions, hand gestures, the object resting on the black velvet mat on the glass counter). Avoid text on screens or impossible physics.

Return ONLY valid JSON matching the exact schema requested. No markdown fences, no commentary."""


_INTRO = (
    ("counter_question", "brick", "Ask about the object and where it came from. Sound curious about this particular thing."),
    ("walk_in", "customer", "Name the item and tell the story of how you got it. Keep connected sentences in one shot."),
    ("counter_question", "brick", "Follow up on a detail or find out what the customer wants to do with it."),
    ("customer_ask", "customer", "Answer and say what you want for the item or how much you need to borrow."),
)

_DECISION = ("customer_final", "customer", "Answer the last offer at the counter. If you take it, shake hands.")

# Short episode archetypes — selectable via PAWN_EPISODE_LENGTH=short
EPISODE_ARCHETYPES_SHORT: list[dict[str, Any]] = [
    {
        "id": "instant_fake_pass",
        "weight": 11,
        "uses_expert": False,
        "description": "SHORT PUNCHY VIGNETTE (~30s). Customer brings a bold historical claim; Brick or Pops spots a glaring physical tell immediately and passes on the spot.",
        "beats": [
            *_INTRO,
            ("spot_the_fake", "brick", "Brick examines it closely and immediately points out a concrete, deadpan physical giveaway proving it's a modern reproduction."),
            ("hard_pass", "pops", "Pops bluntly tells them they can't put a fake in the display case and passes with zero offer."),
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reacts wryly to walking out empty-handed."),
        ],
    },
    {
        "id": "pawn_loan_rush",
        "weight": 11,
        "uses_expert": False,
        "description": "FAST VEGAS PAWN LOAN (~40s). Customer does NOT want to sell — they want a short-term pawn loan for quick cash tonight, and Brick negotiates collateral terms.",
        "beats": [
            *_INTRO,
            ("brick_history", "brick", "Brick checks condition and authenticity, noting what it's actually worth if they default on the loan."),
            ("haggle_open", "brick", "Brick offers a realistic collateral loan amount lower than what the customer wanted."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the Vegas parking lot feels relieved walking out with loan cash knowing they'll come back for it."),
        ],
    },
    {
        "id": "chumbo_solo_chaos",
        "weight": 13,
        "uses_expert": False,
        "description": "MEDIUM COMEDY SEGMENT (~48s). Chumbo works the counter solo, gets excited about the piece, and nearly overpays until Pops or Brick steps in.",
        "beats": [
            *_INTRO,
            ("chumbo_hype", "chumbo", "Chumbo geeks out over the item, drops a funny half-baked take on its history, and wants to buy it immediately."),
            ("pops_intervenes", "pops", "Pops walks over behind the counter, glares at Chumbo, and bluntly shuts down Chumbo's excitement."),
            ("chumbo_confessional", "chumbo", "Chumbo talking-head confessional deadpan defending his hilariously shaky business logic."),
            ("haggle_close", "brick", "Brick steps in with a realistic final cash offer while Chumbo nods sheepishly."),
            _DECISION,
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot reflects on dealing with Chumbo and Brick."),
        ],
    },
    {
        "id": "pops_vintage_spotlight",
        "weight": 9,
        "uses_expert": False,
        "description": "OLD-SCHOOL DEAL (~50s). Pops actually loves this classic piece from his own era and takes over the negotiation while grumbling at Brick.",
        "beats": [
            *_INTRO,
            ("pops_nostalgia", "pops", "Pops lights up slightly behind the counter, reminiscing deadpan about seeing or using one back in the day."),
            ("pops_confessional", "pops", "Pops talking-head confessional grumbling that nobody makes real craftsmanship anymore, unlike the kids running his shop."),
            ("customer_counter", "customer", "Customer realizes Pops genuinely wants it and tries to hold firm on a strong counter-offer."),
            ("haggle_close", "pops", "Pops gruffly drops a take-it-or-leave-it cash offer — no nonsense, no games."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the parking lot reacts to haggling with the Old Man."),
        ],
    },
    {
        "id": "quick_counter_haggle",
        "weight": 18,
        "uses_expert": False,
        "description": "CLASSIC MULTI-ROUND COUNTER HAGGLE (~62s). NO EXPERT. Brick knows the item's history cold and engages in a real tense back-and-forth negotiation.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer explains why they are willing to part with it today."),
            ("brick_history", "brick", "Brick inspects the item closely on the counter and drops a cool, genuinely specific historical fact about it himself."),
            ("haggle_open", "brick", "Brick makes his realistic lowball opening offer explaining margin, overhead, or condition."),
            ("customer_counter", "customer", "Customer pushes back across the counter with a lower but still hopeful counter-offer."),
            ("brick_confessional", "brick", "Brick confessional weighing how long it'll sit in the case versus how rare it really is."),
            ("haggle_close", "brick", "Brick delivers his firm 'meet me here or walk' final number (or closes the deal)."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the sunny Las Vegas parking lot reflects on taking the cash or walking out."),
        ],
    },
    {
        "id": "test_drive_demo",
        "weight": 12,
        "uses_expert": False,
        "description": "EXTENDED LIVE-DEMO SEGMENT (~68s). Functional vintage gadget, instrument, or mechanical curiosity — Brick insists on testing it live before talking numbers.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer confessional bragging about its rarity and insisting it still works great."),
            ("brick_test_call", "brick", "Brick refuses to talk numbers until they actually test it out right now."),
            ("live_demo", "chumbo", "Chumbo reports what happened when he tried the item, with deadpan enthusiasm."),
            ("brick_confessional", "brick", "Brick confessional reacting to how the live test went and calculating resale value."),
            ("haggle_open", "brick", "Brick throws out his opening cash offer now that they know how it works."),
            ("customer_counter", "customer", "Customer tries to bump Brick up a bit after the working demo."),
            ("haggle_close", "brick", "Brick hits them with his final take-it-or-leave-it offer to close or pass."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the Vegas parking lot reflects on the test and final outcome."),
        ],
    },
    {
        "id": "classic_expert",
        "weight": 16,
        "uses_expert": True,
        "description": "A short counter deal. Something about the piece is worth a second opinion. The specialist clears it up and the buyer and seller decide where that leaves them.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer shares what they hope the specialist will confirm."),
            ("call_buddy", "brick", "Brick inspects it carefully and says he's calling a buddy who specializes in this exact niche."),
            ("expert_inspect", "expert", "Expert arrives at the counter, examines construction details, and shares fascinating real historical context."),
            ("expert_appraisal", "expert", "Expert delivers their honest verdict on authenticity and announces the real market appraisal value."),
            ("brick_confessional", "brick", "Brick confessional weighing the expert's number against shop overhead and auction fees."),
            ("haggle_open", "brick", "Brick makes his opening offer well below retail value."),
            ("customer_counter", "customer", "Customer cites the expert's appraisal and pushes back hard with a counter-offer."),
            ("haggle_close", "brick", "Brick delivers his final 'best I can do' cash offer across the counter."),
            _DECISION,
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot sums up the appraisal and deal outcome."),
        ],
    },
    {
        "id": "three_way_shop_banter",
        "weight": 10,
        "uses_expert": False,
        "description": "FULL-FAMILY COUNTER SHOWDOWN (~66s). Rick, Chumlee, and the Old Man all weigh in with clashing opinions before Rick makes the final call.",
        "beats": [
            *_INTRO,
            ("chumbo_hype", "chumbo", "Chumbo immediately loves it and makes a goofy case for keeping it in the shop."),
            ("brick_history", "brick", "Brick jumps in with the real historical backstory and what collectors actually look for."),
            ("pops_intervenes", "pops", "Pops chimes in with a dry, grumpy reality check about how much shelf space it takes up."),
            ("customer_confessional", "customer", "Customer confessional laughing about haggling with the whole family at once."),
            ("haggle_open", "brick", "Brick makes his opening offer."),
            ("haggle_close", "brick", "After brief counter pushback, Brick lands on his final cash number."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the sunny Vegas parking lot sums up the deal."),
        ],
    },
]

# Full-length story outlines. The writer can add exchanges to fit the edit clock.
EPISODE_ARCHETYPES_FULL: list[dict[str, Any]] = [
    {
        "id": "classic_expert_full",
        "weight": 24,
        "uses_expert": True,
        "description": "A full-length counter deal with time to hear how the seller got the item, see what the specialist notices, and follow the negotiation. Let the exchange find its own pace.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer shares what they plan to do with the cash."),
            ("brick_history", "brick", "Brick inspects construction details closely, asks a sharp provenance question, and drops real historical context."),
            ("customer_story", "customer", "Customer answers the question with a detail that helps establish authenticity."),
            ("chumbo_banter", "chumbo", "Chumbo leans over the counter, admires the piece, and drops a deadpan goofy observation."),
            ("call_buddy", "brick", "Brick says he needs a specialist to verify authenticity and real market value before talking numbers."),
            ("brick_confessional", "brick", "Brick confessional explaining the risk on an item like this and why calling his buddy is make-or-break."),
            ("expert_inspect", "expert", "Expert arrives at the counter, inspects hallmarks, wear, and materials closely."),
            ("expert_history", "expert", "Expert explains the fascinating historical significance and points out concrete authenticity clues (or red flags)."),
            ("expert_appraisal", "expert", "Expert delivers an honest retail/auction valuation range and leaves them to hash out a deal."),
            ("customer_react_confessional", "customer", "Customer confessional reacting to the expert's appraisal and recalibrating what they'll accept."),
            ("haggle_open", "brick", "Brick makes his opening offer based on what the specialist found."),
            ("customer_counter", "customer", "Customer cites the expert's valuation and pushes back with a firm counter-offer."),
            ("brick_pushback", "brick", "Brick raises his offer modestly, explaining auction fees and how long it could sit in the display case."),
            ("customer_counter_2", "customer", "Customer hesitates, counters lower, and tries to get Brick to meet them partway."),
            ("brick_confessional_2", "brick", "Quick tense confessional weighing whether to stretch a little further or let it walk."),
            ("haggle_close", "brick", "Brick delivers his firm 'best I can do' final cash number."),
            _DECISION,
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reflects on the appraisal and deal outcome."),
        ],
    },
    {
        "id": "counter_haggle_full",
        "weight": 20,
        "uses_expert": False,
        "description": "Counter haggle without an expert. Brick knows the history cold. Pops and Chumbo chime in as the negotiation develops.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer privately explains how much room they have to negotiate."),
            ("brick_history", "brick", "Brick inspects the item closely and drops specific, genuinely interesting historical facts himself."),
            ("customer_story", "customer", "Customer fills in extra details about condition, original parts, or provenance."),
            ("pops_intervenes", "pops", "Pops strolls up behind the counter, looks it over, and gives a dry, blunt reality check."),
            ("brick_confessional", "brick", "Brick confessional weighing collector demand versus restoration and shelf time."),
            ("haggle_open", "brick", "Brick makes his realistic lowball opening cash offer."),
            ("customer_counter", "customer", "Customer pushes back firmly across the counter with a counter-offer."),
            ("pops_confessional", "pops", "Pops confessional grumbling deadpan about tough negotiators or shop overhead."),
            ("brick_pushback", "brick", "Brick inches up modestly and explains why he can't pay retail."),
            ("customer_counter_2", "customer", "Customer drops slightly again and asks Brick to meet in the middle."),
            ("chumbo_banter", "chumbo", "Chumbo chimes in behind the counter with funny side commentary that earns a glare from Brick."),
            ("brick_pushback_2", "brick", "Brick holds tight or bumps his number one last time with a pragmatic explanation."),
            ("haggle_close", "brick", "Brick gives his last cash offer and waits for the customer to answer."),
            _DECISION,
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reacts to the final outcome."),
        ],
    },
    {
        "id": "test_drive_demo_full",
        "weight": 16,
        "uses_expert": False,
        "description": "A test of a vintage gadget, instrument or mechanical curiosity changes what the shop will pay. Let the staff describe what they noticed.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer confessional bragging about how rare it is and swearing it still works great."),
            ("brick_history", "brick", "Brick inspects the build quality and explains the cool engineering history behind it."),
            ("customer_story", "customer", "Customer explains what still works and the last time they used it."),
            ("brick_test_call", "brick", "Brick refuses to talk numbers until they actually fire it up and test it live right now."),
            ("chumbo_confessional", "chumbo", "Chumbo confessional thrilled to test it out and hoping he doesn't accidentally break it."),
            ("live_demo", "chumbo", "Chumbo reports a specific result from trying the item."),
            ("live_demo_react", "brick", "Brick reacts to how the live test went — impressed or spotting a quirk that affects value."),
            ("pops_intervenes", "pops", "Pops walks over grumbling about Chumbo messing with pricey merchandise."),
            ("brick_confessional", "brick", "Brick confessional factoring the working demo into his cash offer."),
            ("haggle_open", "brick", "Brick throws out his opening cash offer now that he's seen it work."),
            ("customer_counter", "customer", "Customer points out it passed the live test and counters high."),
            ("brick_pushback", "brick", "Brick comes up slightly while citing repair/resale risk."),
            ("customer_counter_2", "customer", "Customer makes one last compromise counter-offer."),
            ("haggle_close", "brick", "Brick lands on his final 'best I can do' cash offer across the counter."),
            _DECISION,
            ("chumbo_confessional_2", "chumbo", "Chumbo wrap-up confessional joking about wanting to keep it for himself."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot sums up the demo and deal."),
        ],
    },
    {
        "id": "chumbo_solo_chaos_full",
        "weight": 15,
        "uses_expert": False,
        "description": "Chumbo works the counter solo and gets carried away. Pops intervenes and Brick takes over the haggle.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer confessional hoping dealing with Chumbo means getting top dollar."),
            ("chumbo_hype", "chumbo", "Chumbo geeks out over the piece and drops a funny, half-baked historical take."),
            ("customer_story", "customer", "Customer plays along and talks up how rare and collectible it is."),
            ("chumbo_confessional", "chumbo", "Chumbo confessional deadpan insisting he knows exactly what he's doing behind the counter."),
            ("pops_intervenes", "pops", "Pops walks up behind Chumbo, glares at him, and bluntly shuts down the hype."),
            ("pops_confessional", "pops", "Pops confessional grumbling that leaving Chumbo at the counter costs the shop money every week."),
            ("brick_history", "brick", "Brick strolls over, actually examines the piece properly, and gives real factual history."),
            ("haggle_open", "brick", "Brick takes over negotiations and drops a realistic opening offer."),
            ("customer_counter", "customer", "Customer glances at Chumbo and pushes back with a higher counter-offer."),
            ("chumbo_banter", "chumbo", "Chumbo chimes in with goofy support that accidentally blows Brick's poker face."),
            ("brick_pushback", "brick", "Brick tells Chumbo to zip it and raises his offer modestly."),
            ("customer_counter_2", "customer", "Customer tries one more nudge to bump Brick up."),
            ("haggle_close", "brick", "Brick drops his firm final cash number — take it or leave it."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the sunny Vegas parking lot laughs about negotiating with the whole crew."),
        ],
    },
    {
        "id": "three_way_family_showdown_full",
        "weight": 13,
        "uses_expert": False,
        "description": "Pops genuinely loves a classic piece from his era. Chumbo hypes it, Brick defends the budget, and everyone clashes during the haggle.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer confessional sharing its history and hoping the shop recognizes its rarity."),
            ("pops_nostalgia", "pops", "Pops lights up slightly behind the counter, reminiscing deadpan about seeing one back in his day."),
            ("chumbo_hype", "chumbo", "Chumbo loves how cool it looks and pitches putting it right in the front showcase."),
            ("brick_history", "brick", "Brick drops sharp historical context and brings sober market reality to the counter."),
            ("pops_confessional", "pops", "Pops confessional grumbling that nobody builds real craftsmanship anymore."),
            ("customer_story", "customer", "Customer sees Pops loves it and leans into the piece's condition and provenance."),
            ("brick_confessional", "brick", "Brick confessional joking that Pops wants it, Chumbo wants it, and Brick is the one writing the check."),
            ("haggle_open", "pops", "Pops gruffly drops a no-nonsense opening cash offer."),
            ("customer_counter", "customer", "Customer holds firm knowing the shop really wants it."),
            ("brick_pushback", "brick", "Brick steps in with a realistic counter-offer citing resale margin."),
            ("customer_counter_2", "customer", "Customer comes down slightly for a final ask."),
            ("pops_intervenes", "pops", "Pops tells Brick bluntly to quit penny-pinching and buy it before it walks out the door."),
            ("haggle_close", "brick", "Brick shakes his head with a smirk and delivers the final deal-sealing number."),
            _DECISION,
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot reflects on haggling with three generations."),
        ],
    },
    {
        "id": "pawn_loan_full",
        "weight": 12,
        "uses_expert": False,
        "description": "The customer wants a short-term pawn loan on a prized piece and negotiates hard on loan terms.",
        "beats": [
            *_INTRO,
            ("customer_confessional", "customer", "Customer explains why they need quick Vegas cash tonight and swear they're coming back for it."),
            ("brick_history", "brick", "Brick examines authenticity and craftsmanship, noting what it's worth if they default."),
            ("customer_story", "customer", "Customer shares the sentimental story and why it means too much to ever sell outright."),
            ("chumbo_banter", "chumbo", "Chumbo admires the item respectfully and cracks a light Las Vegas joke."),
            ("brick_confessional", "brick", "Brick confessional explaining pawn-loan economics and why collateral has to stay conservative."),
            ("haggle_open", "brick", "Brick offers a conservative collateral loan amount lower than what the customer asked."),
            ("customer_counter", "customer", "Customer pushes back explaining the exact amount they need tonight."),
            ("pops_intervenes", "pops", "Pops chimes in dryly on whether customers actually come back to redeem their loans."),
            ("brick_pushback", "brick", "Brick bumps the loan offer modestly and explains the pickup window."),
            ("customer_counter_2", "customer", "Customer tries one last nudge to hit their target loan number."),
            ("brick_confessional_2", "brick", "Brick quick confessional deciding if the piece is strong enough collateral to stretch."),
            ("haggle_close", "brick", "Brick delivers his final collateral loan offer across the counter."),
            _DECISION,
            ("exit_interview", "customer", "Customer in the Vegas parking lot reacts walking out with loan cash or keeping the heirloom."),
        ],
    },
]

# Backward-compatible default export combining both sets
EPISODE_ARCHETYPES: list[dict[str, Any]] = EPISODE_ARCHETYPES_SHORT + EPISODE_ARCHETYPES_FULL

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


# These are possible sources of tension, independent of who buys, who visits
# and what the object turns out to be worth.
_COMEDY_ANGLES = {
    "provenance": "The story of where it came from is funnier than the object.",
    "stakes": "The seller has an oddly specific, deeply personal reason this deal has to happen today.",
    "upkeep": "An absurd inconvenience of owning the thing comes out when the buyer asks a practical question.",
    "expertise": "Someone knows a startling amount about one tiny detail. Let us find out why.",
    "use": "The owner's everyday use for the object would make a collector wince.",
    "terms": "The two sides can see eye to eye on money and still get hung up on one ridiculous detail.",
}


# The offline writer only has two customer asides to work with. These lines
# never go into the model's prompt or its transcript examples.
_FALLBACK_ASIDES = {
    "provenance": (
        "I bought it at a yard sale. I knew it looked familiar, but we were two towns over.",
        "Turns out my wife rented a table out there specifically so I wouldn't buy it back.",
    ),
    "stakes": (
        "I promised my wife I'd sell something from the collection every time I bought something.",
        "That squares us up through March. I did a lot of damage at a flea market in April.",
    ),
    "upkeep": (
        "I keep it in a climate-controlled storage unit. They raised the rent on me again.",
        "I've been sleeping in my brother's den. This thing had its own thermostat.",
    ),
    "expertise": (
        "I can pick out a reproduction over the phone. I used to make them for a living.",
        "I wasn't worried he'd spot a fake. I was worried he'd ask what I used to charge.",
    ),
    "use": (
        "My mom puts it in every photo when she sells stuff online. It's there for scale.",
        "Now she has to retake the photos. She's got a whole dining room set up there.",
    ),
    "terms": (
        "My brother and I inherited it. We worked out a custody schedule with a mediator.",
        "Splitting the money's easy. I gotta call the mediator about the carrying case.",
    ),
}


def _choose_comedy_angle(recent_scripts: list[dict]) -> str:
    recent = [s["comedy_angle"] for s in recent_scripts if s.get("comedy_angle")][:3]
    return random.choice([angle for angle in _COMEDY_ANGLES if angle not in recent])


CUSTOMER_DEMOGRAPHICS = [
    "28-year-old tattooed male Las Vegas motorcycle mechanic in a faded black band t-shirt and trucker cap",
    "67-year-old retired Navy veteran with white crew cut wearing a crisp khaki collared polo and wire glasses",
    "33-year-old stylish female vintage boutique owner in a dark olive utility jacket and gold hoop earrings",
    "46-year-old bearded Nevada rancher in a plaid flannel shirt and weathered boots",
    "25-year-old energetic male sneakerhead and retro gamer in a vintage varsity hoodie",
    "59-year-old former Strip blackjack dealer (male) in a short-sleeve patterned bowling shirt",
    "39-year-old female studio audio engineer with dark curly hair in a burgundy henley",
    "71-year-old retired high-school history teacher (male) in a tweed vest and button-down",
    "31-year-old male desert off-road racer with short beard in a dusty grey Carhartt work shirt",
    "48-year-old upbeat female estate-sale flipper from Henderson in a bright coral blouse and sunglasses",
    "52-year-old burly retired Las Vegas stagehand (male) in a navy Henley and silver wristwatch",
    "29-year-old female indie guitar player with shoulder-length blonde hair in a faded moto jacket",
]


# Older scripts use cast names in beat IDs. The writer sees the work being done at the counter.
_OUTLINE_ROLES = {"brick": "buyer", "rick": "buyer", "chumbo": "coworker", "chumlee": "coworker",
                  "pops": "veteran", "old man": "veteran"}


def _outline(text: str) -> str:
    return re.sub(r"(?<![a-z])(?:brick|rick|chumbo|chumlee|pops|old man)(?![a-z])",
                  lambda m: _OUTLINE_ROLES[m[0].lower()], text, flags=re.I)


_LEGACY_BEATS = {_outline(beat): beat for arch in EPISODE_ARCHETYPES for beat, _, _ in arch["beats"]}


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
        raise ValueError("Scriptwriter returned no JSON object in its final answer")
    return json.loads(cleaned[start : end + 1])


def _choose_archetype(archetype_id: str | None = None, episode_length: str = "full") -> dict[str, Any]:
    all_archs = EPISODE_ARCHETYPES_FULL + EPISODE_ARCHETYPES_SHORT
    if archetype_id:
        for arch in all_archs:
            if arch["id"] == archetype_id:
                return arch
    mode = (episode_length or "full").strip().lower()
    if mode == "short":
        pool = EPISODE_ARCHETYPES_SHORT
    elif mode == "mixed":
        pool = random.choice((EPISODE_ARCHETYPES_SHORT, EPISODE_ARCHETYPES_FULL))
    else:
        pool = EPISODE_ARCHETYPES_FULL
    uses_expert = random.random() < 0.70
    pool = [a for a in pool if a["uses_expert"] == uses_expert]
    weights = [a["weight"] for a in pool]
    return random.choices(pool, weights=weights, k=1)[0]


class EpisodeWriter:
    def __init__(self, settings: Settings, bible: dict[str, Any], *, openai_effort: str = OPENAI_EFFORT):
        self.settings = settings
        self.bible = bible
        self.openai = not settings.writer_lora and settings.llm_url == OPENAI_URL
        self.ref2va = uses_ref2va(settings)
        self.openai_effort = openai_effort
        self.openai_usage: list[dict] = []

    def _guest_fit(self, item: str, profiles: dict, headers: dict, question: str = "") -> dict[str, str]:
        """Screen familiar guests against an independently selected object and appraisal question."""
        prompt = {
            "item": item, "actual appraisal": question,
            "specialists": {name: p["specialty"] for name, p in profiles.items()},
        }
        instruction = (
            "You book appraisers for a pawn shop. Which listed person's established day job qualifies them "
            "to answer a specific authentication question for this exact item? If the actual appraisal is "
            "supplied, judge that question specifically. An antique isn't automatically local history, "
            "a museum job isn't expertise in all collectibles, and audio equipment isn't always guitar gear. "
            "Don't invent experience, provenance or a signature. When uncertain, leave the list empty. "
            'Return {"matches":{"exact name":"specific question in their field"}} or {"matches":{}}.'
        )
        try:
            raw = self._request_json({"model": self.settings.llm_model, "temperature": 0, "max_tokens": 260,
                                      "messages": [{"role": "system", "content": instruction},
                                                   {"role": "user", "content": json.dumps(prompt)}]}, headers, 45)
            matches = raw.get("matches")
            if isinstance(matches, dict):
                return {name: q for name, q in matches.items() if name in profiles and isinstance(q, str) and q.strip()}
        except (requests.RequestException, ValueError, OverflowError) as exc:
            log.info("Guest match unavailable for %s: %s", item, exc)
        return {}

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
        pitched_item: str = "",
        guest_matches: dict[str, str] | None = None,
        comedic: bool = False,
    ) -> str:
        cast = self.bible["cast"]
        customer_demo = random.choice(CUSTOMER_DEMOGRAPHICS)
        # The episode adapter tends to copy verbatim examples. Keep the full
        # duplicate check in code and leave old items out of its draft context.
        recent_block = "\n".join(f"- {name}" for name in recent_items[:120]) or "(none yet)"
        if self.settings.writer_lora or self.openai:
            recent_block = "The producer checks against the catalog. Keep the chosen object."
        ledger_block = "\n".join(f"- {name}" for name in ledger_items[:8]) or "(shelf is empty)"

        is_instant_pass = archetype["id"] == "instant_fake_pass"
        is_pawn_loan = archetype["id"].startswith("pawn_loan") or ((not is_instant_pass) and random.random() < 0.12)
        authentic_find = (not is_instant_pass) and random.random() < 0.55
        deal_closes = False if is_instant_pass else (random.random() < 0.68)

        forced_ask = int(requested_price) if requested_price and int(requested_price) > 0 else None
        def asking_price(anchors: list[int]) -> int:
            # Keep the scale of the premise but avoid a tiny menu of exact prices.
            return forced_ask or negotiation.round_price(random.choice(anchors) * random.uniform(0.7, 1.3))

        if is_instant_pass:
            sample_ask = asking_price([4500, 12000, 28000, 65000])
            sample_appraised = min(sample_ask, random.choice([20, 35, 50]))
            sample_offer = 0
            outcome_hint = "INSTANT PASS: Brick/Pops exposes an unmistakable tell proving it's a modern reproduction. Offer is $0, deal_closed is false."
        elif authentic_find:
            sample_ask = asking_price([1200, 3500, 6500, 14000, 25000, 48000])
            if random.random() < 0.2:
                sample_appraised = negotiation.round_price(sample_ask * random.uniform(1.15, 1.8))
            else:
                sample_appraised = negotiation.round_price(sample_ask * random.uniform(0.5, 0.95))
            sample_offer = min(sample_ask, negotiation.round_price(sample_appraised * random.uniform(0.35, 0.6)))
            loan_note = " The customer is asking for a short-term PAWN LOAN rather than selling outright." if is_pawn_loan else ""
            outcome_hint = (
                f"GENUINE RARE FIND: The item IS authentic and historically fascinating (real value around ${_format_money(sample_appraised)[1:]}).{loan_note} "
                f"Brick negotiates realistically for shop margin around ${_format_money(sample_offer)[1:]}. "
                + ("The deal CLOSES after tough haggling." if deal_closes else "The customer WALKS OUT holding firm on their price.")
            )
        else:
            sample_ask = asking_price([900, 2500, 8000, 19000, 42000])
            sample_appraised = min(sample_ask, random.choice([50, 100, 150, 250, 450]))
            sample_offer = min(sample_ask, negotiation.round_price(sample_appraised * random.uniform(0.3, 0.55)))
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
        elif pitched_item:
            premise_instruction = f"\nThe walk-in has already brought this item: {pitched_item!r}. Use that exact item_name.\n"
        else:
            category = random.choice(ITEM_CATEGORIES)
            premise_instruction = (
                f"\nTake {category} in a ridiculous direction. Pick something you can actually set on the counter.\n"
                if comedic and not self.openai else
                f"\nCategory inspiration: **{category}**.\n"
                "Invent a brand-new, visually striking, genuinely intriguing or uniquely quirky historical/vintage item. "
                "Do NOT overuse 'cursed' or 'haunted' clichés, and do NOT repeat anything from the recent items list.\n"
            )

        casting = "The shop handles this appraisal at the counter."
        if archetype["uses_expert"]:
            casting = ("Someone at the counter calls a specialist to settle a concrete question about this object. "
                       "Let the specialist inspect it and give their own opinion. Create a one-off guest whose "
                       "day job plausibly gives them that knowledge.")
            if guest_matches:
                choices = "\n".join(f"- {name}: {question}" for name, question in guest_matches.items())
                casting += (" Consider one of these contacts only if their day job answers the actual question. "
                            "Keep the object and its provenance intact. Use a one-off if the connection is loose.\n" + choices)

        if self.openai and comedic:
            # The response schema already defines every field. Give the writer the roles
            # and timing budget without prescribing a sequence of lines or a punchline.
            staff = ", ".join(f"{key} ({actor['name']})" for key, actor in cast.items())
            if archetype["uses_expert"]:
                staff += ", expert"
            deal = "pawn loan" if is_pawn_loan else "sale"
            if is_instant_pass:
                deal = "reproduction the shop passes on without an offer"
            length = (video_review.FULL if archetype in EPISODE_ARCHETYPES_FULL
                      else f"Short scene, about {len(archetype['beats'])} turns.")
            expert = ("Use call_buddy before the expert visit and expert_appraisal for the valuation."
                      if archetype["uses_expert"] else "Leave expert fields empty.")
            return f"""{premise_instruction.strip()}
{negotiation.OPENING}
{length} Let complete thoughts run up to {MAX_SPOKEN_WORDS} spoken words per turn.
Deal type: {deal}. {casting} {expert}
Available speakers: customer, {staff}. Use staff keys in speaker and their names in dialogue.
Use these beat labels as needed: counter_question, walk_in, customer_story, buyer_history,
customer_ask (once), haggle_open, customer_counter, buyer_pushback, haggle_close (last shop offer),
customer_final. Let the customer give the decision.
{negotiation.CLOSING}
Write prices as dollar figures in dialogue and integers in the matching fields. Use new_price
for intermediate bids only. Keep actions and camera directions brief and filmable."""

        # Vary the outline itself. Extra bargaining turns form a pair, and a
        # coworker's reaction is optional unless the premise depends on it.
        raw_beats = list(archetype["beats"])
        if random.random() < 0.2:
            raw_beats[:2] = [
                ("walk_in", "customer", "Introduce the object by name, leaving the price for later."),
                ("counter_question", "brick", "Ask how the customer got it."),
                ("customer_story", "customer", "Tell the story in one natural turn."),
            ]
        if len(raw_beats) >= 8:
            omit = set()
            if random.random() < 0.5:
                omit.update({"customer_counter_2", "brick_pushback_2"})
            if random.random() < 0.5:
                omit.update({"chumbo_banter", "chumbo_confessional_2"})
            if random.random() < 0.45:
                omit.add(random.choice(["customer_confessional", "brick_confessional", "brick_confessional_2"]))
            raw_beats = [entry for entry in raw_beats if entry[0] not in omit]

        shots_schema = []
        for idx, (beat, default_speaker, guidance) in enumerate(raw_beats, start=1):
            shots_schema.append(
                {
                    "index": idx,
                    "beat": _outline(beat),
                    "speaker": f"actual staff key for the {_outline(default_speaker)}" if default_speaker in cast else default_speaker,
                    "dialogue": _outline(guidance),
                    "action": "Concrete physical gesture/expression while speaking.",
                    "camera": "Broadcast reality-TV shot framing.",
                }
            )

        for shot in shots_schema:
            if shot["beat"] in {"haggle_open", "buyer_pushback", "buyer_pushback_2",
                                "customer_counter", "customer_counter_2"}:
                shot["new_price"] = "optional intermediate bid in whole dollars, or 0 for no bid"
        expert_fields = (
            f'  "expert_name": "First and last name only",\n'
            f'  "expert_credential": "Hyper-specific 4-7 word credential in ALL CAPS",\n'
            f'  "expert_visual_prompt": "Candid reality-TV portrait of this specialist in everyday work clothes",\n'
            f'  "expert_voice": "Concise voice description (pitch, cadence, personality)",\n'
            if archetype["uses_expert"]
            else '  "expert_name": "",\n  "expert_credential": "",\n  "expert_visual_prompt": "",\n  "expert_voice": "",\n'
        )

        corpus_dir = self.settings.data_dir / "script_corpus"
        real_excerpts = [] if self.settings.writer_lora or self.openai else sample_show_references(
            corpus_dir, item=requested_item or pitched_item or category, expert=archetype["uses_expert"],
            sold=deal_closes, comedic=comedic,
        )
        style_reference_block = ""
        if real_excerpts:
            joined = "\n\n---\n\n".join(real_excerpts)
            style_reference_block = (
                "\nAUTHENTIC SHOW VOICE & HAGGLING RHYTHM REFERENCE (real Pawn Stars transcript excerpts — "
                "listen for the dry humor and how the conversation moves from the story to the price. "
                "DO NOT copy the specific items below, invent your own fresh item):\n"
                f"{joined}\n"
            )

        staff = "\n".join(f"- {key}: {person['name']}. {person['role']}" for key, person in random.sample(list(cast.items()), len(cast)))
        pacing = f"Stay near {len(shots_schema)} shots."
        if self.ref2va:
            if archetype in EPISODE_ARCHETYPES_FULL:
                low, high = video_review.TARGET_SECONDS
                pacing = video_review.FULL if self.openai else (
                    f"Aim for about {low}–{high} seconds in up to {video_review.MAX_FULL_SHOTS} shots."
                )
            if self.openai:
                pacing += "\n" + video_review.STAGING
        prices = ("Use JSON integers for price fields. Leave the amounts in the fields for the dialogue editor."
                  if self.openai else "Use whole dollars in the price fields. Write matching dollar figures in dialogue.")
        return f"""Write one complete episode of INFINITE PAWN using outline: **{_outline(archetype['id'])}**
Story outline: {_outline(archetype['description'])}
{premise_instruction}
{casting}
Outcome requirement: {_outline(outcome_hint)}
{style_reference_block}
Available shop staff (speaker key, on-screen name and role):
{staff}
Choose the buyer after choosing the item. Match the job to the person: a hands-on test, a resale decision, or historical identification. Use actual staff keys for speakers and their on-screen names in dialogue and action. A buyer or coworker is a job in this scene.
Use whoever would naturally handle this deal. Any of the staff can take the lead, make a call or negotiate.
Let the seller's object and the shop's offer carry the conversation. The speaker assignments and cuts below
are suggestions. Keep the walk-in, the decision and any requested specialist visit.
{negotiation.CLOSING}
{negotiation.OPENING}
Follow the suggested opening speaker. Use counter_question for shop questions and walk_in for the
customer's introduction. Include exactly one customer_ask turn after the story and before any specialist
or negotiation. Let the first exchange lead into the rest of the deal. Avoid telling the origin twice.
{pacing}
When an earlier shop bid or seller counter improves the story,
include "new_price" in that shot as a whole dollar amount. Let earlier shop bids rise toward the final_offer,
seller counters fall toward it. The shop makes the last offer. Make the seller's decision unmistakable.
{prices}

Recent items already used (DO NOT repeat):
{recent_block}

Items currently sitting in the shop (optional brief callback):
{ledger_block}

Return ONE JSON object with this structure. Use the beat keys below for the shots you keep, in story order:
{{
  "archetype": "{_outline(archetype['id'])}",
  "title": "Short punchy episode title (3-6 words)",
  "item_name": "Full item name (under 65 chars)",
  "item_visual_prompt": "Detailed photorealistic studio description of the physical object alone on a black velvet mat, true scale, distinctive silhouette, materials, and the visible feature that explains its use, no text overlays",
  "asking_price": {sample_ask},
  "appraised_value": {sample_appraised},
  "final_offer": {sample_offer},
  "deal_closed": {str(deal_closes).lower()},
  "deal_type": "{'loan' if is_pawn_loan else 'sale'}",
  "bumper_tagline": "Short dramatic cable-TV teaser under 70 chars",
  "history_facts": [
    "Short punchy Pawn-Stars-style historical trivia bullet #1 about this item (12-20 words)",
    "Short punchy historical trivia bullet #2 about its rarity, maker, or era (12-20 words)"
  ],
  "customer_name": "Distinct everyday first name matching the customer demographic below",
  "customer_occupation": "Realistic 2-4 word occupation matching the customer demographic",
  "customer_visual_prompt": "Photorealistic candid reality-TV portrait matching this distinct customer vibe: {customer_demo}",
  "customer_voice": "Concise voice description (pitch, accent, energy)",
{expert_fields}  "shots": {json.dumps(shots_schema, indent=2)}
}}

{video_review.EDIT}"""

    def _hydrate_episode(
        self,
        raw: dict[str, Any],
        *,
        submitted_by: str = "",
        requested_price: int | None = None,
        episode_id: str | None = None,
        comedy_angle: str = "",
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

        deal_type = "loan" if raw.get("deal_type") == "loan" else "sale"
        item_name = str(raw["item_name"]).strip()
        customer_name = str(raw.get("customer_name", "Gary")).strip()
        customer_occ = str(raw.get("customer_occupation", "Las Vegas Collector")).strip()
        customer_voice = str(raw.get("customer_voice", "earnest everyday American voice")).strip()
        expert_name = str(raw.get("expert_name", "")).strip()
        expert_cred = str(raw.get("expert_credential", "")).strip()
        expert_voice = str(raw.get("expert_voice", "dry scholarly voice")).strip()
        expert_visual = str(raw.get("expert_visual_prompt") or "").strip()
        profile = self.bible.get("returning_experts", {}).get(expert_name)
        if profile:
            expert_cred = profile["credential"]
            expert_visual = profile["appearance"]
            expert_voice = profile["voice"]

        default_frames = nearest_valid_frames(self.settings.video_frames)
        style = self.bible["show"]["visual_style"]

        # Only layout/set/cast metadata per beat; real-TV chyrons are assigned sparingly below
        # (never screenplay beat labels like "BACKSTORY" or "HAGGLING", and never on every single cut).
        beat_table: dict[str, dict[str, Any]] = {
            "walk_in": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "counter_question": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "customer_ask": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "customer_confessional": {"set_name": "confessional", "cast_refs": ["customer"], "include_item": False, "sting_before": "blues_short"},
            "brick_history": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "call_buddy": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "expert_inspect": {"set_name": "counter_wide", "cast_refs": ["expert"], "include_item": True, "sting_before": ""},
            "expert_appraisal": {"set_name": "counter_wide", "cast_refs": ["expert"], "include_item": True, "sting_before": "blues_short"},
            "brick_confessional": {"set_name": "confessional", "cast_refs": ["brick"], "include_item": False, "sting_before": ""},
            "chumbo_hype": {"set_name": "counter_wide", "cast_refs": ["chumbo"], "include_item": True, "sting_before": "blues_short"},
            "chumbo_confessional": {"set_name": "confessional", "cast_refs": ["chumbo"], "include_item": False, "sting_before": ""},
            "pops_intervenes": {"set_name": "counter_wide", "cast_refs": ["pops", "chumbo"], "include_item": True, "sting_before": "blues_short"},
            "pops_nostalgia": {"set_name": "counter_wide", "cast_refs": ["pops"], "include_item": True, "sting_before": ""},
            "pops_confessional": {"set_name": "confessional", "cast_refs": ["pops"], "include_item": False, "sting_before": "blues_short"},
            "brick_test_call": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "live_demo": {"set_name": "counter_wide", "cast_refs": ["chumbo", "brick"], "include_item": True, "sting_before": "blues_short"},
            "spot_the_fake": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": "blues_short"},
            "hard_pass": {"set_name": "counter_wide", "cast_refs": ["pops", "brick"], "include_item": True, "sting_before": ""},
            "haggle_open": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": "blues_short"},
            "customer_counter": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "haggle": {"set_name": "counter_wide", "cast_refs": ["brick", "chumbo"], "include_item": True, "sting_before": "blues_short"},
            "haggle_close": {"set_name": "counter_wide", "cast_refs": ["brick", "chumbo"], "include_item": True, "sting_before": "blues_short"},
            "customer_story": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "customer_react_confessional": {"set_name": "confessional", "cast_refs": ["customer"], "include_item": False, "sting_before": ""},
            "chumbo_banter": {"set_name": "counter_wide", "cast_refs": ["chumbo", "brick"], "include_item": True, "sting_before": ""},
            "chumbo_confessional_2": {"set_name": "confessional", "cast_refs": ["chumbo"], "include_item": False, "sting_before": ""},
            "expert_history": {"set_name": "counter_wide", "cast_refs": ["expert"], "include_item": True, "sting_before": ""},
            "live_demo_react": {"set_name": "counter_wide", "cast_refs": ["brick", "chumbo"], "include_item": True, "sting_before": ""},
            "brick_confessional_2": {"set_name": "confessional", "cast_refs": ["brick"], "include_item": False, "sting_before": ""},
            "brick_pushback": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "brick_pushback_2": {"set_name": "counter_wide", "cast_refs": ["brick"], "include_item": True, "sting_before": ""},
            "customer_counter_2": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "customer_final": {"set_name": "counter_wide", "cast_refs": ["customer"], "include_item": True, "sting_before": ""},
            "exit_interview": {
                "set_name": "parking_lot",
                "cast_refs": ["customer"],
                "include_item": not deal_closed,
                "sting_before": "cash_register" if deal_closed else "blues_short",
            },
        }

        hydrated_shots: list[ShotSpec] = []
        introduced_speakers: set[str] = set()
        raw_shots = raw.get("shots") or []
        prev_dialogue_norm = ""
        for rs in raw_shots:
            dialogue = str(rs.get("dialogue", "")).strip().strip('"')
            role = str(rs.get("speaker", "")).strip()
            if role:
                dialogue = re.sub(rf"^{re.escape(role)}(?:\s*:\s*|\s+says\s+)", "", dialogue, flags=re.I)
            norm_dlg = re.sub(r"\W+", " ", dialogue.lower()).strip()
            if not norm_dlg or norm_dlg == prev_dialogue_norm:
                continue
            prev_dialogue_norm = norm_dlg
            idx = len(hydrated_shots) + 1
            beat = str(rs.get("beat", "walk_in"))
            beat = _LEGACY_BEATS.get(beat, beat)
            speaker = role.casefold()
            # A beat describes the camera setup. Never give the buyer's words
            # and voice to the seller because the writer chose the wrong setup.
            if beat == "counter_question" and speaker not in cast:
                raise ValueError("A shop employee asks the counter question")
            if beat in {"walk_in", "customer_ask", "exit_interview"} and speaker != "customer":
                raise ValueError(f"The customer should speak in the {beat} shot")
            if beat.startswith("customer_") and speaker in cast:
                if "confessional" in beat:
                    beat = "brick_confessional"
                elif beat in {"customer_counter", "customer_counter_2", "customer_final"}:
                    beat = "brick_pushback"
                else:
                    beat = "brick_history"
            elif beat == "haggle_close" and speaker == "customer":
                beat = "customer_final"
            elif speaker == "expert" and not expert_name:
                raise ValueError("Give the visiting specialist a name")
            cfg = beat_table.get(beat, beat_table["walk_in"])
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
            if speaker in cast and cast_refs[0] in cast and speaker != cast_refs[0]:
                cast_refs = [speaker, *(ref for ref in cast_refs[1:] if ref != speaker)]
            if speaker not in cast_refs:
                cast_refs.insert(0, speaker)
            cast_refs = cast_refs[:2]

            action = str(rs.get("action", "")).strip()
            camera = str(rs.get("camera", "medium shot, subtle handheld broadcast camera")).strip()
            buyer = None
            if beat == "customer_final" and speaker == "customer" and deal_closed:
                staff = [s for s in hydrated_shots if s.speaker in cast and s.set_name == "counter_wide"]
                if staff:
                    buyer = next((s.speaker for s in reversed(staff) if s.beat == "haggle_close"), staff[-1].speaker)
            if buyer:
                cast_refs = [buyer, "customer"]
                camera = "Waist-up two-shot across the glass counter, both faces and hands in frame"
                action = "The customer and buyer shake right hands once over the counter, then let go."

            ref_parts = []
            img_num = 2
            for role_key in cast_refs:
                if role_key == "brick":
                    ref_parts.append(f"the bald pawn shop owner from image {img_num}")
                elif role_key == "chumbo":
                    ref_parts.append(f"the goofy heavyset associate in a backwards cap from image {img_num}")
                elif role_key == "pops":
                    ref_parts.append(f"the grumpy silver-haired elderly founder from image {img_num}")
                elif role_key == "corey":
                    ref_parts.append(f"the younger shop manager with tattooed forearms from image {img_num}")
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
            elif buyer:
                scene_clause = (
                    f"Inside the pawn shop from image 1, {ref_parts[0]} on the left and {ref_parts[1]} on the right "
                    f"clasp right hands across the counter{item_clause}."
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
                    if speaker in cast
                    else "on the customer side of the narrow glass counter angled 3/4 toward the pawn owner off-frame"
                )
                scene_clause = (
                    f"Candid three-quarter broadcast reality-TV shot inside the pawn shop from image 1 "
                    f"showing {ref_parts[0]} standing {position}{item_clause}, looking across the counter (not at the camera). {action}"
                )

            keyframe_prompt = f"{scene_clause} {camera}. {style}"

            # Introduce the actual speaker. Reveal the price only when the seller asks for it.
            chyron_title = ""
            chyron_subtitle = ""
            chyron_badge = ""
            if beat == "customer_ask" or (speaker == "customer" and "customer" not in introduced_speakers):
                chyron_title = item_name.upper()
                chyron_subtitle = f"{customer_name.upper()} • {customer_occ.upper()}"
                if beat == "customer_ask":
                    chyron_badge = f"ASKING: {_format_money(asking)}"
                introduced_speakers.add("customer")
            elif beat == "exit_interview":
                outcome = "LOAN FOR" if deal_type == "loan" else "SOLD FOR"
                chyron_title = f"{outcome} {_format_money(final_offer)}" if deal_closed else "NO DEAL"
                chyron_subtitle = f"{customer_name.upper()} • OUTSIDE {self.bible['show']['shop_name']}"
                chyron_badge = "CASH PAID" if deal_closed else "NO DEAL"
            elif beat == "expert_appraisal" and appraised > 0:
                chyron_title = (expert_name or "SPECIALIST APPRAISER").upper()
                chyron_subtitle = (expert_cred or "INDEPENDENT HISTORIAN").upper()[:62]
                chyron_badge = f"APPRAISAL: {_format_money(appraised)}"
                introduced_speakers.add("expert")
            elif speaker not in introduced_speakers:
                introduced_speakers.add(speaker)
                if speaker in cast:
                    chyron_title = cast[speaker]["name"].upper()
                    chyron_subtitle = cast[speaker]["chyron_title"]
                elif speaker == "expert":
                    chyron_title = (expert_name or "SPECIALIST APPRAISER").upper()
                    chyron_subtitle = (expert_cred or "INDEPENDENT HISTORIAN").upper()[:62]
                else:
                    chyron_title = customer_name.upper()
                    chyron_subtitle = customer_occ.upper()[:62]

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
                    chyron_title=chyron_title,
                    chyron_subtitle=chyron_subtitle,
                    chyron_badge=chyron_badge,
                    frames=frames_for_dialogue_ref2va(dialogue) if self.ref2va else default_frames,
                    sting_before=cfg["sting_before"],
                )
            )

        return EpisodeScript(
            episode_id=ep_id,
            comedy_angle=comedy_angle,
            title=str(raw.get("title") or item_name[:48]).strip(),
            item_name=item_name,
            item_visual_prompt=str(raw.get("item_visual_prompt") or f"Photorealistic photo of {item_name}").strip(),
            asking_price=asking,
            appraised_value=appraised,
            final_offer=final_offer,
            deal_closed=deal_closed,
            deal_type=deal_type,
            customer_name=customer_name,
            customer_occupation=customer_occ,
            customer_visual_prompt=str(
                raw.get("customer_visual_prompt")
                or f"Candid reality TV portrait of {customer_name}, an everyday Las Vegas pawn shop customer"
            ).strip(),
            customer_voice=customer_voice,
            expert_name=expert_name,
            expert_credential=expert_cred,
            expert_visual_prompt=expert_visual,
            expert_voice=expert_voice,
            bumper_tagline=str(
                raw.get("bumper_tagline")
                or f"WILL BRICK MAKE A DEAL AT {_format_money(asking)}?"
            ).strip().upper(),
            history_facts=[str(x).strip() for x in (raw.get("history_facts") or []) if str(x).strip()][:2],
            submitted_by=submitted_by,
            shots=hydrated_shots,
        )

    def _request_json(self, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
        options = dict(payload)
        options.setdefault("response_format", {"type": "json_object"})
        if self.settings.writer_lora:
            if self.settings.llm_model != self.settings.writer_lora or not self.settings.llm_url.startswith("http://127.0.0.1:"):
                raise RuntimeError("The trained writer must run inside a verified producer session")
            # The adapter was trained on full episodes. Leave the base model in
            # charge of unrelated JSON tasks, including reviewing the draft.
            # An empty list inherits the server's global scale in llama.cpp.
            options.setdefault("lora", [{"id": 0, "scale": 0.0}])
            options["chat_template_kwargs"] = {"enable_thinking": False}
            timeout = max(timeout, 60 + int(options["max_tokens"]) // 9)
        elif self.openai:
            # Reasoning models share their completion budget with the returned JSON.
            reasoning_budget = {"low": 1500, "medium": 4096, "high": 8192}[self.openai_effort]
            options["max_completion_tokens"] = options.pop("max_tokens") + reasoning_budget
            options.pop("temperature", None)
            options["store"] = False
            # JSON mode also requires an explicit instruction on short item and guest prompts.
            if options["response_format"]["type"] == "json_object" and not any(
                "json" in msg["content"].lower() for msg in options["messages"]
            ):
                options["messages"] = [*options["messages"], {"role": "user", "content": "Return only JSON."}]
            if self.openai_effort != "low" or self.settings.llm_model.startswith(("gpt-5", "gpt-6", "o")):
                options["reasoning_effort"] = self.openai_effort
            timeout = max(timeout, 120 if self.openai_effort == "low" else 360)
        elif self.settings.llm_model == "spark":
            options["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            options["reasoning_effort"] = "low"
        while True:
            resp = requests.post(f"{self.settings.llm_url}/chat/completions", headers=headers, json=options,
                                 timeout=timeout, allow_redirects=not self.openai)
            if self.openai and resp.status_code != 200:
                try:
                    error = resp.json().get("error") or {}
                except ValueError:
                    error = {}
                raise WriterAPIError(f"OpenAI HTTP {resp.status_code} (code={error.get('code')}, param={error.get('param')})")
            if self.settings.writer_lora:
                resp.raise_for_status()
                break
            if resp.status_code == 400:
                unsupported = next((key for key in ("chat_template_kwargs", "reasoning_effort", "response_format")
                                    if key in options and key in resp.text), None)
                if unsupported:
                    del options[unsupported]
                    continue
            resp.raise_for_status()
            break
        body = resp.json()
        if self.openai:
            usage = body.get("usage") or {}
            self.openai_usage.append({
                "model": body["model"], "input_tokens": usage.get("prompt_tokens", 0),
                "reasoning_effort": options.get("reasoning_effort"),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            })
            log.info("OpenAI response %s (effort=%s), %s input and %s output tokens", body["model"],
                     options.get("reasoning_effort"),
                     usage.get("prompt_tokens"), usage.get("completion_tokens"))
        if self.settings.writer_lora and body.get("model") != self.settings.writer_lora:
            raise RuntimeError("Unexpected model returned a scriptwriter response")
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        finish = choice.get("finish_reason") or "unspecified"
        tokens = (body.get("usage") or {}).get("completion_tokens")
        if finish == "length":
            raise OverflowError(f"Scriptwriter reached its output limit ({tokens} tokens)")
        try:
            return _extract_json(content)
        except ValueError as exc:
            raise ValueError(f"Invalid script JSON (finish={finish}, output_tokens={tokens}, answer_chars={len(content)})") from exc

    def _write_dialogue(self, raw: dict, headers: dict, history: str, comedic: bool,
                        plan: list[negotiation.Line], *, full: bool, repairs: dict[int, str] | None = None) -> None:
        """Lock the proposed transaction and edit only words. Retry individual lines in context."""
        if (comedic or not self.openai) and repairs is None:
            # Keep the first performance intact wherever it fits the actual deal and shot.
            repairs = {}
            for shot, line in zip(raw["shots"], plan, strict=True):
                try:
                    shot["dialogue"] = negotiation.spoken_line(line, shot["dialogue"], raw.get("expert_name", ""))
                except ValueError as exc:
                    repairs[line.index] = str(exc)
            if not repairs:
                return
        brief = {k: raw.get(k) for k in ("item_name", "customer_name", "expert_name", "deal_type",
                                           "asking_price", "appraised_value", "final_offer", "deal_closed")}
        brief["direction"] = history
        # Internal cast keys can differ from the names the audience hears.
        names = {key: actor["name"] for key, actor in self.bible["cast"].items()}
        brief["on_screen_names"] = names
        expert_name = str(raw.get("expert_name") or "")
        instructions = comedy.EDIT if self.openai and comedic else (
            "Edit this pawn shop conversation for natural, relaxed American speech. Keep the concrete details. "
            "The customer is selling or borrowing. Shop staff buy or lend. On a loan the customer keeps ownership. "
            "Respect the deal outcome. Use everyday language and let the item drive the bargaining."
        )
        instructions += "\nUse the on-screen names when addressing staff. Keep internal role keys out of dialogue."
        instructions += "\n" + negotiation.OPENING + "\n" + video_review.EDIT
        if self.ref2va and full:
            instructions += "\n" + video_review.FULL
        instructions += "\n" + negotiation.RULES
        pending = repairs or {line.index: "edit dialogue" for line in plan}
        if repairs:
            brief["review"] = repairs
            instructions += ("\nFix the issues in review. Return only the numbered lines in edit_only. "
                             "Follow each line's purpose. If amount is null, leave out all prices, "
                             "including any figures quoted in the review. "
                             "The remaining dialogue will be used verbatim. Keep the original story.")
        for attempt in range(2):
            brief["scene"] = [dict(asdict(line), draft=shot.get("dialogue", ""))
                              for line, shot in zip(plan, raw["shots"])]
            # Don't send the rejected bid or decision back as a line to imitate.
            # The fixed plan and the surrounding conversation supply its context.
            for line in brief["scene"]:
                idx = line["index"]
                if idx in pending and (repairs or attempt) and "shorten" not in pending[idx]:
                    line["draft"] = ""
            brief["edit_only"] = pending
            request = {
                "model": self.settings.llm_model, "temperature": 0.55 if not attempt else 0.2,
                "max_tokens": 2400,
                "messages": [{"role": "system", "content": instructions},
                             {"role": "user", "content": json.dumps(brief, ensure_ascii=False)}],
            }
            if self.settings.writer_lora and (attempt or repairs):
                fields = {str(i): {"type": "string"} for i in pending}
                request["response_format"] = {
                    "type": "json_object", "schema": {"type": "object", "properties": fields,
                    "required": list(fields), "additionalProperties": False},
                }
            answer = self._request_json(request, headers, timeout=120)
            errors = {}
            for index in pending:
                slot = plan[index - 1]
                try:
                    text = negotiation.spoken_line(slot, answer.get(str(index), ""), expert_name)
                except ValueError as exc:
                    errors[index] = str(exc)
                else:
                    raw["shots"][index - 1]["dialogue"] = text
            if not errors:
                return
            log.info("Dialogue revisions for %s: %s", raw.get("title"), errors)
            pending = errors
            instructions = ("Write just the missing lines identified by edit_only. Return a JSON object mapping "
                            f"those shot numbers to natural turns of up to {MAX_SPOKEN_WORDS} spoken words. "
                            "Keep the explanation intact. No labels. Respect the outcome. "
                            "If amount is null, use NO prices, brackets or placeholders. Never accept before "
                            "the last offer. Only if amount is positive use [PRICE] once in that sentence.")
        # A busy transcript can steer edits back to the same wrong bid.
        # Isolate the speaking role and purpose for stubborn lines.
        for index in pending:
            slot = plan[index - 1]
            if slot.amount:
                hint = (f"Write three complete replies within {MAX_SPOKEN_WORDS} spoken words each. Each MUST contain [PRICE] "
                        "in place of the dollar value. Make it sound right when we replace [PRICE] "
                        "with the dollar value. No other numbers.")
            else:
                hint = (f"Give three different complete responses up to {MAX_SPOKEN_WORDS} spoken words each. "
                        "No money, numbers, tags or brackets.")
            if slot.speaker == "expert":
                role = "You appraise retail value. You cannot make an offer, sell or negotiate."
            elif slot.speaker == "customer":
                role = "You are the customer, asking the shop for money."
            else:
                role = "You work at the shop and decide what you can pay or lend."
            context = {"item": raw["item_name"], "speaker": names.get(slot.speaker, slot.speaker),
                       "purpose": slot.purpose or slot.beat,
                       "transaction": raw.get("deal_type", "sale"), "accepted": raw["deal_closed"]}
            if not self.openai and "shorten" in pending[index]:
                # A confessional or cutaway can be unrelated to the preceding speaker.
                context["line_to_shorten"] = raw["shots"][index - 1]["dialogue"]
                hint = "Shorten the supplied line in the same voice. Keep its meaning. " + hint
            elif slot.beat == "exit_interview":
                # The seller is outside reflecting on the deal, not answering the last cutaway.
                context["final_offer"] = raw["final_offer"]
                context["outside_after_deal"] = True
            elif index > 1:
                context["respond_to"] = raw["shots"][index - 2]["dialogue"]
            if repairs:
                context["review"] = repairs[index]
            answer = self._request_json({
                "model": self.settings.llm_model, "temperature": 0.4, "max_tokens": 200,
                "messages": [{"role": "system", "content":
                              f"Write for a dry Vegas pawn shop scene. {role} {hint} "
                              'Return only JSON {"options":["first","second","third"]}.'},
                             {"role": "user", "content": json.dumps(context)}],
            }, headers, timeout=45)
            options = answer.get("options")
            if not isinstance(options, list):
                raise ValueError(f"Missing dialogue alternatives for shot {index}")
            for text in options[:3]:
                if not isinstance(text, str) or not text.strip():
                    continue
                try:
                    dialogue = negotiation.spoken_line(slot, text, expert_name)
                except ValueError as exc:
                    pending[index] = str(exc)
                    continue
                if any(dialogue.casefold() == str(shot.get("dialogue", "")).strip().casefold()
                       for shot in raw["shots"] if shot["index"] != index):
                    pending[index] = "line already used"
                    continue
                raw["shots"][index - 1]["dialogue"] = dialogue
                break
            else:
                raise ValueError(f"Unresolved dialogue on shot {index}: {pending[index]}")

    def _pitch_comedy(self, angle: str, recent: list[str], requested: str, notes: str,
                      headers: dict[str, str]) -> dict[str, str]:
        brief = {"inspiration": _COMEDY_ANGLES[angle], "avoid": [],
                 "setting": "" if requested else random.choice(CUSTOMER_DEMOGRAPHICS),
                 "viewer_item": requested, "viewer_notes": notes}
        request = {
            "model": self.settings.llm_model, "temperature": 0.95, "max_tokens": 1350,
            "messages": [{"role": "system", "content": comedy.PITCH + ("\n" + video_review.ITEM if self.ref2va else "")},
                         {"role": "user", "content": json.dumps(brief)}],
        }
        result = self._request_json(request, headers, timeout=90)
        choices = comedy.usable_pitches(result, requested, recent)
        # Read the actual contenders cold, without the pitch writer's preferred order.
        random.shuffle(choices)
        selection = self._request_json({
            "model": self.settings.llm_model, "temperature": 0.2, "max_tokens": 400,
            "messages": [{"role": "system", "content": comedy.SELECT},
                         {"role": "user", "content": json.dumps(choices)}],
        }, headers, timeout=90)
        return comedy.select_pitch(selection, choices)

    def _review_episode(self, script: EpisodeScript, headers: dict[str, str],
                        plan: list[negotiation.Line] | None = None) -> None:
        # Keep deal verification separate. A good punchline can distract the
        # comedy reviewer from a conflicting spoken offer or a role reversal.
        transcript = negotiation.review_transcript(script, plan) if plan else comedy.transcript(script)
        terms = f"\nTransaction: {script.deal_type}."
        if not plan:
            terms += f" Seller asks ${script.asking_price}."
            if script.appraised_value:
                terms += f" Estimated resale ${script.appraised_value}."
        if script.final_offer:
            decision = "accepts" if script.deal_closed else "declines"
            amount = "" if plan else f" of ${script.final_offer}"
            terms += f" The customer {decision} the last shop offer{amount}."
        else:
            terms += " The shop makes no offer and the customer keeps the item."
        terms += "\nNames on screen: " + json.dumps(
            {shot.speaker: shot.speaker_display for shot in script.shots}, ensure_ascii=False
        )

        def review(instruction: str, conversation: str) -> dict:
            return self._request_json({
                "model": self.settings.llm_model, "temperature": 0.1, "max_tokens": 500,
                "messages": [{"role": "system", "content": instruction},
                             {"role": "user", "content": conversation}],
            }, headers, timeout=60)

        rules = negotiation.PLANNED_REVIEW if plan else negotiation.CONTINUITY
        result = review(negotiation.REVIEW + rules + terms, transcript)
        if result.get("verdict") != "ACCEPT" or not str(result.get("reason", "")).strip():
            raise negotiation.DialogueRejected(result, len(script.shots))
        if self.openai and script.comedy_angle:
            result = review(comedy.REVIEW, comedy.transcript(script))
            comedy.check_review(result, script)
        log.info("Dialogue review passed for %s: %s", script.title, str(result["reason"])[:250])

    def _review_video(self, script: EpisodeScript, raw: dict, headers: dict, full: bool) -> EpisodeScript:
        brief = video_review.brief(script, full)
        result = self._request_json({
            "model": self.settings.llm_model, "temperature": 0.1, "max_tokens": 1800,
            "messages": [{"role": "system", "content": video_review.REVIEW},
                         {"role": "user", "content": json.dumps(brief, ensure_ascii=False)}],
        }, headers, timeout=120)
        # RESTAGE supplies the final directions. A camera note should never discard the dialogue.
        fixes = video_review.staging_fixes(result, len(script.shots))
        if fixes:
            log.info("Adjusting staging in %s, shots %s", script.title, sorted(fixes))
            for index, (action, camera) in fixes.items():
                raw["shots"][index - 1].update(action=action, camera=camera)
            script = self._hydrate_episode(raw, submitted_by=script.submitted_by, requested_price=script.asking_price,
                                           episode_id=script.episode_id, comedy_angle=script.comedy_angle)
        script.estimated_duration_sec = video_review.duration(script, full)
        script.video_review = "ref2va-v3"
        log.info("Video review passed for %s (%s seconds): %s",
                 script.title, script.estimated_duration_sec, result["reason"][:300])
        return script

    def _check_cast(self, shots: list[dict], guest: str, uses_expert: bool) -> None:
        """The dialogue editor cannot change shot order, casting, or the specialist visit."""
        staff = self.bible["cast"]
        if any(s["speaker"] not in {*staff, "expert", "customer"} for s in shots):
            raise ValueError("Use actual cast keys for staff speakers.")
        call = next((i for i, s in enumerate(shots)
                     if s["beat"] == "call_buddy" and s["speaker"] in staff), None)
        first_visit = next((i for i, s in enumerate(shots) if s["speaker"] == "expert"), None)
        if uses_expert:
            if call is None or first_visit is None or call >= first_visit:
                raise ValueError("The shop must call a specialist in a call_buddy shot before the specialist speaks.")
            if not guest:
                raise ValueError("Give the visiting specialist a name")
        elif call is not None or first_visit is not None:
            raise ValueError("Let the shop handle this deal themselves.")

    def write_episode(
        self,
        *,
        recent_items: list[str] | None = None,
        recent_scripts: list[dict] | None = None,
        ledger_items: list[str] | None = None,
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
        notes: str = "",
        archetype_id: str | None = None,
        comedic: bool = False,
        allow_fallback: bool = True,
    ) -> EpisodeScript:
        """Generate a full structured episode script via the configured OpenAI-compatible LLM."""
        archetype = _choose_archetype(archetype_id, episode_length=self.settings.episode_length)
        full = archetype in EPISODE_ARCHETYPES_FULL
        # Local comedy uses the same show outline and examples as an ordinary deal.
        # Keep a marker for Studio rewrites without assigning a premise or judging jokes.
        comedy_angle = ""
        if comedic:
            comedy_angle = _choose_comedy_angle(recent_scripts or []) if self.openai else "freeform"
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        # Only show the writer the guest roster after the item is fixed. Most visits use a one-off.
        consider_returning_guest = (
            archetype["uses_expert"] and bool(self.bible.get("returning_experts")) and random.random() < 0.35
        )
        pitched_item = ""
        if not (self.openai and comedic) and consider_returning_guest and not requested_item:
            avoid = [] if self.settings.writer_lora or self.openai else (recent_items or [])[:40]
            inspiration = ("Pick something so absurd you want to hear the seller explain it."
                           if comedic else "Mix everyday finds and rarities.")
            pitch = (
                f"Choose one specific item a customer might bring to a Las Vegas pawn shop. "
                f"Draw inspiration from {random.choice(ITEM_CATEGORIES)}. {inspiration} "
                f"Recent items to avoid duplicating: {json.dumps(avoid)}. "
                f"{video_review.ITEM if self.ref2va else ''} "
                'Return only {"item_name":"a concrete, distinctive item name under 65 characters"}.'
            )
            try:
                pitch_payload = {
                    "model": self.settings.llm_model,
                    "temperature": 0.9,
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": pitch}],
                }
                idea = self._request_json(pitch_payload, headers, timeout=30)
                if (isinstance(idea.get("item_name"), str)
                        and not comedy.similar_item(idea["item_name"], recent_items or [])):
                    pitched_item = idea["item_name"].strip()
            except (requests.RequestException, ValueError, OverflowError) as exc:
                log.info("Item pitch unavailable, continuing with a one-off specialist: %s", exc)

        recent_titles = [d["title"] for d in recent_scripts or [] if d.get("title")]
        system_prompt = SYSTEM_PROMPT.format(tone=_COMEDY_TONE if comedic else _ORDINARY_TONE)
        if self.openai and comedic:
            system_prompt = comedy.DRAFT
        last_exc: Exception | None = None
        max_tokens = 5500
        new_pitch = True
        for attempt in range(3):
            try:
                if new_pitch:
                    premise = (self._pitch_comedy(comedy_angle, recent_items or [], requested_item, notes, headers)
                               if self.openai and comedic else None)
                    if premise:
                        pitched_item = premise["item_name"]
                    guest_matches = {}
                    if consider_returning_guest and (pitched_item or requested_item):
                        guest_matches = self._guest_fit(pitched_item or requested_item,
                                                        self.bible["returning_experts"], headers)
                    user_prompt = self._build_user_prompt(
                        archetype=archetype, recent_items=recent_items or [],
                        ledger_items=[] if self.settings.writer_lora or self.openai else ledger_items or [],
                        requested_item=requested_item, requested_price=requested_price,
                        submitted_by="" if self.openai else submitted_by,
                        notes=notes, pitched_item=pitched_item, guest_matches=guest_matches, comedic=comedic,
                    )
                    history = recent_patterns((recent_scripts or [])[:24])
                    if premise:
                        history += comedy.direction(premise)
                    user_prompt += "\n" + history
                revision = "" if new_pitch or not last_exc else f"\nRevision needed: {last_exc}"
                req_payload = {
                    "model": self.settings.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt + revision},
                    ],
                    "temperature": 0.82 if new_pitch else 0.55,
                    "max_tokens": max_tokens,
                }
                new_pitch = False
                if self.settings.writer_lora:
                    req_payload["lora"] = [{"id": 0, "scale": 1.0}]
                    if requested_item or pitched_item:
                        req_payload["response_format"] = {
                            "type": "json_object",
                            "schema": {"type": "object", "properties": {
                                "archetype": {"type": "string"}, "title": {"type": "string"},
                                "item_name": {"const": requested_item or pitched_item},
                            }, "required": ["archetype", "title", "item_name"], "additionalProperties": True},
                        }
                    log.info("Drafting with %s at scale 1 (attempt %d)", self.settings.writer_lora, attempt + 1)
                elif self.openai and (requested_item or pitched_item):
                    req_payload["response_format"] = _openai_draft_format(requested_item or pitched_item)
                raw = self._request_json(req_payload, headers, timeout=180)
                shot_limit = video_review.MAX_FULL_SHOTS if self.ref2va and full else len(archetype["beats"]) + 4
                if len(raw.get("shots") or []) > shot_limit:
                    raise ValueError(f"Use at most {shot_limit} shots. Combine repeated beats.")
                if len(raw.get("shots") or []) < 4:
                    raise ValueError(f"Expected >=4 shots, got {len(raw.get('shots') or [])}")
                item = str(raw.get("item_name") or "").strip()
                if not item:
                    raise ValueError("Give the object a specific item_name.")
                if not requested_item and comedy.similar_item(item, recent_items or []):
                    # Retrying the same category at lower temperature tends to reproduce the same item.
                    new_pitch = True
                    pitched_item = ""
                    raise ValueError("Choose a different object. A similar item was already used.")
                if pitched_item and item.casefold() != pitched_item.casefold():
                    raise ValueError(f"Keep the selected item_name exactly as written: {pitched_item!r}")
                title = str(raw.get("title") or item[:48]).strip()
                if comedy.repeated(title, recent_titles):
                    if self.openai or comedy.repeated(item, recent_titles):
                        raise ValueError(f"Episode title already used: {title!r}. Give this deal a unique title.")
                    # A fresh item can supply the label without discarding a whole local draft.
                    raw["title"] = item
                # Snap non-viewer prices to realistic cash denominations (never $351!)
                if requested_price and int(requested_price) > 0:
                    raw["asking_price"] = int(requested_price)
                else:
                    ask = negotiation.cash_number(raw["asking_price"])
                    if ask <= 0:
                        raise ValueError("A positive asking price is required")
                    raw["asking_price"] = negotiation.round_price(ask)
                if "final_offer" not in raw:
                    raise ValueError("A final offer or explicit zero is required")
                for field in ("appraised_value", "final_offer"):
                    value = negotiation.cash_number(raw.get(field, 0))
                    if value < 0:
                        raise ValueError(f"Negative {field}")
                    raw[field] = negotiation.round_price(value) if value else 0
                guest = str(raw.get("expert_name", "")).strip()
                roster = self.bible.get("returning_experts", {})
                if guest.casefold() in {name.casefold() for name in roster}:
                    appraisal = " ".join(shot.get("dialogue", "") for shot in raw["shots"]
                                         if shot.get("speaker") == "expert" or shot.get("beat") == "call_buddy")
                    if guest not in guest_matches or not self._guest_fit(raw["item_name"], {guest: roster[guest]}, headers, appraisal):
                        raise ValueError("Use a one-off specialist who works directly with this kind of item.")
                aliases = {profile["name"].casefold(): key for key, profile in self.bible["cast"].items()}
                if guest:
                    aliases[guest.casefold()] = "expert"
                customer = str(raw.get("customer_name", "")).strip()
                if customer:
                    aliases[customer.casefold()] = "customer"
                for shot in raw["shots"]:
                    role = str(shot.get("speaker") or "").strip().casefold()
                    beat = str(shot.get("beat", ""))
                    if not role and (beat.startswith("customer_") or beat in {"walk_in", "exit_interview"}):
                        role = "customer"
                    if not role and guest and beat.startswith("expert_"):
                        role = "expert"
                    if role not in {*self.bible["cast"], "expert", "customer"}:
                        role = aliases.get(role, role)
                    shot["speaker"] = role
                    # Both labels use the same counter. Follow the speaker rather than
                    # throwing away a scene because the buyer opened the walk-in.
                    if beat == "walk_in" and role in self.bible["cast"]:
                        shot["beat"] = "counter_question"
                    elif beat == "counter_question" and role == "customer":
                        shot["beat"] = "customer_story"
                self._check_cast(raw["shots"], guest, archetype["uses_expert"])
                if not isinstance(raw.get("deal_closed"), bool):
                    raise ValueError("deal_closed must be a JSON boolean")
                ask, offer = int(raw["asking_price"]), int(raw["final_offer"])
                ceiling = min(ask, raw["appraised_value"] or ask)
                if offer > ceiling or (raw["deal_closed"] and not offer):
                    terms = {key: raw[key] for key in ("item_name", "asking_price", "appraised_value",
                                                       "deal_closed", "final_offer")}
                    log.info("Requesting a corrected offer for %s before writing dialogue", raw["item_name"])
                    corrected = self._request_json({
                        "model": self.settings.llm_model, "temperature": 0.1, "max_tokens": 150,
                        "messages": [{"role": "system", "content":
                                      f"Correct only the shop's final offer. Keep the outcome. Leave room for resale. "
                                      f"The shop cannot pay more than ${ceiling}. Use zero only for an outright pass. "
                                      'Return JSON {"final_offer": integer}.'},
                                     {"role": "user", "content": json.dumps(terms)}],
                    }, headers, timeout=45)
                    amount = negotiation.cash_number(corrected["final_offer"])
                    if amount < 0:
                        raise ValueError("Negative corrected offer")
                    raw["final_offer"] = negotiation.round_price(amount) if amount else 0
                    # negotiation.plan validates the corrected terms before any line is edited.
                for i, shot in enumerate(raw["shots"], start=1):
                    shot["index"] = i
                plan = negotiation.plan(raw, self.bible["cast"])
                self._write_dialogue(raw, headers, history, comedic, plan, full=full)
                script = self._hydrate_episode(raw, submitted_by=submitted_by, requested_price=requested_price,
                                               comedy_angle=comedy_angle)
                if len(script.shots) != len(raw["shots"]):
                    raise ValueError("Give every shot distinct dialogue")
                if self.ref2va and self.openai:
                    video_review.duration(script, full)
                try:
                    self._review_episode(script, headers, plan)
                except negotiation.DialogueRejected as exc:
                    if not exc.repairs:
                        raise
                    log.info("Revising %s after dialogue review: %s", script.title, exc.repairs)
                    self._write_dialogue(raw, headers, history, comedic, plan, full=full, repairs=exc.repairs)
                    revised = self._hydrate_episode(raw, submitted_by=submitted_by, requested_price=requested_price,
                                                    episode_id=script.episode_id, comedy_angle=comedy_angle)
                    if len(revised.shots) != len(script.shots):
                        raise ValueError("A revision lost a line of dialogue")
                    script = revised
                    self._review_episode(script, headers, plan)
                if self.ref2va and self.openai:
                    script = self._review_video(script, raw, headers, full)
                elif self.ref2va:
                    # The local outline targets a runtime. Only a single take has a hard speech budget.
                    script.estimated_duration_sec = video_review.duration(script, full=False)
                script.script_review = "story+comedy-v5" if self.openai and comedic else "story-v4"
                script.writer_lora = self.settings.writer_lora
                if self.openai:
                    script.writer_model = self.openai_usage[-1]["model"]
                    script.writer_effort = self.openai_usage[-1]["reasoning_effort"] or ""
                else:
                    script.writer_model = (self.settings.spark_llm_mode if self.settings.llm_model == "spark"
                                           else self.settings.llm_model)
                return script
            except WriterAPIError:
                raise
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, OverflowError):
                    max_tokens = min(12288, max_tokens + 3072)
                if isinstance(exc, (comedy.StoryRejected, negotiation.DialogueRejected)):
                    # A line-specific note belongs to the finished transcript. The
                    # next draft has no such transcript, so give it a fresh brief.
                    new_pitch = True
                log.warning("Script attempt %d/3 failed: %s", attempt + 1, exc)
        if (self.openai or comedic or not allow_fallback or self.settings.writer_lora) and last_exc is not None:
            if (not self.openai and isinstance(last_exc, (ValueError, OverflowError))
                    and not isinstance(last_exc, requests.RequestException)):
                raise DraftRejected(str(last_exc)) from last_exc
            raise last_exc
        return self.fallback_episode(
            requested_item=requested_item,
            requested_price=requested_price,
            submitted_by=submitted_by,
            comedy_angle=comedy_angle,
        )

    def fallback_episode(
        self,
        *,
        requested_item: str = "",
        requested_price: int | None = None,
        submitted_by: str = "",
        comedy_angle: str = "",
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
                    "beat": "counter_question",
                    "speaker": "brick",
                    "dialogue": "What have you got there? Where'd you find it?",
                    "action": "Brick leans in for a closer look.",
                    "camera": "Medium shot across glass pawn counter, handheld broadcast camera",
                },
                {
                    "index": 2,
                    "beat": "walk_in",
                    "speaker": "customer",
                    "dialogue": f"It's a {item}. I found it in my grandfather's garage when we were getting his house ready to sell.",
                    "action": "The seller points to the item on the mat.",
                    "camera": "Medium shot of the customer across the glass counter",
                },
                {
                    "index": 3,
                    "beat": "counter_question",
                    "speaker": "brick",
                    "dialogue": "You'd be surprised what turns up in garages. How much are you looking to get?",
                    "action": "Brick turns the item over thoughtfully under the fluorescent lights.",
                    "camera": "Medium reverse shot behind the glass pawn counter",
                },
                {
                    "index": 4,
                    "beat": "customer_ask",
                    "speaker": "customer",
                    "dialogue": f"I'd like to get {_format_money(asking)} for it.",
                    "action": "The customer looks up at Brick.",
                    "camera": "Over the counter toward the customer",
                },
                {
                    "index": 5,
                    "beat": "haggle_close",
                    "speaker": "brick",
                    "dialogue": f"I've got one guy who collects these, and he's pretty picky about condition. I can do {_format_money(offer)}.",
                    "action": "Brick rests an elbow on the counter.",
                    "camera": "Medium shot behind the glass pawn counter",
                },
                {
                    "index": 6,
                    "beat": "customer_final",
                    "speaker": "customer",
                    "dialogue": "Well, it's more than I'd get at a yard sale. You've got a deal.",
                    "action": "The customer smiles and nods.",
                    "camera": "Medium shot across the counter toward the customer",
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
        if comedy_angle:
            # Keep the offline script's price-bearing negotiation intact.
            setup, payoff = _FALLBACK_ASIDES[comedy_angle]
            raw["shots"][1]["dialogue"] = f"It's a {item}. {setup}"
            raw["shots"][-1]["dialogue"] = payoff
        return self._hydrate_episode(raw, submitted_by=submitted_by, comedy_angle=comedy_angle)
