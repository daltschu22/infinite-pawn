"""LLM-powered multi-archetype comedy scriptwriter for Infinite Pawn (besticandois.com)."""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from typing import Any

import requests

from .config import Settings, nearest_valid_frames
from .dialogue import MAX_SPOKEN_WORDS, NUMBER, recent_patterns, spoken_words
from .models import EpisodeScript, ShotSpec
from .script_corpus import sample_real_deal_excerpts


log = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are the head writer for "INFINITE PAWN" (besticandois.com), a sharp, deadpan American cable reality TV show inspired by Pawn Stars, set at "Gold & Aluminum Pawn" in Las Vegas, Nevada.

STYLE & TONE:
- Study real Pawn Stars: it is NOT just absurd/cursed memes. Half the charm is genuinely fascinating, rare, cool, or oddly specific historical/vintage items — mixed with sharp pawn-shop economics, colorful Las Vegas characters, real back-and-forth haggling, dry humor, and occasional surprises.
- Draw from rich variety: Cold War & Space Race artifacts, golden-era Las Vegas casino memorabilia, Victorian/1800s brass tools & maritime instruments, rare 1970s–90s prototype electronics/arcade gear, Hollywood stunt/movie props, antique musical instruments, sports & motorsport history, obscure Americana, rare first editions, AND occasional wildly bizarre oddities.
- Vary the outcomes: sometimes it's a genuinely rare authentic find worth thousands (and the buyer still negotiates hard on margin); sometimes a customer gets a pleasant surprise worth MORE than they asked; sometimes a subtle tell exposes a modern reproduction; sometimes the customer wants a PAWN LOAN instead of selling; sometimes the shop buys it, sometimes the seller walks out!
- Let the staff sound like people who work together: Brick knows the history, Hoss knows what will sell, Chumbo gets curious, and Pops watches what they spend. An ordinary deal can stay between two people.

CRITICAL DIALOGUE & TIMING RULE FOR REALISTIC TELEVISION:
- Write 100% NATURAL, RELAXED, CONVERSATIONAL AMERICAN ENGLISH — like real human beings talking casually across a Las Vegas pawn counter on History Channel.
- Use natural contractions and real show rhythm ("Look, it's really cool, I'd love to have it in the shop, but I gotta make a profit on it. Best I can do is 350 bucks.").
- STRICTLY FORBIDDEN:
  * Never write choppy staccato fragments ("Chipped housing. Cash, right there. Deal?" or "It ran. Original bulbs.").
  * Never write cheesy cartoon exclamations or nonsensical non-sequiturs ("Whoa, that thing is blinding! I could drive a car!").
  * Never write awkward oddball dollar amounts like $351 or $970 — real pawn shops always negotiate in clean round numbers ($50, $150, $350, $500, $750, $1,200, $2,500).
- Vary reply length. A simple answer can be short. Aim for 8–20 spoken words, at most 24 including prices and dates. Do not pad replies with generic agreement.

VISUAL CONTINUITY RULE:
Describe concrete, filmable visual details (facial expressions, hand gestures, the object resting on the black velvet mat on the glass counter). Avoid text on screens or impossible physics.

Return ONLY valid JSON matching the exact schema requested. No markdown fences, no commentary."""


# Short episode archetypes (4 to 10 shots, ~30s–85s) — selectable via PAWN_EPISODE_LENGTH=short
EPISODE_ARCHETYPES_SHORT: list[dict[str, Any]] = [
    {
        "id": "instant_fake_pass",
        "weight": 11,
        "uses_expert": False,
        "description": "SHORT PUNCHY VIGNETTE (4 shots, ~30s). Customer brings a bold historical claim; Brick or Pops spots a glaring physical tell immediately and passes on the spot.",
        "beats": [
            ("walk_in", "customer", "Customer sets the supposed treasure on the counter and names an ambitious asking price."),
            ("spot_the_fake", "brick", "Brick examines it closely and immediately points out a concrete, deadpan physical giveaway proving it's a modern reproduction."),
            ("hard_pass", "pops", "Pops bluntly tells them they can't put a fake in the display case and passes with zero offer."),
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reacts wryly to walking out empty-handed."),
        ],
    },
    {
        "id": "pawn_loan_rush",
        "weight": 11,
        "uses_expert": False,
        "description": "FAST VEGAS PAWN LOAN (5 shots, ~40s). Customer does NOT want to sell — they want a short-term pawn loan for quick cash tonight, and Brick negotiates collateral terms.",
        "beats": [
            ("walk_in", "customer", "Customer puts a sentimental valuable on the counter and says they want a pawn loan, not to sell it."),
            ("brick_history", "brick", "Brick checks condition and authenticity, noting what it's actually worth if they default on the loan."),
            ("haggle_open", "brick", "Brick offers a realistic collateral loan amount lower than what the customer wanted."),
            ("customer_counter", "customer", "Customer pushes back slightly or agrees so they can get their item back next month."),
            ("exit_interview", "customer", "Customer in the Vegas parking lot feels relieved walking out with loan cash knowing they'll come back for it."),
        ],
    },
    {
        "id": "chumbo_solo_chaos",
        "weight": 13,
        "uses_expert": False,
        "description": "MEDIUM COMEDY SEGMENT (6 shots, ~48s). Chumbo works the counter solo, gets excited about the piece, and nearly overpays until Pops or Brick steps in.",
        "beats": [
            ("walk_in", "customer", "Customer brings the cool/quirky item up to Chumbo at the counter and names a high asking price."),
            ("chumbo_hype", "chumbo", "Chumbo geeks out over the item, drops a funny half-baked take on its history, and wants to buy it immediately."),
            ("pops_intervenes", "pops", "Pops walks over behind the counter, glares at Chumbo, and bluntly shuts down Chumbo's excitement."),
            ("chumbo_confessional", "chumbo", "Chumbo talking-head confessional deadpan defending his hilariously shaky business logic."),
            ("haggle_close", "brick", "Brick steps in with a realistic final cash offer while Chumbo nods sheepishly."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot reflects on dealing with Chumbo and Brick."),
        ],
    },
    {
        "id": "pops_vintage_spotlight",
        "weight": 9,
        "uses_expert": False,
        "description": "OLD-SCHOOL DEAL (6 shots, ~50s). Pops actually loves this classic piece from his own era and takes over the negotiation while grumbling at Brick.",
        "beats": [
            ("walk_in", "customer", "Customer brings in a classic mid-century, military, maritime, or old-Vegas artifact and asks a steep price."),
            ("pops_nostalgia", "pops", "Pops lights up slightly behind the counter, reminiscing deadpan about seeing or using one back in the day."),
            ("pops_confessional", "pops", "Pops talking-head confessional grumbling that nobody makes real craftsmanship anymore, unlike the kids running his shop."),
            ("customer_counter", "customer", "Customer realizes Pops genuinely wants it and tries to hold firm on a strong counter-offer."),
            ("haggle_close", "pops", "Pops gruffly drops a take-it-or-leave-it cash offer — no nonsense, no games."),
            ("exit_interview", "customer", "Customer in the parking lot reacts to haggling with the Old Man."),
        ],
    },
    {
        "id": "quick_counter_haggle",
        "weight": 18,
        "uses_expert": False,
        "description": "CLASSIC MULTI-ROUND COUNTER HAGGLE (7-8 shots, ~62s). NO EXPERT. Brick knows the item's history cold and engages in a real tense back-and-forth negotiation.",
        "beats": [
            ("walk_in", "customer", "Customer sets the item on the counter, introduces it, and names their asking price."),
            ("customer_confessional", "customer", "Customer explains how they ended up with the item and what they're hoping to walk out with."),
            ("brick_history", "brick", "Brick inspects the item closely on the counter and drops a cool, genuinely specific historical fact about it himself."),
            ("haggle_open", "brick", "Brick makes his realistic lowball opening offer explaining margin, overhead, or condition."),
            ("customer_counter", "customer", "Customer pushes back across the counter with a lower but still hopeful counter-offer."),
            ("brick_confessional", "brick", "Brick confessional weighing how long it'll sit in the case versus how rare it really is."),
            ("haggle_close", "brick", "Brick delivers his firm 'meet me here or walk' final number (or closes the deal)."),
            ("exit_interview", "customer", "Customer in the sunny Las Vegas parking lot reflects on taking the cash or walking out."),
        ],
    },
    {
        "id": "test_drive_demo",
        "weight": 12,
        "uses_expert": False,
        "description": "EXTENDED LIVE-DEMO SEGMENT (8 shots, ~68s). Functional vintage gadget, instrument, or mechanical curiosity — Brick insists on testing it live before talking numbers.",
        "beats": [
            ("walk_in", "customer", "Customer sets the vintage mechanical/electronic/musical item on the counter and pitches what it does + asking price."),
            ("customer_confessional", "customer", "Customer confessional bragging about its rarity and insisting it still works great."),
            ("brick_test_call", "brick", "Brick refuses to talk numbers until they actually test it out right now."),
            ("live_demo", "chumbo", "Chumbo eagerly tests or operates the vintage gadget/instrument at the counter with deadpan enthusiasm."),
            ("brick_confessional", "brick", "Brick confessional reacting to how the live test went and calculating resale value."),
            ("haggle_open", "brick", "Brick throws out his opening cash offer now that they know how it works."),
            ("customer_counter", "customer", "Customer tries to bump Brick up a bit after the working demo."),
            ("haggle_close", "brick", "Brick hits them with his final take-it-or-leave-it offer to close or pass."),
            ("exit_interview", "customer", "Customer in the Vegas parking lot reflects on the test and final outcome."),
        ],
    },
    {
        "id": "classic_expert",
        "weight": 16,
        "uses_expert": True,
        "description": "A short counter deal. Something about the piece is worth a second opinion. The specialist clears it up and the buyer and seller decide where that leaves them.",
        "beats": [
            ("walk_in", "customer", "Customer introduces the intriguing high-stakes historical object and states their optimistic asking price."),
            ("customer_confessional", "customer", "Customer shares the family story or estate-sale provenance behind the piece."),
            ("call_buddy", "brick", "Brick inspects it carefully and says he's calling a buddy who specializes in this exact niche."),
            ("expert_inspect", "expert", "Expert arrives at the counter, examines construction details, and shares fascinating real historical context."),
            ("expert_appraisal", "expert", "Expert delivers their honest verdict on authenticity and announces the real market appraisal value."),
            ("brick_confessional", "brick", "Brick confessional weighing the expert's number against shop overhead and auction fees."),
            ("haggle_open", "brick", "Brick makes his opening offer well below retail value."),
            ("customer_counter", "customer", "Customer cites the expert's appraisal and pushes back hard with a counter-offer."),
            ("haggle_close", "brick", "Brick delivers his final 'best I can do' cash offer across the counter."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot sums up the appraisal and deal outcome."),
        ],
    },
    {
        "id": "three_way_shop_banter",
        "weight": 10,
        "uses_expert": False,
        "description": "FULL-FAMILY COUNTER SHOWDOWN (8 shots, ~66s). Rick, Chumlee, and the Old Man all weigh in with clashing opinions before Rick makes the final call.",
        "beats": [
            ("walk_in", "customer", "Customer brings an eye-catching piece to the counter and names their asking price."),
            ("chumbo_hype", "chumbo", "Chumbo immediately loves it and makes a goofy case for keeping it in the shop."),
            ("brick_history", "brick", "Brick jumps in with the real historical backstory and what collectors actually look for."),
            ("pops_intervenes", "pops", "Pops chimes in with a dry, grumpy reality check about how much shelf space it takes up."),
            ("customer_confessional", "customer", "Customer confessional laughing about haggling with the whole family at once."),
            ("haggle_open", "brick", "Brick makes his opening offer."),
            ("haggle_close", "brick", "After brief counter pushback, Brick lands on his final cash number."),
            ("exit_interview", "customer", "Customer in the sunny Vegas parking lot sums up the deal."),
        ],
    },
]

# Full TV-length episode archetypes (15 to 18 shots, ~2–2.5 minutes) — default via PAWN_EPISODE_LENGTH=full
EPISODE_ARCHETYPES_FULL: list[dict[str, Any]] = [
    {
        "id": "classic_expert_full",
        "weight": 24,
        "uses_expert": True,
        "description": "A full-length counter deal with time to hear how the seller got the item, see what the specialist notices, and follow the negotiation. Let the exchange find its own pace.",
        "beats": [
            ("walk_in", "customer", "Customer sets the high-stakes historical item on the counter, introduces it, and names their ambitious asking price."),
            ("customer_confessional", "customer", "Customer shares where they got the piece and what they plan to do with the cash."),
            ("brick_history", "brick", "Brick inspects construction details closely, asks a sharp provenance question, and drops real historical context."),
            ("customer_story", "customer", "Customer answers Brick's question about how it was stored, passed down, or discovered."),
            ("chumbo_banter", "chumbo", "Chumbo leans over the counter, admires the piece, and drops a deadpan goofy observation."),
            ("call_buddy", "brick", "Brick says he needs a specialist to verify authenticity and real market value before talking numbers."),
            ("brick_confessional", "brick", "Brick confessional explaining the risk on an item like this and why calling his buddy is make-or-break."),
            ("expert_inspect", "expert", "Expert arrives at the counter, inspects hallmarks, wear, and materials closely."),
            ("expert_history", "expert", "Expert explains the fascinating historical significance and points out concrete authenticity clues (or red flags)."),
            ("expert_appraisal", "expert", "Expert delivers an honest retail/auction valuation range and leaves them to hash out a deal."),
            ("customer_react_confessional", "customer", "Customer confessional reacting to the expert's appraisal and recalibrating what they'll accept."),
            ("haggle_open", "brick", "Brick asks what they want now, then drops his classic lowball opening offer citing margin and overhead."),
            ("customer_counter", "customer", "Customer cites the expert's valuation and pushes back with a firm counter-offer."),
            ("brick_pushback", "brick", "Brick raises his offer modestly, explaining auction fees and how long it could sit in the display case."),
            ("customer_counter_2", "customer", "Customer hesitates, counters lower, and tries to get Brick to meet them partway."),
            ("brick_confessional_2", "brick", "Quick tense confessional weighing whether to stretch a little further or let it walk."),
            ("haggle_close", "brick", "Brick delivers his firm 'best I can do' final cash number and shakes hands (or passes)."),
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reflects on the appraisal and deal outcome."),
        ],
    },
    {
        "id": "counter_haggle_full",
        "weight": 20,
        "uses_expert": False,
        "description": "FULL 2-MINUTE MULTI-ROUND COUNTER HAGGLE (16 shots, ~2m05s). NO EXPERT. Brick knows the history cold, Pops & Chumbo chime in, and the negotiation goes four real rounds across the glass counter.",
        "beats": [
            ("walk_in", "customer", "Customer sets the vintage piece on the glass counter, explains what it is, and names their asking price."),
            ("customer_confessional", "customer", "Customer confessional sharing the backstory and what number they really hope to walk out with."),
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
            ("customer_final", "customer", "Customer thinks it over across the counter and either accepts the deal or decides to keep it."),
            ("haggle_close", "brick", "Brick seals the handshake and tells Chumbo to write up the paperwork (or wishes them luck)."),
            ("exit_interview", "customer", "Customer outside in the sunny Vegas parking lot reacts to the final outcome."),
        ],
    },
    {
        "id": "test_drive_demo_full",
        "weight": 16,
        "uses_expert": False,
        "description": "FULL 2.2-MINUTE LIVE-DEMO SEGMENT (17 shots, ~2m15s). Functional vintage gadget, instrument, or mechanical curiosity — Brick insists on testing it live with Chumbo before multi-round haggling.",
        "beats": [
            ("walk_in", "customer", "Customer puts the functional vintage machine/instrument/gadget on the counter and names their asking price."),
            ("customer_confessional", "customer", "Customer confessional bragging about how rare it is and swearing it still works great."),
            ("brick_history", "brick", "Brick inspects the build quality and explains the cool engineering history behind it."),
            ("customer_story", "customer", "Customer explains how they acquired it and what still works."),
            ("brick_test_call", "brick", "Brick refuses to talk numbers until they actually fire it up and test it live right now."),
            ("chumbo_confessional", "chumbo", "Chumbo confessional thrilled to test it out and hoping he doesn't accidentally break it."),
            ("live_demo", "chumbo", "Chumbo eagerly operates or demonstrates the vintage item at the counter with deadpan enthusiasm."),
            ("live_demo_react", "brick", "Brick reacts to how the live test went — impressed or spotting a quirk that affects value."),
            ("pops_intervenes", "pops", "Pops walks over grumbling about Chumbo messing with pricey merchandise."),
            ("brick_confessional", "brick", "Brick confessional factoring the working demo into his cash offer."),
            ("haggle_open", "brick", "Brick throws out his opening cash offer now that he's seen it work."),
            ("customer_counter", "customer", "Customer points out it passed the live test and counters high."),
            ("brick_pushback", "brick", "Brick comes up slightly while citing repair/resale risk."),
            ("customer_counter_2", "customer", "Customer makes one last compromise counter-offer."),
            ("haggle_close", "brick", "Brick lands on his final 'best I can do' cash offer across the counter."),
            ("chumbo_confessional_2", "chumbo", "Chumbo wrap-up confessional joking about wanting to keep it for himself."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot sums up the demo and deal."),
        ],
    },
    {
        "id": "chumbo_solo_chaos_full",
        "weight": 15,
        "uses_expert": False,
        "description": "FULL 2-MINUTE CHUMBO COUNTER CHAOS (16 shots, ~2m05s). Chumbo works the counter solo, gets way too hyped, Pops shuts it down, and Brick takes over a full haggle.",
        "beats": [
            ("walk_in", "customer", "Customer brings an eye-catching item up to Chumbo solo at the counter with a steep asking price."),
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
            ("customer_final", "customer", "Customer makes the final call across the counter (shakes hands or packs up)."),
            ("exit_interview", "customer", "Customer in the sunny Vegas parking lot laughs about negotiating with the whole crew."),
        ],
    },
    {
        "id": "three_way_family_showdown_full",
        "weight": 13,
        "uses_expert": False,
        "description": "FULL 2-MINUTE FAMILY SHOWDOWN (16 shots, ~2m05s). Pops genuinely loves a classic piece from his era, Chumbo hypes it, Brick defends the budget, and everyone clashes during the haggle.",
        "beats": [
            ("walk_in", "customer", "Customer brings a classic vintage artifact to the counter and states a steep asking price."),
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
            ("customer_final", "customer", "Customer reacts across the counter — closes the deal or politely walks."),
            ("exit_interview", "customer", "Customer outside in the Vegas parking lot reflects on haggling with three generations."),
        ],
    },
    {
        "id": "pawn_loan_full",
        "weight": 12,
        "uses_expert": False,
        "description": "FULL 2-MINUTE VEGAS PAWN LOAN (15 shots, ~1m55s). Customer does NOT want to sell — they want a short-term collateral pawn loan on a prized piece and negotiate hard on loan terms.",
        "beats": [
            ("walk_in", "customer", "Customer sets a prized heirloom on the counter and says they want a short-term pawn loan, not to sell."),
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
            ("customer_final", "customer", "Customer agrees to the loan terms (or decides not to risk pawning it)."),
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
    "provenance": "A routine question about where it came from uncovers an increasingly wild chain of events.",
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


def _negotiation_lines(shots: list[dict], cast: dict) -> tuple[int, list[int]]:
    staff = [i for i, shot in enumerate(shots) if shot.get("speaker") in cast]
    if not staff:
        raise ValueError("The deal needs a shop employee at the counter")
    close = next((i for i in reversed(staff) if shots[i]["beat"] in ("haggle_close", "hard_pass")), staff[-1])
    # Include a seller who names the agreed price immediately before the handshake.
    start = close - 1 if close and shots[close - 1]["beat"] == "customer_final" else close
    bidding = {"haggle", "haggle_open", "customer_counter", "customer_counter_2", "customer_final",
               "buyer_pushback", "buyer_pushback_2", "brick_pushback", "brick_pushback_2"}
    return close, [i for i, shot in enumerate(shots) if i >= start or shot["beat"] in bidding]


_PRICE_TOKENS = {"[OFFER]": "final_offer", "[ASK]": "asking_price", "[VALUE]": "appraised_value"}
_OTHER_AMOUNT = re.compile(
    r"\d|[$£€]|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|grand|million|half|zero|one (?:dollar|buck))\b", re.I
)


_QUANTITY = re.compile(
    r"\b(?:\d+(?:\.\d+)?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?)"
    r"[- ](?:days?|weeks?|months?|years?|hours?|percent)\b", re.I
)
_BID = re.compile(r"\[(BID|COUNTER|COST):(\d{1,9})\]")
_PRICE_FORMAT = (
    "Use [OFFER] for the actual final offer, [ASK] for the original ask and [VALUE] for the appraisal. "
    "Use [BID:amount] for each earlier shop bid and its echoes, [COUNTER:amount] for a seller counter, "
    "and [COST:amount] for unrelated costs, with whole digits inside the brackets. "
    "Keep shop bids at or below the final offer. Seller counters stay between the final offer and "
    "the original ask and move down, shop bids move up. Do not bid above the seller's own price. "
    "On the final shop line name [OFFER] if positive. Label every spoken cash amount in the negotiation and exit. "
    "REPLACE the spoken amounts inline; a tag appended after the sentence does not count. Example for a $200 "
    "final price: buyer 'I could start at [BID:100].', seller 'Could you do [COUNTER:300]?', buyer "
    "'Best I can do is [OFFER].', seller 'I can live with that.' Other quantities can keep their units."
)


def _valid_price_line(text: str, final_shop_line: bool, offer: int) -> bool:
    if final_shop_line and offer > 0 and "[OFFER]" not in text:
        return False
    if any(kind == "BID" and int(amount) > offer for kind, amount in _BID.findall(text)):
        return False
    remainder = _BID.sub("", text)
    for token in _PRICE_TOKENS:
        remainder = remainder.replace(token, "")
    return not (_OTHER_AMOUNT.search(_QUANTITY.sub("", remainder)) or "[" in remainder or "]" in remainder)


def _bind_prices(raw: dict, cast: dict) -> None:
    shots = raw["shots"]
    close, negotiation = _negotiation_lines(shots, cast)
    offer = int(raw["final_offer"])
    for shot in shots:
        # Some writers annotate a fixed slot with its value. The catalog still owns that value.
        text = re.sub(r"\[(OFFER|ASK|VALUE):\s*\$?[\d,]+\]", r"[\1]", shot["dialogue"], flags=re.I)
        shot["dialogue"] = re.sub(r"\[(BID|COUNTER|COST):\s*\$?([\d,]+)\]",
                                 lambda m: "[" + m[1].upper() + ":" + m[2].replace(",", "") + "]", text, flags=re.I)
    if offer < 0 or offer > int(raw["asking_price"]):
        raise ValueError("The shop cannot offer more than the original ask or a negative amount")
    if raw.get("deal_closed") and offer <= 0:
        raise ValueError("An accepted deal needs a positive final offer")
    invalid = [i for i in negotiation if not _valid_price_line(shots[i]["dialogue"], i == close, offer)]
    if invalid:
        raise ValueError(f"Correct the price or placeholder in shots {[i + 1 for i in invalid]}. "
                         "Earlier shop bids cannot exceed the final offer. Put [OFFER] in the final shop offer.")

    # Only track new numbers proposed by that side, not echoes or unrelated costs.
    bid, counter = 0, int(raw["asking_price"])
    for i in negotiation:
        shot = shots[i]
        for kind, value in _BID.findall(shot["dialogue"]):
            amount = int(value)
            if kind == "COUNTER" and shot["speaker"] == "customer":
                if not max(offer, 1) <= amount <= counter:
                    raise ValueError(f"Seller counter in shot {i+1} must be between {offer} and {counter}")
                counter = amount
            elif kind == "BID" and shot["speaker"] in cast:
                if not max(bid, 1) <= amount <= offer:
                    raise ValueError(f"Shop bid in shot {i+1} must be between {bid} and {offer}")
                bid = amount
    for shot in shots:
        text = _BID.sub(lambda m: _format_money(int(m[2])), shot["dialogue"])
        for token, field in _PRICE_TOKENS.items():
            text = text.replace(token, _format_money(int(raw[field])))
        shot["dialogue"] = re.sub(r"(\$[\d,]+) (?:dollars?|bucks?)\b", r"\1", text, flags=re.I)


def _format_money(amount: int) -> str:
    return f"${amount:,}"


def _round_pawn_price(amount: float) -> int:
    """Round pawn-shop dollar amounts to realistic cash denominations (never $351 or $970!)."""
    val = max(10, int(round(amount)))
    if val < 100:
        return max(10, int(round(val / 5.0) * 5))
    if val < 500:
        return int(round(val / 25.0) * 25)
    if val < 2500:
        return int(round(val / 50.0) * 50)
    if val < 10000:
        return int(round(val / 100.0) * 100)
    return int(round(val / 500.0) * 500)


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
    def __init__(self, settings: Settings, bible: dict[str, Any]):
        self.settings = settings
        self.bible = bible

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
    ) -> str:
        cast = self.bible["cast"]
        customer_demo = random.choice(CUSTOMER_DEMOGRAPHICS)
        recent_block = "\n".join(f"- {name}" for name in recent_items[:120]) or "(none yet)"
        ledger_block = "\n".join(f"- {name}" for name in ledger_items[:8]) or "(shelf is empty)"

        is_instant_pass = archetype["id"] == "instant_fake_pass"
        is_pawn_loan = archetype["id"].startswith("pawn_loan") or ((not is_instant_pass) and random.random() < 0.12)
        authentic_find = (not is_instant_pass) and random.random() < 0.55
        deal_closes = False if is_instant_pass else (random.random() < 0.68)

        forced_ask = int(requested_price) if requested_price and int(requested_price) > 0 else None
        def asking_price(anchors: list[int]) -> int:
            # Keep the scale of the premise but avoid a tiny menu of exact prices.
            return forced_ask or _round_pawn_price(random.choice(anchors) * random.uniform(0.7, 1.3))

        if is_instant_pass:
            sample_ask = asking_price([4500, 12000, 28000, 65000])
            sample_appraised = min(sample_ask, random.choice([20, 35, 50]))
            sample_offer = 0
            outcome_hint = "INSTANT PASS: Brick/Pops exposes an unmistakable tell proving it's a modern reproduction. Offer is $0, deal_closed is false."
        elif authentic_find:
            sample_ask = asking_price([1200, 3500, 6500, 14000, 25000, 48000])
            if random.random() < 0.2:
                sample_appraised = _round_pawn_price(sample_ask * random.uniform(1.15, 1.8))
            else:
                sample_appraised = _round_pawn_price(sample_ask * random.uniform(0.5, 0.95))
            sample_offer = min(sample_ask, _round_pawn_price(sample_appraised * random.uniform(0.35, 0.6)))
            loan_note = " The customer is asking for a short-term PAWN LOAN rather than selling outright." if is_pawn_loan else ""
            outcome_hint = (
                f"GENUINE RARE FIND: The item IS authentic and historically fascinating (real value around ${_format_money(sample_appraised)[1:]}).{loan_note} "
                f"Brick negotiates realistically for shop margin around ${_format_money(sample_offer)[1:]}. "
                + ("The deal CLOSES after tough haggling." if deal_closes else "The customer WALKS OUT holding firm on their price.")
            )
        else:
            sample_ask = asking_price([900, 2500, 8000, 19000, 42000])
            sample_appraised = min(sample_ask, random.choice([50, 100, 150, 250, 450]))
            sample_offer = min(sample_ask, _round_pawn_price(sample_appraised * random.uniform(0.3, 0.55)))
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
            premise_instruction = (
                f"\nCategory inspiration: **{random.choice(ITEM_CATEGORIES)}**.\n"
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

        # Vary the outline itself. Extra bargaining turns form a pair, and a
        # coworker's reaction is optional unless the premise depends on it.
        raw_beats = list(archetype["beats"])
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
                    "dialogue": f"Up to 20 spoken words: {_outline(guidance)}",
                    "action": "Concrete physical gesture/expression while speaking.",
                    "camera": "Broadcast reality-TV shot framing.",
                }
            )

        expert_fields = (
            f'  "expert_name": "First and last name only",\n'
            f'  "expert_credential": "Hyper-specific 4-7 word credential in ALL CAPS",\n'
            f'  "expert_visual_prompt": "Candid reality-TV portrait of this specialist in everyday work clothes",\n'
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

        staff = "\n".join(f"- {key}: {person['name']}. {person['role']}" for key, person in random.sample(list(cast.items()), len(cast)))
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
are suggestions. Keep the walk-in, the decision and any requested specialist visit. Skip banter, extra
counteroffers or a confessional when they add nothing.

Recent items already used (DO NOT repeat):
{recent_block}

Items currently sitting in the shop (optional brief callback):
{ledger_block}

Return ONE JSON object with this structure. Use the beat keys below for the shots you keep, in story order:
{{
  "archetype": "{_outline(archetype['id'])}",
  "title": "Short punchy episode title (3-6 words)",
  "item_name": "Full item name (under 65 chars)",
  "item_visual_prompt": "Detailed photorealistic studio description of the physical object alone on a black velvet mat, concrete shapes, patina, colors, materials, no text overlays",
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

Keep lines under 24 spoken words. Use a short answer when that's all the situation needs."""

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
        customer_only_beats = {
            "walk_in",
            "customer_confessional",
            "customer_story",
            "customer_counter",
            "customer_counter_2",
            "customer_react_confessional",
            "customer_final",
            "exit_interview",
        }
        raw_shots = raw.get("shots") or []
        prev_dialogue_norm = ""
        for rs in raw_shots:
            dialogue = str(rs.get("dialogue", "")).strip().strip('"')
            norm_dlg = re.sub(r"\W+", " ", dialogue.lower()).strip()
            if not norm_dlg or norm_dlg == prev_dialogue_norm:
                continue
            prev_dialogue_norm = norm_dlg
            idx = len(hydrated_shots) + 1
            beat = str(rs.get("beat", "walk_in"))
            beat = _LEGACY_BEATS.get(beat, beat)
            cfg = beat_table.get(beat, beat_table["walk_in"])
            speaker = str(rs.get("speaker", "brick")).lower()
            if beat in customer_only_beats:
                speaker = "customer"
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

            # Sparse real-TV chyrons: Shot 1 item+ask, first appearance of each person (name+title only),
            # expert appraisal value, and final exit outcome. All other cuts stay clean full-frame video.
            chyron_title = ""
            chyron_subtitle = ""
            chyron_badge = ""
            if idx == 1 or beat == "walk_in":
                chyron_title = item_name.upper()
                chyron_subtitle = f"{customer_name.upper()} • {customer_occ.upper()}"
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
                    frames=default_frames,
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
        options = dict(payload, response_format={"type": "json_object"})
        if self.settings.llm_model == "spark":
            options["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            options["reasoning_effort"] = "low"
        while True:
            resp = requests.post(f"{self.settings.llm_url}/chat/completions", headers=headers, json=options, timeout=timeout)
            if resp.status_code == 400:
                unsupported = next((key for key in ("chat_template_kwargs", "reasoning_effort", "response_format")
                                    if key in options and key in resp.text), None)
                if unsupported:
                    del options[unsupported]
                    continue
            resp.raise_for_status()
            break
        body = resp.json()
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

    def _polish_dialogue(self, raw: dict[str, Any], *, headers: dict[str, str], history: str = "") -> dict[str, Any]:
        """Pass-2 Script Doctor: rewrite stiff/corny/illogical AI dialogue into real human Pawn Stars conversation."""
        shots = raw.get("shots") or []
        if not shots:
            return raw

        item_name = str(raw.get("item_name") or "").strip()
        ask = int(raw.get("asking_price") or 0)
        appraised = int(raw.get("appraised_value") or 0)
        offer = int(raw.get("final_offer") or 0)
        closed = bool(raw.get("deal_closed", False))
        customer = str(raw.get("customer_name") or "Customer").strip()
        close, ending = _negotiation_lines(shots, self.bible["cast"])
        lines_in = [
            {
                "index": int(s.get("index", i + 1)),
                "beat": str(s.get("beat", "")),
                "speaker": str(s.get("speaker", "")),
                "dialogue": str(s.get("dialogue", "")),
            }
            for i, s in enumerate(shots)
        ]

        doctor_sys = (
            "You are the veteran showrunner & dialogue editor for Pawn Stars on History Channel. "
            "Your job is to fix awkward, robotic, cheesy, or illogical AI-written reality TV lines so they sound "
            "100% like real everyday Americans talking casually at a Las Vegas pawn shop.\n\n"
            "STRICT RULES:\n"
            "1. Kill ANY logical nonsense (e.g., someone saying 'rode on a belt buckle', a 'battery cover' on a silver coin, "
            "or an exit line that contradicts whether they sold or kept the item).\n"
            "2. Kill ANY choppy staccato movie-trailer fragments ('Chipped housing. Cash, right there. Deal?') and ANY "
            "corny cartoon exclamations ('Whoa, that thing is blinding! I could drive a car!').\n"
            "3. Write natural, relaxed spoken American English with real contractions and real show cadence:\n"
            "   - Brick (the bald boss): sharp, pragmatic, dry Vegas humor, talks about shop overhead and resale margin.\n"
            "   - Chumbo (floor associate): laid-back, genuinely funny deadpan goofiness, never cartoon-stupid.\n"
            "   - Pops (the Old Man / founder): gruff, blunt, dry one-liners, zero patience for nonsense.\n"
            "   - Hoss (corey, shop manager): matter-of-fact, experienced at sizing up a deal.\n"
            "   - Customers & Experts: sound like real normal people, NOT actors reading ad copy.\n"
            "   - Use our show's names (Brick, Hoss, Chumbo, Pops, Gold & Aluminum Pawn) when addressing people.\n"
            f"4. Keep exact price facts consistent (asking=${ask:,}, appraised=${appraised:,}, final_offer=${offer:,}, deal_closed={closed}).\n"
            "5. Vary line length, usually 8–20 spoken words and never over 24 including prices. Keep short replies short. Drop routine acknowledgments.\n"
            'Return ONLY a JSON object: {"shots": [{"index": 1, "dialogue": "..."}, ...]}.'
        )

        doctor_user = (
            f"Episode: {raw.get('title', '')}\n"
            f"Item: {item_name}\n"
            f"Customer: {customer} ({raw.get('customer_occupation', '')})\n"
            f"Visiting appraiser: {raw.get('expert_name') or 'none'}\n"
            f"Outcome: ask=${ask:,}, value=${appraised:,}, offer=${offer:,}, deal_closed={closed}\n\n"
            f"Negotiation shot numbers: {[i+1 for i in ending]}. Final shop offer: shot {close+1}. "
            f"{_PRICE_FORMAT}\n"
            f"Draft dialogue to rewrite naturally:\n{json.dumps(lines_in, indent=2)}"
        )

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": doctor_sys},
                {"role": "user", "content": doctor_user + "\n" + history},
            ],
            "temperature": 0.55,
            "max_tokens": 3200,
        }
        try:
            polished = self._request_json(payload, headers, timeout=120)
            by_idx = {int(item["index"]): str(item["dialogue"]).strip().strip('"') for item in (polished.get("shots") or []) if item.get("dialogue")}
            if by_idx:
                for i, s in enumerate(shots):
                    s_idx = int(s.get("index", i + 1))
                    if by_idx.get(s_idx):
                        s["dialogue"] = by_idx[s_idx]
        except (requests.RequestException, ValueError, KeyError, TypeError, OverflowError) as exc:
            log.warning("Keeping original dialogue after polish failure: %s", exc)
        return raw

    def _reconcile_prices(self, raw: dict, headers: dict) -> None:
        close, ending = _negotiation_lines(raw["shots"], self.bible["cast"])
        instructions = (
            "Edit only the supplied negotiation lines. Keep each speaker, the deal outcome, the item and the "
            "natural wording. The customer sells or borrows; shop staff buy or lend. Keep each side’s point of view. Keep loan terms when applicable. For a zero offer write a natural refusal. "
            "Return JSON with lines as an array of dialogue strings in exactly the supplied order. " + _PRICE_FORMAT
        )
        original = {i: {k: raw["shots"][i][k] for k in ("speaker", "beat", "dialogue")} for i in ending}
        context = {"item": raw["item_name"], "asking": raw["asking_price"], "value": raw["appraised_value"],
                   "offer": raw["final_offer"], "accepted": raw["deal_closed"], "final_shop_line": ending.index(close),
                   "reminder": "Lower or remove any earlier bid above the final offer, including echoes."}
        for _ in range(2):
            try:
                _bind_prices(raw, self.bible["cast"])
                return
            except ValueError as exc:
                context["correction"] = str(exc)
                context["ending"] = [{k: raw["shots"][i][k] for k in ("speaker", "beat", "dialogue")} for i in ending]
            answer = self._request_json({"model": self.settings.llm_model, "temperature": 0.2, "max_tokens": 2000,
                                         "messages": [{"role": "system", "content": instructions},
                                                      {"role": "user", "content": json.dumps(context)}]}, headers, 65)
            lines = answer.get("lines")
            if isinstance(lines, list) and len(lines) == len(ending) and all(isinstance(v, str) and v.strip() for v in lines):
                for idx, line in zip(ending, lines):
                    raw["shots"][idx]["dialogue"] = line.strip()
        # Keep good lines. For a stubborn mistagged number, ask for the rationale without
        # the figure and insert the recorded final offer ourselves on the closing shot.
        offer = int(raw["final_offer"])
        bad = [i for i in ending if not _valid_price_line(raw["shots"][i]["dialogue"], i == close, offer)]
        if bad:
            request = {"item": raw["item_name"], "accepted": raw["deal_closed"],
                       "lines": [original[i] for i in bad]}
            neutral = self._request_json({
                "model": self.settings.llm_model, "temperature": 0.2, "max_tokens": 1300,
                "messages": [{"role": "system", "content":
                              'Rewrite EACH line keeping its meaning, tone and item details while OMITTING all numbers, '
                              'prices, currency, placeholders, and brackets. Use "that" for a price if needed. '
                              'Example: "Two-fifty is light for a working amp" becomes "That feels light for a working amp." '
                              'Return {"lines":["one revised sentence per original line"]} in original order.'},
                             {"role": "user", "content": json.dumps(request)}]}, headers, 65)
            lines = neutral.get("lines")
            if not isinstance(lines, list) or len(lines) != len(bad):
                raise ValueError("Incomplete negotiation revisions")
            for i, line in zip(bad, lines):
                if not isinstance(line, str) or not line.strip() or "[" in line or not _valid_price_line(line, False, offer):
                    raise ValueError("The revised negotiation still contains an unbound amount")
                if i == close and offer > 0:
                    line = line.rstrip(" .") + ". I can do [OFFER]."
                raw["shots"][i]["dialogue"] = line
        _bind_prices(raw, self.bible["cast"])

    def _fit_dialogue(self, raw: dict, headers: dict) -> None:
        """Shorten only over-budget takes after expanding all price placeholders."""
        for _ in range(2):
            long = [shot for shot in raw["shots"] if spoken_words(shot["dialogue"]) > MAX_SPOKEN_WORDS]
            if not long:
                return
            reply = self._request_json({
                "model": self.settings.llm_model, "temperature": 0.25, "max_tokens": 1800,
                "messages": [{"role": "system", "content":
                              'Shorten each line to about 12 spoken words. Preserve all numbers exactly, '
                              'the speaker, intent, and any acceptance or refusal. No placeholders. '
                              'Return {"lines":["one shortened line per input, in order"]}.'},
                             {"role": "user", "content": json.dumps([s["dialogue"] for s in long])}],
            }, headers, 80)
            lines = reply.get("lines")
            if not isinstance(lines, list) or len(lines) != len(long):
                continue
            for shot, text in zip(long, lines):
                if (isinstance(text, str) and 1 <= spoken_words(text) <= MAX_SPOKEN_WORDS
                        and "[" not in text and NUMBER.findall(text) == NUMBER.findall(shot["dialogue"])):
                    shot["dialogue"] = text.strip()
        if any(spoken_words(s["dialogue"]) > MAX_SPOKEN_WORDS for s in raw["shots"]):
            raise ValueError("Shorten long lines, especially dates and prices, to fit 24 spoken words")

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
        comedy_angle = _choose_comedy_angle(recent_scripts or []) if comedic else ""
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        # Only show the writer the guest roster after the item is fixed. Most visits use a one-off.
        consider_returning_guest = (
            archetype["uses_expert"] and bool(self.bible.get("returning_experts")) and random.random() < 0.35
        )
        pitched_item = ""
        if consider_returning_guest and not requested_item:
            pitch_direction = (
                "Pick something real that could lead to a bizarre but believable conversation. "
                if comedic else ""
            )
            pitch = (
                f"Choose one specific item a customer might bring to a Las Vegas pawn shop. "
                f"Draw inspiration from {random.choice(ITEM_CATEGORIES)}. Mix everyday finds and rarities. "
                f"{pitch_direction}"
                f"Recent items to avoid duplicating: {json.dumps((recent_items or [])[:40])}. "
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
                if isinstance(idea.get("item_name"), str):
                    pitched_item = idea["item_name"].strip()
            except (requests.RequestException, ValueError, OverflowError) as exc:
                log.info("Item pitch unavailable, continuing with a one-off specialist: %s", exc)

        guest_matches = {}
        if consider_returning_guest and (pitched_item or requested_item):
            guest_matches = self._guest_fit(pitched_item or requested_item, self.bible["returning_experts"], headers)

        user_prompt = self._build_user_prompt(
            archetype=archetype,
            recent_items=recent_items or [],
            ledger_items=ledger_items or [],
            requested_item=requested_item,
            requested_price=requested_price,
            submitted_by=submitted_by,
            notes=notes,
            pitched_item=pitched_item,
            guest_matches=guest_matches,
        )
        history = recent_patterns(recent_scripts or [])
        if comedic:
            # Both the draft and the dialogue editor see the same direction.
            history += (
                "\nPlay this deal as deadpan comedy. Let one part of the story get genuinely wild. "
                f"Try this if it fits. {_COMEDY_ANGLES[comedy_angle]} "
                "Find the version that fits this particular item. Plant a specific detail in the spoken dialogue, "
                "then let a later question or revelation make it even stranger. Keep the setup and payoff when editing. "
                "Everyone takes the transaction seriously. Let the shop worry about authenticity, resale and margin. "
                "Keep the item, prices, casting and outcome intact. Skip canned jokes, winks and supernatural explanations."
            )
        if history:
            user_prompt += "\n" + history

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.82,
            "max_tokens": 5500,
        }

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                req_payload = dict(payload, temperature=0.82 if attempt == 0 else 0.55)
                raw = self._request_json(req_payload, headers, timeout=180)
                if len(raw.get("shots") or []) < 4:
                    raise ValueError(f"Expected >=4 shots, got {len(raw.get('shots') or [])}")
                if pitched_item and str(raw.get("item_name", "")).strip().casefold() != pitched_item.casefold():
                    raise ValueError(f"Keep the selected item_name exactly as written: {pitched_item!r}")
                # Snap non-viewer prices to realistic cash denominations (never $351!)
                if not (requested_price and int(requested_price) > 0) and raw.get("asking_price"):
                    raw["asking_price"] = _round_pawn_price(float(raw["asking_price"]))
                if raw.get("appraised_value"):
                    raw["appraised_value"] = _round_pawn_price(float(raw["appraised_value"]))
                if raw.get("final_offer"):
                    raw["final_offer"] = _round_pawn_price(float(raw["final_offer"]))
                guest = str(raw.get("expert_name", "")).strip()
                roster = self.bible.get("returning_experts", {})
                if guest.casefold() in {name.casefold() for name in roster}:
                    appraisal = " ".join(shot.get("dialogue", "") for shot in raw["shots"]
                                         if shot.get("speaker") == "expert" or shot.get("beat") == "call_buddy")
                    if guest not in guest_matches or not self._guest_fit(raw["item_name"], {guest: roster[guest]}, headers, appraisal):
                        raise ValueError("Use a one-off specialist who works directly with this kind of item.")
                if any(shot.get("speaker") not in {*self.bible["cast"], "expert", "customer"} for shot in raw["shots"]):
                    raise ValueError("Use actual cast keys for staff speakers.")
                if requested_price and int(requested_price) > 0:
                    raw["asking_price"] = int(requested_price)
                raw.setdefault("appraised_value", 0)
                if not isinstance(raw.get("deal_closed"), bool):
                    raise ValueError("deal_closed must be a JSON boolean")
                ask, offer = int(raw["asking_price"]), int(raw["final_offer"])
                if ask <= 0 or not 0 <= offer <= ask or (raw["deal_closed"] and not offer):
                    raise ValueError("The final offer must be between zero and the ask, positive if accepted")
                for i, shot in enumerate(raw["shots"], start=1):
                    shot["index"] = i
                raw = self._polish_dialogue(raw, headers=headers, history=history)
                self._reconcile_prices(raw, headers)
                self._fit_dialogue(raw, headers)
                script = self._hydrate_episode(raw, submitted_by=submitted_by, requested_price=requested_price,
                                               comedy_angle=comedy_angle)
                call = next((i for i, shot in enumerate(script.shots) if
                             shot.beat == "call_buddy" and shot.speaker in self.bible["cast"]), None)
                if archetype["uses_expert"]:
                    if call is None or not any(s.speaker == "expert" for s in script.shots[call + 1:]):
                        raise ValueError("Include a call_buddy shot from the shop and let the expert speak afterward.")
                elif call is not None or any(s.speaker == "expert" for s in script.shots):
                    raise ValueError("Let the shop handle this deal themselves.")
                return script
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, OverflowError):
                    payload["max_tokens"] = min(12288, payload["max_tokens"] + 3072)
                elif isinstance(exc, ValueError):
                    payload["messages"][-1] = {"role": "user", "content": f"{user_prompt}\nRevision needed: {exc}"}
                log.warning("Script attempt %d/3 failed: %s", attempt + 1, exc)
        if not allow_fallback and last_exc is not None:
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
        if comedy_angle:
            # Keep the offline script's price-bearing negotiation intact.
            setup, payoff = _FALLBACK_ASIDES[comedy_angle]
            raw["shots"][1]["dialogue"] = setup
            raw["shots"][-1]["dialogue"] = payoff
        return self._hydrate_episode(raw, submitted_by=submitted_by, comedy_angle=comedy_angle)
