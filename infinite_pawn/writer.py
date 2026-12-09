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

CRITICAL DIALOGUE & TIMING RULE FOR REALISTIC TELEVISION:
- Write 100% NATURAL, RELAXED, CONVERSATIONAL AMERICAN ENGLISH — like real human beings talking casually across a Las Vegas pawn counter on History Channel.
- Use natural contractions and real show rhythm ("Look, it's really cool, I'd love to have it in the shop, but I gotta make a profit on it. Best I can do is 350 bucks.").
- STRICTLY FORBIDDEN:
  * Never write choppy staccato fragments ("Chipped housing. Cash, right there. Deal?" or "It ran. Original bulbs.").
  * Never write cheesy cartoon exclamations or nonsensical non-sequiturs ("Whoa, that thing is blinding! I could drive a car!").
  * Never write awkward oddball dollar amounts like $351 or $970 — real pawn shops always negotiate in clean round numbers ($50, $150, $350, $500, $750, $1,200, $2,500).
- Every shot's `dialogue` should be **14 to 24 words** (1 or 2 smooth, natural spoken sentences that actually react to what the previous speaker just said, fitting comfortably in 5 to 7 seconds).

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
        "description": "FULL FEATURE EXPERT APPRAISAL DEAL (9-10 shots, ~78s). Brick isn't 100% sure on authenticity or market value, calls in a niche expert, hears the history & appraisal, then haggles hard.",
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
        "description": "FULL 2.5-MINUTE FEATURE EXPERT DEAL (18 shots, ~2m20s). Full walk-in, backstory, banter, expert authentication + valuation, and genuine 3-round counter haggling with confessionals.",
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
        raise ValueError(f"LLM output did not contain a JSON object: {cleaned[:300]}")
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
        pool = all_archs
    else:
        pool = EPISODE_ARCHETYPES_FULL
    weights = [a["weight"] for a in pool]
    return random.choices(pool, weights=weights, k=1)[0]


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
        customer_demo = random.choice(CUSTOMER_DEMOGRAPHICS)
        expert_arch = random.choice(self.bible.get("expert_archetypes", ["eccentric museum curator"]))
        recent_block = "\n".join(f"- {name}" for name in recent_items[:25]) or "(none yet)"
        ledger_block = "\n".join(f"- {name}" for name in ledger_items[:8]) or "(shelf is empty)"

        is_instant_pass = archetype["id"] == "instant_fake_pass"
        is_pawn_loan = archetype["id"].startswith("pawn_loan") or ((not is_instant_pass) and random.random() < 0.12)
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
                sample_appraised = _round_pawn_price(sample_ask * random.uniform(1.15, 1.8))
            else:
                sample_appraised = _round_pawn_price(sample_ask * random.uniform(0.5, 0.95))
            sample_offer = _round_pawn_price(sample_appraised * random.uniform(0.35, 0.6))
            loan_note = " The customer is asking for a short-term PAWN LOAN rather than selling outright." if is_pawn_loan else ""
            outcome_hint = (
                f"GENUINE RARE FIND: The item IS authentic and historically fascinating (real value around ${_format_money(sample_appraised)[1:]}).{loan_note} "
                f"Brick negotiates realistically for shop margin around ${_format_money(sample_offer)[1:]}. "
                + ("The deal CLOSES after tough haggling." if deal_closes else "The customer WALKS OUT holding firm on their price.")
            )
        else:
            sample_ask = forced_ask or random.choice([900, 2500, 8000, 19000, 42000])
            sample_appraised = min(sample_ask, random.choice([50, 100, 150, 250, 450]))
            sample_offer = _round_pawn_price(sample_appraised * random.uniform(0.3, 0.55))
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

        # Dynamically vary beat count on longer archetypes so episodes naturally span 4 to 10 shots (~30s to ~85s)!
        raw_beats = list(archetype["beats"])
        optional_drops = {"customer_confessional", "brick_confessional", "haggle_open"}
        if len(raw_beats) >= 8 and random.random() < 0.45:
            droppable = [i for i, (b, _, _) in enumerate(raw_beats) if b in optional_drops]
            if droppable:
                raw_beats.pop(random.choice(droppable))

        shots_schema = []
        for idx, (beat, default_speaker, guidance) in enumerate(raw_beats, start=1):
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
  "customer_name": "Distinct everyday first name matching the customer demographic below",
  "customer_occupation": "Realistic 2-4 word occupation matching the customer demographic",
  "customer_visual_prompt": "Photorealistic candid reality-TV portrait matching this distinct customer vibe: {customer_demo}",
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
            "expert_inspect": {
                "set_name": "counter_wide",
                "cast_refs": ["expert"],
                "include_item": True,
                "chyron_title": (expert_name or "SPECIALIST APPRAISER").upper(),
                "chyron_subtitle": (expert_cred or "INDEPENDENT HISTORIAN").upper()[:62],
                "chyron_badge": "EXPERT REVIEW",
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
            "customer_story": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": f"ASKING {_format_money(asking)}",
                "chyron_badge": "BACKSTORY",
                "sting_before": "",
            },
            "customer_react_confessional": {
                "set_name": "confessional",
                "cast_refs": ["customer"],
                "include_item": False,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": customer_occ.upper()[:62],
                "chyron_badge": "",
                "sting_before": "",
            },
            "chumbo_banter": {
                "set_name": "counter_wide",
                "cast_refs": ["chumbo", "brick"],
                "include_item": True,
                "chyron_title": cast["chumbo"]["name"].upper(),
                "chyron_subtitle": cast["chumbo"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "",
            },
            "chumbo_confessional_2": {
                "set_name": "confessional",
                "cast_refs": ["chumbo"],
                "include_item": False,
                "chyron_title": cast["chumbo"]["name"].upper(),
                "chyron_subtitle": cast["chumbo"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "",
            },
            "expert_history": {
                "set_name": "counter_wide",
                "cast_refs": ["expert"],
                "include_item": True,
                "chyron_title": (expert_name or "SPECIALIST APPRAISER").upper(),
                "chyron_subtitle": (expert_cred or "INDEPENDENT HISTORIAN").upper()[:62],
                "chyron_badge": "HISTORY",
                "sting_before": "",
            },
            "live_demo_react": {
                "set_name": "counter_wide",
                "cast_refs": ["brick", "chumbo"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": "TEST VERDICT",
                "chyron_badge": "",
                "sting_before": "",
            },
            "brick_confessional_2": {
                "set_name": "confessional",
                "cast_refs": ["brick"],
                "include_item": False,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": cast["brick"]["chyron_title"],
                "chyron_badge": "",
                "sting_before": "",
            },
            "brick_pushback": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": f"ASKING {_format_money(asking)}",
                "chyron_badge": "HAGGLING",
                "sting_before": "",
            },
            "brick_pushback_2": {
                "set_name": "counter_wide",
                "cast_refs": ["brick"],
                "include_item": True,
                "chyron_title": cast["brick"]["name"].upper(),
                "chyron_subtitle": f"ASKING {_format_money(asking)}",
                "chyron_badge": "COUNTER-OFFER",
                "sting_before": "",
            },
            "customer_counter_2": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": "MEETING IN THE MIDDLE?",
                "chyron_badge": "COUNTER-OFFER",
                "sting_before": "",
            },
            "customer_final": {
                "set_name": "counter_wide",
                "cast_refs": ["customer"],
                "include_item": True,
                "chyron_title": customer_name.upper(),
                "chyron_subtitle": "DECISION TIME",
                "chyron_badge": "DEAL!" if deal_closed else "NO DEAL",
                "sting_before": "",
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

    def _polish_dialogue(self, raw: dict[str, Any], *, headers: dict[str, str]) -> dict[str, Any]:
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
            "   - Customers & Experts: sound like real normal people, NOT actors reading ad copy.\n"
            "   - ALWAYS use our show's parody names (Brick, Chumbo, Pops, Gold & Aluminum Pawn) in dialogue — never slip in real-life names like Rick or Chumlee.\n"
            f"4. Keep exact price facts consistent (asking=${ask:,}, appraised=${appraised:,}, final_offer=${offer:,}, deal_closed={closed}).\n"
            "5. Keep each line to 14-24 natural spoken words (1 or 2 smooth sentences) so it speaks cleanly in 5-7 seconds.\n"
            'Return ONLY a JSON object: {"shots": [{"index": 1, "dialogue": "..."}, ...]}.'
        )

        doctor_user = (
            f"Episode: {raw.get('title', '')}\n"
            f"Item: {item_name}\n"
            f"Customer: {customer} ({raw.get('customer_occupation', '')})\n"
            f"Outcome: ask=${ask:,}, value=${appraised:,}, offer=${offer:,}, deal_closed={closed}\n\n"
            f"Draft dialogue to rewrite naturally:\n{json.dumps(lines_in, indent=2)}"
        )

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": doctor_sys},
                {"role": "user", "content": doctor_user},
            ],
            "temperature": 0.55,
            "max_tokens": 3200,
            "reasoning_effort": "low",
        }
        try:
            resp = requests.post(
                f"{self.settings.llm_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            )
            if resp.status_code == 400 and "reasoning_effort" in resp.text:
                payload.pop("reasoning_effort", None)
                resp = requests.post(
                    f"{self.settings.llm_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=120,
                )
            resp.raise_for_status()
            polished = _extract_json(resp.json()["choices"][0]["message"].get("content") or "")
            by_idx = {int(item["index"]): str(item["dialogue"]).strip().strip('"') for item in (polished.get("shots") or []) if item.get("dialogue")}
            if by_idx:
                for i, s in enumerate(shots):
                    s_idx = int(s.get("index", i + 1))
                    if s_idx in by_idx and len(by_idx[s_idx].split()) >= 5:
                        s["dialogue"] = by_idx[s_idx]
        except Exception:
            pass
        return raw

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
        archetype = _choose_archetype(archetype_id, episode_length=self.settings.episode_length)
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
            "temperature": 0.82,
            "max_tokens": 5500,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low",
        }

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                req_payload = dict(payload, temperature=0.82 if attempt == 0 else 0.6)
                resp = requests.post(
                    f"{self.settings.llm_url}/chat/completions",
                    headers=headers,
                    json=req_payload,
                    timeout=180,
                )
                if resp.status_code == 400 and ("reasoning_effort" in resp.text or "response_format" in resp.text):
                    req_payload.pop("reasoning_effort", None)
                    req_payload.pop("response_format", None)
                    resp = requests.post(
                        f"{self.settings.llm_url}/chat/completions",
                        headers=headers,
                        json=req_payload,
                        timeout=180,
                    )
                resp.raise_for_status()
                body = resp.json()
                message = body["choices"][0]["message"]
                content = message.get("content") or ""
                raw = _extract_json(content)
                if len(raw.get("shots") or []) < 4:
                    raise ValueError(f"Expected >=4 shots, got {len(raw.get('shots') or [])}")
                # Snap non-viewer prices to realistic cash denominations (never $351!)
                if not (requested_price and int(requested_price) > 0) and raw.get("asking_price"):
                    raw["asking_price"] = _round_pawn_price(float(raw["asking_price"]))
                if raw.get("appraised_value"):
                    raw["appraised_value"] = _round_pawn_price(float(raw["appraised_value"]))
                if raw.get("final_offer"):
                    raw["final_offer"] = _round_pawn_price(float(raw["final_offer"]))
                raw = self._polish_dialogue(raw, headers=headers)
                return self._hydrate_episode(raw, submitted_by=submitted_by, requested_price=requested_price)
            except Exception as exc:
                last_exc = exc
        if not allow_fallback and last_exc is not None:
            raise last_exc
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
