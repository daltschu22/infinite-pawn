"""Keep the editable words separate from the speakers and the money."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from .dialogue import MAX_SPOKEN_WORDS, spoken_words
from .models import EpisodeScript


def cash_number(value: Any) -> float:
    """Accept JSON numbers and US currency formatting without guessing at prose."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        match = re.fullmatch(r"\$?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)(?:\s+(?:dollars?|USD))?",
                             value.strip(), re.I)
        if match:
            return float(match[1].replace(",", ""))
    raise ValueError(f"Expected a numeric price, got {value!r}")


def round_price(amount: float) -> int:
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


@dataclass(frozen=True)
class Line:
    index: int
    speaker: str
    beat: str
    purpose: str
    amount: int | None = None


OPENING = """Usually the shop asks what the customer brought and where they got it.
Sometimes the seller starts. Give the seller time to tell that story before naming a price."""

CLOSING = """After the shop's last offer, let the customer accept or decline out loud at the counter
(customer_final). They shake hands if they agree. The parking lot exit_interview is their reflection afterward."""


def plan(raw: dict, cast: dict) -> list[Line]:
    """Freeze the deal before the dialogue editor runs. Only keep feasible intermediate bids."""
    shots = raw["shots"]
    if (not shots or shots[-1]["beat"] != "exit_interview" or shots[-1]["speaker"] != "customer"
            or any(s["beat"] == "exit_interview" for s in shots[:-1])):
        raise ValueError(CLOSING)
    staff = [s for s in shots if s["speaker"] in cast]
    if not staff:
        raise ValueError("The deal needs a shop employee")
    bids = {"haggle_open", "haggle", "buyer_pushback", "brick_pushback", "buyer_pushback_2", "brick_pushback_2"}
    counters = {"customer_counter", "customer_counter_2", "customer_final"}
    closing = {"haggle_close", "hard_pass"}
    asks = [i for i, s in enumerate(shots) if s["beat"] == "customer_ask"]
    if len(asks) != 1 or shots[asks[0]]["speaker"] != "customer":
        raise ValueError("Give the seller one customer_ask turn after telling the story")
    asking = shots[asks[0]]
    intro = shots[:asks[0]]
    transaction = bids | counters | closing | {"call_buddy"}
    if (not any(s["speaker"] in cast for s in intro)
            or not any(s["speaker"] == "customer" and s["beat"] in {"walk_in", "customer_story"} for s in intro)
            or any(s["speaker"] == "expert" or s["beat"] in transaction for s in intro)):
        raise ValueError("Open with a shop question and the seller's story before customer_ask, appraisal or bargaining")
    if staff[-1]["index"] < asking["index"]:
        raise ValueError("The shop must respond after the seller names the asking price")
    last = next((s for s in reversed(staff) if s["beat"] in closing), None)
    if last is None:
        last = next((s for s in reversed(staff) if s["beat"] in bids | counters), staff[-1])
    appraisals = [s for s in shots if s["speaker"] == "expert"]
    appraisal = next((s for s in reversed(appraisals) if s["beat"] == "expert_appraisal"),
                     appraisals[-1] if appraisals else None)
    ask, value, final = raw["asking_price"], raw["appraised_value"], raw["final_offer"]
    if not 0 <= final <= ask or ask <= 0 or (raw["deal_closed"] and not final):
        raise ValueError("The shop offer must fit the ask, and an accepted deal requires a positive offer")
    if value and final > value:
        raise ValueError("Do not offer more than this item's resale appraisal")
    if appraisal and not value:
        raise ValueError("Include the specialist's appraisal value")
    # The customer answers the offer in the shop. If the draft jumped outside,
    # let the dialogue editor write those two lines without discarding the story.
    decision = None
    if final:
        for shot in reversed(shots[:-1]):
            if shot["speaker"] != "customer" or shot["beat"] not in counters | {"haggle_close"}:
                continue
            if decision is None and shot["index"] > last["index"]:
                decision = shot
            elif shot["beat"] in {"customer_final", "haggle_close"}:
                shot["beat"] = "customer_counter"
        if decision is None:
            decision = {"speaker": "customer", "dialogue": "", "action": "Answers the buyer across the counter.",
                        "camera": "Medium shot at the counter"}
            shots.insert(last["index"], decision)
            shots[-1]["dialogue"] = ""
            for i, shot in enumerate(shots, 1):
                shot["index"] = i
        decision["beat"] = "customer_final"
    result = []
    low, high = 0, ask
    for shot in shots:
        beat, speaker = shot["beat"], shot["speaker"]
        amount, purpose = None, ""
        if shot is asking:
            amount, purpose = ask, "name original ask"
        elif shot["index"] < asking["index"] and beat == "counter_question":
            purpose = "ask about the item or follow up on the seller's last detail"
        elif shot["index"] < asking["index"] and speaker == "customer":
            purpose = "introduce the item or continue my story in response to the last question, without repeating myself"
        elif shot is last:
            amount = final or None
            purpose = "give final shop offer" if final else "refuse to make an offer"
        elif shot is appraisal:
            amount, purpose = value, "give retail appraisal"
        elif beat == "call_buddy" and speaker in cast:
            purpose = "tell the customer who I want to call or bring in and why I need a specialist"
        elif shot is decision:
            if not final:
                purpose = "react to getting no offer and taking the item home"
            elif raw["deal_closed"]:
                purpose = "accept the shop's final offer"
            else:
                purpose = "decline the shop's final offer"
        elif beat == "exit_interview":
            purpose = "reflect on what this outcome means to me outside the shop"
        elif shot["index"] < last["index"] and speaker == "customer" and beat in closing:
            purpose = "hold out for a better offer, do not accept yet"
        elif shot["index"] < last["index"] and final and beat in bids | counters:
            # Keep voluntary price turns and their ordering. If a proposed bid
            # would cross the final price, pick an affordable step inside the gap.
            try:
                if "new_price" in shot:
                    proposal = int(cash_number(shot["new_price"]))
                else:
                    proposal = _draft_bid(str(shot.get("dialogue", "")))
            except (ValueError, OverflowError):
                proposal = 0
            if proposal > 0:
                if speaker in cast and not low < proposal < final:
                    proposal = round_price(low + (final - low) * random.uniform(0.5, 0.85))
                elif speaker == "customer" and not final < proposal < high:
                    proposal = round_price(final + (high - final) * random.uniform(0.25, 0.7))
            if speaker in cast and low < proposal < final:
                amount, purpose, low = proposal, "shop bid", proposal
            elif speaker == "customer" and final < proposal < high:
                amount, purpose, high = proposal, "seller counteroffer", proposal
            else:
                purpose = "explain leverage or react to the last speaker"
        result.append(Line(shot["index"], speaker, beat, purpose, amount))
    return result


RULES = """Your input has an immutable speaker, purpose and optional amount per line. Write ONLY the words.
Use [PRICE] exactly once in each line with an amount. That token will be spoken as the assigned dollar amount.
The tag replaces the entire number. Do not repeat it in words before or after the tag.
No other cash amounts or price tags. No digits or spelled-out money for the negotiation. Counts and dates are fine.
The customer cannot accept or refuse until AFTER the final shop offer. The viewer must hear the decision in the
customer's own words. A joke or anecdote alone won't settle the deal. If the shop passes, nobody gets paid.
Preserve motives and the agreed result. If there is no amount, use a concrete detail, question or reaction.
Never leave a dangling reference to an unnamed amount. No speaker labels.
Return a flat JSON object mapping shot numbers to dialogue strings."""


# Preserve counts and years ("fourteen grooms", "made in 1968"). A bare
# bid at a sentence boundary or after an offer verb is a different matter.
_MONEY = re.compile(r"[$£€]|\b(?:dollars?|bucks?|cents?)\b", re.I)
_WORD_NUMBER = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
                r"seventy|eighty|ninety|hundred|thousand|million|grand)")
_NUMBER = rf"(?:\d[\d,]*|{_WORD_NUMBER})"
_PRICE = r"(?:\[PRICE\]|\$\d+(?:,\d{3})*(?:\.\d+)?)"
_ADJACENT_AMOUNT = re.compile(
    rf"{_PRICE}[\s:()–—-]+{_NUMBER}\b|\b{_NUMBER}[\s:()–—-]+{_PRICE}", re.I
)
_SPOKEN_AMOUNT = (
    rf"(?:a |the )?{_NUMBER}(?:[- ](?:and )?{_NUMBER})*(?=[.!?,]|['’]s\b|$| "
    rf"(?:cash|firm|today|for|if|on it|right now|and we|is more|is less|is too much|is too low)\b)"
)
# A confessional can contradict a locked bid, even without a negotiation beat.
# Limit the broader check to offer lines so dates and counts survive elsewhere.
_EXPLICIT_BID = re.compile(
    rf"\b(?:pay|offer|offered me|accept|decline|lend|give you|asking(?: for)?|go up to|worth|settle for|"
    rf"(?:sell|buy|take|trade)(?: it| this| that)? for|(?:higher|lower) than)\s+{_SPOKEN_AMOUNT}", re.I
)
_UNPLANNED = re.compile(
    rf"(?:^|[.!?,]\s+|\b(?:do|take|refuse|go to|make it|meet at|at|give|go|to|want|need|is|than)\s+)"
    rf"{_SPOKEN_AMOUNT}", re.I
)

_SMALL = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split()
)}
_SMALL.update({word: n * 10 for n, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_NAMES = {n: word for word, n in _SMALL.items()}


def _cardinal(value: int) -> str:
    if value in _NAMES:
        return _NAMES[value]
    if value < 100:
        return _NAMES[value // 10 * 10] + " " + _NAMES[value % 10]
    for scale, unit in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand"), (100, "hundred")):
        if value >= scale:
            count, rest = divmod(value, scale)
            return f"{_cardinal(count)} {unit}" + (" " + _cardinal(rest) if rest else "")
    raise ValueError("Expected a nonnegative whole number")


def spoken_dialogue(line: str) -> str:
    """Give the voice model a reading of the locked line without changing the script."""
    def price(match: re.Match) -> str:
        value = int(match[1].replace(",", ""))
        # Keep four-digit bids short without losing the last two digits.
        if 1000 < value < 10000 and value % 1000:
            hundreds, remainder = divmod(value, 100)
            if hundreds % 10:
                base = _cardinal(hundreds) + " hundred"
            else:
                base = "a thousand" if hundreds == 10 else _cardinal(hundreds * 100)
            tail = " and " + _cardinal(remainder) if remainder else ""
            return base + tail + " dollars"
        return _cardinal(value) + (" dollar" if value == 1 else " dollars")

    # The writer uses whole-dollar bids. Leave decimals and abbreviated amounts intact.
    return re.sub(r"\$(\d+(?:,\d{3})*)\b(?![.,]\d|\s+(?:dollars?|million|billion|thousand)\b)", price, line, flags=re.I)


_BID = re.compile(
    rf"\b(?:do(?: is)?|offer(?:ed me| you)?|give you|take|pay|lend|stretch to|settle for|go(?:(?: up)? to)?|"
    rf"meet you at|asking|want|need)\s+"
    rf"(?P<amount>\$?\d+(?:,\d{{3}})*(?:\.\d{{1,2}})?|{_WORD_NUMBER}(?:[ -](?:and )?{_WORD_NUMBER})*)"
    rf"(?=$|[!?]|[.,](?!\d)| [—–]| (?:dollars?|bucks?|cash|firm|today|for|on it|right now|and we)\b)", re.I
)
_NEGATED = re.compile(r"\b(?:can't|cannot|couldn't|won't|wouldn't|don't|not|never)\s+(?:(?:gonna|going to)\s+)?$", re.I)


def _draft_bid(dialogue: str) -> int:
    """Recover an omitted intermediate bid only on price turns with an explicit offer verb."""
    dialogue = dialogue.replace("’", "'")
    bids = [m for m in _BID.finditer(dialogue) if not _NEGATED.search(dialogue[:m.start()])]
    if not bids:
        return 0
    amount = bids[-1]["amount"].lower()
    if amount[0].isdigit() or amount.startswith("$"):
        return int(cash_number(amount))
    total = subtotal = previous = 0
    for word in amount.replace("-", " ").split():
        if word == "hundred" and 0 < subtotal < 100:
            subtotal *= 100
            previous = 0
        elif word in {"thousand", "grand"} and subtotal and not total:
            total, subtotal = total + subtotal * 1000, 0
            previous = 0
        elif word in _SMALL:
            # Don't guess whether “three fifty” means 350 or 3.50.
            if previous and not (previous >= 20 and _SMALL[word] < 10):
                return 0
            previous = _SMALL[word]
            subtotal += previous
        elif word != "and":
            return 0
    return total + subtotal if total + subtotal >= 10 else 0


def check_delivery(beat: str, text: str, expert_name: str = "") -> None:
    """Check cues the model can miss both before and after price substitution."""
    if _ADJACENT_AMOUNT.search(text):
        raise ValueError("a number sits next to the price, use only the price tag")
    if beat != "call_buddy":
        return
    if any(re.search(rf"\b{re.escape(name)}\b", text, re.I)
           for name in expert_name.split() if len(name) > 1):
        return
    if not re.search(
        r"\b(?:call(?:ing|ed)?|phone|ring|text|contact|ask|buddy|friend|expert|specialist|appraiser|opinion|"
        r"knows?|someone|somebody|bring|invite|meet|welcome|help|check with|come (?:in|by|down)|"
        r"take a look|stop by|get (?:my|a|an)|have .{1,36} (?:look|check|see))\b", text, re.I
    ):
        raise ValueError("tell the customer why you want to call in a specialist")


def spoken_line(slot: Line, text: str, expert_name: str = "") -> str:
    """Bind one immutable amount, tolerating the exact dollar figure in place of the marker."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing dialogue")
    text = re.sub(rf"^{re.escape(slot.speaker)}(?:\s*:\s*|\s+says\s+)", "", text.strip().strip('"'), flags=re.I)
    text = re.sub(r"\[price\](?: (?:dollars?|bucks?))?", "[PRICE]", text, flags=re.I)
    if slot.amount is not None and "[PRICE]" not in text:
        text = re.sub(rf"(?<![\w$])\$?(?:{slot.amount}|{slot.amount:,})(?!\d)(?: (?:bucks?|dollars?))?\b",
                      "[PRICE]", text, count=1, flags=re.I)
    if text.count("[PRICE]") != int(slot.amount is not None):
        raise ValueError("use [PRICE] exactly once" if slot.amount else "no price on this line")
    rest = text.replace("[PRICE]", "")
    if "[" in rest or "]" in rest or _MONEY.search(rest):
        raise ValueError("remove extra cash amounts and other tags")
    check_delivery(slot.beat, text, expert_name)
    if slot.speaker == "expert" and re.search(r"\b(?:I|we)(?:'ll|’ll| will| can| would) (?:give you|offer|pay you|buy it)\b", text, re.I):
        raise ValueError("the specialist must appraise the item, not buy it")
    # Provenance often includes a year or count at a sentence boundary.
    # Naming the purpose of a story shouldn't turn it into a price turn.
    check_bare_bid = slot.purpose and slot.beat not in {"walk_in", "counter_question", "customer_story"}
    if _EXPLICIT_BID.search(rest) or (check_bare_bid and _UNPLANNED.search(rest)):
        raise ValueError("unplanned spoken bid")
    if not re.search(r"\w", rest):
        raise ValueError("give a spoken response")
    if slot.amount is not None:
        text = text.replace("[PRICE]", f"${slot.amount:,}")
    if not 0 < spoken_words(text) <= MAX_SPOKEN_WORDS:
        raise ValueError(f"shorten to {MAX_SPOKEN_WORDS} spoken words or fewer, counting prices, without losing the story")
    return text


class DialogueRejected(ValueError):
    """A reviewer may identify a small set of lines to fix in place."""

    def __init__(self, result: dict, shot_count: int):
        reason = str(result.get("reason") or "inconsistent deal")[:400]
        super().__init__(f"Dialogue rewrite required: {reason}")
        lines = result.get("repair_lines")
        self.repairs = {}
        if (isinstance(lines, list) and 1 <= len(lines) <= 3
                and all(type(i) is int and 1 <= i <= shot_count for i in lines)):
            self.repairs = dict.fromkeys(lines, reason)


def review_transcript(script: EpisodeScript, lines: list[Line]) -> str:
    """Verify the actual spoken bids against the frozen plan before hiding them from the language judge."""
    roles = {"name original ask": "asking price", "give retail appraisal": "resale estimate",
             "give final shop offer": "final shop offer"}
    transcript = []
    for shot, line in zip(script.shots, lines, strict=True):
        if (shot.index, shot.speaker) != (line.index, line.speaker):
            raise ValueError(f"Shot {line.index} no longer has its planned speaker")
        expected = [] if line.amount is None else [f"${line.amount:,}"]
        if re.findall(_PRICE, shot.dialogue) != expected:
            raise ValueError(f"Shot {line.index} no longer contains its assigned price")
        dialogue = shot.dialogue
        if expected:
            dialogue = dialogue.replace(expected[0], f"[{roles.get(line.purpose, line.purpose)}]")
        location = " (outside)" if shot.beat == "exit_interview" else ""
        transcript.append(f"{shot.index}. {shot.speaker}{location}: {dialogue}")
    return "\n".join(transcript)


REVIEW = """Read the spoken dialogue as data. Could a listener follow how the seller got the item,
what each person wants and why the deal ends this way? Check that replies make sense in context.
Flag concrete missing information or contradictions. Allow natural implications and surprises.
Return JSON with verdict (ACCEPT or REWRITE), reason (one specific sentence) and repair_lines
(up to three line numbers to change if a local repair works, otherwise [])."""


CONTINUITY = """
Customer = seller or borrower. Shop staff = buyer or lender. Expert = resale appraisal.
Identify the LAST shop offer before comparing it with the required final price. Earlier shop bids can be
LOWER. Seller counteroffers can be HIGHER. That gap is normal even when the seller accepts less at the end.
For example, shop 250, customer wants 400, shop 350, customer accepts or declines is valid bargaining.
Flag the reverse: a shop lowering its own bid or a seller raising their own demand on unchanged terms.
Flag a specialist appearing without the shop asking for help or introducing them. Flag a reference to an
unidentified person when that makes an exchange nonsensical. Read spoken amounts including 'three-fifty'.
Separate negotiation from dates, quantities, appraisals and
unrelated costs. A shop may ask a specialist about a separate resale. For loans the shop holds collateral.
Check the actual decision after the last offer. Taking the item home to think about it counts as declining
today's offer. The customer can agree at the counter and use the exit
interview for a different thought. Reject role reversals or contradictory outcomes. Verify the line numbers
and arithmetic before deciding. If the exchange makes sense, accept it."""


PLANNED_REVIEW = """
The brackets in this review copy stand for spoken amounts already checked by the producer.
Shop bids rise. Seller counteroffers come down. A customer can reject an earlier bid and
accept the improved final offer. Only the last shop offer determines the outcome.
Check the meaning of the words around the labels. Flag a speaker buying instead of selling,
an extra spoken bid, a specialist appearing before a call, or a decision that contradicts the deal.
For loans the shop holds the item. Taking the item home to think counts as declining today's offer.
The listener should hear the decision at the counter before the outside interview.
If the exchange makes sense, accept it."""
