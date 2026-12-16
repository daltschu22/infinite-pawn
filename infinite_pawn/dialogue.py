"""Shared speech budget and recent dialogue context for the episode writer."""

from collections import Counter
import re

# At the renderer's 3.25 words/second, a complete thought can use the
# existing ten-second Ref2VA window. Prices and dates count as spoken.
MAX_SPOKEN_WORDS = 31
NUMBER = re.compile(r"(?<!\w)\$?\d[\d,]*(?:\.\d+)?\b")


def _number_words(value: int) -> int:
    if value < 100:
        return 1 + int(value >= 20 and value % 10 != 0)
    for scale in (1_000_000_000, 1_000_000, 1_000, 100):
        if value >= scale:
            prefix, rest = divmod(value, scale)
            return _number_words(prefix) + 1 + (_number_words(rest) if rest else 0)


def spoken_words(text: str) -> int:
    """Approximate spoken length including prices, years and other numbers."""
    count = sum(bool(re.search(r"\w", token)) for token in NUMBER.sub(" ", text).split())
    for match in NUMBER.finditer(text):
        token = match[0].replace(",", "")
        integer, _, fraction = token.lstrip("$").partition(".")
        count += _number_words(int(integer)) + int(token.startswith("$"))
        if fraction:
            count += 1 + len(fraction)
    return count


def recent_patterns(scripts: list[dict]) -> str:
    if not scripts:
        return ""
    names, starts, buyers, prices = Counter(), Counter(), Counter(), Counter()
    for script in scripts:
        name = script.get("customer_name", "").split()
        if name:
            names[name[0]] += 1
        prices[script["asking_price"]] += 1
        shots = script["shots"]
        buyers.update(shot["speaker"] for shot in shots if shot["beat"] == "haggle_close")
        starts.update({" ".join(re.findall(r"[\w'’]+", shot["dialogue"].casefold())[:3]) for shot in shots})

    def frequent(counts: Counter) -> str:
        return ", ".join(f"{name} ({n})" for name, n in counts.most_common(6) if name and n > 1) or "none"

    return (
        f"Notes from the last {len(scripts)} deals. Repeated first names: {frequent(names)}. "
        f"Frequent line openings: {frequent(starts)}. Common asking prices: {frequent(prices)}. "
        f"Frequent closers: {frequent(buyers)}. Favor fresh names and phrasing. Let the item's "
        "details decide who handles it and how much haggling it needs. No required cameos."
    )
