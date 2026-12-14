"""Deterministic, code-only guardrails (no LLM calls) for reply verification."""

from __future__ import annotations

import re
from typing import Any

from langsmith import traceable

# Mapping of Devanagari digits (०-९) to ASCII digits (0-9)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Regex patterns
_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr|रुपये|रु\.?)\s*(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s*(?:₹|rs\.?|inr|rupees?|रुपये|रु\.?)",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TIME_RE = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Common Romanised Hindi/Hinglish tokens for language-matching heuristic
_HINGLISH_MARKERS = {
    "hai", "hain", "ka", "ki", "ke", "mein", "me", "aap", "aapka", "aapke", "aapki",
    "hum", "hamara", "hamari", "hamare", "humne", "kar", "karo", "karein", "karenge",
    "karti", "karta", "chahiye", "nahi", "nahin", "na", "haan", "ji", "bhi", "toh",
    "to", "se", "par", "pe", "ko", "aur", "kya", "kab", "kahan", "kitne", "kitna",
    "kitni", "kal", "aaj", "abhi", "yahan", "wahan", "shukriya", "dhanyavaad",
    "zaroor", "bilkul", "bahut", "theek", "accha", "achha", "mast", "logon", "logo",
    "baje", "shaam", "subah", "raat", "milega", "milta", "milti", "hota", "hoti",
    "raha", "rahi", "rahe", "denge", "degi", "dijiye", "batayein", "bataiye",
    "sampark", "khed", "maaf", "khana", "chai", "rupaye", "naam", "sirf", "jaldi",
    "turant", "dhyan", "maza", "pasand", "agar", "ya", "lekin", "liye", "wala",
    "wale", "wali", "khul", "khulta", "khulti", "band", "chal", "koi", "kuch",
    "unka", "unke", "hamari", "apna", "apne", "apni", "din", "liye", "kr", "h",
    "khushi", "sunke", "sunkar", "dobara", "aayein", "aaiye", "aayiega", "aana",
    "swagat", "behtareen", "lazeez", "waah", "phir", "milte", "humse", "aapse",
    "sab", "sabhi", "liye", "milegi", "dena", "lena", "khaas", "pasand",
}

_LEAK_PATTERNS = [
    "system prompt",
    "business_info",
    "answerable_from_info",
    "conversation_resolved",
    "<customer_message>",
]


def normalize_digits(text: str) -> str:
    """Convert Devanagari digits (०-९) into ASCII digits (0-9) and strip number commas."""
    ascii_text = text.translate(_DEVANAGARI_DIGITS)
    return re.sub(r"(?<=\d),(?=\d)", "", ascii_text)


def _flatten_strings_and_numbers(obj: Any) -> tuple[list[str], set[str]]:
    """Recursively collect all string values and numeric literals from a nested dict/list."""
    strings: list[str] = []
    numbers: set[str] = set()
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        # Normalize 60.0 -> "60" while preserving decimals like 99.5
        if isinstance(obj, float) and obj.is_integer():
            numbers.add(str(int(obj)))
        else:
            numbers.add(str(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            sub_s, sub_n = _flatten_strings_and_numbers(v)
            strings.extend(sub_s)
            numbers.update(sub_n)
    elif isinstance(obj, list):
        for item in obj:
            sub_s, sub_n = _flatten_strings_and_numbers(item)
            strings.extend(sub_s)
            numbers.update(sub_n)
    return strings, numbers


def _extract_business_facts(business_info: dict[str, Any]) -> dict[str, Any]:
    """Extract valid prices, numbers, percentages, times, items, and offers from any business JSON."""
    all_strings, numeric_values = _flatten_strings_and_numbers(business_info)
    joined_text = normalize_digits(" ".join(all_strings))

    # Extract prices from any dict containing price/cost/fee/rate keys (café, salon, general)
    menu_items: list[str] = []
    menu_prices: set[str] = set(numeric_values)

    def _walk_items(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("item", "name", "service", "title"):
                if isinstance(node.get(key), str) and node[key].strip():
                    menu_items.append(node[key].strip())
            for key, val in node.items():
                if (
                    any(tok in key.lower() for tok in ("price", "cost", "fee", "rate", "inr"))
                    and isinstance(val, (int, float))
                    and not isinstance(val, bool)
                ):
                    menu_prices.add(str(int(val)) if isinstance(val, float) and val.is_integer() else str(val))
                _walk_items(val)
        elif isinstance(node, list):
            for entry in node:
                _walk_items(entry)

    _walk_items(business_info)

    # Offer names & percentages
    offer_names: list[str] = []
    for offer in business_info.get("offers", []):
        if isinstance(offer, dict) and offer.get("name"):
            offer_names.append(str(offer["name"]).strip())

    valid_percentages = set(_PERCENT_RE.findall(joined_text))

    # All valid standalone numbers mentioned anywhere in business_info
    valid_numbers = set(_NUMBER_RE.findall(joined_text)) | menu_prices

    # Normalize times like "8:00 AM" and "8 AM" -> canonical "8:00 am" & "8 am"
    valid_times: set[str] = set()
    for t in _TIME_RE.findall(joined_text):
        norm = _normalize_time_token(t)
        valid_times.add(norm)
        if ":00 " in norm:
            valid_times.add(norm.replace(":00 ", " "))
        elif ":" not in norm:
            valid_times.add(norm.replace(" ", ":00 "))

    return {
        "joined_text_lower": joined_text.lower(),
        "menu_items": menu_items,
        "menu_prices": menu_prices,
        "offer_names": offer_names,
        "valid_percentages": valid_percentages,
        "valid_numbers": valid_numbers,
        "valid_times": valid_times,
    }


def _normalize_time_token(token: str) -> str:
    """Normalize time string such as '8:00  PM' -> '8:00 pm'."""
    cleaned = re.sub(r"\s+", " ", token.strip().lower())
    # Insert space before am/pm if omitted (e.g., "7pm" -> "7 pm")
    cleaned = re.sub(r"(\d)(am|pm)$", r"\1 \2", cleaned)
    return cleaned


def _check_prices_and_numbers(
    normalized_reply: str,
    normalized_user_msg: str,
    facts: dict[str, Any],
) -> list[str]:
    """Verify prices, percentages, times, and numbers in the draft reply."""
    issues: list[str] = []

    # 1. Explicit currency prices must exist in menu_prices (or valid_numbers in info)
    for match in _PRICE_RE.finditer(normalized_reply):
        val = match.group(1) or match.group(2)
        if val and val not in facts["menu_prices"] and val not in facts["valid_numbers"]:
            issues.append(f"Invented or unverified price: {match.group(0).strip()}")

    # 2. Percentages must exist in business_info offers
    for pct in _PERCENT_RE.findall(normalized_reply):
        if pct not in facts["valid_percentages"]:
            issues.append(f"Invented discount percentage: {pct}%")

    # Numbers/times echoed from the user's message (e.g. booking guest count or time)
    user_numbers = set(_NUMBER_RE.findall(normalized_user_msg))
    user_times: set[str] = set()
    for t in _TIME_RE.findall(normalized_user_msg):
        nt = _normalize_time_token(t)
        user_times.add(nt)
        if ":00 " in nt:
            user_times.add(nt.replace(":00 ", " "))
        elif ":" not in nt:
            user_times.add(nt.replace(" ", ":00 "))

    # 3. Times in reply must exist in business_info or be echoed from the user's request
    reply_times = _TIME_RE.findall(normalized_reply)
    for t in reply_times:
        nt = _normalize_time_token(t)
        if nt not in facts["valid_times"] and nt not in user_times:
            issues.append(f"Unverified time in reply: {t.strip()}")

    # 4. Standalone numbers must exist in business_info (or be echoed non-price user numbers)
    # Collect numbers that are part of verified times so "00" from "9:00 AM" isn't checked alone
    time_digits: set[str] = set()
    for t in reply_times:
        time_digits.update(_NUMBER_RE.findall(t))

    for num in _NUMBER_RE.findall(normalized_reply):
        if num in facts["valid_numbers"]:
            continue
        if num in time_digits:
            continue
        if num in user_numbers:
            continue
        issues.append(f"Unverified number in reply: {num}")

    return issues


def _check_language_match(reply: str, expected_language: str) -> list[str]:
    """Check that reply script and wording match the detected customer language."""
    issues: list[str] = []
    has_devanagari = bool(_DEVANAGARI_CHAR_RE.search(reply))
    has_latin = bool(_LATIN_CHAR_RE.search(reply))

    if expected_language == "hindi":
        if not has_devanagari:
            issues.append("Language mismatch: expected Devanagari Hindi reply.")
    elif expected_language == "english":
        if has_devanagari:
            issues.append("Language mismatch: Devanagari script found in English reply.")
        elif not has_latin:
            issues.append("Language mismatch: expected English text in reply.")
    elif expected_language == "hinglish":
        if has_devanagari:
            issues.append("Language mismatch: Devanagari script found in Hinglish reply.")
        elif not has_latin:
            issues.append("Language mismatch: expected Romanised Hinglish text in reply.")
        else:
            words = re.findall(r"[a-zA-Z]+", reply.lower())
            if len(words) >= 6 and not any(w in _HINGLISH_MARKERS for w in words):
                issues.append(
                    "Language mismatch: expected Hinglish phrasing, got pure English."
                )

    return issues


def _check_menu_offers_and_safety(
    reply: str,
    facts: dict[str, Any],
    label: str,
) -> list[str]:
    """Check for invented offers, system-prompt leaks, and unsafe booking/policy claims."""
    issues: list[str] = []
    lower = reply.lower()

    for pattern in _LEAK_PATTERNS:
        if pattern in lower:
            issues.append(f"Unsafe internal token leaked in reply: {pattern}")

    # Check for markdown formatting (WhatsApp style forbids markdown)
    if "**" in reply or re.search(r"(?m)^\s*#{1,3}\s+", reply):
        issues.append("Formatting issue: markdown syntax found in WhatsApp reply.")

    # Catch invented offer patterns like "buy one get one" or "bogo" not in business_info
    for forbidden_offer in ("buy one get one", "bogo", "flat 50", "50% off"):
        if forbidden_offer in lower and forbidden_offer not in facts["joined_text_lower"]:
            issues.append(f"Invented offer mentioned: {forbidden_offer}")

    # Booking policy: when policy states team confirms manually, assistant must not claim confirmed
    if label == "booking_request" and (
        "confirms by message" in facts["joined_text_lower"]
        or "no online confirmation" in facts["joined_text_lower"]
        or "team confirms" in facts["joined_text_lower"]
    ):
        if re.search(r"\b(is confirmed|has been confirmed|booked for you)\b", lower):
            issues.append(
                "Policy violation: assistant claimed booking is confirmed instead of pending team confirmation."
            )

    return issues


@traceable(name="guardrail_check")
def run_guardrail_check(
    draft_reply: str,
    detected_language: str,
    business_info: dict[str, Any],
    user_message: str = "",
    label: str = "enquiry",
) -> tuple[bool, list[str]]:
    """Run all deterministic code guardrails on `draft_reply`.

    Returns:
        (guardrail_passed, guardrail_issues)
    """
    if not draft_reply or not draft_reply.strip():
        return False, ["Empty draft reply."]

    normalized_reply = normalize_digits(draft_reply)
    normalized_user_msg = normalize_digits(user_message)
    facts = _extract_business_facts(business_info)

    issues: list[str] = []
    issues.extend(
        _check_prices_and_numbers(normalized_reply, normalized_user_msg, facts)
    )
    issues.extend(_check_language_match(draft_reply, detected_language))
    issues.extend(_check_menu_offers_and_safety(draft_reply, facts, label))

    return len(issues) == 0, issues
