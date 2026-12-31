"""The value of a knowledge vault entry in a search result, unless it is a secret.

Three signs, each enough: the agent that stored the entry called it sensitive
("high"); its type or caption names a secret; its value looks like one. The last
two do not trust the agent. An address, a price or an order number is no secret.
"""

from __future__ import annotations

import re

HIDDEN = "[secret, not shown]"
_LABEL = (
    r"pass(?:word|code|phrase|key)s?|pwd|pins?|puk|cvv2?|cvc|otp"
    r"|(?:api|access|secret|private|recovery|encryption|licen[cs]e|activation|auth|bearer|refresh|session)[ _-]?(?:keys?|tokens?|codes?)"
    r"|(?:security|door|gate|alarm|safe|entry|lock|one[ -]time|log-?in|verification)[ _-]?codes?"
)
_NAMES = re.compile(
    rf"\b(?:{_LABEL}|credentials?|secrets?|tokens?|iban|(?:credit|debit|bank)[ _-]?(?:card|account)(?: numbers?)?"
    r"|card numbers?|social security(?: numbers?)?|ssn|passport numbers?)\b",
    re.I,
)
_SAID = re.compile(
    rf"(\b(?:{_LABEL})\b[^\S\n]*(?:is|:|=|(?:for|of) [^\n:]{{1,40}}?(?: is|:))[^\S\n]*[“\"'`]?)(?!\[)([^\s“”\"'`,;]+)",
    re.I,
)
_VALUES = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^-]*(?:-----END [A-Z ]*PRIVATE KEY-----)?|\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}|\bxox[abprs]-[A-Za-z0-9-]{10,}|\bAKIA[0-9A-Z]{16}\b"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_.-]{10,}|\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"
    r"|(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"
)
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def _card(match: re.Match[str]) -> bool:
    """The check digit of payment cards; a long order number seldom passes."""
    digits = [int(c) for c in re.sub(r"\D", "", match.group())][::-1]
    return sum(digits[0::2] + [sum(divmod(2 * x, 10)) for x in digits[1::2]]) % 10 == 0


def _looks_secret(value: str) -> bool:
    return bool(_VALUES.search(value) or _SAID.search(value) or any(map(_card, _CARD.finditer(value))))


def is_secret(value: str, caption: str = "", entry_type: str = "", sensitivity: str = "") -> bool:
    return (
        (sensitivity or "").strip().lower() == "high"
        or bool(_NAMES.search(f"{entry_type} {caption}".replace("_", " ")))
        or _looks_secret(value or "")
    )


def with_value(caption: str, value: str, entry_type: str = "", sensitivity: str = "") -> str:
    """The caption of a vault entry with its value, or with a note that it is a secret."""
    if not value:
        return caption
    return f"{caption}: {HIDDEN if is_secret(value, caption, entry_type, sensitivity) else value}"
