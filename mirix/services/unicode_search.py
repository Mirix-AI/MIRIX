"""Small Unicode matching primitives shared by graph and keyword retrieval."""

from __future__ import annotations

import re
from collections.abc import Iterator
from unicodedata import normalize

# Include compatibility ideographs and the supplementary Han planes.
HAN = "[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
_HAN_RE = re.compile(HAN)
_WORD_RE = re.compile(r"[^\W_]+")
_UNITS = re.compile(rf"{HAN}|(?:(?!{HAN})[^\W_])+|[^\w\s]|_")
_QUOTED_NAMES = re.compile(r'"([^"\n]{2,80})"|“([^“”\n]{2,80})”|「([^「」\n]{2,80})」|『([^『』\n]{2,80})』')


def normalized_text(value: str) -> str:
    return " ".join(normalize("NFC", (value or "").lower()).split())


def has_han(value: str) -> bool:
    return bool(_HAN_RE.search(value or ""))


def has_unicode_letters(value: str) -> bool:
    return any(ch.isalpha() and not ch.isascii() for ch in value or "")


def word_tokens(value: str, *, han_unigrams: bool = False) -> Iterator[str]:
    """Use Han-adjacent pairs, keeping other scripts and numbers in runs."""
    for word in _WORD_RE.findall(normalized_text(value)):
        if not has_han(word):
            yield word
            continue
        units = _UNITS.findall(word)
        if han_unigrams:
            yield from units
        else:
            for left, right in zip(units, units[1:]):
                yield left + right


def _requires_boundary(ch: str) -> bool:
    return ch.isalnum() and not has_han(ch)


def literal_spans(query: str, name: str) -> Iterator[tuple[int, int]]:
    """Find complete surface forms in already-normalized text.

    Han names can touch other Han text. A Latin or numeric endpoint must
    still end at a word boundary, including where it touches the other script.
    """
    if not name:
        return
    for match in re.finditer(re.escape(name), query):
        start, end = match.span()
        if start and _requires_boundary(name[0]) and _requires_boundary(query[start - 1]):
            continue
        if end < len(query) and _requires_boundary(name[-1]) and _requires_boundary(query[end]):
            continue
        yield start, end


def literal_span(query: str, name: str) -> tuple[int, int] | None:
    return next(literal_spans(query, name), None)


def unicode_query_spans(query: str, *, max_candidates: int = 1024) -> list[str]:
    """Literal spans for indexed lookups, with a budget for short names.

    Keep the input bounded and protect short windows so two characters
    later in a normal query can still seed retrieval.
    """
    query = normalized_text(query)[:384]
    candidates: dict[str, None] = {}
    for match in _QUOTED_NAMES.finditer(query):
        value = next(group for group in match.groups() if group is not None)
        if has_unicode_letters(value):
            candidates[value] = None
    units = [(m.group(), m.start(), m.end()) for m in _UNITS.finditer(query)]
    def add(start: int, width: int) -> None:
        section = units[start:start + width]
        if all(unit[0].isalnum() for unit in section):
            value = query[section[0][1]:section[-1][2]]
            if len(value) >= 2 and has_unicode_letters(value):
                candidates[value] = None

    # Two and three units fit across the whole bounded input. Reserve a
    # separate pass for them before spending the remaining budget on long names.
    for width in (1, 2, 3):
        for start in range(len(units) - width + 1):
            add(start, width)
            if len(candidates) >= max_candidates:
                return list(candidates)
    for start in range(len(units)):
        for width in range(4, min(24, len(units) - start) + 1):
            add(start, width)
            if len(candidates) >= max_candidates:
                return list(candidates)
    return list(candidates)
