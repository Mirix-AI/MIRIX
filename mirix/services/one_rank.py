"""One ranked list over all memory types.

A conversation retrieval returns one list per memory type and says nothing
about their order, so a caller with little room does not know what to leave
out. Here all records of a user stand in one order for a question:

1. **Words** — Okapi BM25 (k1 = 1.2, b = 0.75) over the text of every record,
   with English compound splitting and CJK bigram tokenization.
2. **Meaning** — cosine of the embeddings of the question and of that text.
3. **Fusion** — reciprocal rank, ``1 / (k + rank)`` summed with k = 60, as in
   the skill retrieval (:mod:`mirix.services.skill_retrieval`).
4. **Passages** — a long record is searched and shown in pieces of about 400
   characters, each with the title of the record, so that one long record does
   not take the room of ten short ones. A passage whose words almost all stand
   in one before it is left out.

Only passage vectors are kept (in a bounded in-memory LRU cache, and
optionally in PostgreSQL), not questions or retrieval results.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import select

from mirix.settings import settings
from mirix.utils import to_naive_utc

K1, B, K = 1.2, 0.75, 60
MAX_ITEMS = 150
PASSAGE_CHARS = 400
REPEAT = 0.9  # so much of its words already stands in one passage before it: a repeat
LOOKED_AT = 400  # so many of the best passages are looked at for repeats
STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her his how i if in into is it its"
    " me my not of on or our she so than that the their them then there these they this to up us was we were what when"
    " where which who whom whose why will with would you your".split()
)
# Chinese, Japanese and Korean are written without spaces between words, or with endings on them.
_CJK = "ᄀ-ᇿ々぀-ヿㇰ-ㇿ㐀-䶿一-鿿가-힯豈-﫿ｦ-ﾟ\U00020000-\U0003ffff"
_IS_CJK = re.compile(f"[{_CJK}]")
_CJK_EDGE = re.compile(rf"(?<=[{_CJK}])(?=[^{_CJK}\s])|(?<=[^{_CJK}\s])(?=[{_CJK}])")
_WORD = re.compile(r"[^\W_]+(?:[._'’@:/-][^\W_]+|_[^\W_]+)*")
_SENTENCE_END = re.compile(r"(?<=[.!?;”\"])\s+(?=[\w“\"(])|(?<=[。！？；])")


def words(text: str) -> List[str]:
    """Lower case; a name like plan_01.txt also counts as its parts; a simple plural is the same word.

    A run of Chinese, Japanese or Korean characters counts as its pairs of neighbours.
    """
    text = text.lower()
    if _IS_CJK.search(text):
        text = _CJK_EDGE.sub(" ", text)
    out: List[str] = []
    for word in _WORD.findall(text):
        if _IS_CJK.match(word):
            out += [word[i : i + 2] for i in range(len(word) - 1)] or [word]
            continue
        parts = re.split(r"[._'’@:/-]", word)
        out += [
            w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in ([word, *parts] if len(parts) > 1 else [word])
            if w not in STOP_WORDS and (len(w) > 1 or w.isdigit())
        ]
    return out


def bm25(question: str, docs: Sequence[Sequence[str]]) -> List[float]:
    if not docs:
        return []
    mean = sum(map(len, docs)) / len(docs)
    if mean == 0:
        return [0.0] * len(docs)
    counts = [Counter(doc) for doc in docs]
    df = Counter(word for count in counts for word in count)
    asked = [w for w in dict.fromkeys(words(question)) if w in df]
    idf = {w: math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) for w in asked}
    return [
        sum(
            idf[w] * count[w] * (K1 + 1) / (count[w] + K1 * (1 - B + B * len(doc) / mean))
            for w in asked
            if w in count
        )
        for doc, count in zip(docs, counts)
    ]


def rank(
    question: str,
    vector: Optional[np.ndarray],
    vectors: Optional[np.ndarray],
    docs: Sequence[Sequence[str]],
) -> List[Tuple[int, float]]:
    """(index, score) of the records that either list has found, the best first."""
    lanes = [bm25(question, docs)]
    if vector is not None and vectors is not None and len(vectors) > 0:
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(vector) + 1e-9
        lanes.append([float(s) for s in vectors @ vector / norms])
    scores = [0.0] * len(docs)
    for lane in lanes:
        found = sorted((i for i, s in enumerate(lane) if s > 0), key=lambda i: (-lane[i], i))
        for place, i in enumerate(found, 1):
            scores[i] += 1 / (K + place)
    return sorted(((i, s) for i, s in enumerate(scores) if s > 0), key=lambda x: (-x[1], x[0]))


def passages(text: str) -> List[str]:
    """Pieces of at most about PASSAGE_CHARS characters, cut at the end of a line or a sentence, never inside a line of a table."""
    out: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for part in _SENTENCE_END.split(line) if len(line) > PASSAGE_CHARS else [line]:
            if not part:
                continue
            if out and len(out[-1]) + len(part) + 1 <= PASSAGE_CHARS:
                out[-1] += "\n" + part
            else:
                out.append(part)
    return out


def without_repeats(ranked: Sequence[Tuple[int, float]], docs: Sequence[Sequence[str]]) -> List[Tuple[int, float]]:
    seen: List[set[str]] = []
    out: List[Tuple[int, float]] = []
    for i, score in ranked:
        own = set(docs[i])
        if own and any(len(own & other) >= REPEAT * len(own) for other in seen):
            continue
        seen.append(own)
        out.append((i, score))
    return out


def _record_types() -> Dict[str, Tuple[Any, Tuple[str, ...]]]:
    """Memory type -> its table and the columns that make the text of a record, the first one being its title."""
    from mirix.orm.block import Block
    from mirix.orm.episodic_memory import EpisodicEvent
    from mirix.orm.knowledge_vault import KnowledgeVaultItem
    from mirix.orm.procedural_memory import ProceduralMemoryItem
    from mirix.orm.resource_memory import ResourceMemoryItem
    from mirix.orm.semantic_memory import SemanticMemoryItem

    return {
        "episodic": (EpisodicEvent, ("summary", "details")),
        "semantic": (SemanticMemoryItem, ("name", "summary", "details")),
        "resource": (ResourceMemoryItem, ("title", "summary", "content")),
        "core": (Block, ("label", "value")),
        "procedural": (ProceduralMemoryItem, ("name", "description", "instructions")),
        "knowledge_vault": (KnowledgeVaultItem, ("caption", "secret_value", "entry_type", "sensitivity")),
    }


def _texts(memory_type: str, row: Any, columns: Sequence[str]) -> List[str]:
    """The texts under which a record is searched and shown."""
    from mirix.services.vault_values import with_value

    if memory_type == "knowledge_vault":
        if not (row.caption or "").strip():
            return []
        return [
            with_value(row.caption, row.secret_value, row.entry_type, row.sensitivity)
            if settings.retrieval_vault_values
            else row.caption
        ]
    if memory_type == "core" and (not (row.value or "").strip() or row.label == "persona"):
        return []
    body = "\n".join(value for value in (getattr(row, c) for c in columns) if value)
    if not body.strip():
        return []
    title, _, rest = body.partition("\n")
    chunks = passages(rest)
    return [f"{title}\n{passage}" for passage in chunks] if chunks else [title]


def _iso(moment: Optional[datetime]) -> str:
    if moment is None:
        return ""
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


async def _load(
    user_id: str,
    scopes: Optional[List[str]],
    filter_tags: Optional[dict],
    memory_types: Sequence[str],
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> List[dict]:
    from mirix.database.filter_tags_query import apply_memory_filters
    from mirix.server.server import db_context

    start_utc = to_naive_utc(start_date)
    end_utc = to_naive_utc(end_date)
    records: List[dict] = []
    async with db_context() as session:
        for memory_type, (model, columns) in _record_types().items():
            if memory_type not in memory_types:
                continue
            times = [model.created_at, model.updated_at, *([model.occurred_at] if memory_type == "episodic" else [])]
            query = select(model.id, *times, *(getattr(model, c) for c in columns)).where(model.user_id == user_id)
            query = apply_memory_filters(query, model, filter_tags, scopes=scopes)
            if memory_type == "episodic":
                if start_utc is not None:
                    query = query.where(model.occurred_at >= start_utc)
                if end_utc is not None:
                    query = query.where(model.occurred_at <= end_utc)
            query = query.order_by(model.created_at, model.id)
            for row in (await session.execute(query)).all():
                moment = row.occurred_at if memory_type == "episodic" else row.updated_at or row.created_at
                for text in _texts(memory_type, row, columns):
                    records.append({"id": row.id, "memory_type": memory_type, "timestamp": _iso(moment), "text": text})
    return records


async def retrieve_ranked(
    question: str,
    *,
    user_id: str,
    scopes: Optional[List[str]],
    filter_tags: Optional[dict],
    memory_types: Sequence[str],
    embedding_config: Any,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> List[dict]:
    """The records of ``memory_types`` for ``question``, the best first, at most ``MAX_ITEMS``."""
    records = await _load(
        user_id,
        scopes,
        filter_tags,
        memory_types,
        start_date=start_date,
        end_date=end_date,
    )
    texts = [record["text"] for record in records]
    if not texts or not question.strip():
        return []
    from mirix.services.one_rank_vectors import embed

    vectors, vector = await embed(texts, question, embedding_config)

    def order() -> List[Tuple[int, float]]:
        docs = [words(text) for text in texts]
        ranked = rank(question, vector, vectors, docs)
        return without_repeats(ranked[:LOOKED_AT], docs)

    ranked = await asyncio.to_thread(order)
    return [{**records[i], "retrieval_scores": {"rrf": round(score, 5)}} for i, score in ranked[:MAX_ITEMS]]
