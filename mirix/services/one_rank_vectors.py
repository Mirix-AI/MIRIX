"""Passage vector cache for :mod:`mirix.services.one_rank`.

Vectors are cached in a bounded in-memory LRU cache and, when PostgreSQL is
configured and ``MIRIX_RETRIEVAL_ONE_RANK`` is enabled, persisted in the
``one_rank_vectors`` table (created lazily on first warm pass; outside
``Base.metadata`` so operators who leave the switch off see no schema change).

The key describes the embedding config and exact input text, not the record id,
so an edit during embedding can never associate a stale vector with new text.
Only a complete scan of all active clients can retire stale keys; a filtered
search knows nothing about them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from mirix import embeddings
from mirix.constants import (
    BUILD_EMBEDDINGS_FOR_MEMORY,
    DEFAULT_ORG_ID,
    MAX_EMBEDDING_DIM,
)
from mirix.schemas.embedding_config import EmbeddingConfig
from mirix.services.one_rank import _record_types, _texts
from mirix.settings import settings

logger = logging.getLogger(__name__)
PAGE = 256
SEARCH_BATCH = 8
WARM_BATCH = 4
LOCAL_LIMIT = 32768  # 4 bytes a dimension each: 128 MiB at 1,024 dimensions
_local: OrderedDict[bytes, np.ndarray] = OrderedDict()


def clear_local_cache() -> None:
    """Clear the in-memory passage vector LRU cache."""
    _local.clear()


def _keys(config: EmbeddingConfig, passages: Iterable[str]) -> dict[str, bytes]:
    identity = [
        config.embedding_model,
        config.embedding_dim,
        config.embedding_endpoint_type,
        config.embedding_endpoint,
        config.azure_endpoint,
        config.azure_deployment,
        config.azure_version,
    ]
    prefix = json.dumps(identity).encode()
    return {passage: hashlib.sha256(prefix + passage.encode()).digest() for passage in dict.fromkeys(passages)}


async def _vector(model: Any, dim: int, passage: str) -> np.ndarray:
    vector = (await model.get_text_embedding(passage))[:dim]
    if len(vector) != dim:
        raise ValueError("Incomplete one-rank embedding")
    return np.round(np.asarray(vector), 5).astype(np.float32)


def _remember(vectors: dict[bytes, np.ndarray]) -> None:
    for key, value in vectors.items():
        _local[key] = value
        _local.move_to_end(key)
    while len(_local) > LOCAL_LIMIT:
        _local.popitem(last=False)


async def _save(conn: AsyncConnection, vectors: dict[bytes, np.ndarray]) -> None:
    await conn.execute(
        text("""INSERT INTO one_rank_vectors (digest, data) VALUES (:digest, :data)
                ON CONFLICT (digest) DO UPDATE SET data = excluded.data
                WHERE octet_length(one_rank_vectors.data) <> octet_length(excluded.data)"""),
        [{"digest": key, "data": vectors[key].astype("<f4", copy=False).tobytes()} for key in sorted(vectors)],
    )


async def embed(
    texts: Sequence[str], question: str, config: EmbeddingConfig | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read once in bulk, fill any gaps ourselves, then restore passage order."""
    if not BUILD_EMBEDDINGS_FOR_MEMORY or config is None or not texts:
        return None, None
    dim = min(config.embedding_dim, MAX_EMBEDDING_DIM)
    keys = _keys(config, texts)
    found = {key: _local[key] for key in keys.values() if key in _local}
    unread = [key for key in keys.values() if key not in found]
    persist = bool(unread and settings.retrieval_one_rank and settings.mirix_pg_uri_no_default)
    if persist:
        from mirix.server.server import engine

        try:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT digest, data FROM one_rank_vectors WHERE digest = ANY(:keys)"),
                    {"keys": unread},
                )
                found.update((key, np.frombuffer(data, "<f4")) for key, data in rows if len(data) == 4 * dim)
        except SQLAlchemyError:
            logger.warning("Cannot read one-rank vectors; embedding on demand")

    missing = [passage for passage, key in keys.items() if key not in found]
    q_key = _keys(config, [question])[question]
    model = (
        await embeddings.embedding_model(config)
        if missing or q_key not in found
        else None
    )
    for start in range(0, len(missing), SEARCH_BATCH):
        batch = missing[start : start + SEARCH_BATCH]
        values = await asyncio.gather(*(_vector(model, dim, passage) for passage in batch))
        fresh = {keys[passage]: value for passage, value in zip(batch, values)}
        found.update(fresh)
        if persist:
            try:
                async with engine.begin() as conn:
                    await _save(conn, fresh)
            except SQLAlchemyError:
                logger.warning("Cannot save one-rank vectors")
                persist = False
    _remember(found)
    query = found[q_key] if q_key in found else await _vector(model, dim, question)
    return np.stack([found[keys[passage]] for passage in texts]), query


def _page_keys(config: EmbeddingConfig, kind: str, rows: Sequence[Any], columns: Sequence[str]) -> dict[str, bytes]:
    return _keys(config, (passage for row in rows for passage in _texts(kind, row, columns)))


async def _scan(conn: AsyncConnection):
    """Use each client's top-level retrieval agent (meta first), across all its users and read scopes."""
    from mirix.database.filter_tags_query import apply_memory_filters
    from mirix.orm.agent import Agent
    from mirix.orm.client import Client
    from mirix.orm.user import User

    clients = (
        select(Client.organization_id, Client.read_scopes, Agent.embedding_config)
        .join(Agent, Agent._created_by_id == Client.id)
        .where(
            ~Client.is_deleted,
            Client.status == "active",
            ~Agent.is_deleted,
            Agent.parent_id.is_(None),
            Agent.organization_id == Client.organization_id,
        )
        .distinct(Client.id)
        .order_by(Client.id, (Agent.agent_type == "meta_memory_agent").desc().nulls_last(), Agent.created_at, Agent.id)
    )
    known = dict((await conn.execute(text("SELECT digest, octet_length(data) FROM one_rank_vectors"))).all())
    seen, whole, pending = set(), set(), []
    for org, scopes, config in await conn.execute(clients):
        if config is None:
            continue
        dim = min(config.embedding_dim, MAX_EMBEDDING_DIM)
        missing = {}
        for kind, (model, columns) in _record_types().items():
            query = (
                select(model.id, *(getattr(model, col) for col in columns))
                .join(User, User.id == model.user_id)
                .where(func.coalesce(User.organization_id, DEFAULT_ORG_ID) == org, ~User.is_deleted)
            )
            query = apply_memory_filters(query, model, None, scopes=scopes).order_by(model.id).limit(PAGE)
            page = query
            while rows := (await conn.execute(page)).all():
                keys = await asyncio.to_thread(_page_keys, config, kind, rows, columns)
                for passage, key in keys.items():
                    if known.get(key) == 4 * dim:
                        whole.add(key)
                    elif key not in seen:
                        missing[key] = passage
                    seen.add(key)
                if len(rows) < PAGE:
                    break
                page = query.where(model.id > rows[-1].id)
        if missing:
            pending.append((config, missing))
    stale = known.keys() - seen
    if stale:
        await conn.execute(text("DELETE FROM one_rank_vectors WHERE digest = ANY(:keys)"), {"keys": list(stale)})
    await conn.commit()
    return pending, whole


async def _load(conn: AsyncConnection, keys: Iterable[bytes]) -> None:
    """Bring kept vectors into memory, so that the first search after a start finds them there."""
    unread = [key for key in keys if key not in _local][: max(0, LOCAL_LIMIT - len(_local))]
    for start in range(0, len(unread), PAGE):
        rows = await conn.execute(
            text("SELECT digest, data FROM one_rank_vectors WHERE digest = ANY(:keys)"),
            {"keys": unread[start : start + PAGE]},
        )
        _remember({key: np.frombuffer(data, "<f4") for key, data in rows})
    await conn.commit()


async def _backfill(conn: AsyncConnection, config: EmbeddingConfig, missing: dict[bytes, str]) -> None:
    """Recheck for foreground fills. Vary the order so bad inputs can't always block the same queue."""
    model = await embeddings.embedding_model(config)
    dim = min(config.embedding_dim, MAX_EMBEDDING_DIM)
    keys = list(missing)
    random.shuffle(keys)
    for start in range(0, len(keys), WARM_BATCH):
        batch = keys[start : start + WARM_BATCH]
        ready = set(
            await conn.scalars(
                text("SELECT digest FROM one_rank_vectors WHERE digest = ANY(:keys) AND octet_length(data) = :size"),
                {"keys": batch, "size": 4 * dim},
            )
        )
        await conn.commit()
        batch = [key for key in batch if key not in ready]
        if not batch:
            continue
        values = await asyncio.gather(*(_vector(model, dim, missing[key]) for key in batch), return_exceptions=True)
        fresh = {key: value for key, value in zip(batch, values) if not isinstance(value, Exception)}
        if not fresh:
            logger.warning("One-rank embedding unavailable; retrying next pass")
            break
        await _save(conn, fresh)
        await conn.commit()
        _remember(fresh)


async def _pass(engine: AsyncEngine) -> None:
    """One scanner per database. No transaction or record lock spans an embedding call."""
    async with engine.connect() as conn:
        try:
            if not await conn.scalar(text("SELECT pg_try_advisory_lock(hashtext('mirix.one_rank'))")):
                return
            await conn.execute(
                text("CREATE TABLE IF NOT EXISTS one_rank_vectors (digest bytea PRIMARY KEY, data bytea NOT NULL)")
            )
            await conn.commit()
            pending, whole = await _scan(conn)
            await _load(conn, whole)
            for config, missing in pending:
                try:
                    await _backfill(conn, config, missing)
                except SQLAlchemyError:
                    raise
                except Exception:
                    logger.exception("Could not warm one-rank vectors; retrying next pass")
            await conn.execute(text("SELECT pg_advisory_unlock(hashtext('mirix.one_rank'))"))
        except BaseException:
            # Never return a session holding the advisory lock to the pool.
            await conn.invalidate()
            raise


async def warm() -> None:
    if not BUILD_EMBEDDINGS_FOR_MEMORY:
        return
    from mirix.server.server import engine

    while True:
        try:
            await _pass(engine)
        except Exception:
            logger.exception("One-rank index pass failed; will retry")
        await asyncio.sleep(10)
