import os
import json
import re
import string
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz
from sqlalchemy import delete, func, select, text

from mirix.constants import BUILD_EMBEDDINGS_FOR_MEMORY
from mirix.embeddings import embedding_model
from mirix.log import get_logger
from mirix.orm.errors import NoResultFound
from mirix.orm.semantic_memory import SemanticMemoryItem
from mirix.schemas.agent import AgentState
from mirix.schemas.client import Client as PydanticClient
from mirix.schemas.semantic_memory import SemanticMemoryItem as PydanticSemanticMemoryItem
from mirix.schemas.semantic_memory import (
    SemanticMemoryItemUpdate,
)
from mirix.schemas.user import User as PydanticUser
from mirix.services import han_keyword_search as han_search
from mirix.services.unicode_search import has_han
from mirix.services.memory_identity import NUMBER_PATTERN
from mirix.services.utils import build_query, update_timezone
from mirix.settings import settings
from mirix.utils import enforce_types, generate_unique_short_id_async

logger = get_logger(__name__)

_DEDUP_STOP = frozenset(
    "the a an and or of to in on at for with from that this it is was were be been "
    "have has had do does did his her their about shared mentioned they them".split()
)
# Numbers, years and month names. Two rows that disagree on any of these are two different
# facts however similar their wording — the project has already been burned once by a merge
# rule that collapsed "two dogs" with "three dogs" and "first tournament" with "second
# tournament", so quantity and date are treated as identity, not as detail.
_DEDUP_HARD = re.compile(
    NUMBER_PATTERN + r"|\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|first|second|third)\b|"
    r"\b(january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\b",
    re.I,
)


def _dedup_tokens(text: str) -> set:
    words = re.sub(r"[^a-z0-9 ]", " ", str(text or "").lower()).split()
    return {w for w in words if len(w) > 3 and w not in _DEDUP_STOP}


def _dedup_safe(a: str, b: str) -> bool:
    """Only merge when the two texts agree on every quantity and date they mention."""
    # Preserve order and multiplicity as well as the spelling of each value.
    return tuple(m.group(0).lower() for m in _DEDUP_HARD.finditer(a or "")) == tuple(
        m.group(0).lower() for m in _DEDUP_HARD.finditer(b or "")
    )


class SemanticMemoryManager:
    """Manager class to handle business logic related to Semantic Memory Items."""

    def __init__(self):
        from mirix.server.server import db_context

        self.session_maker = db_context

    def _clean_text_for_search(self, text: str) -> str:
        """
        Clean text by removing punctuation and normalizing whitespace.

        Args:
            text: Input text to clean

        Returns:
            Cleaned text with punctuation removed and normalized whitespace
        """
        if not text:
            return ""

        # Remove punctuation using string.punctuation
        # Create translation table that maps each punctuation character to space
        translator = str.maketrans(string.punctuation, " " * len(string.punctuation))
        text = text.translate(translator)

        # Convert to lowercase and normalize whitespace
        text = re.sub(r"\s+", " ", text.lower().strip())

        return text

    def _preprocess_text_for_bm25(self, text: str) -> List[str]:
        """
        Preprocess text for BM25 search by tokenizing and cleaning.

        Args:
            text: Input text to preprocess

        Returns:
            List of cleaned tokens
        """
        if not text:
            return []

        # Clean text first
        cleaned_text = self._clean_text_for_search(text)

        # Split into tokens and filter out empty strings and very short tokens
        tokens = [token for token in cleaned_text.split() if token.strip() and len(token) > 1]
        return tokens

    def _parse_embedding_field(self, embedding_value):
        """
        Helper method to parse embedding field from different PostgreSQL return formats.

        Args:
            embedding_value: The raw embedding value from PostgreSQL query

        Returns:
            List of floats or None if parsing fails
        """
        if embedding_value is None:
            return None

        try:
            # If it's already a list or tuple, convert to list
            if isinstance(embedding_value, (list, tuple)):
                return list(embedding_value)

            # If it's a string, try different parsing approaches
            if isinstance(embedding_value, str):
                # Remove any whitespace
                embedding_value = embedding_value.strip()

                # Check if it's a JSON array string: "[-0.006639634,-0.0114432...]"
                if embedding_value.startswith("[") and embedding_value.endswith("]"):
                    try:
                        return json.loads(embedding_value)
                    except json.JSONDecodeError:
                        # If JSON parsing fails, try manual parsing
                        # Remove brackets and split by comma
                        inner = embedding_value[1:-1]  # Remove [ and ]
                        return [float(x.strip()) for x in inner.split(",") if x.strip()]

                # Try comma-separated values
                if "," in embedding_value:
                    return [float(x.strip()) for x in embedding_value.split(",") if x.strip()]

                # Try space-separated values
                if " " in embedding_value:
                    return [float(x.strip()) for x in embedding_value.split() if x.strip()]

            # Try using the original deserialize_vector approach for binary data
            try:
                from mirix.helpers.converters import deserialize_vector

                class MockDialect:
                    name = "postgresql"

                return deserialize_vector(embedding_value, MockDialect())
            except Exception:
                pass

            # If all else fails, return None to avoid validation errors
            return None

        except Exception as e:
            logger.debug("Warning: Failed to parse embedding field: %s", e)
            return None

    def _count_word_matches(self, item_data: Dict[str, Any], query_words: List[str], search_field: str = "") -> int:
        """
        Count how many of the query words are present in the semantic memory item data.

        Args:
            item_data: Dictionary containing semantic memory item data
            query_words: List of query words to search for
            search_field: Specific field to search in, or empty string to search all text fields

        Returns:
            Number of query words found in the item
        """
        if not query_words:
            return 0

        # Determine which text fields to search in
        if search_field == "name":
            search_texts = [item_data.get("name", "")]
        elif search_field == "summary":
            search_texts = [item_data.get("summary", "")]
        elif search_field == "details":
            search_texts = [item_data.get("details", "")]
        elif search_field == "source":
            search_texts = [item_data.get("source", "")]
        else:
            # Search across all relevant text fields
            search_texts = [
                item_data.get("name", ""),
                item_data.get("summary", ""),
                item_data.get("details", ""),
                item_data.get("source", ""),
            ]

        # Combine all search texts and clean them (remove punctuation)
        combined_text = " ".join(text for text in search_texts if text)
        cleaned_combined_text = self._clean_text_for_search(combined_text)

        # Count how many query words are present
        word_matches = 0
        for word in query_words:
            # Query words are already cleaned, so we can do direct comparison
            if word in cleaned_combined_text:
                word_matches += 1

        return word_matches

    async def _postgresql_fulltext_search(
        self,
        session,
        base_query,
        query_text,
        search_field,
        limit,
        user_id,
        filter_tags=None,
        scopes=None,
    ):
        """
        Efficient PostgreSQL-native full-text search using ts_rank_cd for BM25-like functionality.
        This method leverages PostgreSQL's built-in full-text search capabilities and GIN indexes.

        Args:
            session: Database session
            base_query: Base SQLAlchemy query (not used, kept for API compatibility)
            query_text: Search query string
            search_field: Field to search in ('name', 'summary', 'details', 'source', etc.)
            limit: Maximum number of results to return
            user_id: User ID to filter by
            filter_tags: Optional dict of tag key-value pairs to filter by (e.g., {"scope": "CARE"})
            scopes: Optional list of scope strings the caller is authorized to read.

        Returns:
            List of SemanticMemoryItem objects ranked by relevance
        """
        from sqlalchemy import func

        from mirix.database.filter_tags_query import build_filter_tags_raw_sql

        han_terms = han_search.query_terms(query_text) if has_han(query_text) else None

        # Clean and prepare the search query
        cleaned_query = self._clean_text_for_search(query_text)
        if not cleaned_query.strip():
            return []

        # Split into words and create a tsquery - PostgreSQL will handle the ranking
        query_words = [word.strip() for word in cleaned_query.split() if word.strip()]
        if not query_words:
            return []

        # Create tsquery string with improved logic
        tsquery_parts = []
        for word in query_words:
            # Escape special characters for tsquery
            escaped_word = word.replace("'", "''").replace("&", "").replace("|", "").replace("!", "").replace(":", "")
            if escaped_word and len(escaped_word) > 1:  # Skip very short words
                # Add both exact and prefix matching for better results
                if len(escaped_word) >= 3:
                    tsquery_parts.append(f"('{escaped_word}' | '{escaped_word}':*)")
                else:
                    tsquery_parts.append(f"'{escaped_word}'")

        if not tsquery_parts and not han_terms:
            return []

        # Use AND logic for multiple terms to find more relevant documents
        # but fallback to OR if AND produces no results
        if len(tsquery_parts) > 1:
            tsquery_string_and = " & ".join(tsquery_parts)  # AND logic for precision
            tsquery_string_or = " | ".join(tsquery_parts)  # OR logic for recall
        else:
            tsquery_string_and = tsquery_string_or = next(iter(tsquery_parts), "")

        # Determine which field to search based on search_field
        if search_field == "name":
            tsvector_sql = "to_tsvector('english', coalesce(name, ''))"
            rank_sql = "ts_rank_cd(to_tsvector('english', coalesce(name, '')), to_tsquery('english', :tsquery), 32)"
        elif search_field == "summary":
            tsvector_sql = "to_tsvector('english', coalesce(summary, ''))"
            rank_sql = "ts_rank_cd(to_tsvector('english', coalesce(summary, '')), to_tsquery('english', :tsquery), 32)"
        elif search_field == "details":
            tsvector_sql = "to_tsvector('english', coalesce(details, ''))"
            rank_sql = "ts_rank_cd(to_tsvector('english', coalesce(details, '')), to_tsquery('english', :tsquery), 32)"
        elif search_field == "source":
            tsvector_sql = "to_tsvector('english', coalesce(source, ''))"
            rank_sql = "ts_rank_cd(to_tsvector('english', coalesce(source, '')), to_tsquery('english', :tsquery), 32)"
        else:
            # Search across all relevant text fields with weighting
            tsvector_sql = """setweight(to_tsvector('english', coalesce(name, '')), 'A') ||
                             setweight(to_tsvector('english', coalesce(summary, '')), 'B') ||
                             setweight(to_tsvector('english', coalesce(details, '')), 'C') ||
                             setweight(to_tsvector('english', coalesce(source, '')), 'D')"""
            rank_sql = """ts_rank_cd(
                setweight(to_tsvector('english', coalesce(name, '')), 'A') ||
                setweight(to_tsvector('english', coalesce(summary, '')), 'B') ||
                setweight(to_tsvector('english', coalesce(details, '')), 'C') ||
                setweight(to_tsvector('english', coalesce(source, '')), 'D'),
                to_tsquery('english', :tsquery), 32)"""

        ts_config = "english"
        if han_terms is not None:
            if not han_terms:
                return []
            tsquery_string_and = han_search.tsquery(han_terms, "&")
            tsquery_string_or = han_search.tsquery(han_terms, "|")
            tsvector_sql, rank_sql = han_search.pg_fulltext(search_field, ('name', 'summary', 'details', 'source'))
            ts_config = "simple"

        # Build WHERE clauses dynamically
        where_clauses = [
            "is_deleted = false",
            f"{tsvector_sql} @@ to_tsquery('{ts_config}', :tsquery)",
            "user_id = :user_id",
        ]
        query_params = {
            "tsquery": tsquery_string_and,
            "user_id": user_id,
            "limit_val": limit or 50,
        }
        if han_terms:
            query_params.update(han_search.pg_query_params(query_text, han_terms))

        ft_clauses, ft_params = build_filter_tags_raw_sql(filter_tags, scopes=scopes)
        where_clauses.extend(ft_clauses)
        query_params.update(ft_params)

        where_clause = " AND ".join(where_clauses)
        # Raw partial rows need the non-nullable provenance fields when native
        # Han ranking succeeds (the ILIKE fallback selected them already).
        provenance = "source_refs, prior_values," if han_terms else ""

        # Try AND query first for more precise results
        try:
            and_query_sql = text(
                f"""
                SELECT
                    id, created_at, name, summary, details, source,
                    name_embedding, summary_embedding, details_embedding, embedding_config,
                    organization_id, last_modify, user_id,
                    {provenance} {rank_sql} as rank_score
                FROM semantic_memory
                WHERE {where_clause}
                ORDER BY rank_score DESC, created_at DESC
                LIMIT :limit_val
            """
            )

            result = await session.execute(and_query_sql, query_params)
            results = result.all()

            # If AND query returns sufficient results, use them
            if len(results) >= min(limit or 10, 10) or (han_terms and (results or len(han_terms) == 1)):
                semantic_items = []
                for row in results:
                    data = dict(row._mapping)
                    # Remove the rank_score field before creating the object
                    data.pop("rank_score", None)

                    # Parse JSON fields that are returned as strings from raw SQL
                    json_fields = ["last_modify", "embedding_config", "source_refs", "prior_values"]
                    for field in json_fields:
                        if field in data and isinstance(data[field], str):
                            try:
                                data[field] = json.loads(data[field])
                            except (json.JSONDecodeError, TypeError):
                                pass

                    # Parse embedding fields
                    embedding_fields = [
                        "name_embedding",
                        "summary_embedding",
                        "details_embedding",
                    ]
                    for field in embedding_fields:
                        if field in data and data[field] is not None:
                            data[field] = self._parse_embedding_field(data[field])

                    semantic_items.append(SemanticMemoryItem(**data))

                return [item.to_pydantic() for item in semantic_items]

        except Exception as e:
            logger.debug("PostgreSQL AND query error: %s", e)

        # If AND query fails or returns too few results, try OR query
        try:
            # Update query params for OR query
            or_query_params = query_params.copy()
            or_query_params["tsquery"] = tsquery_string_or

            or_query_sql = text(
                f"""
                SELECT
                    id, created_at, name, summary, details, source,
                    name_embedding, summary_embedding, details_embedding, embedding_config,
                    organization_id, last_modify, user_id,
                    {provenance} {rank_sql} as rank_score
                FROM semantic_memory
                WHERE {where_clause}
                ORDER BY rank_score DESC, created_at DESC
                LIMIT :limit_val
            """
            )

            results = await session.execute(or_query_sql, or_query_params)

            semantic_items = []
            for row in results:
                data = dict(row._mapping)
                # Remove the rank_score field before creating the object
                data.pop("rank_score", None)

                # Parse JSON fields that are returned as strings from raw SQL
                json_fields = ["last_modify", "embedding_config", "source_refs", "prior_values"]
                for field in json_fields:
                    if field in data and isinstance(data[field], str):
                        try:
                            data[field] = json.loads(data[field])
                        except (json.JSONDecodeError, TypeError):
                            pass

                # Parse embedding fields
                embedding_fields = [
                    "name_embedding",
                    "summary_embedding",
                    "details_embedding",
                ]
                for field in embedding_fields:
                    if field in data and data[field] is not None:
                        data[field] = self._parse_embedding_field(data[field])

                semantic_items.append(SemanticMemoryItem(**data))

            return [item.to_pydantic() for item in semantic_items]

        except Exception as e:
            # If there's an error with the tsquery, fall back to simpler search
            logger.debug("PostgreSQL full-text search error: %s", e)
            # Fall back to simple ILIKE search
            fallback_field = (
                getattr(SemanticMemoryItem, search_field)
                if search_field and hasattr(SemanticMemoryItem, search_field)
                else SemanticMemoryItem.name
            )
            fallback_query = base_query.where(func.lower(fallback_field).contains(query_text.lower())).order_by(
                SemanticMemoryItem.created_at.desc()
            )

            if limit:
                fallback_query = fallback_query.limit(limit)

            results = await session.execute(fallback_query)
            semantic_items = [SemanticMemoryItem(**dict(row._mapping)) for row in results]
            return [item.to_pydantic() for item in semantic_items]

    @update_timezone
    @enforce_types
    async def get_semantic_item_by_id(
        self, semantic_memory_id: str, user: PydanticUser, timezone_str: str
    ) -> Optional[PydanticSemanticMemoryItem]:
        """Fetch a semantic memory item by ID (with cache - Redis or a custom cache provider)."""
        cache_provider = None
        try:
            from mirix.database.cache_provider import get_cache_provider

            cache_provider = get_cache_provider()

            if cache_provider:
                cache_key = f"{cache_provider.SEMANTIC_PREFIX}{semantic_memory_id}"
                cached_data = await cache_provider.get_json(cache_key)
                if cached_data:
                    logger.debug("Cache HIT for semantic memory %s", semantic_memory_id)
                    return PydanticSemanticMemoryItem(**cached_data)
        except Exception as e:
            logger.warning(
                "Cache read failed for semantic memory %s: %s",
                semantic_memory_id,
                e,
            )

        async with self.session_maker() as session:
            try:
                semantic_memory_item = await SemanticMemoryItem.read(
                    db_session=session, identifier=semantic_memory_id, user=user
                )
                pydantic_item = semantic_memory_item.to_pydantic()

                try:
                    if cache_provider:
                        cache_key = f"{cache_provider.SEMANTIC_PREFIX}{semantic_memory_id}"
                        data = pydantic_item.model_dump(mode="json")
                        await cache_provider.set_json(cache_key, data, ttl=settings.redis_ttl_default)
                        logger.debug(
                            "Populated cache for semantic memory %s",
                            semantic_memory_id,
                        )
                except Exception as e:
                    logger.warning(
                        "Failed to populate cache for semantic memory %s: %s",
                        semantic_memory_id,
                        e,
                    )

                return pydantic_item
            except NoResultFound:
                raise NoResultFound(f"Semantic memory item with id {semantic_memory_id} not found.")

    @update_timezone
    @enforce_types
    async def get_most_recently_updated_item(
        self, user: PydanticUser, timezone_str: str = None
    ) -> Optional[PydanticSemanticMemoryItem]:
        """
        Fetch the most recently updated semantic memory item based on last_modify timestamp.
        Filter by user_id from actor.
        Returns None if no items exist.
        """
        async with self.session_maker() as session:
            # Use proper PostgreSQL JSON text extraction and casting for ordering
            from sqlalchemy import DateTime, cast, text

            query = select(SemanticMemoryItem).order_by(
                cast(text("semantic_memory.last_modify ->> 'timestamp'"), DateTime).desc()
            )

            # Filter by user_id for multi-user support
            query = query.where(SemanticMemoryItem.user_id == user.id)

            result = await session.execute(query.limit(1))
            item = result.scalar_one_or_none()

            return [item.to_pydantic()] if item else None

    @enforce_types
    async def create_item(
        self,
        item_data: PydanticSemanticMemoryItem,
        actor: PydanticClient,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
        use_cache: bool = True,
    ) -> PydanticSemanticMemoryItem:
        """Create a new semantic memory item.

        Args:
            item_data: The semantic memory data to create
            actor: Client performing the operation (for audit trail)
            client_id: Client application identifier (defaults to actor.id)
            user_id: End-user identifier (optional)
            use_cache: If True, cache in Redis. If False, skip caching.
        """

        # Backward compatibility
        if client_id is None:
            client_id = actor.id

        # Ensure ID is set before model_dump
        if not item_data.id:
            item_data.id = await generate_unique_short_id_async(
                self.session_maker, SemanticMemoryItem, "sem"
            )

        data_dict = item_data.model_dump()

        # Validate required fields
        required_fields = ["summary", "name"]
        for field in required_fields:
            if field not in data_dict or not data_dict[field]:
                raise ValueError(f"Required field '{field}' missing from semantic memory data")

        # Set client_id and user_id on the memory
        data_dict["client_id"] = client_id
        data_dict["user_id"] = user_id

        # semantic_memory.created_at is TIMESTAMP WITHOUT TIME ZONE; normalize to naive UTC
        created = data_dict.get("created_at")
        if isinstance(created, datetime) and created.tzinfo is not None:
            data_dict["created_at"] = created.astimezone(timezone.utc).replace(tzinfo=None)

        logger.debug("create_item: client_id=%s, user_id=%s", client_id, user_id)

        # MIRIX_WRITE_DEDUP: fold a near-duplicate into the row it duplicates.
        #
        # Measured on the LoCoMo store, 12.3% of semantic summaries near-duplicate another
        # row for the same user. That is not merely wasted space — duplication is a VOTE.
        # One 6 Jan 2024 family dinner produced three rows, two with "Homemade Lasagna" in
        # the name, while the sentence that actually answered "what is Evan's favourite
        # food" ("Ginger snaps are my weakness for sure!") produced none. Retrieval
        # faithfully returned the lasagna rows and the answer followed them.
        #
        # Merge is APPEND-ONLY and never regenerates text. Every LLM rewrite pass in this
        # pipeline has been shown to lose or invent content: 71% of quoted work-titles in
        # this store appear nowhere in the source conversation. A dedup that rewrites would
        # be adding another such pass at the point where the surviving row is decided.
        _thresh = float(os.environ.get("MIRIX_WRITE_DEDUP", "0") or 0)
        if _thresh > 0 and user_id:
            merged = await self._merge_into_duplicate(data_dict, user_id, _thresh, actor)
            if merged is not None:
                return merged

        async with self.session_maker() as session:
            item = SemanticMemoryItem(**data_dict)
            await item.create_with_redis(session, actor=actor, use_cache=use_cache)
            return item.to_pydantic()

    async def _merge_into_duplicate(self, data_dict, user_id, thresh, actor):
        """Return the existing row this one duplicates, details appended; else None."""
        incoming = f"{data_dict.get('name') or ''} {data_dict.get('summary') or ''}"
        want = _dedup_tokens(incoming)
        if len(want) < 3:            # too short to judge; never merge on thin evidence
            return None
        try:
            async with self.session_maker() as session:
                rows = (await session.execute(
                    select(SemanticMemoryItem)
                    .where(SemanticMemoryItem.user_id == user_id)
                    .where(SemanticMemoryItem.is_deleted.is_(False))
                    .order_by(SemanticMemoryItem.created_at.desc())
                    .limit(300)
                )).scalars().all()
                best, best_j = None, 0.0
                for r in rows:
                    have = _dedup_tokens(f"{r.name or ''} {r.summary or ''}")
                    if not have:
                        continue
                    j = len(want & have) / len(want | have)
                    if j > best_j:
                        best, best_j = r, j
                if best is None or best_j < thresh:
                    return None
                if not _dedup_safe(incoming, f"{best.name or ''} {best.summary or ''}"):
                    return None
                new_details = str(data_dict.get("details") or "").strip()
                old_details = str(best.details or "")
                if new_details and new_details not in old_details:
                    best.details = (old_details + "\n" + new_details).strip()
                    session.add(best)
                    await session.commit()
                    await session.refresh(best)
                logger.info(
                    "write-dedup: folded %r into %s (jaccard %.2f)",
                    (data_dict.get("name") or "")[:60], best.id, best_j,
                )
                return best.to_pydantic()
        except Exception as e:  # noqa: BLE001
            # Never let dedup block a write: losing the memory entirely is far worse than
            # keeping a duplicate, and this runs inside a 4.5h ingest.
            logger.warning("write-dedup failed, inserting normally: %s", e)
            return None

    @enforce_types
    async def update_item(
        self,
        item_update: SemanticMemoryItemUpdate,
        user: PydanticUser,
        actor: PydanticClient,
    ) -> PydanticSemanticMemoryItem:
        """Update an existing semantic memory item."""
        async with self.session_maker() as session:
            item = await SemanticMemoryItem.read(db_session=session, identifier=item_update.id, user=user)
            update_data = item_update.model_dump(exclude_unset=True)
            for k, v in update_data.items():
                if k not in [
                    "id",
                    "updated_at",
                ]:  # Exclude updated_at - handled by update() method
                    setattr(item, k, v)
            # updated_at is automatically set to current UTC time by item.update()
            await item.update_with_redis(session, actor=actor)  # Updates Redis JSON cache
            return item.to_pydantic()

    @enforce_types
    async def create_many_items(
        self,
        items: List[PydanticSemanticMemoryItem],
        user: PydanticUser,
    ) -> List[PydanticSemanticMemoryItem]:
        """Create multiple semantic memory items."""
        return [await self.create_item(i, user) for i in items]

    async def get_total_number_of_items(self, user: PydanticUser) -> int:
        """Get the total number of items in the semantic memory for the user."""
        async with self.session_maker() as session:
            query = select(func.count(SemanticMemoryItem.id)).where(SemanticMemoryItem.user_id == user.id)
            result = await session.execute(query)
            return result.scalar_one()

    @update_timezone
    @enforce_types
    async def list_semantic_items(
        self,
        agent_state: AgentState,
        user: PydanticUser,
        query: str = "",
        embedded_text: Optional[List[float]] = None,
        search_field: str = "",
        search_method: str = "embedding",
        limit: Optional[int] = 50,
        timezone_str: str = None,
        filter_tags: Optional[dict] = None,
        scopes: Optional[List[str]] = None,
        use_cache: bool = True,
        similarity_threshold: Optional[float] = None,
    ) -> List[PydanticSemanticMemoryItem]:
        """
        List semantic memory items with various search methods.

        Args:
            agent_state: The agent state containing embedding configuration
            query: Search query string
            embedded_text: Pre-computed embedding for semantic search
            search_field: Field to search in ('name', 'summary', 'details', 'source')
            search_method: Search method to use:
                - 'embedding': Vector similarity search using embeddings
                - 'string_match': Simple string containment search
                - 'bm25': **RECOMMENDED** - PostgreSQL native full-text search (ts_rank_cd) when using PostgreSQL,
                               falls back to in-memory BM25 for SQLite
                - 'fuzzy_match': Fuzzy string matching (legacy, kept for compatibility)
            limit: Maximum number of results to return
            timezone_str: Timezone string for timestamp conversion
            use_cache: If True, try Redis cache first. If False, skip cache and query PostgreSQL directly.

        Returns:
            List of semantic memory items matching the search criteria

        Note:
            **For PostgreSQL users**: 'bm25' is now the recommended method for text-based searches as it uses
            PostgreSQL's native full-text search with ts_rank_cd for BM25-like scoring. This is much more efficient
            than loading all documents into memory and leverages your existing GIN indexes.

            **For SQLite users**: 'bm25' now has fallback support that uses in-memory BM25 processing.

            Performance comparison:
            - PostgreSQL 'bm25': Native DB search, very fast, scales well
            - Fallback 'bm25' (SQLite): In-memory processing, slower for large datasets but still provides
              proper BM25 ranking
        """
        query = query.strip() if query else ""
        is_empty_query = not query or query == ""

        # Extract organization_id from user for multi-tenant isolation
        organization_id = user.organization_id

        # Try Redis Search first (if cache enabled and Redis is available)
        from mirix.database.redis_client import get_redis_client

        redis_client = get_redis_client()

        if use_cache and redis_client and not (search_method == "bm25" and has_han(query)):
            try:
                # Case 1: No query - get recent items (regardless of search_method)
                if is_empty_query:
                    logger.debug(
                        "Searching cache for recent semantic items with filter_tags=%s",
                        filter_tags,
                    )
                    results = await redis_client.search_recent(
                        index_name=redis_client.SEMANTIC_INDEX,
                        limit=limit or 50,
                        user_id=user.id,
                        organization_id=organization_id,
                        sort_by="created_at_ts",
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    logger.debug(
                        "Cache search returned %d results",
                        len(results) if results else 0,
                    )
                    if results:
                        logger.debug(
                            "Cache HIT: returned %d recent semantic items",
                            len(results),
                        )
                        # Clean Redis-specific fields before Pydantic validation
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]
                    # If no results, fall through to PostgreSQL (don't return empty list)

                # Case 2: Vector similarity search
                elif search_method == "embedding":
                    if embedded_text is None:
                        import numpy as np

                        from mirix.constants import MAX_EMBEDDING_DIM
                        from mirix.embeddings import embedding_model

                        embed_model = await embedding_model(agent_state.embedding_config)
                        embedded_text = await embed_model.get_text_embedding(query)
                        embedded_text = np.array(embedded_text)
                        embedded_text = np.pad(
                            embedded_text,
                            (0, MAX_EMBEDDING_DIM - embedded_text.shape[0]),
                            mode="constant",
                        ).tolist()

                    vector_field = f"{search_field}_embedding" if search_field else "summary_embedding"

                    results = await redis_client.search_vector(
                        index_name=redis_client.SEMANTIC_INDEX,
                        embedding=embedded_text,
                        vector_field=vector_field,
                        limit=limit or 50,
                        user_id=user.id,
                        organization_id=organization_id,
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    if results:
                        logger.debug(
                            "Cache vector search HIT: found %d semantic items",
                            len(results),
                        )
                        # Clean Redis-specific fields before Pydantic validation
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]

                # Case 3: Full-text search
                elif search_method in ["bm25", "string_match"]:
                    fields = [search_field] if search_field else ["name", "summary", "details"]

                    results = await redis_client.search_text(
                        index_name=redis_client.SEMANTIC_INDEX,
                        query=query,
                        search_fields=fields,
                        limit=limit or 50,
                        user_id=user.id,
                        organization_id=organization_id,
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    if results:
                        logger.debug(
                            "Cache text search HIT: found %d semantic items",
                            len(results),
                        )
                        # Clean Redis-specific fields before Pydantic validation
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]

            except Exception as e:
                logger.warning(
                    "Cache search failed for semantic memory, falling back to PostgreSQL: %s",
                    e,
                )
                # Fall through to PostgreSQL

        # Log when bypassing cache or Redis unavailable
        if not use_cache:
            logger.debug("Bypassing cache (use_cache=False), querying PostgreSQL directly for semantic memory")
        elif not redis_client:
            logger.debug("Cache unavailable, querying PostgreSQL directly for semantic memory")
        else:
            logger.debug("Cache returned no results, falling back to PostgreSQL for semantic memory")

        logger.debug("PostgreSQL fallback: query='%s', filter_tags=%s", query, filter_tags)
        async with self.session_maker() as session:
            if query == "":
                # Use proper PostgreSQL JSON text extraction and casting for ordering
                from sqlalchemy import DateTime, cast, text

                query_stmt = (
                    select(SemanticMemoryItem)
                .where(SemanticMemoryItem.user_id == user.id, SemanticMemoryItem.is_deleted.is_(False))
                    .where(SemanticMemoryItem.organization_id == organization_id)
                    .order_by(
                        cast(
                            text("semantic_memory.last_modify ->> 'timestamp'"),
                            DateTime,
                        ).desc()
                    )
                )

                from mirix.database.filter_tags_query import apply_memory_filters

                query_stmt = apply_memory_filters(
                    query_stmt, SemanticMemoryItem, filter_tags, scopes=scopes
                )

                if limit:
                    query_stmt = query_stmt.limit(limit)
                result = await session.execute(query_stmt)
                semantic_items = result.scalars().all()
                logger.debug(
                    "PostgreSQL returned %d semantic items (filter_tags=%s)",
                    len(semantic_items),
                    filter_tags,
                )
                return [item.to_pydantic() for item in semantic_items]

            else:
                base_query = (
                    select(
                        SemanticMemoryItem.id.label("id"),
                        SemanticMemoryItem.created_at.label("created_at"),
                        SemanticMemoryItem.name.label("name"),
                        SemanticMemoryItem.summary.label("summary"),
                        SemanticMemoryItem.details.label("details"),
                        SemanticMemoryItem.source.label("source"),
                        SemanticMemoryItem.name_embedding.label("name_embedding"),
                        SemanticMemoryItem.summary_embedding.label("summary_embedding"),
                        SemanticMemoryItem.details_embedding.label("details_embedding"),
                        SemanticMemoryItem.embedding_config.label("embedding_config"),
                        SemanticMemoryItem.organization_id.label("organization_id"),
                        SemanticMemoryItem.last_modify.label("last_modify"),
                        SemanticMemoryItem.user_id.label("user_id"),
                        SemanticMemoryItem.agent_id.label("agent_id"),
                        # source_refs / prior_values are non-nullable on the
                        # Pydantic schema; selecting them explicitly avoids
                        # to_pydantic() passing None and failing validation.
                        SemanticMemoryItem.source_refs.label("source_refs"),
                        SemanticMemoryItem.prior_values.label("prior_values"),
                    )
                    .where(SemanticMemoryItem.user_id == user.id)
                    .where(SemanticMemoryItem.organization_id == organization_id)
                )

                from mirix.database.filter_tags_query import apply_memory_filters

                base_query = apply_memory_filters(
                    base_query, SemanticMemoryItem, filter_tags, scopes=scopes
                )

                if search_method == "embedding":
                    embed_query = True
                    embedding_config = agent_state.embedding_config

                    main_query = await build_query(
                        base_query=base_query,
                        query_text=query,
                        embedded_text=embedded_text,
                        embed_query=embed_query,
                        embedding_config=embedding_config,
                        search_field=eval("SemanticMemoryItem." + search_field + "_embedding"),
                        target_class=SemanticMemoryItem,
                        similarity_threshold=similarity_threshold,
                    )

                elif search_method == "string_match":
                    search_field = eval("SemanticMemoryItem." + search_field)
                    main_query = base_query.where(func.lower(search_field).contains(query.lower()))

                elif search_method == "bm25":
                    # Check if we're using PostgreSQL - use native full-text search if available
                    if settings.mirix_pg_uri_no_default:
                        # Use PostgreSQL native full-text search
                        return await self._postgresql_fulltext_search(
                            session,
                            base_query,
                            query,
                            search_field,
                            limit,
                            user.id,
                            filter_tags=filter_tags,
                            scopes=scopes,
                        )
                    else:
                        # Fallback to in-memory BM25 for SQLite (legacy method)
                        # Load all candidate items (memory-intensive, kept for
                        # compatibility). Mirror base_query's WHERE set (org +
                        # filter_tags + scopes) so the SQLite fallback enforces
                        # the SAME scope filtering as the PG/other paths.
                        candidate_query = (
                            select(SemanticMemoryItem)
                            .where(SemanticMemoryItem.user_id == user.id)
                            .where(SemanticMemoryItem.organization_id == organization_id)
                        )
                        candidate_query = apply_memory_filters(
                            candidate_query, SemanticMemoryItem, filter_tags, scopes=scopes
                        )
                        result = await session.execute(candidate_query)
                        all_items = result.scalars().all()

                        if not all_items:
                            return []

                        if has_han(query):
                            documents = [
                                (getattr(item, search_field) or "") if search_field in ('name', 'summary', 'details', 'source') else (item.name or "")
                                for item in all_items
                            ]
                            return [all_items[index].to_pydantic() for index in han_search.rank_documents(documents, query, limit)]

                        # Prepare documents for BM25
                        documents = []
                        valid_items = []

                        for item in all_items:
                            # Determine which field to use for search
                            if search_field and hasattr(item, search_field):
                                text_to_search = getattr(item, search_field) or ""
                            else:
                                text_to_search = item.name or ""

                            # Preprocess the text into tokens
                            tokens = self._preprocess_text_for_bm25(text_to_search)

                            # Only include items that have tokens after preprocessing
                            if tokens:
                                documents.append(tokens)
                                valid_items.append(item)

                        if not documents:
                            return []

                        # Initialize BM25 with the documents
                        bm25 = BM25Okapi(documents)

                        # Preprocess the query
                        query_tokens = self._preprocess_text_for_bm25(query)

                        if not query_tokens:
                            # If query has no valid tokens, return most recent items
                            return [item.to_pydantic() for item in valid_items[:limit]]

                        # Get BM25 scores for all documents
                        scores = bm25.get_scores(query_tokens)

                        # Create scored items list
                        scored_items = list(zip(scores, valid_items))

                        # Sort by BM25 score in descending order
                        scored_items.sort(key=lambda x: x[0], reverse=True)

                        # Get top items based on limit
                        top_items = [item for score, item in scored_items[:limit]]
                        semantic_items = top_items

                        # Return the list after converting to Pydantic
                        return [item.to_pydantic() for item in semantic_items]

                elif search_method == "fuzzy_match":
                    # Fuzzy matching: load all candidate items into memory and compute a fuzzy match score.
                    # Mirror base_query's WHERE set (org + filter_tags + scopes)
                    # so fuzzy reads enforce the SAME scope filtering.
                    candidate_query = (
                        select(SemanticMemoryItem)
                        .where(SemanticMemoryItem.user_id == user.id)
                        .where(SemanticMemoryItem.organization_id == organization_id)
                    )
                    candidate_query = apply_memory_filters(
                        candidate_query, SemanticMemoryItem, filter_tags, scopes=scopes
                    )
                    result = await session.execute(candidate_query)
                    all_items = result.scalars().all()
                    scored_items = []
                    for item in all_items:
                        # Determine which field to use:
                        # 1. If a search_field is provided (e.g., "concept" or "summary") and exists in the item, use it.
                        # 2. Otherwise, default to using the "concept" field.
                        if search_field and hasattr(item, search_field):
                            text_to_search = getattr(item, search_field)
                        else:
                            text_to_search = item.name
                        # Compute the fuzzy matching score using partial_ratio for better short-to-long matching.
                        score = fuzz.partial_ratio(query.lower(), text_to_search.lower())
                        scored_items.append((score, item))

                    # Sort items descending by score and pick the top ones.
                    scored_items.sort(key=lambda x: x[0], reverse=True)
                    top_items = [item for score, item in scored_items[:limit]]
                    return [item.to_pydantic() for item in top_items]

                if limit:
                    main_query = main_query.limit(limit)

                result = await session.execute(main_query)
                results = result.all()

                semantic_items = []
                for row in results:
                    data = dict(row._mapping)
                    semantic_items.append(SemanticMemoryItem(**data))

                return [item.to_pydantic() for item in semantic_items]

    @enforce_types
    async def insert_semantic_item(
        self,
        actor: PydanticClient,
        agent_state: AgentState,
        agent_id: str,
        name: str,
        summary: str,
        details: Optional[str],
        source: Optional[str],
        organization_id: str,
        filter_tags: Optional[dict] = None,
        use_cache: bool = True,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> PydanticSemanticMemoryItem:
        """
        Create a new semantic memory entry using provided parameters.

        Auto-route: when ``filter_tags`` contains a ``source_meta`` dict
        (chunk_id / serial / occurred_at) AND ``name`` is shaped like
        ``"<entity> / <relation>"``, the call is forwarded to
        ``upsert_with_conflict_resolution`` for deterministic merge with
        ``prior_values`` history. Otherwise the legacy free-form path is
        used unchanged.
        """
        # ---- conflict-resolution auto-route ------------------------------
        source_meta = (filter_tags or {}).get("source_meta")
        if settings.graph_pipeline and source_meta and isinstance(name, str) and " / " in name:
            entity, _, relation = name.partition(" / ")
            entity, relation = entity.strip(), relation.strip()
            if entity and relation:
                # The ``source_meta`` dict is the per-ingest payload sent by
                # the client. Carry every field through as the source_ref
                # so the ordering tuple (occurred_at > serial > created_at)
                # in the manager can use whichever fields are present.
                return await self.upsert_with_conflict_resolution(
                    actor=actor,
                    agent_state=agent_state,
                    agent_id=agent_id,
                    entity=entity,
                    relation=relation,
                    value=summary,
                    source_ref=dict(source_meta),
                    organization_id=organization_id,
                    extra_filter_tags={
                        k: v for k, v in (filter_tags or {}).items() if k != "source_meta"
                    },
                    use_cache=use_cache,
                    client_id=client_id,
                    user_id=user_id,
                )
        try:
            # Set defaults for required fields
            from mirix.services.user_manager import UserManager

            if client_id is None:
                client_id = actor.id
            if user_id is None:
                user_id = UserManager.ADMIN_USER_ID
                logger.debug("user_id not provided, using DEFAULT_USER_ID: %s", user_id)

            # Conditionally calculate embeddings based on BUILD_EMBEDDINGS_FOR_MEMORY flag
            if BUILD_EMBEDDINGS_FOR_MEMORY:
                # TODO: need to check if we need to chunk the text
                embed_model = await embedding_model(agent_state.embedding_config)
                name_embedding = await embed_model.get_text_embedding(name)
                summary_embedding = await embed_model.get_text_embedding(summary)
                details_embedding = await embed_model.get_text_embedding(details)
                embedding_config = agent_state.embedding_config
            else:
                name_embedding = None
                summary_embedding = None
                details_embedding = None
                embedding_config = None

            semantic_item = await self.create_item(
                item_data=PydanticSemanticMemoryItem(
                    client_id=client_id,  # Required field: client app that created this memory
                    user_id=user_id,  # Required field: end-user who owns this memory
                    agent_id=agent_id,
                    name=name,
                    summary=summary,
                    details=details,
                    source=source,
                    organization_id=organization_id,
                    details_embedding=details_embedding,
                    name_embedding=name_embedding,
                    summary_embedding=summary_embedding,
                    embedding_config=embedding_config,
                    filter_tags=filter_tags,
                ),
                actor=actor,
                use_cache=use_cache,
                client_id=client_id,
                user_id=user_id,
            )

            # Note: Item is already added to clustering tree in create_item()

            # Graph memory write path: index the new row into the hypergraph.
            # Sync hook; failures are logged and do not affect the PG insert
            # that already completed.
            if settings.enable_graph_memory:
                try:
                    from mirix.services.graph_memory_manager_v7 import V7GraphManager

                    source_meta = (
                        dict(filter_tags["source_meta"])
                        if filter_tags and isinstance(filter_tags.get("source_meta"), dict)
                        else None
                    )
                    await V7GraphManager().process_memory(
                        source_kind="semantic",
                        source_id=semantic_item.id,
                        text=(name or "") + "\n" + (summary or "") + "\n" + (details or ""),
                        title=name,
                        summary=summary,
                        source_meta=source_meta,
                        agent_state=agent_state,
                        organization_id=organization_id,
                        user_id=user_id or "unknown",
                        # Semantic knowledge is distilled from the whole dialogue,
                        # so its role provenance is "shared" (same convention as
                        # the rebuild script). The live hook previously passed
                        # nothing, losing role attribution on organic builds.
                        role="shared",
                    )
                except Exception as graph_err:
                    logger.warning("Semantic graph write failed (non-fatal): %s", graph_err)

            return semantic_item
        except Exception as e:
            raise e

    @staticmethod
    def _build_cr_filter_tags(
        entity: str,
        relation: str,
        existing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Merge the conflict-resolution lookup keys into a filter_tags dict.

        ``cr_entity`` and ``cr_relation`` are the index used by
        ``upsert_with_conflict_resolution`` to find the canonical item for a
        given (entity, relation) pair within a user_id. Other tags
        (scope, project_id, ...) are preserved.
        """
        out: Dict[str, Any] = dict(existing or {})
        out["cr_entity"] = entity
        out["cr_relation"] = relation
        return out

    @staticmethod
    def _source_ref_key(source_ref: Optional[Dict[str, Any]]) -> tuple:
        """Total ordering for source refs.

        Priority: occurred_at > serial > created_at (caller fills created_at
        when nothing else is available). All missing → very small key, so
        the caller's new ref wins ties via the explicit ``-1`` fallback.
        """
        if not source_ref:
            return (0, "", -1, "")
        # occurred_at: ISO 8601 strings compare lexicographically when in UTC.
        occurred = source_ref.get("occurred_at") or ""
        serial = source_ref.get("serial")
        created = source_ref.get("created_at") or ""
        # Each tier becomes its own sort key; "" sorts before any real value.
        return (
            1 if occurred else 0, occurred,
            1 if serial is not None else 0, serial if serial is not None else -1,
            1 if created else 0, created,
        )

    async def _find_by_entity_relation(
        self,
        entity: str,
        relation: str,
        user_id: str,
        actor: PydanticClient,
    ) -> Optional[SemanticMemoryItem]:
        """Lookup the existing canonical item for (entity, relation) under
        this user, or None. Uses the ``cr_entity`` / ``cr_relation`` keys
        the upsert path writes into ``filter_tags``.
        """
        async with self.session_maker() as session:
            # Postgres: filter_tags is JSONB; use ->> operator. SQLite path
            # falls back to a Python-side filter for the small subset that
            # already matches user_id.
            if settings.mirix_pg_uri_no_default:
                stmt = (
                    select(SemanticMemoryItem)
                    .where(SemanticMemoryItem.user_id == user_id)
                    .where(text("(filter_tags->>'cr_entity') = :ent"))
                    .where(text("(filter_tags->>'cr_relation') = :rel"))
                    .params(ent=entity, rel=relation)
                    .limit(1)
                )
                result = await session.execute(stmt)
                row = result.scalar_one_or_none()
                return row
            # SQLite fallback
            stmt = select(SemanticMemoryItem).where(
                SemanticMemoryItem.user_id == user_id
            )
            result = await session.execute(stmt)
            for row in result.scalars().all():
                ft = row.filter_tags or {}
                if ft.get("cr_entity") == entity and ft.get("cr_relation") == relation:
                    return row
            return None

    async def upsert_with_conflict_resolution(
        self,
        actor: PydanticClient,
        agent_state: AgentState,
        agent_id: str,
        entity: str,
        relation: str,
        value: str,
        source_ref: Dict[str, Any],
        organization_id: str,
        status: str = "asserted",
        extra_filter_tags: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> PydanticSemanticMemoryItem:
        """Deterministic upsert of a (entity, relation, value) fact.

        Lookup the existing canonical item for this (entity, relation) and:

        - If no existing item, insert a new one with ``name = "<entity> /
          <relation>"``, ``summary = value``, ``source_refs = [source_ref]``,
          and ``filter_tags`` carrying ``cr_entity``/``cr_relation``.
        - If the new source_ref has a strictly larger sort key than the
          existing canonical's most recent ref, replace the canonical:
          old summary/source_refs move into ``prior_values`` with status
          ``"superseded"``; new value becomes the current ``summary``.
        - Otherwise append the new ref to ``prior_values`` as a late-arriving
          older version (so the audit trail is preserved without changing
          the current canonical).
        - ``status="corrected"`` forces a replace and marks the displaced
          version with ``status="corrected"`` regardless of source_ref order.

        Returns the canonical item after the upsert.

        No LLM is involved in this method — the merge is deterministic on
        the contents of ``source_ref``.
        """
        from mirix.services.user_manager import UserManager

        if client_id is None:
            client_id = actor.id
        if user_id is None:
            user_id = UserManager.ADMIN_USER_ID

        existing = await self._find_by_entity_relation(entity, relation, user_id, actor)
        merged_tags = self._build_cr_filter_tags(entity, relation, extra_filter_tags)

        if existing is None:
            # Cold path: behave like a regular insert, but seed source_refs
            # and stash the cr_entity/cr_relation in filter_tags.
            name = f"{entity} / {relation}"
            details = f"Current value: {value}"
            item = await self.insert_semantic_item(
                actor=actor,
                agent_state=agent_state,
                agent_id=agent_id,
                name=name,
                summary=value,
                details=details,
                source=str(source_ref) if source_ref else "",
                organization_id=organization_id,
                filter_tags=merged_tags,
                use_cache=use_cache,
                client_id=client_id,
                user_id=user_id,
            )
            # Patch source_refs onto the row in-place; insert_semantic_item
            # doesn't take it as a parameter to keep the legacy surface stable.
            async with self.session_maker() as session:
                db_row = await SemanticMemoryItem.read(
                    db_session=session, identifier=item.id, actor=actor
                )
                db_row.source_refs = [source_ref] if source_ref else []
                await session.commit()
                await session.refresh(db_row)
                return db_row.to_pydantic()

        # Hot path: an existing canonical exists. Compare source_refs and
        # decide whether the new ref supersedes it.
        existing_refs: List[Dict[str, Any]] = list(existing.source_refs or [])
        # The "most recent" existing ref is the max under our ordering.
        existing_top = max(existing_refs, key=self._source_ref_key) if existing_refs else None
        new_wins = (
            status == "corrected"
            or existing_top is None
            or self._source_ref_key(source_ref) > self._source_ref_key(existing_top)
        )

        async with self.session_maker() as session:
            db_row = await SemanticMemoryItem.read(
                db_session=session, identifier=existing.id, actor=actor
            )
            now_iso = datetime.now(timezone.utc).isoformat()

            if new_wins:
                # Move the current value into prior_values, swap in the new.
                prior_entry = {
                    "value": db_row.summary,
                    "source_refs": list(db_row.source_refs or []),
                    "status": "corrected" if status == "corrected" else "superseded",
                    "moved_at": now_iso,
                }
                db_row.prior_values = list(db_row.prior_values or []) + [prior_entry]
                db_row.summary = value
                db_row.details = f"Current value: {value}"
                db_row.source_refs = [source_ref] if source_ref else []
                # Keep the cr_entity/cr_relation tags intact while merging
                # any extra tags from this update.
                merged_existing = self._build_cr_filter_tags(
                    entity, relation, {**(db_row.filter_tags or {}), **(extra_filter_tags or {})}
                )
                db_row.filter_tags = merged_existing
                db_row.last_modify = {
                    "timestamp": now_iso,
                    "operation": "cr_supersede" if status != "corrected" else "cr_correct",
                }
            else:
                # Late-arriving older fact — record in prior_values, don't
                # touch the canonical.
                prior_entry = {
                    "value": value,
                    "source_refs": [source_ref] if source_ref else [],
                    "status": "superseded",
                    "moved_at": now_iso,
                    "note": "late-arrived older fact",
                }
                db_row.prior_values = list(db_row.prior_values or []) + [prior_entry]
                db_row.last_modify = {
                    "timestamp": now_iso,
                    "operation": "cr_record_late",
                }

            await session.commit()
            await session.refresh(db_row)
            return db_row.to_pydantic()

    async def delete_semantic_item_by_id(self, semantic_memory_id: str, actor: PydanticClient) -> None:
        """Delete a semantic memory item by ID (removes from cache)."""
        async with self.session_maker() as session:
            try:
                item = await SemanticMemoryItem.read(db_session=session, identifier=semantic_memory_id, actor=actor)
                # Remove from cache before hard delete
                from mirix.database.cache_provider import get_cache_provider

                cache_provider = get_cache_provider()
                if cache_provider:
                    cache_key = f"{cache_provider.SEMANTIC_PREFIX}{semantic_memory_id}"
                    await cache_provider.delete(cache_key)
                await item.hard_delete(session)
            except NoResultFound:
                raise NoResultFound(f"Semantic memory item with id {semantic_memory_id} not found.")

    @enforce_types
    async def delete_by_client_id(self, actor: PydanticClient) -> int:
        """
        Bulk delete all semantic memory records for a client (removes from Redis cache).
        Optimized with single DB query and batch Redis deletion.

        Args:
            actor: Client whose memories to delete (uses actor.id as client_id)

        Returns:
            Number of records deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Get IDs for Redis cleanup (only fetch IDs, not full objects)
            result = await session.execute(
                select(SemanticMemoryItem.id).where(SemanticMemoryItem.client_id == actor.id)
            )
            item_ids = [row[0] for row in result.all()]

            count = len(item_ids)
            if count == 0:
                return 0

            # Bulk delete in single query
            await session.execute(delete(SemanticMemoryItem).where(SemanticMemoryItem.client_id == actor.id))

            await session.commit()

        # Batch delete from Redis cache (outside of session context)
        redis_client = get_redis_client()
        if redis_client and item_ids:
            redis_keys = [f"{redis_client.SEMANTIC_PREFIX}{item_id}" for item_id in item_ids]

            # Delete in batches to avoid command size limits
            BATCH_SIZE = 1000
            for i in range(0, len(redis_keys), BATCH_SIZE):
                batch = redis_keys[i : i + BATCH_SIZE]
                await redis_client.client.delete(*batch)

        return count

    async def soft_delete_by_client_id(self, actor: PydanticClient) -> int:
        """
        Bulk soft delete all semantic memory records for a client (updates Redis cache).

        Args:
            actor: Client whose memories to soft delete (uses actor.id as client_id)

        Returns:
            Number of records soft deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Query all non-deleted records for this client (use actor.id)
            result = await session.execute(
                select(SemanticMemoryItem).where(
                    SemanticMemoryItem.client_id == actor.id,
                    SemanticMemoryItem.is_deleted == False,
                )
            )
            items = result.scalars().all()

            count = len(items)
            if count == 0:
                return 0

            # Extract IDs BEFORE committing (to avoid detached instance errors)
            item_ids = [item.id for item in items]

            # Soft delete from database (set is_deleted = True directly, don't call item.delete())
            for item in items:
                item.is_deleted = True
                item.set_updated_at()

            await session.commit()

        # Invalidate Redis cache (semantic keys are JSON type, not hash; delete to avoid WRONGTYPE)
        redis_client = get_redis_client()
        if redis_client:
            for item_id in item_ids:
                redis_key = f"{redis_client.SEMANTIC_PREFIX}{item_id}"
                try:
                    await redis_client.delete(redis_key)
                except Exception:
                    pass

        return count

    async def soft_delete_by_user_id(self, user_id: str) -> int:
        """
        Bulk soft delete all semantic memory records for a user (updates Redis cache).

        Args:
            user_id: ID of the user whose memories to soft delete

        Returns:
            Number of records soft deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Query all non-deleted records for this user
            result = await session.execute(
                select(SemanticMemoryItem).where(
                    SemanticMemoryItem.user_id == user_id,
                    SemanticMemoryItem.is_deleted == False,
                )
            )
            items = result.scalars().all()

            count = len(items)
            if count == 0:
                return 0

            # Extract IDs BEFORE committing (to avoid detached instance errors)
            item_ids = [item.id for item in items]

            # Soft delete from database (set is_deleted = True directly, don't call item.delete())
            for item in items:
                item.is_deleted = True
                item.set_updated_at()

            await session.commit()

        # Invalidate Redis cache (semantic keys are JSON type, not hash; delete to avoid WRONGTYPE)
        redis_client = get_redis_client()
        if redis_client:
            for item_id in item_ids:
                redis_key = f"{redis_client.SEMANTIC_PREFIX}{item_id}"
                try:
                    await redis_client.delete(redis_key)
                except Exception:
                    pass

        return count

    async def delete_by_user_id(self, user_id: str) -> int:
        """
        Bulk hard delete all semantic memory records for a user (removes from Redis cache).
        Optimized with single DB query and batch Redis deletion.

        Args:
            user_id: ID of the user whose memories to delete

        Returns:
            Number of records deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Get IDs for Redis cleanup (only fetch IDs, not full objects)
            result = await session.execute(
                select(SemanticMemoryItem.id).where(SemanticMemoryItem.user_id == user_id)
            )
            item_ids = [row[0] for row in result.all()]

            count = len(item_ids)
            if count == 0:
                return 0

            # Bulk delete in single query
            await session.execute(delete(SemanticMemoryItem).where(SemanticMemoryItem.user_id == user_id))

            await session.commit()

        # Batch delete from Redis cache (outside of session context)
        redis_client = get_redis_client()
        if redis_client and item_ids:
            redis_keys = [f"{redis_client.SEMANTIC_PREFIX}{item_id}" for item_id in item_ids]

            # Delete in batches to avoid command size limits
            BATCH_SIZE = 1000
            for i in range(0, len(redis_keys), BATCH_SIZE):
                batch = redis_keys[i : i + BATCH_SIZE]
                await redis_client.client.delete(*batch)

        return count

    @update_timezone
    @enforce_types
    async def list_semantic_items_by_org(
        self,
        agent_state: AgentState,
        organization_id: str,
        query: str = "",
        embedded_text: Optional[List[float]] = None,
        search_field: str = "",
        search_method: str = "embedding",
        limit: Optional[int] = 50,
        timezone_str: str = None,
        filter_tags: Optional[dict] = None,
        scopes: Optional[List[str]] = None,
        use_cache: bool = True,
        similarity_threshold: Optional[float] = None,
    ) -> List[PydanticSemanticMemoryItem]:
        """List semantic memory items across ALL users in an organization."""
        from mirix.database.redis_client import get_redis_client

        redis_client = get_redis_client()

        if use_cache and redis_client and not (search_method == "bm25" and has_han(query)):
            try:
                if not query or query == "":
                    results = await redis_client.search_recent_by_org(
                        index_name=redis_client.SEMANTIC_INDEX,
                        limit=limit or 50,
                        organization_id=organization_id,
                        sort_by="created_at_ts",
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    if results:
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]
                elif search_method == "embedding":
                    if embedded_text is None:
                        import numpy as np

                        from mirix.constants import MAX_EMBEDDING_DIM
                        from mirix.embeddings import embedding_model

                        embedded_text = await (await embedding_model(agent_state.embedding_config)).get_text_embedding(query)
                        embedded_text = np.array(embedded_text)
                        embedded_text = np.pad(
                            embedded_text,
                            (0, MAX_EMBEDDING_DIM - embedded_text.shape[0]),
                            mode="constant",
                        ).tolist()

                    vector_field = (
                        f"{search_field}_embedding"
                        if search_field in ["name", "summary", "details"]
                        else "details_embedding"
                    )
                    results = await redis_client.search_vector_by_org(
                        index_name=redis_client.SEMANTIC_INDEX,
                        embedding=embedded_text,
                        vector_field=vector_field,
                        limit=limit or 50,
                        organization_id=organization_id,
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    if results:
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]
                else:
                    results = await redis_client.search_text_by_org(
                        index_name=redis_client.SEMANTIC_INDEX,
                        query_text=query,
                        search_field=search_field or "details",
                        search_method=search_method,
                        limit=limit or 50,
                        organization_id=organization_id,
                        filter_tags=filter_tags,
                        scopes=scopes,
                    )
                    if results:
                        results = redis_client.clean_redis_fields(results)
                        return [PydanticSemanticMemoryItem(**item) for item in results]
            except Exception as e:
                logger.warning("Cache search failed: %s", e)

        async with self.session_maker() as session:
            # Return full SemanticMemoryItem objects, not individual columns
            base_query = select(SemanticMemoryItem).where(SemanticMemoryItem.organization_id == organization_id)

            from mirix.database.filter_tags_query import apply_memory_filters

            base_query = apply_memory_filters(
                base_query, SemanticMemoryItem, filter_tags, scopes=scopes
            )

            # Handle empty query - fall back to recent sort
            if not query or query == "":
                base_query = base_query.order_by(SemanticMemoryItem.created_at.desc())
                if limit:
                    base_query = base_query.limit(limit)
                result = await session.execute(base_query)
                items = result.scalars().all()
                return [item.to_pydantic() for item in items]

            # Embedding search
            if search_method == "embedding":
                import numpy as np

                from mirix.constants import MAX_EMBEDDING_DIM
                from mirix.embeddings import embedding_model

                embedding_config = agent_state.embedding_config
                if embedded_text is None:
                    embedded_text = await (await embedding_model(embedding_config)).get_text_embedding(query)

                # Pad to MAX_EMBEDDING_DIM so query vector matches DB column dimension (pgvector requirement)
                embedded_text = np.array(embedded_text)
                if embedded_text.shape[0] != MAX_EMBEDDING_DIM:
                    embedded_text = np.pad(
                        embedded_text,
                        (0, MAX_EMBEDDING_DIM - embedded_text.shape[0]),
                        mode="constant",
                    ).tolist()
                else:
                    embedded_text = embedded_text.tolist()

                # Determine which embedding field to search
                if search_field == "name":
                    embedding_field = SemanticMemoryItem.name_embedding
                elif search_field == "summary":
                    embedding_field = SemanticMemoryItem.summary_embedding
                elif search_field == "details":
                    embedding_field = SemanticMemoryItem.details_embedding
                else:
                    embedding_field = SemanticMemoryItem.details_embedding

                embedding_query_field = embedding_field.cosine_distance(embedded_text).label("distance")
                base_query = base_query.add_columns(embedding_query_field)

                # Apply similarity threshold if provided
                if similarity_threshold is not None:
                    base_query = base_query.where(embedding_query_field < similarity_threshold)

                base_query = base_query.order_by(embedding_query_field)

            # BM25 search
            elif search_method == "bm25":
                from sqlalchemy import func

                # Determine search field
                if search_field == "name":
                    text_field = SemanticMemoryItem.name
                elif search_field == "summary":
                    text_field = SemanticMemoryItem.summary
                elif search_field == "details":
                    text_field = SemanticMemoryItem.details
                else:
                    text_field = SemanticMemoryItem.details

                if has_han(query):
                    if not settings.mirix_pg_uri_no_default:
                        return await han_search.sqlite_keyword_rows(session, base_query, text_field.key, query, limit)
                    base_query = han_search.pg_keyword_order(base_query, text_field, query)
                else:
                    tsquery = func.plainto_tsquery("english", query)
                    tsvector = func.to_tsvector("english", text_field)
                    rank = func.ts_rank_cd(tsvector, tsquery).label("rank")

                    base_query = base_query.add_columns(rank).where(tsvector.op("@@")(tsquery)).order_by(rank.desc())

            if limit:
                base_query = base_query.limit(limit)

            result = await session.execute(base_query)
            items = result.scalars().all()
            return [item.to_pydantic() for item in items]
