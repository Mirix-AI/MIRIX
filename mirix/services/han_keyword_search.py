"""Han keyword segmentation for the existing SQLite and PostgreSQL rankers."""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi
from sqlalchemy import column, false, func, literal_column, text
from sqlalchemy.dialects.postgresql import TSVECTOR

from mirix.services.unicode_search import (
    HAN,
    has_han,
    literal_span,
    normalized_text,
    word_tokens,
)

# Same unit boundaries as the Python tokenizer. Keep punctuation while finding
# adjacent pairs so no token spans a separator.
_PG_UNITS = rf"({HAN})|((?:(?!{HAN})[[:alnum:]])+)|."
_MAX_TERMS = 32


def is_single_han_keyword(query: str) -> bool:
    value = normalized_text(query)
    return len(value) == 1 and has_han(value)


def query_terms(query: str, *, limit: int | None = _MAX_TERMS) -> list[str]:
    terms = list(dict.fromkeys(word_tokens(query, han_unigrams=is_single_han_keyword(query))))
    # A shared numeric suffix such as "7号" is not evidence by itself.
    informative = [term for term in terms if not term[0].isdigit()]
    return (informative or terms)[:limit]


def rank_documents(documents: Sequence[str], query: str, limit: int | None) -> list[int]:
    terms = query_terms(query)
    han_unigrams = is_single_han_keyword(query)
    tokenized = [list(word_tokens(document, han_unigrams=han_unigrams)) for document in documents]
    if not terms or not any(tokenized):
        return []
    term_set = set(terms)
    scores = BM25Okapi(tokenized).get_scores(terms)
    exact_query = normalized_text(query)
    ranking = []
    for index, (tokens, score) in enumerate(zip(tokenized, scores)):
        overlap = term_set.intersection(tokens)
        if overlap:
            exact = literal_span(normalized_text(documents[index]), exact_query) is not None
            ranking.append((exact, overlap == term_set, float(score), len(overlap), -index))
    if any(exact or full for exact, full, *_ in ranking):
        ranking = [item for item in ranking if item[0] or item[1]]
    return [-item[-1] for item in sorted(ranking, reverse=True)[:limit]]


def pg_normalized(column_sql: str) -> str:
    return f"normalize(lower(coalesce({column_sql}, '')))"


def pg_vector(column_sql: str, *, han_unigrams: bool = False) -> str:
    """Native FTS over adjacent Han units; schema and English indexes stay intact."""
    value = pg_normalized(column_sql)
    token = "unit" if han_unigrams else """CASE
        WHEN (is_han OR following_han) AND following IS NOT NULL THEN unit || following
        WHEN NOT is_han AND NOT coalesce(previous_han, false) THEN unit
    END"""
    return f"""to_tsvector('simple', coalesce((
        SELECT string_agg({token}, ' ' ORDER BY pos)
        FROM (
            SELECT coalesce(part[1], part[2]) AS unit, part[1] IS NOT NULL AS is_han,
                   lag(part[1] IS NOT NULL) OVER w AS previous_han,
                   lead(coalesce(part[1], part[2])) OVER w AS following,
                   lead(part[1] IS NOT NULL) OVER w AS following_han, pos
            FROM regexp_matches({value}, '{_PG_UNITS}', 'g') WITH ORDINALITY AS parts(part, pos)
            WINDOW w AS (ORDER BY pos)
        ) AS units
    ), ''))"""


def tsquery(terms: Sequence[str], operator: str) -> str:
    # The tokenizer returns alphanumeric units only, with no tsquery syntax.
    return f" {operator} ".join(f"'{term}'" for term in terms)


def _pg_literal_pattern(value: str) -> str:
    # Han can touch other Han text, but a Latin or numeric unit is atomic.
    non_han_word = rf"(?:(?!{HAN})[[:alnum:]])"
    left = rf"(?<!{non_han_word})" if value[0].isalnum() and not has_han(value[0]) else ""
    right = rf"(?!{non_han_word})" if value[-1].isalnum() and not has_han(value[-1]) else ""
    return left + re.escape(value) + right


def pg_query_params(query: str, terms: Sequence[str]) -> dict:
    boundaries = [_pg_literal_pattern(term) if not all(has_han(ch) for ch in term) else "" for term in terms]
    return {
        "han_terms": list(terms),
        "han_bounds": boundaries,
        "han_any": "|".join(re.escape(term) for term in terms),
        "han_exact": _pg_literal_pattern(normalized_text(query)),
    }


def _pg_query_vector(column_sql: str) -> str:
    value = pg_normalized(column_sql)
    # Ordinary memory search only needs matched lexemes. Project their first
    # document positions instead of segmenting every character of every row.
    # Full weighted frequencies still use pg_vector() for procedural BM25.
    return f"""(
        SELECT CASE WHEN body ~ :han_any THEN CAST(coalesce((
            SELECT string_agg(quote_literal(term) || ':' || least(pos, 16383), ' ')
            FROM unnest(CAST(:han_terms AS text[]), CAST(:han_bounds AS text[])) AS wanted(term, boundary)
            CROSS JOIN LATERAL (SELECT strpos(body, term) AS pos OFFSET 0) AS located
            WHERE CASE WHEN pos > 0 THEN boundary = '' OR body ~ boundary ELSE false END
        ), '') AS tsvector) ELSE CAST('' AS tsvector) END
        FROM (SELECT {value} AS body OFFSET 0) AS memory_text
    )"""


def pg_fulltext(search_field: str, columns: Sequence[str]) -> tuple[str, str]:
    fields = [search_field] if search_field in columns else list(columns)
    vectors = [_pg_query_vector(field) for field in fields]
    if len(fields) == 1:
        vector = vectors[0]
    else:
        vector = "(" + " || ".join(f"setweight({part}, '{weight}')" for part, weight in zip(vectors, "ABCD")) + ")"
    fts = "to_tsquery('simple', :tsquery)"
    exact = " OR ".join(f"{pg_normalized(field)} ~ :han_exact" for field in fields)
    rank = f"(CASE WHEN {exact} THEN 1.0 ELSE 0 END + ts_rank_cd({vector}, {fts}, 32))"
    return vector, rank


def pg_keyword_order(stmt, text_field, query: str):
    """Apply Han matching to an already-scoped SQLAlchemy organization query."""
    terms = query_terms(query)
    if not terms:
        return stmt.where(false())
    field = str(text_field.expression)
    params = pg_query_params(query, terms)
    vector = (
        text("SELECT " + _pg_query_vector(field))
        .bindparams(han_terms=params["han_terms"], han_bounds=params["han_bounds"], han_any=params["han_any"])
        .columns(column("vector", TSVECTOR))
        .scalar_subquery()
    )
    keyword_query = func.to_tsquery(literal_column("'simple'"), tsquery(terms, "|"))
    value = literal_column(pg_normalized(field))
    return stmt.where(vector.op("@@")(keyword_query)).order_by(
        value.op("~")(params["han_exact"]).desc(),
        func.ts_rank_cd(vector, keyword_query).desc(),
    )


async def sqlite_keyword_rows(session, stmt, field: str, query: str, limit: int | None):
    rows = (await session.execute(stmt)).scalars().all()
    documents = [getattr(row, field) or "" for row in rows]
    return [rows[index].to_pydantic() for index in rank_documents(documents, query, limit)]
