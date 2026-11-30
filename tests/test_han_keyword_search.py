from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mirix.database import redis_client
from mirix.orm.episodic_memory import EpisodicEvent
from mirix.orm.knowledge_vault import KnowledgeVaultItem
from mirix.orm.organization import Organization
from mirix.orm.procedural_memory import ProceduralMemoryItem
from mirix.orm.resource_memory import ResourceMemoryItem
from mirix.orm.semantic_memory import SemanticMemoryItem
from mirix.orm.user import User as UserRow
from mirix.schemas.agent import AgentState
from mirix.schemas.user import User
from mirix.services.episodic_memory_manager import EpisodicMemoryManager
from mirix.services.han_keyword_search import query_terms, rank_documents
from mirix.services.knowledge_vault_manager import KnowledgeVaultManager
from mirix.services.procedural_memory_manager import ProceduralMemoryManager
from mirix.services.resource_memory_manager import ResourceMemoryManager
from mirix.services.semantic_memory_manager import SemanticMemoryManager
from mirix.services.skill_retrieval import _bm25_scores, _sqlite_corpus


@pytest.mark.parametrize(
    ("query", "documents"),
    [
        ("青岚7号", ["昨晚白汀7号离开月湾", "青岚7号停靠云汀港", "旁边出现北风70号"]),
        ("中文RAG检索", ["英文RAG召回取得结果", "我们完成了中文RAG检索的验证", "昨天讨论了模型"]),
        ("林禾", ["昨夜林舟到达星港", "林禾就在星港上岸", "今天去度假"]),
    ],
)
def test_han_keyword_ranking_keeps_identity_context(query, documents):
    assert rank_documents(documents, query, 3) == [1]


def test_han_terms_keep_latin_runs_and_drop_uninformative_numeric_suffix():
    assert query_terms("中文RAG检索") == ["中文", "文rag", "rag检", "检索"]
    assert query_terms("青岚7号") == ["青岚", "岚7"]
    assert query_terms("7号") == ["7号"]
    assert rank_documents(["林禾完成了记录"], "从何处来", 3) == []


@pytest.mark.parametrize(("query", "target"), [("猫", 0), ("茶", 1)])
def test_single_han_keyword_matches_a_character_in_continuous_text(query, target):
    documents = ["档案记载林禾养了一只猫。", "林禾购买了绿茶。", "昨夜林禾到达星港。"]
    assert query_terms(query) == [query]
    assert rank_documents(documents, query, 3) == [target]
    rows = [
        SimpleNamespace(id=str(i), name="record", triggers=[], description=body, retrieval_embedding=None)
        for i, body in enumerate(documents)
    ]
    corpus = _sqlite_corpus(rows, query, None)
    assert {key for key, score in _bm25_scores(corpus).items() if score > 0} == {str(target)}


def _memory_rows():
    cases = [
        (
            SemanticMemoryItem,
            SemanticMemoryManager,
            "list_semantic_items",
            "summary",
            dict(name="Record", details="", source="synthetic", source_refs=[{"turn_id": 1}]),
        ),
        (
            EpisodicEvent,
            EpisodicMemoryManager,
            "list_episodic_memory",
            "summary",
            dict(
                occurred_at=datetime(2025, 5, 3),
                actor="林禾",
                event_type="visit",
                details="",
                source_refs=[{"turn_id": 1}],
            ),
        ),
        (
            ResourceMemoryItem,
            ResourceMemoryManager,
            "list_resources",
            "summary",
            dict(title="Record", content="", resource_type="text"),
        ),
        (
            KnowledgeVaultItem,
            KnowledgeVaultManager,
            "list_knowledge",
            "caption",
            dict(entry_type="bookmark", source="synthetic", sensitivity="low", secret_value="synthetic sample"),
        ),
        (
            ProceduralMemoryItem,
            ProceduralMemoryManager,
            "list_procedures",
            "instructions",
            dict(name="record", description="Record", version="0.1.0", entry_type="workflow"),
        ),
    ]
    return cases


@pytest.mark.asyncio
async def test_han_keyword_managers_keep_scopes_and_search_fields(tmp_path, monkeypatch):
    from db_isolation import isolated_database

    from mirix.server import server

    # A positive cache hit must not short-circuit the authoritative Han lane.
    stale = AsyncMock(side_effect=AssertionError("Redis must not rank Han keywords"))
    monkeypatch.setattr(
        redis_client,
        "get_redis_client",
        lambda: SimpleNamespace(
            search_text=stale,
            search_text_by_org=stale,
        ),
    )
    org = f"org-{uuid4().hex}"
    uid = f"user-{uuid4().hex}"
    user = User(id=uid, organization_id=org, name="Synthetic User", timezone="UTC")
    agent = AgentState.model_construct(embedding_config=None)
    async with isolated_database(tmp_path):
        async with server.db_context() as session:
            session.add(Organization(id=org, name="Synthetic Org"))
            await session.flush()
            session.add(UserRow(id=uid, organization_id=org, name="Synthetic User", timezone="UTC", status="active"))
            await session.flush()
            for model, _, _, field, attributes in _memory_rows():
                for label, scope, content in (
                    ("target", "review", "档案记载林禾昨夜到达星港，带了猫粮和绿茶。"),
                    ("private", "private", "林禾带了猫粮和绿茶。"),
                    ("distractor", "review", "林舟今天在云汀。"),
                ):
                    row = dict(attributes)
                    if model is ProceduralMemoryItem:
                        row["name"] += "-" + label
                    session.add(
                        model(
                            id=f"{uid}-{label}",
                            user_id=uid,
                            organization_id=org,
                            created_at=datetime(2025, 5, 3),
                            filter_tags={"scope": scope},
                            **{field: content},
                            **row,
                        )
                    )
            await session.commit()

        for model, manager_type, method, field, _ in _memory_rows():
            manager = manager_type()
            for query in ("林禾后来去了哪里？", "猫", "茶"):
                params = dict(
                    agent_state=agent,
                    query=query,
                    search_field=field,
                    search_method="bm25",
                    limit=3,
                    timezone_str="UTC",
                    scopes=["review"],
                )
                items = await getattr(manager, method)(user=user, **params)
                assert [row.id for row in items] == [f"{uid}-target"], model.__name__
                by_org = await getattr(manager, method + "_by_org")(organization_id=org, **params)
                assert [row.id for row in by_org] == [f"{uid}-target"], model.__name__
                if model in (EpisodicEvent, SemanticMemoryItem):
                    assert items[0].source_refs == [{"turn_id": 1}]
    stale.assert_not_awaited()
