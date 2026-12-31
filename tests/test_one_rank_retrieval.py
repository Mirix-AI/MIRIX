"""Tests for opt-in unified cross-type ranked retrieval (one_rank) and vault_values."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import mirix.embeddings as embeddings_module
import mirix.orm  # noqa: F401 -- register every ORM class before create_all
from mirix import constants
from mirix.client import MirixClient
from mirix.client.render import RENDER_ORDER, render_retrieved_memories
from mirix.orm.base import Base
from mirix.orm.block import Block as BlockORM
from mirix.orm.episodic_memory import EpisodicEvent as EpisodicORM
from mirix.orm.knowledge_vault import KnowledgeVaultItem as VaultORM
from mirix.orm.organization import Organization as OrganizationORM
from mirix.orm.procedural_memory import ProceduralMemoryItem as ProceduralORM
from mirix.orm.resource_memory import ResourceMemoryItem as ResourceORM
from mirix.orm.semantic_memory import SemanticMemoryItem as SemanticORM
from mirix.orm.user import User as UserORM
from mirix.schemas.agent import AgentState, AgentType
from mirix.schemas.client import Client as PydanticClient
from mirix.schemas.embedding_config import EmbeddingConfig
from mirix.schemas.llm_config import LLMConfig
from mirix.server import rest_api
from mirix.services import one_rank, one_rank_vectors, vault_values
from mirix.services.user_manager import UserManager
from mirix.settings import settings

SCOPE = "test"


class _Spy:
    def __init__(self, name: str):
        self.name = name
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, method: str):
        if method.startswith("_"):
            raise AttributeError(method)

        async def call(*args, **kwargs):
            self.calls.append((method, kwargs))
            if method == "get_total_number_of_items":
                return 0
            return []

        return call


class _DeterministicEmbedder:
    """Tiny 3D embedder keyed by topic keywords for repeatable cosine tests."""

    def __init__(self):
        self.calls: list[str] = []

    async def get_text_embedding(self, text: str) -> list[float]:
        self.calls.append(text)
        low = text.lower()
        if any(tok in low for tok in ("printer", "receipt", "cable")):
            return [1.0, 0.0, 0.0]
        if any(tok in low for tok in ("h100", "gpu", "显卡", "价格")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def _make_config(model: str = "fake-embed", dim: int = 3) -> EmbeddingConfig:
    return EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_endpoint="http://127.0.0.1:9/v1",
        embedding_model=model,
        embedding_dim=dim,
    )


class TestWordsAndPassages:
    def test_english_compound_and_plural_tokens(self):
        assert one_rank.words("Saved plan_01.txt at 9:30") == [
            "saved",
            "plan_01.txt",
            "plan",
            "01",
            "txt",
            "9:30",
            "9",
            "30",
        ]
        assert one_rank.words("two classes, 5 buses a b") == [
            "two",
            "classe",
            "5",
            "buse",
        ]
        assert one_rank.words("") == []

    def test_cjk_bigrams_and_mixed_text(self):
        assert one_rank.words("显卡价格是多少？") == [
            "显卡",
            "卡价",
            "价格",
            "格是",
            "是多",
            "多少",
        ]
        assert one_rank.words("用GPU训练") == ["用", "gpu", "训练"]
        assert one_rank.words("价格:3000元") == ["价格", "3000", "元"]

    def test_passages_keep_short_lines_and_split_long_lines(self):
        table = "\n".join(f"Row {n} | cedar {n} | {n}.50" for n in range(60))
        chunks = one_rank.passages(table)
        assert len(chunks) > 3
        assert "\n".join(chunks) == table
        assert all(len(c) <= one_rank.PASSAGE_CHARS for c in chunks)

        long_en = "One short sentence stands here. " * 40
        long_zh = "这里有一句很短的话。" * 90
        assert all(len(p) <= one_rank.PASSAGE_CHARS for p in one_rank.passages(long_en))
        assert all(len(p) <= one_rank.PASSAGE_CHARS for p in one_rank.passages(long_zh))
        assert one_rank.passages("") == []

    def test_title_only_record_is_not_dropped(self):
        row = SimpleNamespace(summary="Printer rebooted", details="")
        assert one_rank._texts("episodic", row, ("summary", "details")) == [
            "Printer rebooted"
        ]
        empty_row = SimpleNamespace(summary="", details="")
        assert one_rank._texts("episodic", empty_row, ("summary", "details")) == []

    def test_bm25_and_hybrid_rrf_and_repeat_dedup(self):
        assert one_rank.bm25("printer", []) == []
        assert one_rank.bm25("printer", [[], []]) == [0.0, 0.0]

        docs = [
            one_rank.words("printer stops after third receipt when loose cable disconnects"),
            one_rank.words("printer stops after third receipt when loose cable disconnects"),
            one_rank.words("cafeteria serves tomato soup"),
        ]
        vecs = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
        q_vec = np.asarray([1.0, 0.0], dtype=np.float32)

        bm25_only = one_rank.rank("printer receipt", None, None, docs)
        assert [i for i, _ in bm25_only] == [0, 1]

        hybrid = one_rank.rank("printer receipt", q_vec, vecs, docs)
        assert hybrid[0][0] == 0
        assert hybrid[0][1] > hybrid[1][1]
        # Zero vector does not produce NaN.
        zero_res = one_rank.rank(
            "printer", np.asarray([0.0, 0.0], dtype=np.float32), vecs, docs
        )
        assert all(np.isfinite(score) for _, score in zero_res)

        deduped = one_rank.without_repeats(hybrid, docs)
        assert [i for i, _ in deduped] == [0]

        partial_docs = [
            one_rank.words("printer stops after third receipt"),
            one_rank.words("printer stops after third receipt too"),
        ]
        assert [i for i, _ in one_rank.without_repeats([(0, 1.0), (1, 0.9)], partial_docs)] == [0, 1]


class TestVaultValues:
    @pytest.mark.parametrize(
        "caption,value,entry_type,sensitivity",
        [
            ("Office address", "123 Peach St", "address", "low"),
            ("Order number", "1047609281736", "order", "low"),
            ("H100 rate", "$2.60/hr", "price", "low"),
        ],
    )
    def test_non_secrets_are_shown(self, caption, value, entry_type, sensitivity):
        assert vault_values.is_secret(value, caption, entry_type, sensitivity) is False
        assert (
            vault_values.with_value(caption, value, entry_type, sensitivity)
            == f"{caption}: {value}"
        )

    @pytest.mark.parametrize(
        "caption,value,entry_type,sensitivity",
        [
            ("Wi-Fi note", "summer2026", "note", "high"),
            ("GitHub API key", "plain-text", "note", "low"),
            ("Backup", "hello", "credential", "low"),
            ("Note", "sk-proj-1234567890abcdefghijklmnop", "note", "low"),
            ("Note", "ghp_1234567890abcdefghij", "note", "low"),
            ("Note", "xoxb-1234567890-abcdef", "note", "low"),
            ("Note", "AKIAIOSFODNN7EXAMPLE", "note", "low"),
            ("Note", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc", "note", "low"),
            ("Note", "DE89 3704 0044 0532 0130 00", "note", "low"),
            ("Note", "https://alice:hunter2@example.com/db", "note", "low"),
            ("Note", "-----BEGIN RSA PRIVATE KEY-----\nMIIE", "note", "low"),
            ("Note", "password is my-secret-value", "note", "low"),
            ("Note", "4111 1111 1111 1111", "note", "low"),
        ],
    )
    def test_secrets_are_masked(self, caption, value, entry_type, sensitivity):
        assert vault_values.is_secret(value, caption, entry_type, sensitivity) is True
        assert (
            vault_values.with_value(caption, value, entry_type, sensitivity)
            == f"{caption}: {vault_values.HIDDEN}"
        )

    def test_empty_value_returns_caption(self):
        assert vault_values.with_value("Bookmark", "", "bookmark", "low") == "Bookmark"


class TestVectorCache:
    def setup_method(self):
        one_rank_vectors.clear_local_cache()

    def test_keys_depend_on_config_and_text(self):
        c1 = _make_config("model-a", 3)
        c2 = _make_config("model-b", 3)
        k1 = one_rank_vectors._keys(c1, ["hello", "world"])
        k2 = one_rank_vectors._keys(c2, ["hello"])
        assert k1["hello"] != k1["world"]
        assert k1["hello"] != k2["hello"]

    def test_local_cache_lru_eviction(self, monkeypatch):
        monkeypatch.setattr(one_rank_vectors, "LOCAL_LIMIT", 2)
        v = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        one_rank_vectors._remember({b"a": v, b"b": v})
        one_rank_vectors._remember({b"a": v})  # touch a
        one_rank_vectors._remember({b"c": v})  # evicts b
        assert list(one_rank_vectors._local.keys()) == [b"a", b"c"]

    @pytest.mark.asyncio
    async def test_embed_fallbacks_and_cache_hit_skips_model_factory(self, monkeypatch):
        cfg = _make_config()
        assert await one_rank_vectors.embed(["hello"], "q", None) == (None, None)
        assert await one_rank_vectors.embed([], "q", cfg) == (None, None)

        monkeypatch.setattr(one_rank_vectors, "BUILD_EMBEDDINGS_FOR_MEMORY", False)
        assert await one_rank_vectors.embed(["hello"], "q", cfg) == (None, None)

        monkeypatch.setattr(one_rank_vectors, "BUILD_EMBEDDINGS_FOR_MEMORY", True)
        monkeypatch.setattr(settings, "pg_uri", None)
        monkeypatch.setattr(settings, "pg_db", None)
        calls = 0

        async def factory(_cfg):
            nonlocal calls
            calls += 1
            return _DeterministicEmbedder()

        monkeypatch.setattr(embeddings_module, "embedding_model", factory)
        vecs, q = await one_rank_vectors.embed(["printer cable"], "printer cable", cfg)
        assert vecs is not None and q is not None and calls == 1
        # Exact cache hit on both passage and query does not call factory again.
        vecs2, q2 = await one_rank_vectors.embed(["printer cable"], "printer cable", cfg)
        assert np.array_equal(vecs, vecs2) and np.array_equal(q, q2) and calls == 1


class TestRenderRanked:
    def test_render_order_unchanged_and_ranked_renders(self):
        assert RENDER_ORDER == (
            "core",
            "episodic",
            "semantic",
            "procedural",
            "resource",
            "knowledge_vault",
        )
        response = {
            "success": True,
            "memories": {
                "ranked": {
                    "total_count": 2,
                    "items": [
                        {
                            "id": "e1",
                            "memory_type": "episodic",
                            "timestamp": "2026-12-20T10:00:00Z",
                            "text": "Printer note\nCable was loose.",
                            "retrieval_scores": {"rrf": 0.03279},
                        },
                        {
                            "id": "s1",
                            "memory_type": "semantic",
                            "timestamp": "",
                            "text": "H100 pricing\n$2.60 per hour.",
                        },
                    ],
                }
            },
        }
        rendered = render_retrieved_memories(response)
        assert rendered == (
            "## Relevant memories\n"
            "### [episodic] 2026-12-20T10:00:00Z\n"
            "Printer note\nCable was loose.\n"
            "### [semantic]\n"
            "H100 pricing\n$2.60 per hour."
        )
        assert MirixClient.render_memories(response) == rendered
        assert render_retrieved_memories(response, ["ranked"]) == rendered
        assert render_retrieved_memories({"memories": {"ranked": {"items": []}}}) == ""


@pytest_asyncio.fixture()
async def api(monkeypatch, tmp_path):
    one_rank_vectors.clear_local_cache()
    db_path = tmp_path / "one_rank.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    local = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def _ctx():
        async with local() as session:
            yield session

    import mirix.server.server as server_module

    monkeypatch.setattr(server_module, "db_context", _ctx)
    monkeypatch.setattr(settings, "pg_uri", None)
    monkeypatch.setattr(settings, "pg_db", None)
    monkeypatch.setattr(settings, "retrieval_one_rank", False)
    monkeypatch.setattr(settings, "retrieval_vault_values", False)
    monkeypatch.setattr(constants, "RETRIEVAL_LOG_ENABLED", False)

    org_id = f"org-{uuid.uuid4().hex[:8]}"
    user_id = f"user-{uuid.uuid4().hex[:8]}"
    async with _ctx() as db:
        db.add(OrganizationORM(id=org_id, name=org_id))
        db.add(
            UserORM(
                id=user_id,
                name=user_id,
                organization_id=org_id,
                status="active",
                timezone="UTC",
            )
        )
        db.add_all(
            [
                EpisodicORM(
                    id="epi-in",
                    organization_id=org_id,
                    user_id=user_id,
                    occurred_at=datetime(2026, 12, 20, 10, 0),
                    actor="user",
                    event_type="observation",
                    summary="Printer cable note",
                    details="Colleague replaced her loose cable; receipt printer is fine.",
                    source_refs=[],
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                EpisodicORM(
                    id="epi-old",
                    organization_id=org_id,
                    user_id=user_id,
                    occurred_at=datetime(2026, 12, 10, 10, 0),
                    actor="user",
                    event_type="observation",
                    summary="Old printer test",
                    details="Printer stopped on receipt three last week.",
                    source_refs=[],
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                EpisodicORM(
                    id="epi-deleted",
                    organization_id=org_id,
                    user_id=user_id,
                    occurred_at=datetime(2026, 12, 20, 11, 0),
                    actor="user",
                    event_type="observation",
                    summary="Deleted printer note",
                    details="Should never appear in printer search.",
                    source_refs=[],
                    filter_tags={"scope": SCOPE, "dept": "support"},
                    is_deleted=True,
                ),
                SemanticORM(
                    id="sem-gpu",
                    organization_id=org_id,
                    user_id=user_id,
                    name="显卡租用价格",
                    summary="H100 GPU pricing",
                    details="H100 每小时 2.60 美元。",
                    source="pricing-page",
                    source_refs=[],
                    prior_values=[],
                    filter_tags={"scope": SCOPE, "dept": "ops"},
                ),
                SemanticORM(
                    id="sem-other-scope",
                    organization_id=org_id,
                    user_id=user_id,
                    name="Secret printer plan",
                    summary="Printer details in another scope",
                    details="Should be excluded by scope.",
                    source="internal",
                    source_refs=[],
                    prior_values=[],
                    filter_tags={"scope": "other", "dept": "support"},
                ),
                ResourceORM(
                    id="res-printer",
                    organization_id=org_id,
                    user_id=user_id,
                    title="Receipt printer spec",
                    summary="Hardware note",
                    resource_type="doc",
                    content="",
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                ProceduralORM(
                    id="proc-printer",
                    organization_id=org_id,
                    user_id=user_id,
                    name="reset-printer-cable",
                    entry_type="workflow",
                    description="Reset receipt printer cable",
                    instructions="Unplug and reconnect the printer cable.",
                    triggers=["printer jammed"],
                    examples=[],
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                VaultORM(
                    id="vault-addr",
                    organization_id=org_id,
                    user_id=user_id,
                    entry_type="address",
                    source="user",
                    sensitivity="low",
                    caption="Printer repair shop address",
                    secret_value="42 Oak Ave",
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                VaultORM(
                    id="vault-secret",
                    organization_id=org_id,
                    user_id=user_id,
                    entry_type="api_key",
                    source="user",
                    sensitivity="low",
                    caption="Printer portal api key",
                    secret_value="sk-proj-1234567890abcdefghijklmnop",
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                BlockORM(
                    id="blk-human",
                    organization_id=org_id,
                    user_id=user_id,
                    label="human",
                    value="Handles printer support tickets.",
                    limit=2000,
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
                BlockORM(
                    id="blk-persona",
                    organization_id=org_id,
                    user_id=user_id,
                    label="persona",
                    value="I know everything about printers.",
                    limit=2000,
                    filter_tags={"scope": SCOPE, "dept": "support"},
                ),
            ]
        )
        await db.commit()

    client = PydanticClient(
        id="client-one-rank",
        organization_id=org_id,
        name="client-one-rank",
        write_scope=SCOPE,
        read_scopes=[SCOPE],
    )
    agent_state = AgentState(
        id="agent-one-rank",
        name="meta",
        system="s",
        agent_type=AgentType.meta_memory_agent,
        llm_config=LLMConfig(
            model="fake-model",
            model_endpoint_type="openai",
            model_endpoint="http://127.0.0.1:9/v1",
            context_window=128_000,
            max_output_tokens=4096,
            api_key="fake-key",
        ),
        embedding_config=_make_config(),
        tools=[],
    )
    embedder = _DeterministicEmbedder()

    async def fake_embedding_model(_config, *args, **kwargs):
        return embedder

    class Clients:
        async def get_client_by_id(self, cid):
            return client if cid == client.id else None

        async def get_client_by_api_key(self, key):
            return client if key == "test-key" else None

    class Agents:
        async def list_agents(self, actor, limit=None):
            return [agent_state]

    spies = {
        name: _Spy(name)
        for name in (
            "episodic",
            "semantic",
            "resource",
            "procedural",
            "knowledge_vault",
            "core",
        )
    }
    server = SimpleNamespace(
        client_manager=Clients(),
        agent_manager=Agents(),
        user_manager=UserManager(),
        episodic_memory_manager=spies["episodic"],
        semantic_memory_manager=spies["semantic"],
        resource_memory_manager=spies["resource"],
        procedural_memory_manager=spies["procedural"],
        knowledge_vault_manager=spies["knowledge_vault"],
        block_manager=spies["core"],
    )
    monkeypatch.setattr(embeddings_module, "embedding_model", fake_embedding_model)
    monkeypatch.setattr(rest_api, "get_server", lambda: server)

    async def _fail_if_called(*args, **kwargs):
        raise AssertionError("topic extraction should not be called")

    transport = httpx.ASGITransport(app=rest_api.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield SimpleNamespace(
            http=http,
            user=user_id,
            spies=spies,
            embedder=embedder,
            fail_extraction=_fail_if_called,
            headers={"X-API-Key": "test-key"},
        )
    await engine.dispose()
    one_rank_vectors.clear_local_cache()


@pytest.mark.asyncio
async def test_default_setting_off_uses_existing_path(api, monkeypatch):
    called = False

    async def fake_extract(*args, **kwargs):
        nonlocal called
        called = True
        from mirix.services.topic_extraction import (
            EXTRACTION_STATUS_SKIPPED,
            TopicExtraction,
        )

        return TopicExtraction(
            topics=None, temporal_expression=None, status=EXTRACTION_STATUS_SKIPPED
        )

    monkeypatch.setattr(rest_api, "_extract_retrieval_topics", fake_extract)
    resp = await api.http.post(
        "/memory/retrieve/conversation",
        headers=api.headers,
        json={
            "user_id": api.user,
            "messages": [{"role": "user", "content": "printer cable"}],
            "memory_types": ["episodic"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert called is True
    assert "ranked" not in body["memories"]
    assert "episodic" in body["memories"]


@pytest.mark.asyncio
async def test_one_rank_skips_extraction_and_enforces_filters(api, monkeypatch):
    monkeypatch.setattr(settings, "retrieval_one_rank", True)
    monkeypatch.setattr(rest_api, "_extract_retrieval_topics", api.fail_extraction)

    resp = await api.http.post(
        "/memory/retrieve/conversation",
        headers=api.headers,
        json={
            "user_id": api.user,
            "messages": [{"role": "user", "content": "What happened with the printer cable?"}],
            "filter_tags": {"dept": "support"},
            "start_date": "2026-12-15T00:00:00Z",
            "end_date": "2026-12-21T00:00:00Z",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["retrieval_id"] is None
    assert body["extraction_status"] == "skipped"
    assert body["date_range"] == {
        "start": "2026-12-15T00:00:00",
        "end": "2026-12-21T00:00:00",
    }
    items = body["memories"]["ranked"]["items"]
    ids = {item["id"] for item in items}
    assert "epi-in" in ids
    assert "proc-printer" in ids
    assert "vault-addr" in ids
    assert "res-printer" in ids
    assert "blk-human" in ids
    # Exclusions: out-of-range episodic, deleted, other scope, other dept, persona block.
    assert "epi-old" not in ids
    assert "epi-deleted" not in ids
    assert "sem-other-scope" not in ids
    assert "sem-gpu" not in ids
    assert "blk-persona" not in ids
    assert all("rrf" in item["retrieval_scores"] for item in items)
    # Vault values default off.
    addr = next(item for item in items if item["id"] == "vault-addr")
    assert addr["text"] == "Printer repair shop address"
    # Renders cleanly through MirixClient.render_memories().
    rendered = MirixClient.render_memories(body)
    assert rendered.startswith("## Relevant memories\n")
    assert "epi-in" not in rendered and "Printer cable note" in rendered


@pytest.mark.asyncio
async def test_one_rank_vault_values_cjk_and_core_only(api, monkeypatch):
    monkeypatch.setattr(settings, "retrieval_one_rank", True)
    monkeypatch.setattr(settings, "retrieval_vault_values", True)
    monkeypatch.setattr(rest_api, "_extract_retrieval_topics", api.fail_extraction)

    # Vault values on: non-secret exposed, secret masked.
    resp = await api.http.post(
        "/memory/retrieve/conversation",
        headers=api.headers,
        json={
            "user_id": api.user,
            "messages": [{"role": "user", "content": "printer repair shop address api key"}],
            "memory_types": ["knowledge_vault"],
        },
    )
    assert resp.status_code == 200
    by_id = {item["id"]: item["text"] for item in resp.json()["memories"]["ranked"]["items"]}
    assert by_id["vault-addr"] == "Printer repair shop address: 42 Oak Ave"
    assert by_id["vault-secret"] == f"Printer portal api key: {vault_values.HIDDEN}"

    # CJK search finds Chinese semantic memory.
    cjk = await api.http.post(
        "/memory/retrieve/conversation",
        headers=api.headers,
        json={
            "user_id": api.user,
            "messages": [{"role": "user", "content": "显卡价格是多少？"}],
        },
    )
    assert cjk.status_code == 200
    assert cjk.json()["memories"]["ranked"]["items"][0]["id"] == "sem-gpu"

    # Core-only requests stay on the existing core path.
    async def core_extract(*args, **kwargs):
        from mirix.services.topic_extraction import (
            EXTRACTION_STATUS_SKIPPED,
            TopicExtraction,
        )

        return TopicExtraction(
            topics=None, temporal_expression=None, status=EXTRACTION_STATUS_SKIPPED
        )

    monkeypatch.setattr(rest_api, "_extract_retrieval_topics", core_extract)
    core_resp = await api.http.post(
        "/memory/retrieve/conversation",
        headers=api.headers,
        json={
            "user_id": api.user,
            "messages": [{"role": "user", "content": "hello"}],
            "memory_types": ["core"],
        },
    )
    assert core_resp.status_code == 200
    assert "core" in core_resp.json()["memories"]
    assert "ranked" not in core_resp.json()["memories"]
    assert api.spies["core"].calls
