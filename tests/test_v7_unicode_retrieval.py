from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mirix.database import neo4j_client
from mirix.services import graph_retriever_v7 as graph
from mirix.services import retrieval_policy_v724 as policy
from mirix.services.graph_memory_manager_v7 import anchor_canonical_key
from mirix.services.retrieval_policy_v720 import evidence_lexical_score


@pytest.mark.parametrize(("query", "name", "misleading"), [
    ("能帮我回忆林禾去了哪里吗？", "林禾", "林舟"),
    ("笔记里为什么要采用分布式调度？", "分布式调度", "分布式存储"),
    ("请说说中文RAG检索改善了什么", "中文RAG检索", "英文RAG召回"),
    ("青岚7号停靠在哪儿？", "青岚7号", "白汀7号"),
    ("青岚７号在哪里？", "青岚７号", "青岚7号"),
    ("她用eBPF追踪做了什么", "eBPF追踪", "BPF追踪"),
    ("「星桥-RAG」有什么用途？", "星桥-RAG", "RAG"),
    ("昨晚讨论了Cafe\u0301的安排", "Café", "Cafe"),
])
def test_unicode_lookup_uses_full_identity(query, name, misleading):
    assert anchor_canonical_key(name) in policy.exact_anchor_terms(query)
    assert policy.query_mentions_anchor(query, name)
    assert not policy.query_mentions_anchor(query, misleading)


def test_exact_mentions_do_not_match_a_numeric_prefix():
    assert not policy.query_mentions_anchor("设备青岚70出了什么问题", "青岚7")
    assert not policy.query_mentions_anchor("问一下中文-RAG检索", "RAG")


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("我之前用Python做了什么", "Python"),
        ("我们之前讨论过MIRIX吗", "MIRIX"),
        ("她提到Silver Compass了吗", "Silver Compass"),
    ],
)
def test_han_can_border_a_complete_ascii_anchor(query, name):
    assert policy.query_mentions_anchor(query, name)
    assert anchor_canonical_key(name) in policy.exact_anchor_terms(query)


@pytest.mark.parametrize("query", ["她用CPython做了什么", "她用Python3做了什么",
                                  "她用micro-Python做了什么", "她用Python_sdk做了什么",
                                  "她用éPython做了什么"])
def test_ascii_anchor_still_requires_a_non_han_word_boundary(query):
    assert not policy.query_mentions_anchor(query, "Python")


@pytest.mark.parametrize(
    ("query", "name", "expected"),
    [
        ("林禾买了什么", "林禾", {"买"}),
        ("林禾住在哪里", "林禾", {"住"}),
        ("林禾买了什么，王蓉住在哪里", "王蓉", {"住"}),
        ("我应该记住林禾的名字", "林禾", set()),
        ("林禾住院了吗", "林禾", set()),
        ("林禾买卖行业的记录", "林禾", set()),
        ("有人买了东西", "林禾", set()),
        ("林禾住在哪里", "王蓉", set()),
    ],
)
def test_single_han_predicates_require_a_local_exact_anchor(query, name, expected):
    terms = policy.anchored_short_predicates(query, [name])
    assert terms == expected
    for predicate in ("买", "住"):
        assert policy.predicate_match_score(query, predicate) == 0
        score = policy.predicate_match_score(query, predicate, short_predicates=terms)
        assert (score > 0) == (predicate in expected)


def test_nested_mixed_name_does_not_open_an_unrelated_anchor():
    full = graph.V7AnchorHit("full", "中文RAG检索", "method", 1.0)
    part = graph.V7AnchorHit("part", "RAG检索", "method", 1.0)
    acronym = graph.V7AnchorHit("acronym", "RAG", "method", 1.0)
    match = graph.V7Retriever._match_unicode_anchors
    assert match("中文RAG检索用于什么？", [part, acronym, full]) == [full]
    assert match("对比中文RAG检索和RAG检索", [part, full]) == [full, part]


def test_short_exact_candidate_survives_a_long_question():
    query = "请把以前聊过的事情整理一下，" * 17 + "尤其是我们第一次见到林禾之后发生的事情"
    assert "林禾" in policy.exact_anchor_terms(query)


def test_unicode_predicate_lexical_evidence_and_explicit_time():
    query = "林禾2025年5月3日到达哪里了？"
    assert policy.predicate_match_score(query, "到达") > 0
    assert policy.predicate_match_score(query, "离开") == 0
    assert evidence_lexical_score(query, "昨夜林禾到达星港") > evidence_lexical_score(query, "昨夜林舟离开月池")
    plan = policy.plan_query(query)
    assert (plan.years, plan.months, plan.days) == ((2025,), (5,), (3,))
    correct = SimpleNamespace(lit_keys=["date"], lit_vals=["2025年5月3日"])
    wrong = SimpleNamespace(lit_keys=["date"], lit_vals=["2025-05-04"])
    assert policy.temporal_state_score(query, correct) > 0 > policy.temporal_state_score(query, wrong)
    # An invalid day is neither silently corrected nor mistaken for a model number.
    assert policy.plan_query("青岚7号在2025年2月30日到达了吗？").days == ()


def test_explicit_role_direction_beats_swapped_roles_without_guessing():
    query = "从云汀到星港航行是哪天？"
    left = dict(id="a", name="云汀", anchor_type="location")
    right = dict(id="b", name="星港", anchor_type="location")
    correct = SimpleNamespace(args=[dict(left, role="出发地"), dict(right, role="destination")])
    reverse = SimpleNamespace(args=[dict(left, role="抵达"), dict(right, role="origin")])
    assert policy.role_alignment_score(query, correct, ["a", "b"]) > 0
    assert policy.role_alignment_score(query, reverse, ["a", "b"]) < 0
    assert policy.role_alignment_score("云汀和星港之间的航行", correct, ["a", "b"]) == 0


@pytest.mark.asyncio
async def test_exact_seed_traversal_can_run_without_query_embedding(monkeypatch):
    r = graph.V7Retriever()
    monkeypatch.setattr(graph.settings, "enable_graph_memory", True)
    monkeypatch.setattr(neo4j_client, "get_neo4j_driver", lambda: object())
    monkeypatch.setattr(graph, "embed_batch", AsyncMock(return_value=[None]))
    exact = graph.V7AnchorHit("a", "林禾", "person", 1.0)
    lookup = AsyncMock(return_value=[exact])
    monkeypatch.setattr(r, "_search_exact_anchors", lookup)
    vector = AsyncMock(side_effect=AssertionError("unexpected vector search"))
    monkeypatch.setattr(r, "_search_anchors", vector)
    monkeypatch.setattr(r, "_collect_relation_facts", AsyncMock(return_value=([], [])))
    direct = AsyncMock(return_value=([], ["memory-shared"]))
    monkeypatch.setattr(r, "_collect_ids_from_anchors", direct)
    monkeypatch.setattr(r, "_collect_frame_refs", AsyncMock(return_value=([], [])))
    monkeypatch.setattr(r, "_expand_via_pg", AsyncMock(return_value=([], [])))
    hit = graph.V7MemoryRow("memory-shared", "semantic", "林禾的记录", "", None)
    monkeypatch.setattr(r, "_fetch_episodic", AsyncMock(return_value=[]))
    monkeypatch.setattr(r, "_fetch_semantic", AsyncMock(side_effect=[[hit], []]))
    anchors, _, semantic = await r.retrieve_rows(query="林禾去了哪里？", user_id="synthetic", agent_state=None)
    assert anchors == [exact] and semantic == [hit]
    assert direct.call_args.kwargs["anchor_ids"] == ["a"]
    lookup.assert_awaited_once()
    vector.assert_not_awaited()
