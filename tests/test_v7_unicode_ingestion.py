import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mirix.services import entity_resolver, frame_extractor, graph_memory_manager_v7
from mirix.services.frame_extractor import Frame, FrameResult
from mirix.services.graph_memory_manager_v7 import (
    V7GraphManager,
    anchor_canonical_key,
    frame_identity_for_source,
)
from mirix.services.lightrag_extractor import ExtractedEntity


@pytest.mark.parametrize(
    ("name", "entity_type", "admitted"),
    [
        ("林禾", "person", True),
        ("星港", "location", True),
        ("分布式调度", "method", True),
        ("量子", "concept", True),
        ("中文RAG检索", "concept", True),
        ("向量RAG召回", "method", True),
        ("eBPF追踪", "method", True),
        ("用户体验", "concept", True),
        ("“用户体验”", "concept", True),
        ("Nova 云桥", "organization", True),
        ("Nova 雾港", "organization", True),
        ("助手", "person", False),
        ("用戶", "organization", False),
        ("使用者", "person", False),
        ("用户", "person", False),
        ("助理", "person", False),
        ("The User", "person", False),
        ("“用户”", "person", False),
        ("‘用戶’", "person", False),
        ("「 助手 」", "organization", False),
        ("『使用者』", "person", False),
        ("建议", "concept", False),
        ("方法", "method", False),
        ("合成概念" * 7, "concept", False),
        ("RAG" + "合成概念" * 6, "concept", False),
        ("中文RAG检索", "other", False),
        ("林", "person", False),
        ("松影", "other", False),
        ("！。", "object", False),
        ("AI", "organization", False),
        ("advice", "concept", False),
    ],
)
def test_anchor_admission_keeps_specific_compact_names(name, entity_type, admitted):
    manager = V7GraphManager()
    candidates = manager._select_anchors([ExtractedEntity(name, entity_type, "")], max_anchors=8)
    assert bool(candidates) is admitted
    if admitted:
        assert candidates[0].name_lower == anchor_canonical_key(name)


@pytest.mark.asyncio
async def test_unicode_frames_share_anchor_keys_after_entity_resolution(monkeypatch):
    driver = MagicMock()
    session = driver.session.return_value.__aenter__.return_value
    session.run = AsyncMock()
    monkeypatch.setitem(sys.modules, "mirix.database.neo4j_client", SimpleNamespace(get_neo4j_driver=lambda: driver))
    monkeypatch.setattr(graph_memory_manager_v7.settings, "enable_graph_memory", True)
    monkeypatch.setattr(graph_memory_manager_v7, "embed_batch", AsyncMock(return_value=[None, None]))

    entities = [
        ExtractedEntity("青岚7号", "object", ""),
        ExtractedEntity("白汀7号", "object", ""),
        ExtractedEntity("使用者", "person", ""),
        ExtractedEntity("「助手」", "person", ""),
    ]
    extraction = FrameResult(
        entities=entities,
        frames=[
            Frame("协同", [("agent", "青岚7号"), ("companion", "白汀7号"), ("speaker", "使用者")]),
            Frame("协同", [("agent", "青岚7号"), ("companion", "白汀7号"), ("speaker", "“用户”")]),
            Frame("协同", [("companion", "白汀7号"), ("agent", "青岚7号")]),
            Frame("自检", [("agent", "青岚7号"), ("theme", "青岚7号")]),
        ],
    )
    monkeypatch.setattr(frame_extractor, "extract_frames", AsyncMock(return_value=extraction))

    async def resolve(items, **_kwargs):
        assert [item.name for item in items] == ["青岚7号", "白汀7号"]
        items[1].name = '"白汀7号实验平台"'
        return {"白汀7号": items[1].name}

    monkeypatch.setattr(entity_resolver, "canonicalize_entities", resolve)
    result = await V7GraphManager().process_memory(
        source_kind="semantic",
        source_id="synthetic-source",
        text="青岚7号与白汀7号协同。",
        agent_state=MagicMock(),
        organization_id="synthetic-org",
        user_id="synthetic-user",
    )

    assert result["anchors"] == 2
    anchor_write, frame_write = [call.kwargs for call in session.run.await_args_list if "rows" in call.kwargs]
    keys = {row["name_lower"] for row in anchor_write["rows"]}
    assert keys == {"青岚7号", "白汀7号实验平台"}
    assert {row["name_lower"]: row["aliases"] for row in anchor_write["rows"]} == {
        "青岚7号": [], "白汀7号实验平台": ["白汀7号"],
    }
    assert anchor_write["memory_id"] == frame_write["mid"] == "synthetic-source"
    [frame] = frame_write["rows"]
    assert frame["arms"] == [{"role": "agent", "k": "青岚7号"}, {"role": "companion", "k": "白汀7号实验平台"}]
    assert frame["fid"] == frame_identity_for_source(
        "synthetic-user",
        "协同",
        ["agent:青岚7号", "companion:白汀7号实验平台"],
        literals={},
        source_kind="semantic",
        memory_id="another-source",
    )
