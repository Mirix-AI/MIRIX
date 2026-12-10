import json

import pytest

from mirix.services.frame_extractor import FrameResult, _coverage_gaps, _parse
from mirix.services.graph_memory_manager_v7 import (
    anchor_canonical_key,
    frame_identity_for_source,
)


def _frame(roles, literals):
    return {
        "predicate": "航行",
        "args": [
            {"role": role, "name": name, "type": kind}
            for role, name, kind in zip(roles, ("林禾", "星港"), ("person", "location"))
        ],
        "literals": literals,
    }


def test_unicode_roles_keep_swapped_frames_distinct():
    parsed = _parse(json.dumps({
        "frames": [
            _frame(("出发", "抵达"), {"日期": "2025年5月3日", "状态": "已到达", "航程": "7海里"}),
            _frame(("抵达", "出发"), {"日期": "2025年5月3日", "状态": "已到达", "航程": "7海里"}),
        ]
    }))
    assert parsed.frames[0].args == [("出发", "林禾"), ("抵达", "星港")]
    assert parsed.frames[0].literals == {"date": "2025年5月3日", "status": "已到达", "航程": "7海里"}
    ids = {
        frame_identity_for_source(
            "synthetic-user",
            frame.predicate,
            [f"{role}:{anchor_canonical_key(name)}" for role, name in frame.args],
            literals=frame.literals,
            source_kind="semantic",
            memory_id="synthetic-row",
        )
        for frame in parsed.frames
    }
    assert len(ids) == 2


@pytest.mark.parametrize("literals", [
    {"Status": "completed", "状态": "计划"},
    {"状态": "计划", "Status": "completed"},
])
def test_explicit_schema_key_and_ascii_labels_preserve_existing_format(literals):
    frame = _parse(json.dumps({"frames": [_frame(("Origin Point", "To-Station"), literals)]})).frames[0]
    assert frame.args == [("origin_point", "林禾"), ("to_station", "星港")]
    assert frame.literals == {"status": "completed"}


@pytest.mark.parametrize("left,right", [("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"), ('"', '"')])
def test_quoted_unicode_entity_checks_the_full_name(left, right):
    source = f"她使用{left}中文RAG检索{right}整理档案。"
    wrong = _parse(json.dumps({"frames": [_frame(("agent", "theme"), {"名目": "英文RAG召回"})]}))
    right_name = _parse(json.dumps({"frames": [_frame(("agent", "theme"), {"名目": "中文rag检索"})]}))
    assert _coverage_gaps(source, wrong) == ["中文RAG检索"]
    assert not _coverage_gaps(source, right_name)


def test_quoted_unicode_normalizes_combining_marks():
    parsed = _parse(json.dumps({"frames": [_frame(("agent", "theme"), {"名目": "Café"})]}))
    assert not _coverage_gaps("She visited “Cafe\u0301”.", parsed)
    assert _coverage_gaps('She visited "Silver Compass".', FrameResult()) == ["Silver Compass"]
