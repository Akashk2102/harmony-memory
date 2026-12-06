"""Unit tests for SQLite WAL + FTS5 + vector store, supersession, and hard deletes."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from harmony_memory.models import MemoryItem
from harmony_memory.policy import compute_topic_hash
from harmony_memory.store import MemoryStore


def test_slot_key_supersession_and_fts_cleanup() -> None:
    store = MemoryStore(":memory:")
    t1 = datetime(2026, 10, 3, 12, 40, tzinfo=UTC)
    t2 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)

    m1 = MemoryItem(
        user_id="u2",
        source_conv_id="c02",
        created_at=t1,
        updated_at=t1,
        kind="preference",
        slot_key="pref.units.distance",
        content="Use miles for all running distances",
        topic_tags=["running", "distance", "miles"],
    )
    store.upsert_memory(m1)
    assert "miles" in " ".join(m.content for m in store.list_active("u2"))
    assert m1.id in store.search_fts("u2", "miles")

    m2 = MemoryItem(
        user_id="u2",
        source_conv_id="c26",
        created_at=t2,
        updated_at=t2,
        kind="preference",
        slot_key="pref.units.distance",
        content="Use kilometres for all running distances",
        topic_tags=["running", "distance", "kilometres"],
    )
    _, superseded = store.upsert_memory(m2)
    assert superseded == [m1.id]

    active = store.list_active("u2")
    assert len(active) == 1
    assert active[0].id == m2.id
    assert "kilometres" in active[0].content

    old_row = store.get_memory("u2", m1.id)
    assert old_row is not None
    assert old_row.status == "superseded"
    assert old_row.superseded_by == m2.id

    # Superseded memory must no longer appear in FTS5 search
    assert m1.id not in store.search_fts("u2", "miles")
    assert m2.id in store.search_fts("u2", "kilometres")
    store.close()


def test_immediate_cascade_hard_delete_and_tombstones() -> None:
    store = MemoryStore(":memory:")
    vec = np.ones(8, dtype=np.float32) / np.sqrt(8.0)
    m = MemoryItem(
        user_id="u1",
        source_conv_id="c13",
        kind="fact",
        slot_key="career.job_search",
        content="Actively looking for senior product designer roles",
        topic_tags=["career", "job", "design"],
    )
    store.upsert_memory(m, embedding=vec)
    assert len(store.load_active_with_vectors("u1")) == 1

    deleted = store.hard_delete_memories("u1", [m.id], reason="user_forget", source_conv_id="c25")
    assert deleted == [m.id]

    # Gone everywhere: memories table, FTS5, and vector load
    assert store.get_memory("u1", m.id) is None
    assert store.list_all_for_user("u1") == []
    assert store.search_fts("u1", "product designer") == {}
    assert store.load_active_with_vectors("u1") == []

    # Tombstone contains hash only, no plaintext PII
    tombstones = store.list_tombstones("u1")
    assert len(tombstones) == 1
    assert tombstones[0]["topic_hash"] == compute_topic_hash(m.content)
    assert m.content not in str(tombstones[0])
    store.close()


def test_ttl_expiry_and_conversation_purge() -> None:
    store = MemoryStore(":memory:")
    t_create = datetime(2026, 10, 3, 17, 35, tzinfo=UTC)
    exam_end = datetime(2026, 10, 10, 18, 29, tzinfo=UTC)

    exam = MemoryItem(
        user_id="u3",
        source_conv_id="c03",
        created_at=t_create,
        updated_at=t_create,
        kind="event",
        slot_key="event.dbms_midsem",
        content="DBMS mid-sem exam on 10 October",
        valid_until=exam_end,
    )
    store.upsert_memory(exam)

    before_exam = datetime(2026, 10, 8, 10, 0, tzinfo=UTC)
    after_exam = datetime(2026, 10, 11, 10, 0, tzinfo=UTC)
    assert len(store.list_active("u3", now_utc=before_exam)) == 1
    assert store.list_active("u3", now_utc=after_exam) == []

    # Purge conversation removes everything from that conversation_id
    temp_mem = MemoryItem(
        user_id="u3",
        source_conv_id="c16",
        kind="fact",
        content="Temporary session note",
    )
    store.upsert_memory(temp_mem)
    purged = store.purge_conversation("u3", "c16")
    assert purged == [temp_mem.id]
    assert store.get_memory("u3", temp_mem.id) is None
    store.close()
