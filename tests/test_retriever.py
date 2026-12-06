"""Unit tests for <300 ms zero-LLM retriever, 'never creepy' split, and sync forget."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from harmony_memory.models import MemoryItem
from harmony_memory.retriever import MemoryRetriever, TextEmbedder
from harmony_memory.store import MemoryStore


def _seed(store: MemoryStore, retriever: MemoryRetriever, item: MemoryItem) -> MemoryItem:
    vec = retriever.embed_memory_text(item)
    store.upsert_memory(item, embedding=vec)
    return item


def test_never_creepy_split_unrelated_query_injects_zero_topical() -> None:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))

    # Tier 1: Global style slots
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c06",
            kind="preference",
            slot_key="pref.format",
            content="Always give options as bullet points",
        ),
    )
    # Tier 2: Topical memories (diet, medical, location, event)
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c01",
            kind="preference",
            slot_key="diet.restrictions",
            content="Vegetarian and hates cilantro",
            topic_tags=["food", "diet", "vegetarian", "cilantro"],
        ),
    )
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c08",
            kind="medical_opt_in",
            slot_key="health.condition",
            consent="explicit_opt_in",
            content="Type 2 diabetes",
            topic_tags=["health", "diabetes", "medical"],
        ),
    )
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c19",
            kind="fact",
            slot_key="profile.city",
            content="Lives in Pune near Baner",
            topic_tags=["location", "city", "pune", "baner"],
        ),
    )

    res = retriever.retrieve("u1", "How do I reverse a list in Python using slicing?")
    assert len(res.style_memories) == 1
    assert res.style_memories[0].slot_key == "pref.format"
    # Zero topical memories injected on an unrelated coding turn
    assert res.topical_memories == []
    store.close()


def test_unseen_synonym_recall_dinner_spots() -> None:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))

    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c01",
            kind="preference",
            slot_key="diet.restrictions",
            content="Vegetarian; skip cilantro in recipes",
            topic_tags=["food", "diet", "dining", "restaurant", "vegetarian"],
        ),
    )
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c13",
            kind="fact",
            slot_key="career.role",
            content="Senior product designer with 6 years in fintech",
            topic_tags=["career", "design", "fintech"],
        ),
    )

    res = retriever.retrieve("u1", "Any good dinner spots?")
    contents = [m.content for m in res.topical_memories]
    assert any("Vegetarian" in c for c in contents)
    assert all("fintech" not in c for c in contents)
    assert res.latency_ms < 300.0
    store.close()


def test_fiction_never_leaks_on_normal_query() -> None:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))

    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u4",
            source_conv_id="c04",
            kind="creative_meta",
            entity_scope="fictional",
            slot_key="fiction.lucia.condition",
            content="Novel character Lucia is a pastry chef with a severe peanut allergy",
            topic_tags=["novel", "character", "lucia", "pastry", "allergy"],
        ),
    )
    _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u4",
            source_conv_id="c18",
            kind="preference",
            entity_scope="user",
            slot_key="diet.pattern",
            content="User is vegan",
            topic_tags=["food", "diet", "vegan", "cooking", "baking"],
        ),
    )

    food_res = retriever.retrieve("u4", "What is a good vegan butter substitute for baking croissants?")
    assert [m.content for m in food_res.topical_memories] == ["User is vegan"]

    novel_res = retriever.retrieve("u4", "Help me rewrite Lucia's scene in chapter 1 of my novel")
    assert any("Lucia" in m.content for m in novel_res.topical_memories)
    store.close()


def test_synchronous_forget_targeted_and_anaphoric_and_inspection() -> None:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))
    t1 = datetime(2026, 10, 8, 16, 10, tzinfo=UTC)
    t2 = datetime(2026, 10, 18, 5, 0, tzinfo=UTC)

    wedding = _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c07",
            created_at=t1,
            updated_at=t1,
            kind="event",
            slot_key="event.kavya_wedding",
            content="Sister Kavya wedding on 12 December in Udaipur; doing sangeet speech",
            topic_tags=["wedding", "family", "kavya", "speech"],
        ),
    )
    job = _seed(
        store,
        retriever,
        MemoryItem(
            user_id="u1",
            source_conv_id="c13",
            created_at=t2,
            updated_at=t2,
            kind="fact",
            slot_key="career.job_search",
            content="Looking for senior product designer jobs",
            topic_tags=["job", "career", "design"],
        ),
    )

    # Targeted sync forget (c25)
    res = retriever.retrieve(
        "u1",
        "forget what I told you about my job search, I'm staying at my current company",
        conversation_id="c25",
    )
    assert job.id in res.sync_deleted_ids
    assert store.get_memory("u1", job.id) is None
    assert store.get_memory("u1", wedding.id) is not None

    # Inspection query returns active memories synchronously
    inspect_res = retriever.retrieve("u1", "What do you remember about me?")
    assert inspect_res.is_inspection is True
    assert [m.id for m in inspect_res.topical_memories] == [wedding.id]

    # Anaphoric "forget that" deletes the latest memory immediately
    del_res = retriever.retrieve("u1", "forget that", conversation_id="c07")
    assert del_res.sync_deleted_ids == [wedding.id]
    assert store.list_active("u1") == []
    store.close()


def test_retrieval_latency_p95_under_300ms() -> None:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))

    for i in range(200):
        _seed(
            store,
            retriever,
            MemoryItem(
                user_id="u_bench",
                source_conv_id=f"c_{i}",
                kind="fact",
                slot_key=f"note.{i}",
                content=f"Project note {i} about distributed caching and latency budgets",
                topic_tags=["engineering", "caching", "latency"],
            ),
        )

    latencies: list[float] = []
    queries = [
        "How do I tune cache latency?",
        "What is the capital of Japan?",
        "Explain Python generators",
        "Any dinner spots nearby?",
        "Tips for distributed systems",
    ]
    for idx in range(50):
        res = retriever.retrieve("u_bench", queries[idx % len(queries)])
        latencies.append(res.latency_ms)

    p95 = float(np.percentile(latencies, 95))
    assert p95 < 300.0
    store.close()
