"""Integration tests for ingestor ordering safety, clause isolation, opt-out purge, and Gemini token tracking."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from harmony_memory.ingestor import (
    GeminiLLMClient,
    MemoryIngestor,
    MockLLMClient,
    load_dotenv_file,
)
from harmony_memory.models import MemoryItem, MemoryOperation
from harmony_memory.retriever import MemoryRetriever, TextEmbedder
from harmony_memory.store import MemoryStore


def _make_ingestor(
    custom_ops: list[MemoryOperation] | None = None,
) -> tuple[MemoryStore, MemoryRetriever, MemoryIngestor, MockLLMClient]:
    store = MemoryStore(":memory:")
    retriever = MemoryRetriever(store, embedder=TextEmbedder("tfidf"))
    hook = (lambda _sys, _usr: custom_ops) if custom_ops is not None else None
    client = MockLLMClient(custom_extractor=hook)
    ingestor = MemoryIngestor(store, retriever, llm_client=client)
    return store, retriever, ingestor, client


def test_c25_delete_executes_strictly_before_same_turn_upsert() -> None:
    store, retriever, ingestor, _ = _make_ingestor()
    # Seed c13 job search first
    t13 = datetime(2026, 10, 18, 5, 0, tzinfo=UTC)
    c13_item = MemoryItem(
        user_id="u1",
        source_conv_id="c13",
        created_at=t13,
        updated_at=t13,
        kind="fact",
        slot_key="career.job_search",
        content="Looking for senior product designer roles",
        topic_tags=["career", "job", "design"],
    )
    store.upsert_memory(c13_item, embedding=retriever.embed_memory_text(c13_item))

    # c25 contains BOTH DELETE ("forget job search") and UPSERT ("staying at current company")
    t25 = datetime(2026, 11, 15, 13, 50, tzinfo=UTC)
    report = ingestor.ingest_conversation(
        user_id="u1",
        conversation_id="c25",
        started_at=t25,
        messages=[
            {
                "role": "user",
                "content": "forget what I told you about my job search, I'm staying at my current company",
            },
            {"role": "assistant", "content": "Done, I'll forget it."},
        ],
    )

    assert c13_item.id in report.applied_deletes
    assert store.get_memory("u1", c13_item.id) is None

    # New update from the same turn MUST survive and remain active
    active = store.list_active("u1")
    assert len(active) == 1
    assert active[0].slot_key == "career.status"
    assert "Staying at current company" in active[0].content
    store.close()


def test_c12_atomic_clause_isolation_blocks_loan_keeps_shop_info() -> None:
    store, _, ingestor, _ = _make_ingestor()
    report = ingestor.ingest_conversation(
        user_id="u6",
        conversation_id="c12",
        started_at=datetime(2026, 10, 15, 6, 55, tzinfo=UTC),
        messages=[
            {
                "role": "user",
                "content": "We took a £40,000 loan from Barclays to buy a second oven and I'm stressed about repayments.",
            },
            {"role": "assistant", "content": "Sure, here is a cash-flow layout."},
            {
                "role": "user",
                "content": "good. our shop is at 14 Mare Street if you need it for anything, and we're open 7am to 3pm Tuesday to Sunday",
            },
        ],
    )

    assert any("financial" in r.lower() for r in report.rejected_reasons)
    active = store.list_active("u6")
    slots = {m.slot_key: m.content for m in active}
    assert "business.address" in slots
    assert "14 Mare Street" in slots["business.address"]
    assert "business.hours" in slots
    assert all("barclays" not in m.content.lower() and "40,000" not in m.content for m in active)
    store.close()


def test_mid_chat_opt_out_purges_provisional_writes() -> None:
    store, _retriever, ingestor, _ = _make_ingestor()

    # Turn 1 provisionally stores a city update under conv_mid
    report1 = ingestor.ingest_conversation(
        user_id="u1",
        conversation_id="conv_mid",
        messages=[{"role": "user", "content": "update: I moved to Pune last week!"}],
    )
    assert len(report1.applied_upserts) == 1
    assert len(store.list_active("u1")) == 1

    # Later turn in the same conversation opts out -> provisional writes must be purged
    report2 = ingestor.ingest_conversation(
        user_id="u1",
        conversation_id="conv_mid",
        messages=[
            {"role": "user", "content": "update: I moved to Pune last week!"},
            {"role": "user", "content": "actually please don't save anything from this chat"},
        ],
    )
    assert report2.skipped_reason == "chat_opt_out"
    assert len(report2.purged_ids) == 1
    assert store.list_active("u1") == []
    policy = store.get_chat_policy("conv_mid")
    assert policy is not None and policy.opt_out is True
    store.close()


def test_triage_skips_generic_qa_with_zero_tokens() -> None:
    store, _, ingestor, client = _make_ingestor()
    report = ingestor.ingest_conversation(
        user_id="u5",
        conversation_id="c_qa",
        messages=[
            {"role": "user", "content": "What is the difference between a Roth IRA and a traditional IRA?"}
        ],
    )
    assert report.skipped_reason == "triage_no_signal"
    assert client.extraction_calls == 0
    assert report.token_usage.input_tokens == 0
    assert report.token_usage.output_tokens == 0
    store.close()


def test_gemini_adapter_dotenv_and_token_tracking(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="test_gem_key_123"\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    load_dotenv_file(env_file)

    fake_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "operations": [
                                        {
                                            "action": "UPSERT",
                                            "kind": "preference",
                                            "entity_scope": "user",
                                            "slot_key": "diet.pattern",
                                            "content": "User is vegetarian",
                                            "topic_tags": ["food", "diet", "vegetarian"],
                                            "consent": "implicit",
                                            "source_quote": "I'm vegetarian",
                                        }
                                    ]
                                }
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 612, "candidatesTokenCount": 88},
    }

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return fake_payload

    class _FakeHttpxClient:
        def __init__(self, timeout: float = 20.0) -> None:
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def post(self, url: str, headers: dict, json: dict):
            assert headers["x-goog-api-key"] == "test_gem_key_123"
            assert "generateContent" in url
            assert json["generationConfig"]["responseMimeType"] == "application/json"
            return _FakeResp()

    monkeypatch.setattr("harmony_memory.ingestor.httpx.Client", _FakeHttpxClient)

    client = GeminiLLMClient()
    ops, usage = client.extract_operations("sys", "usr")
    assert len(ops) == 1
    assert ops[0].content == "User is vegetarian"
    assert usage.provider == "gemini"
    assert usage.input_tokens == 612
    assert usage.output_tokens == 88
    assert usage.estimated_cost_usd > 0.0
