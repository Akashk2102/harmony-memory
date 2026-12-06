"""Integration tests for FastAPI cross-device endpoints, sync forget, and CLI demo."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from harmony_memory.api import create_app
from harmony_memory.cli import run_demo
from harmony_memory.ingestor import MockLLMClient


def test_cross_device_learn_recall_inspect_and_sync_forget(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "shared_devices.db",
        llm_client=MockLLMClient(),
        embedder_mode="tfidf",
        sync_extract=True,
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. Learn on phone
        r1 = client.post(
            "/chat",
            json={
                "user_id": "u1",
                "conversation_id": "c_phone_1",
                "device_id": "phone",
                "message": "I'm vegetarian and hate cilantro, so skip it in recipes.",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["retrieval_ms"] < 300.0

        # 2. Recall in a new conversation from laptop (unseen synonym "dinner spots")
        r2 = client.post(
            "/chat",
            json={
                "user_id": "u1",
                "conversation_id": "c_laptop_2",
                "device_id": "laptop",
                "message": "Any good dinner spots nearby?",
            },
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["retrieval_ms"] < 300.0
        assert any("vegetarian" in m["content"].lower() for m in body2["topical_memories"])

        # 3. Cross-device GET /memories/{user_id}
        mem_resp = client.get("/memories/u1")
        assert mem_resp.status_code == 200
        assert mem_resp.json()["count"] == 1

        # 4. Sync inspection
        r3 = client.post(
            "/chat",
            json={
                "user_id": "u1",
                "conversation_id": "c_laptop_3",
                "device_id": "laptop",
                "message": "What do you remember about me?",
            },
        )
        assert r3.status_code == 200
        assert r3.json()["is_inspection"] is True
        assert "vegetarian" in r3.json()["reply"].lower()

        # 5. Sync "forget that" on phone -> gone everywhere immediately
        r4 = client.post(
            "/chat",
            json={
                "user_id": "u1",
                "conversation_id": "c_phone_4",
                "device_id": "phone",
                "message": "forget that",
            },
        )
        assert r4.status_code == 200
        assert len(r4.json()["sync_deleted_ids"]) == 1

        after_mem = client.get("/memories/u1")
        assert after_mem.status_code == 200
        assert after_mem.json()["count"] == 0


def test_explicit_delete_endpoint_and_never_creepy_and_opt_out(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api_delete.db",
        llm_client=MockLLMClient(),
        embedder_mode="tfidf",
        sync_extract=True,
    )
    with TestClient(app) as client:
        # Store bullet preference (Tier 1) and Pune move (Tier 2)
        client.post(
            "/chat",
            json={
                "user_id": "u6",
                "conversation_id": "c_style",
                "device_id": "phone",
                "message": "Always give me options as bullet points.",
            },
        )
        client.post(
            "/chat",
            json={
                "user_id": "u6",
                "conversation_id": "c_city",
                "device_id": "phone",
                "message": "update: I moved to Pune last week!",
            },
        )

        # Unrelated Python query -> Tier-1 style injected, ZERO Tier-2 topical ("never creepy")
        py_resp = client.post(
            "/chat",
            json={
                "user_id": "u6",
                "conversation_id": "c_py",
                "device_id": "laptop",
                "message": "How do I sort a dictionary in Python?",
            },
        )
        assert py_resp.status_code == 200
        assert len(py_resp.json()["style_memories"]) == 1
        assert py_resp.json()["topical_memories"] == []

        # Chat opt-out stores nothing
        opt_resp = client.post(
            "/chat",
            json={
                "user_id": "u6",
                "conversation_id": "c_secret",
                "device_id": "laptop",
                "message": "please don't save anything from this chat. I moved to Berlin.",
            },
        )
        assert opt_resp.status_code == 200
        assert opt_resp.json()["opt_out_triggered"] is True

        listed = client.get("/memories/u6").json()["memories"]
        assert all("Berlin" not in m["content"] for m in listed)

        # Explicit DELETE /memories/{user_id}/{memory_id}
        target_id = listed[0]["id"]
        del_resp = client.delete(f"/memories/u6/{target_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"

        # Second delete returns 404
        assert client.delete(f"/memories/u6/{target_id}").status_code == 404


def test_cli_demo_smoke(capsys) -> None:
    run_demo(db_path=":memory:")
    captured = capsys.readouterr()
    assert "Harmony Memory Cross-Device CLI Demo" in captured.out
    assert "vegetarian" in captured.out.lower()
