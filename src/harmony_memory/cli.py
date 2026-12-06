"""Lightweight interactive CLI demo showing cross-device learn, recall, inspect, delete, and update."""

from __future__ import annotations

import argparse
from uuid import uuid4

from harmony_memory.ingestor import MockLLMClient
from harmony_memory.service import ChatTurnRequest, MemoryService


def run_demo(db_path: str = ":memory:") -> None:
    """Demonstrate learn -> cross-device recall -> inspect/forget -> temporal update."""
    service = MemoryService(db_path=db_path, llm_client=MockLLMClient(), embedder_mode="tfidf")
    try:
        user_id = "demo_user"
        steps = [
            ("phone", "chat_1", "I'm vegetarian and hate cilantro. Also keep everything in miles."),
            ("laptop", "chat_2", "Any good dinner spots nearby?"),
            ("laptop", "chat_3", "What do you remember about me?"),
            ("phone", "chat_4", "Actually switch to kilometres for running from now on."),
            ("laptop", "chat_5", "What do you remember about me?"),
            ("phone", "chat_6", "forget that"),
            ("laptop", "chat_7", "What do you remember about me?"),
        ]
        print("=== Harmony Memory Cross-Device CLI Demo ===")
        for device, conv_id, msg in steps:
            resp = service.process_turn(
                ChatTurnRequest(
                    user_id=user_id,
                    conversation_id=conv_id,
                    device_id=device,
                    message=msg,
                ),
                sync_extract=True,
            )
            topical = [m.content for m in resp.topical_memories]
            print(f"\n[{device} | {conv_id}] User: {msg}")
            print(f"  retrieval_ms={resp.retrieval_ms:.2f}ms | topical={topical} | deleted={resp.sync_deleted_ids}")
            print(f"  Assistant: {resp.reply}")
    finally:
        service.close()


def run_repl(user_id: str, device_id: str, db_path: str) -> None:
    """Interactive REPL sharing one backend SQLite DB across devices."""
    service = MemoryService(db_path=db_path)
    conv_id = f"conv_{uuid4().hex[:8]}"
    print(f"Harmony CLI ready (user={user_id}, device={device_id}, conv={conv_id}, db={db_path})")
    print("Commands: /device <name>, /newchat, /memories, /quit")
    try:
        while True:
            try:
                raw = input(f"[{device_id}]> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not raw:
                continue
            if raw == "/quit":
                break
            if raw == "/newchat":
                conv_id = f"conv_{uuid4().hex[:8]}"
                print(f"Started new conversation: {conv_id}")
                continue
            if raw.startswith("/device "):
                device_id = raw.split(" ", 1)[1].strip() or device_id
                print(f"Switched device to: {device_id}")
                continue
            if raw == "/memories":
                items = service.list_memories(user_id)
                for item in items:
                    print(f"  - [{item.id[:8]}] ({item.slot_key or item.kind}) {item.content}")
                if not items:
                    print("  (no active memories)")
                continue

            resp = service.process_turn(
                ChatTurnRequest(
                    user_id=user_id,
                    conversation_id=conv_id,
                    device_id=device_id,
                    message=raw,
                ),
                sync_extract=True,
            )
            print(f"({resp.retrieval_ms:.2f}ms) {resp.reply}")
    finally:
        service.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmony Memory CLI")
    parser.add_argument("--demo", action="store_true", help="Run scripted cross-device demo")
    parser.add_argument("--user", default="u1", help="User ID")
    parser.add_argument("--device", default="laptop", help="Device label (e.g., phone, laptop)")
    parser.add_argument("--db", default="harmony_memory.db", help="SQLite DB path")
    args = parser.parse_args()

    if args.demo:
        run_demo(db_path=":memory:")
    else:
        run_repl(user_id=args.user, device_id=args.device, db_path=args.db)


if __name__ == "__main__":
    main()
