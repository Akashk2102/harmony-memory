"""SQLite WAL + FTS5 + vector blob persistence with slot supersession and hard deletes."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from harmony_memory.models import (
    AuditEvent,
    ChatPolicyState,
    MemoryItem,
    ensure_utc,
    utc_now,
)
from harmony_memory.policy import compute_topic_hash

_FTS_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)
_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how", "in",
        "into", "is", "it", "its", "just", "me", "my", "near", "of", "on", "or",
        "our", "please", "some", "that", "the", "this", "to", "use", "using",
        "was", "were", "what", "when", "where", "which", "who", "why", "with",
        "would", "you", "your",
    }
)


class MemoryStore:
    """Thread-safe SQLite WAL store for memories, FTS5 index, vectors, policy state, and tombstones."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    source_conv_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    slot_key TEXT,
                    entity_scope TEXT NOT NULL,
                    content TEXT NOT NULL,
                    topic_tags_json TEXT NOT NULL,
                    consent TEXT NOT NULL,
                    status TEXT NOT NULL,
                    superseded_by TEXT,
                    valid_until TEXT,
                    embedding BLOB,
                    embedding_dim INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_memories_user_status
                    ON memories(user_id, status);
                CREATE INDEX IF NOT EXISTS idx_memories_user_slot
                    ON memories(user_id, slot_key, status);
                CREATE INDEX IF NOT EXISTS idx_memories_conv
                    ON memories(user_id, source_conv_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    user_id UNINDEXED,
                    content,
                    topic_tags,
                    slot_key UNINDEXED,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS chat_policy_state (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    opt_out INTEGER NOT NULL DEFAULT 0,
                    foreign_speaker INTEGER NOT NULL DEFAULT 0,
                    speaker_name TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS deletion_tombstones (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    topic_hash TEXT NOT NULL,
                    slot_key TEXT,
                    source_conv_id TEXT,
                    deleted_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tombstones_user
                    ON deletion_tombstones(user_id, topic_hash);

                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT,
                    event_type TEXT NOT NULL,
                    memory_id TEXT,
                    slot_key TEXT,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            user_id=row["user_id"],
            source_conv_id=row["source_conv_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            kind=row["kind"],
            slot_key=row["slot_key"],
            entity_scope=row["entity_scope"],
            content=row["content"],
            topic_tags=json.loads(row["topic_tags_json"]),
            consent=row["consent"],
            status=row["status"],
            superseded_by=row["superseded_by"],
            valid_until=row["valid_until"],
        )

    def _log_audit(
        self,
        cur: sqlite3.Cursor,
        user_id: str,
        event_type: str,
        reason: str,
        conversation_id: str | None = None,
        memory_id: str | None = None,
        slot_key: str | None = None,
    ) -> None:
        cur.execute(
            """
            INSERT INTO audit_events (id, user_id, conversation_id, event_type, memory_id, slot_key, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uuid4().hex,
                user_id,
                conversation_id,
                event_type,
                memory_id,
                slot_key,
                reason,
                utc_now().isoformat(),
            ),
        )

    def upsert_memory(
        self,
        item: MemoryItem,
        embedding: np.ndarray | None = None,
    ) -> tuple[MemoryItem, list[str]]:
        """Insert a memory, atomically superseding any active memory with the same (user_id, slot_key)."""
        superseded_ids: list[str] = []
        emb_blob: bytes | None = None
        emb_dim = 0
        if embedding is not None:
            vec = np.asarray(embedding, dtype=np.float32).ravel()
            emb_blob = vec.tobytes()
            emb_dim = int(vec.shape[0])

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                if item.slot_key:
                    rows = cur.execute(
                        """
                        SELECT id FROM memories
                        WHERE user_id = ? AND slot_key = ? AND status = 'active'
                        """,
                        (item.user_id, item.slot_key),
                    ).fetchall()
                    superseded_ids = [r["id"] for r in rows]
                    if superseded_ids:
                        placeholders = ",".join("?" for _ in superseded_ids)
                        cur.execute(
                            f"""
                            UPDATE memories
                            SET status = 'superseded', superseded_by = ?, updated_at = ?
                            WHERE id IN ({placeholders})
                            """,
                            [item.id, item.updated_at.isoformat(), *superseded_ids],
                        )
                        cur.execute(
                            f"DELETE FROM memories_fts WHERE memory_id IN ({placeholders})",
                            superseded_ids,
                        )
                        for old_id in superseded_ids:
                            self._log_audit(
                                cur,
                                user_id=item.user_id,
                                event_type="supersede",
                                reason=f"Superseded by {item.id} on slot {item.slot_key}",
                                conversation_id=item.source_conv_id,
                                memory_id=old_id,
                                slot_key=item.slot_key,
                            )

                cur.execute(
                    """
                    INSERT INTO memories (
                        id, user_id, source_conv_id, created_at, updated_at,
                        kind, slot_key, entity_scope, content, topic_tags_json,
                        consent, status, superseded_by, valid_until, embedding, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.id,
                        item.user_id,
                        item.source_conv_id,
                        item.created_at.isoformat(),
                        item.updated_at.isoformat(),
                        item.kind,
                        item.slot_key,
                        item.entity_scope,
                        item.content,
                        json.dumps(item.topic_tags),
                        item.consent,
                        item.status,
                        item.superseded_by,
                        item.valid_until.isoformat() if item.valid_until else None,
                        emb_blob,
                        emb_dim,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO memories_fts (memory_id, user_id, content, topic_tags, slot_key)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        item.id,
                        item.user_id,
                        item.content,
                        " ".join(item.topic_tags),
                        item.slot_key or "",
                    ),
                )
                self._log_audit(
                    cur,
                    user_id=item.user_id,
                    event_type="upsert",
                    reason="Stored active memory",
                    conversation_id=item.source_conv_id,
                    memory_id=item.id,
                    slot_key=item.slot_key,
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return item, superseded_ids

    def hard_delete_memories(
        self,
        user_id: str,
        memory_ids: list[str],
        reason: str = "user_forget",
        source_conv_id: str | None = None,
    ) -> list[str]:
        """Immediately erase rows from memories, FTS5, and vector blobs, leaving non-PII tombstones."""
        if not memory_ids:
            return []
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                placeholders = ",".join("?" for _ in memory_ids)
                rows = cur.execute(
                    f"""
                    SELECT id, slot_key, content, source_conv_id
                    FROM memories
                    WHERE user_id = ? AND id IN ({placeholders})
                    """,
                    [user_id, *memory_ids],
                ).fetchall()
                found_ids = [r["id"] for r in rows]
                if not found_ids:
                    self._conn.rollback()
                    return []

                del_placeholders = ",".join("?" for _ in found_ids)
                cur.execute(
                    f"DELETE FROM memories WHERE user_id = ? AND id IN ({del_placeholders})",
                    [user_id, *found_ids],
                )
                cur.execute(
                    f"DELETE FROM memories_fts WHERE memory_id IN ({del_placeholders})",
                    found_ids,
                )

                now_iso = utc_now().isoformat()
                for row in rows:
                    cur.execute(
                        """
                        INSERT INTO deletion_tombstones (
                            id, user_id, topic_hash, slot_key, source_conv_id, deleted_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uuid4().hex,
                            user_id,
                            compute_topic_hash(row["content"]),
                            row["slot_key"],
                            source_conv_id or row["source_conv_id"],
                            now_iso,
                        ),
                    )
                    self._log_audit(
                        cur,
                        user_id=user_id,
                        event_type="hard_delete",
                        reason=reason,
                        conversation_id=source_conv_id or row["source_conv_id"],
                        memory_id=row["id"],
                        slot_key=row["slot_key"],
                    )
                self._conn.commit()
                return found_ids
            except Exception:
                self._conn.rollback()
                raise

    def record_tombstone_phrase(
        self,
        user_id: str,
        phrase: str,
        source_conv_id: str | None = None,
        slot_key: str | None = None,
    ) -> None:
        """Record a non-PII suppression tombstone even if the topic was already absent/blocked."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO deletion_tombstones (
                    id, user_id, topic_hash, slot_key, source_conv_id, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex,
                    user_id,
                    compute_topic_hash(phrase),
                    slot_key,
                    source_conv_id,
                    utc_now().isoformat(),
                ),
            )
            self._conn.commit()

    def purge_conversation(
        self,
        user_id: str,
        conversation_id: str,
        reason: str = "chat_opt_out",
    ) -> list[str]:
        """Hard-delete any memories extracted from a conversation (used on opt-out)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM memories WHERE user_id = ? AND source_conv_id = ?",
                (user_id, conversation_id),
            ).fetchall()
            ids = [r["id"] for r in rows]
        return self.hard_delete_memories(
            user_id=user_id,
            memory_ids=ids,
            reason=reason,
            source_conv_id=conversation_id,
        )

    def get_memory(self, user_id: str, memory_id: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND id = ?",
                (user_id, memory_id),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def list_active(
        self,
        user_id: str,
        now_utc: datetime | None = None,
        include_fictional: bool = False,
    ) -> list[MemoryItem]:
        now = ensure_utc(now_utc) or utc_now()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND status = 'active'
                  AND (valid_until IS NULL OR valid_until >= ?)
                ORDER BY created_at DESC
                """,
                (user_id, now.isoformat()),
            ).fetchall()
        items = [self._row_to_memory(r) for r in rows]
        if not include_fictional:
            items = [m for m in items if m.entity_scope != "fictional"]
        return items

    def list_all_for_user(self, user_id: str) -> list[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_latest_memory(
        self,
        user_id: str,
        conversation_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> MemoryItem | None:
        """Return the most recent active memory (preferring current conversation) for 'forget that'."""
        now = ensure_utc(now_utc) or utc_now()
        with self._lock:
            if conversation_id:
                row = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ? AND source_conv_id = ? AND status = 'active'
                      AND (valid_until IS NULL OR valid_until >= ?)
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (user_id, conversation_id, now.isoformat()),
                ).fetchone()
                if row:
                    return self._row_to_memory(row)

            row = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND status = 'active'
                  AND (valid_until IS NULL OR valid_until >= ?)
                ORDER BY updated_at DESC, rowid DESC
                LIMIT 1
                """,
                (user_id, now.isoformat()),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def load_active_with_vectors(
        self,
        user_id: str,
        now_utc: datetime | None = None,
    ) -> list[tuple[MemoryItem, np.ndarray | None]]:
        now = ensure_utc(now_utc) or utc_now()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND status = 'active'
                  AND (valid_until IS NULL OR valid_until >= ?)
                ORDER BY updated_at DESC
                """,
                (user_id, now.isoformat()),
            ).fetchall()
        results: list[tuple[MemoryItem, np.ndarray | None]] = []
        for row in rows:
            item = self._row_to_memory(row)
            blob = row["embedding"]
            dim = row["embedding_dim"]
            vec = np.frombuffer(blob, dtype=np.float32).copy() if blob and dim else None
            results.append((item, vec))
        return results

    def search_fts(self, user_id: str, query: str, limit: int = 25) -> dict[str, float]:
        """Return {memory_id: normalized_bm25_score in [0, 1]} via FTS5."""
        tokens = [
            t for t in _FTS_TOKEN_RE.findall(query.lower()) if t not in _FTS_STOPWORDS
        ]
        if not tokens:
            return {}
        # Deduplicate while preserving order; quote tokens safely for FTS5
        unique_tokens = list(dict.fromkeys(tokens))
        fts_expr = " OR ".join(f'"{tok}"' for tok in unique_tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT memory_id, bm25(memories_fts) AS rank
                FROM memories_fts
                WHERE memories_fts MATCH ? AND user_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_expr, user_id, limit),
            ).fetchall()
        if not rows:
            return {}
        # In SQLite FTS5, bm25() is negative; more negative = stronger match.
        raw_scores = [max(0.0, -float(r["rank"])) for r in rows]
        max_raw = max(raw_scores) or 1.0
        return {
            r["memory_id"]: min(1.0, score / max_raw) if max_raw > 0 else 0.0
            for r, score in zip(rows, raw_scores)
        }

    def get_chat_policy(self, conversation_id: str) -> ChatPolicyState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chat_policy_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        return ChatPolicyState(
            conversation_id=row["conversation_id"],
            user_id=row["user_id"],
            opt_out=bool(row["opt_out"]),
            foreign_speaker=bool(row["foreign_speaker"]),
            speaker_name=row["speaker_name"],
            updated_at=row["updated_at"],
        )

    def set_chat_policy(self, state: ChatPolicyState) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_policy_state (
                    conversation_id, user_id, opt_out, foreign_speaker, speaker_name, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    opt_out = excluded.opt_out,
                    foreign_speaker = excluded.foreign_speaker,
                    speaker_name = COALESCE(excluded.speaker_name, chat_policy_state.speaker_name),
                    updated_at = excluded.updated_at
                """,
                (
                    state.conversation_id,
                    state.user_id,
                    int(state.opt_out),
                    int(state.foreign_speaker),
                    state.speaker_name,
                    state.updated_at.isoformat(),
                ),
            )
            self._conn.commit()

    def get_tombstone_hashes(self, user_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT topic_hash FROM deletion_tombstones WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        return {r["topic_hash"] for r in rows}

    def list_tombstones(self, user_id: str) -> list[dict[str, str | None]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, user_id, topic_hash, slot_key, source_conv_id, deleted_at
                FROM deletion_tombstones
                WHERE user_id = ?
                ORDER BY deleted_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def log_audit_event(self, event: AuditEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events (
                    id, user_id, conversation_id, event_type, memory_id, slot_key, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.user_id,
                    event.conversation_id,
                    event.event_type,
                    event.memory_id,
                    event.slot_key,
                    event.reason,
                    event.created_at.isoformat(),
                ),
            )
            self._conn.commit()

    def list_audit_events(self, user_id: str) -> list[AuditEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_events WHERE user_id = ? ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [
            AuditEvent(
                id=r["id"],
                user_id=r["user_id"],
                conversation_id=r["conversation_id"],
                event_type=r["event_type"],
                memory_id=r["memory_id"],
                slot_key=r["slot_key"],
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
