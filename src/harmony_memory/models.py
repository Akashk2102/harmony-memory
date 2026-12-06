"""Pydantic domain schemas for Harmony Memory."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

MemoryKind = Literal[
    "preference",
    "fact",
    "event",
    "medical_opt_in",
    "business_ops",
    "creative_meta",
]
EntityScope = Literal["user", "business", "fictional", "household_aggregate"]
ConsentStatus = Literal["implicit", "explicit_opt_in"]
MemoryStatus = Literal["active", "superseded", "deleted"]
OperationAction = Literal["UPSERT", "DELETE", "IGNORE", "NONE"]
PolicyOutcome = Literal["allow", "reject", "transform"]
AuditEventType = Literal[
    "upsert",
    "supersede",
    "hard_delete",
    "tombstone_block",
    "policy_reject",
    "opt_out",
    "foreign_speaker",
]

# Only global response-style slots are injected unconditionally on every turn.
STYLE_SLOTS: frozenset[str] = frozenset(
    {
        "pref.language",
        "pref.verbosity",
        "pref.format",
        "pref.explanation_level",
    }
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class MemoryItem(BaseModel):
    """Persisted memory record stored in SQLite + FTS5 + vector index."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    user_id: str
    source_conv_id: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    kind: MemoryKind = "fact"
    slot_key: str | None = None
    entity_scope: EntityScope = "user"
    content: str
    topic_tags: list[str] = Field(default_factory=list)
    consent: ConsentStatus = "implicit"
    status: MemoryStatus = "active"
    superseded_by: str | None = None
    valid_until: datetime | None = None

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _normalize_dt(cls, v: datetime | str) -> datetime:
        dt = datetime.fromisoformat(v) if isinstance(v, str) else v
        norm = ensure_utc(dt)
        assert norm is not None
        return norm

    @field_validator("valid_until", mode="before")
    @classmethod
    def _normalize_optional_dt(cls, v: datetime | str | None) -> datetime | None:
        if v is None:
            return None
        dt = datetime.fromisoformat(v) if isinstance(v, str) else v
        return ensure_utc(dt)


class MemoryOperation(BaseModel):
    """Structured extraction candidate emitted by ingestor before policy gating."""

    action: OperationAction
    kind: MemoryKind = "fact"
    slot_key: str | None = None
    entity_scope: EntityScope = "user"
    content: str = ""
    topic_tags: list[str] = Field(default_factory=list)
    consent: ConsentStatus = "implicit"
    valid_until: datetime | None = None
    delete_target_query: str | None = None
    sensitivity_flags: list[str] = Field(default_factory=list)
    source_quote: str | None = None

    @field_validator("valid_until", mode="before")
    @classmethod
    def _normalize_valid_until(cls, v: datetime | str | None) -> datetime | None:
        if v is None:
            return None
        dt = datetime.fromisoformat(v) if isinstance(v, str) else v
        return ensure_utc(dt)


class ChatPolicyState(BaseModel):
    """Per-conversation governance flags persisted across turns."""

    conversation_id: str
    user_id: str
    opt_out: bool = False
    foreign_speaker: bool = False
    speaker_name: str | None = None
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("updated_at", mode="before")
    @classmethod
    def _normalize_updated_at(cls, v: datetime | str) -> datetime:
        dt = datetime.fromisoformat(v) if isinstance(v, str) else v
        norm = ensure_utc(dt)
        assert norm is not None
        return norm


class PolicyDecision(BaseModel):
    """Result of deterministic policy validation on a candidate operation."""

    outcome: PolicyOutcome
    reason: str
    matched_rule: str | None = None
    operation: MemoryOperation | None = None


class AuditEvent(BaseModel):
    """Non-PII governance & mutation audit entry."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    user_id: str
    conversation_id: str | None = None
    event_type: AuditEventType
    memory_id: str | None = None
    slot_key: str | None = None
    reason: str
    created_at: datetime = Field(default_factory=utc_now)


class ScoredMemory(BaseModel):
    """Topical memory paired with its deterministic hybrid relevance score."""

    memory: MemoryItem
    score: float
    lexical_score: float = 0.0
    semantic_score: float = 0.0


class RetrievalResult(BaseModel):
    """Hot-path retrieval output returned in <300ms with zero LLM calls."""

    style_memories: list[MemoryItem] = Field(default_factory=list)
    topical_memories: list[MemoryItem] = Field(default_factory=list)
    scored_topical: list[ScoredMemory] = Field(default_factory=list)
    latency_ms: float = 0.0
    is_inspection: bool = False
    opt_out_triggered: bool = False
    sync_deleted_ids: list[str] = Field(default_factory=list)
