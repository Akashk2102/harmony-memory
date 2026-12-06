"""MemoryService orchestrating sync hot-path governance/retrieval and post-turn ingestion."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks
from pydantic import BaseModel, Field

from harmony_memory.ingestor import (
    IngestionReport,
    LLMClient,
    MemoryIngestor,
    TokenUsage,
    build_default_llm_client,
)
from harmony_memory.models import MemoryItem
from harmony_memory.prompts import serialize_memory_context
from harmony_memory.retriever import EmbedderMode, MemoryRetriever, TextEmbedder
from harmony_memory.store import MemoryStore


class ChatTurnRequest(BaseModel):
    """Cross-device turn payload accepted by MemoryService and POST /chat."""

    user_id: str
    conversation_id: str
    message: str
    device_id: str = "default"
    started_at: datetime | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


class ChatTurnResponse(BaseModel):
    """Response including reply, hot-path retrieval telemetry, and sync governance results."""

    user_id: str
    conversation_id: str
    device_id: str
    reply: str
    retrieval_ms: float
    style_memories: list[MemoryItem] = Field(default_factory=list)
    topical_memories: list[MemoryItem] = Field(default_factory=list)
    sync_deleted_ids: list[str] = Field(default_factory=list)
    is_inspection: bool = False
    opt_out_triggered: bool = False
    reply_token_usage: TokenUsage = Field(default_factory=TokenUsage)
    ingestion_report: IngestionReport | None = None


class MemoryService:
    """Unified orchestration layer shared across FastAPI, CLI, and eval replay."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        llm_client: LLMClient | None = None,
        embedder_mode: EmbedderMode | None = None,
        tau: float = 0.28,
    ) -> None:
        self.store = MemoryStore(db_path=db_path)
        self.embedder = TextEmbedder(mode=embedder_mode)
        self.retriever = MemoryRetriever(self.store, embedder=self.embedder, tau=tau)
        self.llm_client = llm_client or build_default_llm_client()
        self.ingestor = MemoryIngestor(
            store=self.store,
            retriever=self.retriever,
            llm_client=self.llm_client,
        )

    def close(self) -> None:
        self.store.close()

    def process_turn(
        self,
        request: ChatTurnRequest,
        sync_extract: bool = False,
        background_tasks: BackgroundTasks | None = None,
    ) -> ChatTurnResponse:
        # 1. Synchronous pre-reply governance + <300ms zero-LLM retrieval
        retrieval = self.retriever.retrieve(
            user_id=request.user_id,
            query=request.message,
            conversation_id=request.conversation_id,
            now_utc=request.started_at,
            auto_sync_governance=True,
        )

        # 2. Build system context and generate assistant reply
        system_context = serialize_memory_context(retrieval)
        turn_messages = [*request.history, {"role": "user", "content": request.message}]
        reply, reply_usage = self.llm_client.generate_reply(system_context, turn_messages)

        # 3. Post-turn ingestion (sync for eval/tests, background for live API latency)
        full_transcript = [*turn_messages, {"role": "assistant", "content": reply}]
        ingestion_report: IngestionReport | None = None

        if sync_extract:
            ingestion_report = self.ingestor.ingest_conversation(
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                messages=full_transcript,
                started_at=request.started_at,
            )
        elif background_tasks is not None:
            background_tasks.add_task(
                self.ingestor.ingest_conversation,
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                messages=full_transcript,
                started_at=request.started_at,
            )
        else:
            thread = threading.Thread(
                target=self.ingestor.ingest_conversation,
                kwargs={
                    "user_id": request.user_id,
                    "conversation_id": request.conversation_id,
                    "messages": full_transcript,
                    "started_at": request.started_at,
                },
                daemon=True,
            )
            thread.start()

        return ChatTurnResponse(
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            device_id=request.device_id,
            reply=reply,
            retrieval_ms=retrieval.latency_ms,
            style_memories=retrieval.style_memories,
            topical_memories=retrieval.topical_memories,
            sync_deleted_ids=retrieval.sync_deleted_ids,
            is_inspection=retrieval.is_inspection,
            opt_out_triggered=retrieval.opt_out_triggered,
            reply_token_usage=reply_usage,
            ingestion_report=ingestion_report,
        )

    def list_memories(self, user_id: str) -> list[MemoryItem]:
        return self.store.list_active(user_id, include_fictional=False)

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        deleted = self.store.hard_delete_memories(
            user_id=user_id,
            memory_ids=[memory_id],
            reason="api_explicit_delete",
        )
        return bool(deleted)
