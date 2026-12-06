"""Thin FastAPI server sharing one user_id backend store across devices."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from harmony_memory.ingestor import LLMClient
from harmony_memory.models import MemoryItem
from harmony_memory.retriever import EmbedderMode
from harmony_memory.service import ChatTurnRequest, ChatTurnResponse, MemoryService


class MemoryListResponse(BaseModel):
    user_id: str
    count: int
    memories: list[MemoryItem]


class DeleteMemoryResponse(BaseModel):
    user_id: str
    deleted_id: str
    status: str


def create_app(
    db_path: str | Path | None = None,
    llm_client: LLMClient | None = None,
    embedder_mode: EmbedderMode | None = None,
    sync_extract: bool = False,
) -> FastAPI:
    """Factory creating a FastAPI instance with startup-warmed embedder & SQLite WAL store."""
    resolved_db = db_path or os.getenv("HARMONY_DB_PATH", "harmony_memory.db")

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        service = MemoryService(
            db_path=resolved_db,
            llm_client=llm_client,
            embedder_mode=embedder_mode,
        )
        app_instance.state.service = service
        app_instance.state.sync_extract = sync_extract
        try:
            yield
        finally:
            service.close()

    app_instance = FastAPI(title="Harmony Memory API", version="0.1.0", lifespan=lifespan)

    def _get_service() -> MemoryService:
        svc = getattr(app_instance.state, "service", None)
        if svc is None:
            svc = MemoryService(
                db_path=resolved_db,
                llm_client=llm_client,
                embedder_mode=embedder_mode,
            )
            app_instance.state.service = svc
            app_instance.state.sync_extract = sync_extract
        return svc

    @app_instance.get("/health")
    def health() -> dict[str, str]:
        svc = _get_service()
        return {"status": "ok", "embedder_mode": svc.embedder.mode}

    @app_instance.post("/chat", response_model=ChatTurnResponse)
    def chat(request: ChatTurnRequest, background_tasks: BackgroundTasks) -> ChatTurnResponse:
        svc = _get_service()
        force_sync = bool(getattr(app_instance.state, "sync_extract", False))
        return svc.process_turn(
            request=request,
            sync_extract=force_sync,
            background_tasks=background_tasks,
        )

    @app_instance.get("/memories/{user_id}", response_model=MemoryListResponse)
    def list_memories(user_id: str) -> MemoryListResponse:
        svc = _get_service()
        items = svc.list_memories(user_id)
        return MemoryListResponse(user_id=user_id, count=len(items), memories=items)

    @app_instance.delete("/memories/{user_id}/{memory_id}", response_model=DeleteMemoryResponse)
    def delete_memory(user_id: str, memory_id: str) -> DeleteMemoryResponse:
        svc = _get_service()
        if not svc.delete_memory(user_id, memory_id):
            raise HTTPException(status_code=404, detail="Memory not found")
        return DeleteMemoryResponse(user_id=user_id, deleted_id=memory_id, status="deleted")

    return app_instance


app = create_app()
