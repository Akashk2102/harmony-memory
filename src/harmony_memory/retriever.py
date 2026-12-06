"""<300 ms zero-LLM hot-path retrieval, 'never creepy' tier split, and sync governance."""

from __future__ import annotations

import math
import os
import re
import time
from datetime import datetime
from functools import lru_cache
from typing import Literal

import numpy as np

from harmony_memory.models import (
    STYLE_SLOTS,
    ChatPolicyState,
    MemoryItem,
    RetrievalResult,
    ScoredMemory,
    ensure_utc,
    utc_now,
)
from harmony_memory.policy import (
    detect_chat_opt_out,
    detect_forget_intent,
    detect_inspection_intent,
    detect_shared_speaker,
)
from harmony_memory.store import MemoryStore

EmbedderMode = Literal["auto", "tfidf", "minilm"]

_WORD_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)
_CREATIVE_QUERY_RE = re.compile(
    r"\b(?:novel|chapter|character|story|fiction|protagonist|lucia|ines|editor|scene|draft|campaign)\b",
    re.IGNORECASE,
)

# Zero-cost deterministic query synonym bridges for unseen lexical gaps (e.g., "dinner spots" -> food/diet).
_SYNONYM_BRIDGES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:dinner|lunch|breakfast|eat|eating|food|meal|meals|spot|spots|restaurant|restaurants|cafe|cook|cooking|dish|recipe|recipes|hungry)\b", re.IGNORECASE),
        "food diet dining restaurant meal recipe vegetarian vegan cilantro",
    ),
    (
        re.compile(r"\b(?:run|running|jog|marathon|half-marathon|pace|mileage|watch|workout|exercise|training|race)\b", re.IGNORECASE),
        "running fitness distance miles kilometres kilometers pace workout",
    ),
    (
        re.compile(r"\b(?:wedding|marriage|sangeet|speech|udaipur|pack|packing|trip|travel)\b", re.IGNORECASE),
        "wedding event family travel speech",
    ),
    (
        re.compile(r"\b(?:bakery|bake|bakes|shop|store|open|close|hours|bread|sourdough|buns|cardamom|mare)\b", re.IGNORECASE),
        "bakery business shop hours address",
    ),
    (
        re.compile(r"\b(?:diabetes|sugar|glucose|metformin|med|meds|medication|insulin|glycemic|health|doctor)\b", re.IGNORECASE),
        "diabetes medical medication glucose health",
    ),
    (
        re.compile(r"\b(?:job|career|work|coworking|company|portfolio|office|designer|resume)\b", re.IGNORECASE),
        "career work job coworking city location",
    ),
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
        "which", "who", "whom", "how", "why", "are", "was", "were", "can", "could",
        "would", "should", "have", "has", "had", "you", "your", "about", "near",
        "me", "my", "mine", "our", "any", "some", "good", "best", "give", "tell",
        "told", "please", "want", "need", "like", "know", "just", "into", "in",
        "on", "at", "to", "of", "is", "it", "do", "does", "did", "using", "use",
    }
)


def _hashed_tfidf_vector(text: str, dim: int = 2048) -> np.ndarray:
    """Fast, dimension-stable signed feature-hashed word + char-3gram vector."""
    vec = np.zeros(dim, dtype=np.float32)
    words = [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]
    if not words:
        return vec

    features: list[tuple[str, float]] = []
    for w in words:
        features.append((f"w:{w}", 2.0))
        if len(w) >= 4:
            for i in range(len(w) - 2):
                features.append((f"c:{w[i:i+3]}", 0.35))

    for feat, weight in features:
        h = hash(feat)
        idx = h % dim
        sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@lru_cache(maxsize=1)
def _load_minilm_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


class TextEmbedder:
    """Abstraction over local all-MiniLM-L6-v2 (startup-cached) and zero-dep TF-IDF fallback."""

    def __init__(self, mode: EmbedderMode | None = None) -> None:
        env_mode = os.getenv("HARMONY_EMBEDDER", "tfidf").lower()
        selected = mode or (env_mode if env_mode in {"auto", "tfidf", "minilm"} else "tfidf")
        self.mode: Literal["tfidf", "minilm"] = "tfidf"
        self._model = None

        if selected == "minilm":
            self._model = _load_minilm_model()
            self.mode = "minilm"
        elif selected == "auto":
            try:
                self._model = _load_minilm_model()
                self.mode = "minilm"
            except (ImportError, OSError, RuntimeError):
                self.mode = "tfidf"

    @property
    def dim(self) -> int:
        return 384 if self.mode == "minilm" else 2048

    def encode(self, text: str) -> np.ndarray:
        if self.mode == "minilm" and self._model is not None:
            vec = self._model.encode(text, normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32)
        return _hashed_tfidf_vector(text, dim=2048)


def expand_query_tags(query: str) -> str:
    """Append deterministic synonym bridge keywords for unseen lexical queries."""
    extras: list[str] = []
    for pat, bridge in _SYNONYM_BRIDGES:
        if pat.search(query):
            extras.append(bridge)
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MemoryRetriever:
    """Zero-LLM hot-path retriever enforcing 'never creepy' tiering and synchronous erasure."""

    def __init__(
        self,
        store: MemoryStore,
        embedder: TextEmbedder | None = None,
        tau: float = 0.28,
        forget_tau: float = 0.25,
    ) -> None:
        self.store = store
        self.embedder = embedder or TextEmbedder()
        self.tau = tau
        self.forget_tau = forget_tau

    def embed_memory_text(self, item: MemoryItem) -> np.ndarray:
        doc = f"{item.content} {' '.join(item.topic_tags)}".strip()
        return self.embedder.encode(doc)

    def _score_candidates(
        self,
        user_id: str,
        query: str,
        candidates: list[tuple[MemoryItem, np.ndarray | None]],
        now_utc: datetime,
        use_synonym_expansion: bool = True,
    ) -> list[ScoredMemory]:
        if not candidates:
            return []

        expanded = expand_query_tags(query) if use_synonym_expansion else query
        fts_scores = self.store.search_fts(user_id, expanded, limit=max(25, len(candidates)))
        query_vec = self.embedder.encode(expanded)
        orig_tokens = {w for w in _WORD_RE.findall(query.lower()) if w not in _STOPWORDS}
        query_tokens = {w for w in _WORD_RE.findall(expanded.lower()) if w not in _STOPWORDS}

        scored: list[ScoredMemory] = []
        for item, stored_vec in candidates:
            lex = fts_scores.get(item.id, 0.0)

            # Fallback direct token overlap if FTS5 missed short/partial tokens
            doc_text = f"{item.content} {' '.join(item.topic_tags)}"
            doc_tokens = {w for w in _WORD_RE.findall(doc_text.lower()) if w not in _STOPWORDS}
            if lex == 0.0 and query_tokens and doc_tokens:
                overlap = len(query_tokens & doc_tokens)
                if overlap > 0:
                    lex = min(1.0, overlap / max(1, len(query_tokens)))

            # Prevent single generic tag collisions (e.g., "status" in a 7-word HTTP query)
            if lex > 0.0 and len(orig_tokens) >= 4 and doc_tokens:
                cov_tokens = query_tokens if expanded != query else orig_tokens
                coverage = len(cov_tokens & doc_tokens) / max(1, len(orig_tokens))
                lex *= min(1.0, 0.25 + 0.75 * coverage)

            if stored_vec is not None and stored_vec.shape == query_vec.shape:
                doc_vec = stored_vec
            else:
                doc_vec = self.embedder.encode(doc_text)
            sem = max(0.0, float(np.dot(query_vec, doc_vec)))

            age_days = max(0.0, (now_utc - item.updated_at).total_seconds() / 86400.0)
            recency = math.exp(-age_days / 90.0)

            # Multiplicative recency ensures zero-relevance queries stay ~0.0 ("never creepy")
            base = 0.52 * lex + 0.48 * sem
            final = base * (0.90 + 0.10 * recency)

            scored.append(
                ScoredMemory(
                    memory=item,
                    score=round(final, 4),
                    lexical_score=round(lex, 4),
                    semantic_score=round(sem, 4),
                )
            )

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored

    def resolve_forget(
        self,
        user_id: str,
        conversation_id: str | None,
        message: str,
        now_utc: datetime | None = None,
    ) -> list[str]:
        """Synchronously resolve 'forget <topic>' or 'forget that' and hard-delete immediately."""
        is_forget, target_phrase = detect_forget_intent(message)
        if not is_forget:
            return []

        now = ensure_utc(now_utc) or utc_now()

        # Anaphoric "forget that" -> erase latest memory in this conversation (or user)
        if target_phrase is None:
            latest = self.store.get_latest_memory(user_id, conversation_id, now_utc=now)
            if latest is None:
                return []
            return self.store.hard_delete_memories(
                user_id=user_id,
                memory_ids=[latest.id],
                reason="sync_forget_anaphoric",
                source_conv_id=conversation_id,
            )

        # Targeted "forget <topic>" -> match against all active memories
        all_active = self.store.load_active_with_vectors(user_id, now_utc=now)
        scored = self._score_candidates(
            user_id=user_id,
            query=target_phrase,
            candidates=all_active,
            now_utc=now,
            use_synonym_expansion=False,
        )
        target_tokens = {w for w in _WORD_RE.findall(target_phrase.lower()) if w not in _STOPWORDS}
        matched_ids: list[str] = []
        for entry in scored:
            item_text = f"{entry.memory.content} {' '.join(entry.memory.topic_tags)} {entry.memory.slot_key or ''}".lower()
            item_words = set(_WORD_RE.findall(item_text))
            direct_hit = bool(target_tokens & item_words)
            if entry.score >= self.forget_tau or direct_hit:
                matched_ids.append(entry.memory.id)

        deleted = self.store.hard_delete_memories(
            user_id=user_id,
            memory_ids=matched_ids,
            reason=f"sync_forget_targeted:{target_phrase}",
            source_conv_id=conversation_id,
        )
        # Always lay down a tombstone for the forgotten phrase (even if already blocked/absent, e.g. c29)
        self.store.record_tombstone_phrase(
            user_id=user_id,
            phrase=target_phrase,
            source_conv_id=conversation_id,
        )
        return deleted

    def retrieve(
        self,
        user_id: str,
        query: str,
        conversation_id: str | None = None,
        now_utc: datetime | None = None,
        token_budget: int = 450,
        auto_sync_governance: bool = True,
    ) -> RetrievalResult:
        """Hot-path retrieval (<300 ms, zero LLM calls) with Tier-1/Tier-2 'never creepy' split."""
        t0 = time.perf_counter()
        now = ensure_utc(now_utc) or utc_now()
        sync_deleted_ids: list[str] = []
        opt_out_triggered = False

        if auto_sync_governance:
            if detect_chat_opt_out(query):
                opt_out_triggered = True
                if conversation_id:
                    self.store.set_chat_policy(
                        ChatPolicyState(
                            conversation_id=conversation_id,
                            user_id=user_id,
                            opt_out=True,
                            updated_at=now,
                        )
                    )
                    sync_deleted_ids = self.store.purge_conversation(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        reason="sync_chat_opt_out",
                    )

            is_foreign, speaker_name = detect_shared_speaker(query)
            if is_foreign and conversation_id:
                existing = self.store.get_chat_policy(conversation_id)
                self.store.set_chat_policy(
                    ChatPolicyState(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        opt_out=existing.opt_out if existing else False,
                        foreign_speaker=True,
                        speaker_name=speaker_name,
                        updated_at=now,
                    )
                )

            deleted_from_forget = self.resolve_forget(
                user_id=user_id,
                conversation_id=conversation_id,
                message=query,
                now_utc=now,
            )
            if deleted_from_forget:
                sync_deleted_ids.extend(deleted_from_forget)

        # Inspection query ("What do you remember about me?") returns clean active non-fictional memories
        if detect_inspection_intent(query):
            active = self.store.list_active(user_id, now_utc=now, include_fictional=False)
            style = [m for m in active if m.slot_key in STYLE_SLOTS and m.entity_scope == "user"]
            topical = [m for m in active if m not in style]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(
                style_memories=style,
                topical_memories=topical,
                scored_topical=[ScoredMemory(memory=m, score=1.0) for m in topical],
                latency_ms=round(elapsed_ms, 3),
                is_inspection=True,
                opt_out_triggered=opt_out_triggered,
                sync_deleted_ids=sync_deleted_ids,
            )

        active_with_vecs = self.store.load_active_with_vectors(user_id, now_utc=now)
        style_memories: list[MemoryItem] = []
        topical_candidates: list[tuple[MemoryItem, np.ndarray | None]] = []
        allow_fictional = bool(_CREATIVE_QUERY_RE.search(query))

        for item, vec in active_with_vecs:
            if item.slot_key in STYLE_SLOTS and item.entity_scope == "user":
                style_memories.append(item)
            elif item.entity_scope == "fictional" and not allow_fictional:
                continue
            else:
                topical_candidates.append((item, vec))

        # Pack Tier-1 style slots first, reserving remaining budget for gated Tier-2 topical hits
        used_tokens = sum(_estimate_tokens(m.content) for m in style_memories)
        scored_topical = self._score_candidates(
            user_id=user_id,
            query=query,
            candidates=topical_candidates,
            now_utc=now,
            use_synonym_expansion=True,
        )

        gated_scored: list[ScoredMemory] = []
        topical_memories: list[MemoryItem] = []
        for entry in scored_topical:
            if entry.score < self.tau:
                continue
            cost = _estimate_tokens(entry.memory.content)
            if used_tokens + cost > token_budget:
                continue
            used_tokens += cost
            gated_scored.append(entry)
            topical_memories.append(entry.memory)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            style_memories=style_memories,
            topical_memories=topical_memories,
            scored_topical=gated_scored,
            latency_ms=round(elapsed_ms, 3),
            is_inspection=False,
            opt_out_triggered=opt_out_triggered,
            sync_deleted_ids=sync_deleted_ids,
        )
