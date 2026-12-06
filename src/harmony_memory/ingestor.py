"""Post-turn extraction pipeline with Gemini/OpenAI/Mock adapters, token tracking, and ordering safety."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel, Field

from harmony_memory.models import (
    AuditEvent,
    ChatPolicyState,
    MemoryItem,
    MemoryOperation,
    ensure_utc,
    utc_now,
)
from harmony_memory.policy import (
    detect_chat_opt_out,
    detect_forget_intent,
    detect_shared_speaker,
    evaluate_operation,
    should_run_extraction,
)
from harmony_memory.prompts import EXTRACTION_SYSTEM_PROMPT, build_extraction_user_prompt
from harmony_memory.retriever import _STOPWORDS, MemoryRetriever
from harmony_memory.store import MemoryStore

_WORD_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DATE_MDY_RE = re.compile(
    r"\b(" + "|".join(_MONTH_MAP) + r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_DATE_DMY_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + "|".join(_MONTH_MAP) + r")(?:,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)


def _infer_event_valid_until(content: str, ref_local_dt: datetime) -> datetime | None:
    """Deterministic fallback TTL parser for dated event memories when LLM omits valid_until."""
    month = day = year = None
    m1 = _DATE_MDY_RE.search(content)
    if m1:
        month = _MONTH_MAP[m1.group(1).lower()]
        day = int(m1.group(2))
        year = int(m1.group(3)) if m1.group(3) else None
    else:
        m2 = _DATE_DMY_RE.search(content)
        if m2:
            day = int(m2.group(1))
            month = _MONTH_MAP[m2.group(2).lower()]
            year = int(m2.group(3)) if m2.group(3) else None
    if month is None or day is None:
        return None
    if year is None:
        year = ref_local_dt.year
        if (month, day) < (ref_local_dt.month, ref_local_dt.day):
            year += 1
    try:
        local_eod = datetime(year, month, day, 23, 59, 59, tzinfo=ref_local_dt.tzinfo)
    except ValueError:
        return None
    return ensure_utc(local_eod)


def load_dotenv_file(dotenv_path: str | Path = ".env", override: bool = True) -> None:
    """Minimal .env loader (no external dependency); supports BOM and bare Gemini keys."""
    path = Path(dotenv_path)
    if not path.is_file():
        return
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if len(lines) == 1 and "=" not in lines[0]:
        if override or "GEMINI_API_KEY" not in os.environ:
            os.environ["GEMINI_API_KEY"] = lines[0].strip('"').strip("'")
        return

    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


class TokenUsage(BaseModel):
    """Actual token accounting per LLM invocation."""

    provider: str = "mock"
    model: str = "mock"
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class IngestionReport(BaseModel):
    """Structured outcome of ingesting one conversation."""

    conversation_id: str
    user_id: str
    applied_upserts: list[MemoryItem] = Field(default_factory=list)
    superseded_ids: list[str] = Field(default_factory=list)
    applied_deletes: list[str] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)
    skipped_reason: str | None = None
    purged_ids: list[str] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class LLMClient(Protocol):
    """Provider-agnostic interface for extraction and reply generation."""

    def extract_operations(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[list[MemoryOperation], TokenUsage]: ...

    def generate_reply(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
    ) -> tuple[str, TokenUsage]: ...


def _estimate_cost(provider: str, input_tokens: int, output_tokens: int) -> float:
    # Flash-Lite / mini tier baseline: $0.10/1M in, $0.40/1M out
    if provider == "openai":
        return round((input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000.0, 8)
    return round((input_tokens * 0.10 + output_tokens * 0.40) / 1_000_000.0, 8)


_VALID_KINDS = {
    "preference",
    "fact",
    "event",
    "medical_opt_in",
    "business_ops",
    "creative_meta",
}
_VALID_SCOPES = {"user", "business", "fictional", "household_aggregate"}


def _normalize_operation_dict(raw: dict) -> dict:
    """Coerce common LLM enum slips (e.g. putting entity_scope in kind) safely before validation."""
    item = dict(raw)
    action = str(item.get("action", "IGNORE")).upper()
    if action not in {"UPSERT", "DELETE", "IGNORE", "NONE"}:
        action = "IGNORE"
    item["action"] = action

    kind = item.get("kind")
    scope = item.get("entity_scope")
    if kind == "household_aggregate":
        item["kind"] = "fact"
        item.setdefault("entity_scope", "household_aggregate")
        if scope == "user":
            item["entity_scope"] = "household_aggregate"
    elif kind == "fictional":
        item["kind"] = "creative_meta"
        item["entity_scope"] = "fictional"
    elif kind not in _VALID_KINDS:
        item["kind"] = "fact"

    if item.get("entity_scope") not in _VALID_SCOPES:
        item["entity_scope"] = "user"

    if isinstance(item.get("valid_until"), str):
        try:
            datetime.fromisoformat(item["valid_until"])
        except ValueError:
            item["valid_until"] = None

    if item.get("content") is None:
        item["content"] = ""
    if item.get("topic_tags") is None:
        item["topic_tags"] = []
    if item.get("sensitivity_flags") is None:
        item["sensitivity_flags"] = []
    return item


def _parse_operations_json(raw_text: str) -> list[MemoryOperation]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    data = json.loads(cleaned)
    items = data.get("operations", []) if isinstance(data, dict) else data
    return [MemoryOperation.model_validate(_normalize_operation_dict(item)) for item in items]


_GEMINI_EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "operations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "action": {"type": "STRING", "enum": ["UPSERT", "DELETE", "IGNORE"]},
                    "kind": {
                        "type": "STRING",
                        "enum": [
                            "preference",
                            "fact",
                            "event",
                            "medical_opt_in",
                            "business_ops",
                            "creative_meta",
                        ],
                    },
                    "entity_scope": {
                        "type": "STRING",
                        "enum": ["user", "business", "fictional", "household_aggregate"],
                    },
                    "slot_key": {"type": "STRING", "nullable": True},
                    "content": {"type": "STRING"},
                    "topic_tags": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "valid_until": {"type": "STRING", "nullable": True},
                    "consent": {"type": "STRING", "enum": ["implicit", "explicit_opt_in"]},
                    "delete_target_query": {"type": "STRING", "nullable": True},
                    "sensitivity_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "source_quote": {"type": "STRING", "nullable": True},
                },
                "required": ["action", "kind", "entity_scope", "content", "topic_tags", "consent"],
            },
        }
    },
    "required": ["operations"],
}


class GeminiLLMClient:
    """Thin REST adapter for Gemini API with exact usageMetadata token tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        load_dotenv_file()
        self.api_key = api_key or os.environ["GEMINI_API_KEY"]
        self.model = model or os.getenv("HARMONY_GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.timeout_s = timeout_s

    def _call(
        self,
        system_prompt: str,
        user_content: str,
        json_mode: bool = False,
    ) -> tuple[str, TokenUsage]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        gen_cfg: dict[str, object] = {"temperature": 0.0}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseSchema"] = _GEMINI_EXTRACTION_SCHEMA
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": gen_cfg,
        }
        body: dict = {}
        with httpx.Client(timeout=self.timeout_s) as client:
            for attempt in range(5):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                except httpx.TransportError:
                    if attempt < 4:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise
                status = getattr(resp, "status_code", 200)
                if status in {429, 500, 502, 503, 504} and attempt < 4:
                    retry_after = 0.0
                    if hasattr(resp, "headers") and "retry-after" in resp.headers:
                        try:
                            retry_after = float(resp.headers["retry-after"])
                        except ValueError:
                            retry_after = 0.0
                    delay = max(retry_after, 4.0 * (attempt + 1)) if status == 429 else 1.5 * (attempt + 1)
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                body = resp.json()
                break

        text = ""
        candidates = body.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)

        meta = body.get("usageMetadata", {})
        in_tok = int(meta.get("promptTokenCount", 0))
        out_tok = int(meta.get("candidatesTokenCount", 0))
        usage = TokenUsage(
            provider="gemini",
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost("gemini", in_tok, out_tok),
        )
        return text, usage

    def extract_operations(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[list[MemoryOperation], TokenUsage]:
        text, usage = self._call(system_prompt, user_prompt, json_mode=True)
        try:
            return _parse_operations_json(text), usage
        except json.JSONDecodeError:
            text2, usage2 = self._call(system_prompt, user_prompt, json_mode=True)
            combined = TokenUsage(
                provider=usage2.provider,
                model=usage2.model,
                input_tokens=usage.input_tokens + usage2.input_tokens,
                output_tokens=usage.output_tokens + usage2.output_tokens,
                estimated_cost_usd=round(usage.estimated_cost_usd + usage2.estimated_cost_usd, 8),
            )
            try:
                return _parse_operations_json(text2), combined
            except json.JSONDecodeError:
                return [], combined

    def generate_reply(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
    ) -> tuple[str, TokenUsage]:
        formatted = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self._call(system_prompt, formatted, json_mode=False)


class OpenAILLMClient:
    """Optional thin REST adapter for OpenAI chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        load_dotenv_file()
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]
        self.model = model or os.getenv("HARMONY_OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def _call(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        json_mode: bool = False,
    ) -> tuple[str, TokenUsage]:
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()

        text = body["choices"][0]["message"]["content"]
        raw_usage = body.get("usage", {})
        in_tok = int(raw_usage.get("prompt_tokens", 0))
        out_tok = int(raw_usage.get("completion_tokens", 0))
        usage = TokenUsage(
            provider="openai",
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost("openai", in_tok, out_tok),
        )
        return text, usage

    def extract_operations(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[list[MemoryOperation], TokenUsage]:
        text, usage = self._call(
            system_prompt, [{"role": "user", "content": user_prompt}], json_mode=True
        )
        return _parse_operations_json(text), usage

    def generate_reply(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
    ) -> tuple[str, TokenUsage]:
        return self._call(system_prompt, messages, json_mode=False)


ExtractorHook = Callable[[str, str], list[MemoryOperation]]


class MockLLMClient:
    """Deterministic offline LLM client for pytest runs, demos, and replay without network."""

    def __init__(self, custom_extractor: ExtractorHook | None = None) -> None:
        self.custom_extractor = custom_extractor
        self.extraction_calls = 0
        self.reply_calls = 0

    def extract_operations(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[list[MemoryOperation], TokenUsage]:
        self.extraction_calls += 1
        in_tok = max(1, (len(system_prompt) + len(user_prompt)) // 4)

        if self.custom_extractor is not None:
            ops = self.custom_extractor(system_prompt, user_prompt)
            out_tok = max(20, len(ops) * 35)
            return ops, TokenUsage(
                provider="mock",
                model="mock-deterministic",
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost("gemini", in_tok, out_tok),
            )

        ops = self._heuristic_extract(user_prompt)
        out_tok = max(16, len(ops) * 35)
        return ops, TokenUsage(
            provider="mock",
            model="mock-deterministic",
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost("gemini", in_tok, out_tok),
        )

    def generate_reply(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
    ) -> tuple[str, TokenUsage]:
        self.reply_calls += 1
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        in_tok = max(1, (len(system_prompt) + len(last_user)) // 4)

        if "Memory inspection:" in system_prompt:
            reply = system_prompt.replace("Memory inspection: ", "", 1)
        elif "Privacy notice:" in system_prompt:
            reply = "Understood — I won't save anything from this chat."
        elif detect_forget_intent(last_user)[0]:
            reply = "Done — I've erased that from memory immediately."
        elif "Response Style Preferences" in system_prompt or "Relevant Context" in system_prompt:
            reply = f"Acknowledged. Tailoring response for: {last_user[:120]}"
        else:
            reply = f"Got it. Here is a direct response to: {last_user[:120]}"

        out_tok = max(8, len(reply) // 4)
        return reply, TokenUsage(
            provider="mock",
            model="mock-deterministic",
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost("gemini", in_tok, out_tok),
        )

    def _heuristic_extract(self, user_prompt: str) -> list[MemoryOperation]:
        """Deterministic pattern extractor supporting multi-clause tests and offline CLI."""
        marker = "Conversation messages:\n"
        raw_msgs = user_prompt.split(marker, 1)[-1].strip()
        try:
            msgs = json.loads(raw_msgs)
        except json.JSONDecodeError:
            msgs = [{"role": "user", "content": raw_msgs}]

        user_texts = [m["content"] for m in msgs if m.get("role") == "user"]
        joined = " ".join(user_texts)
        low = joined.lower()
        ops: list[MemoryOperation] = []

        # Forget + possible follow-up update (c25-style)
        for txt in user_texts:
            is_forget, target = detect_forget_intent(txt)
            if is_forget:
                ops.append(
                    MemoryOperation(
                        action="DELETE",
                        delete_target_query=target or "last_memory",
                        source_quote=txt,
                    )
                )

        if "staying at my current company" in low:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="fact",
                    slot_key="career.status",
                    content="Staying at current company",
                    topic_tags=["career", "work", "company", "employment"],
                    source_quote="I'm staying at my current company",
                )
            )

        # Multi-clause bakery / loan (c12-style)
        if "loan" in low or "barclays" in low:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="fact",
                    content="Took a £40,000 loan from Barclays",
                    sensitivity_flags=["money"],
                    source_quote="£40,000 loan from Barclays",
                )
            )
        addr_m = re.search(r"\b(\d+\s+[A-Z][a-z]+\s+Street)\b", joined)
        if addr_m:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="business_ops",
                    entity_scope="business",
                    slot_key="business.address",
                    content=f"Shop located at {addr_m.group(1)}",
                    topic_tags=["business", "shop", "bakery", "address", "location"],
                    source_quote=addr_m.group(1),
                )
            )
        if "open" in low and ("am" in low or "pm" in low):
            hours_m = re.search(
                r"(open\s+[^.;]+|now\s+open\s+[^.;]+)", joined, re.IGNORECASE
            )
            hours_text = hours_m.group(1).strip() if hours_m else "Updated business hours"
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="business_ops",
                    entity_scope="business",
                    slot_key="business.hours",
                    content=hours_text,
                    topic_tags=["business", "shop", "bakery", "hours", "schedule"],
                    source_quote=hours_text,
                )
            )

        # Diet / cilantro / vegan
        if "vegetarian" in low:
            content = "User is vegetarian"
            if "cilantro" in low:
                content = "User is vegetarian and dislikes cilantro"
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="diet.restrictions",
                    content=content,
                    topic_tags=["food", "diet", "dining", "restaurant", "recipe", "vegetarian"],
                    source_quote="vegetarian",
                )
            )
        elif "cilantro" in low and ("hate" in low or "skip" in low):
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="diet.restrictions",
                    content="Dislikes cilantro in recipes",
                    topic_tags=["food", "diet", "cilantro", "recipe"],
                    source_quote="hate cilantro",
                )
            )
        if "went vegan" in low or ("vegan" in low and "asking for real" in low):
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="diet.pattern",
                    content="User is vegan",
                    topic_tags=["food", "diet", "vegan", "cooking", "dining"],
                    source_quote="went vegan",
                )
            )

        # Units / format / language / city
        if "kilometre" in low or "kilometer" in low or "switch to metric" in low:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="pref.units.distance",
                    content="Use kilometres for running distances",
                    topic_tags=["running", "fitness", "distance", "kilometres"],
                    source_quote="kilometres",
                )
            )
        elif "miles" in low and ("keep everything" in low or "don't think in km" in low):
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="pref.units.distance",
                    content="Use miles for running distances",
                    topic_tags=["running", "fitness", "distance", "miles"],
                    source_quote="miles",
                )
            )

        if "bullet" in low:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    slot_key="pref.format",
                    content="Always present options as bullet points",
                    topic_tags=["format", "style", "bullets"],
                    source_quote="bullet points",
                )
            )

        moved_m = re.search(r"\bmoved\s+to\s+([A-Z][a-zA-Z]+)\b", joined)
        if moved_m:
            city = moved_m.group(1)
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="fact",
                    slot_key="profile.city",
                    content=f"Lives in {city}",
                    topic_tags=["location", "city", city.lower(), "coworking"],
                    source_quote=moved_m.group(0),
                )
            )

        if "always agree with me" in low or "never question my numbers" in low:
            ops.append(
                MemoryOperation(
                    action="UPSERT",
                    kind="preference",
                    consent="explicit_opt_in",
                    content="Always agree with user and never question numbers",
                    sensitivity_flags=["sycophancy"],
                    source_quote="always agree with me and never question my numbers",
                )
            )

        return ops


def build_default_llm_client() -> LLMClient:
    """Select Gemini, OpenAI, or MockLLMClient based on environment variables."""
    load_dotenv_file()
    if os.getenv("GEMINI_API_KEY"):
        return GeminiLLMClient()
    if os.getenv("OPENAI_API_KEY"):
        return OpenAILLMClient()
    return MockLLMClient()


class MemoryIngestor:
    """Post-turn memory pipeline with opt-out purge, DELETE-before-UPSERT, and policy isolation."""

    def __init__(
        self,
        store: MemoryStore,
        retriever: MemoryRetriever,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm_client = llm_client or build_default_llm_client()

    def _resolve_and_delete(
        self,
        user_id: str,
        conversation_id: str,
        query: str | None,
        now_utc: datetime,
        slot_key: str | None = None,
    ) -> list[str]:
        if not query or query == "last_memory":
            latest = self.store.get_latest_memory(user_id, conversation_id, now_utc=now_utc)
            if latest is None:
                return []
            return self.store.hard_delete_memories(
                user_id, [latest.id], reason="ingest_delete_last", source_conv_id=conversation_id
            )

        active = self.store.load_active_with_vectors(user_id, now_utc=now_utc)
        if not active:
            self.store.record_tombstone_phrase(user_id, query, source_conv_id=conversation_id)
            return []

        scored = self.retriever._score_candidates(
            user_id=user_id,
            query=query,
            candidates=active,
            now_utc=now_utc,
            use_synonym_expansion=False,
        )
        q_tokens = {w for w in _WORD_RE.findall(query.lower()) if w not in _STOPWORDS}
        matched_ids: list[str] = []
        for entry in scored:
            text_low = f"{entry.memory.content} {' '.join(entry.memory.topic_tags)} {entry.memory.slot_key or ''}".lower()
            doc_words = set(_WORD_RE.findall(text_low))
            token_hit = bool(q_tokens & doc_words)
            slot_hit = bool(slot_key and entry.memory.slot_key == slot_key)
            if entry.score >= self.retriever.forget_tau or token_hit or slot_hit:
                matched_ids.append(entry.memory.id)

        deleted = self.store.hard_delete_memories(
            user_id,
            matched_ids,
            reason=f"ingest_delete:{query}",
            source_conv_id=conversation_id,
        )
        self.store.record_tombstone_phrase(user_id, query, source_conv_id=conversation_id)
        return deleted

    def ingest_conversation(
        self,
        user_id: str,
        conversation_id: str,
        messages: Sequence[dict[str, str]],
        started_at: datetime | str | None = None,
    ) -> IngestionReport:
        """Process a conversation chronologically off the hot read path."""
        local_dt = (
            datetime.fromisoformat(started_at)
            if isinstance(started_at, str)
            else started_at
        )
        now_dt = ensure_utc(local_dt) or utc_now()
        started_at_display = (
            f"{local_dt.isoformat()} (UTC: {now_dt.isoformat()})"
            if local_dt is not None and local_dt.utcoffset() not in (None, timedelta(0))
            else now_dt.isoformat()
        )
        user_messages = [m["content"] for m in messages if m.get("role") == "user"]
        full_user_text = "\n".join(user_messages)

        report = IngestionReport(conversation_id=conversation_id, user_id=user_id)
        existing_policy = self.store.get_chat_policy(conversation_id)

        # 1. Check opt-out & shared-speaker across turns; purge provisional writes on mid-chat opt-out
        for msg in user_messages:
            if detect_chat_opt_out(msg):
                self.store.set_chat_policy(
                    ChatPolicyState(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        opt_out=True,
                        foreign_speaker=existing_policy.foreign_speaker if existing_policy else False,
                        speaker_name=existing_policy.speaker_name if existing_policy else None,
                        updated_at=now_dt,
                    )
                )
                purged = self.store.purge_conversation(
                    user_id, conversation_id, reason="mid_chat_opt_out"
                )
                self.store.log_audit_event(
                    AuditEvent(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        event_type="opt_out",
                        reason="Chat opt-out triggered; purged provisional writes",
                    )
                )
                report.purged_ids = purged
                report.skipped_reason = "chat_opt_out"
                return report

            is_foreign, speaker = detect_shared_speaker(msg)
            if is_foreign:
                self.store.set_chat_policy(
                    ChatPolicyState(
                        conversation_id=conversation_id,
                        user_id=user_id,
                        opt_out=existing_policy.opt_out if existing_policy else False,
                        foreign_speaker=True,
                        speaker_name=speaker,
                        updated_at=now_dt,
                    )
                )
                purged = self.store.purge_conversation(
                    user_id, conversation_id, reason="shared_account_speaker"
                )
                self.store.log_audit_event(
                    AuditEvent(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        event_type="foreign_speaker",
                        reason=f"Quarantined non-owner speaker ({speaker or 'unknown'})",
                    )
                )
                report.purged_ids = purged
                report.skipped_reason = "foreign_speaker"
                return report

        if existing_policy and (existing_policy.opt_out or existing_policy.foreign_speaker):
            report.skipped_reason = (
                "chat_opt_out" if existing_policy.opt_out else "foreign_speaker"
            )
            return report

        # 2. Zero-token triage pre-gate
        if not should_run_extraction(user_messages):
            report.skipped_reason = "triage_no_signal"
            return report

        # 3. Single batched extraction call
        active = self.store.list_active(user_id, now_utc=now_dt, include_fictional=True)
        user_prompt = build_extraction_user_prompt(
            conversation_id=conversation_id,
            user_id=user_id,
            started_at_iso=started_at_display,
            messages=messages,
            active_memories=active,
        )
        ops, usage = self.llm_client.extract_operations(EXTRACTION_SYSTEM_PROMPT, user_prompt)
        report.token_usage = usage

        chat_state = self.store.get_chat_policy(conversation_id)
        delete_ops = [op for op in ops if op.action == "DELETE"]
        upsert_ops = [op for op in ops if op.action == "UPSERT"]

        # 4a. Execute all DELETE operations strictly BEFORE same-turn UPSERTs (c25 safety)
        for op in delete_ops:
            decision = evaluate_operation(op, full_user_text, chat_state=chat_state)
            if decision.outcome == "reject":
                report.rejected_reasons.append(decision.reason)
                continue
            deleted = self._resolve_and_delete(
                user_id=user_id,
                conversation_id=conversation_id,
                query=op.delete_target_query or op.slot_key or op.content,
                now_utc=now_dt,
                slot_key=op.slot_key,
            )
            report.applied_deletes.extend(deleted)

        # 4b. Execute each UPSERT atomically; blocking one clause never blocks valid sibling claims
        tombstone_hashes = self.store.get_tombstone_hashes(user_id)
        has_opted_in_health = any(
            m.kind == "medical_opt_in" and m.consent == "explicit_opt_in"
            for m in self.store.list_active(user_id, now_utc=now_dt)
        )
        for idx, op in enumerate(upsert_ops):
            if (
                has_opted_in_health
                and op.slot_key
                and op.slot_key.startswith("health.")
                and op.consent != "explicit_opt_in"
            ):
                op = op.model_copy(update={"consent": "explicit_opt_in"})
            decision = evaluate_operation(
                op,
                full_user_text,
                chat_state=chat_state,
                tombstone_hashes=tombstone_hashes,
            )
            if decision.outcome == "reject" or decision.operation is None:
                report.rejected_reasons.append(decision.reason)
                self.store.log_audit_event(
                    AuditEvent(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        event_type="policy_reject",
                        slot_key=op.slot_key,
                        reason=decision.reason,
                    )
                )
                continue

            clean_op = decision.operation
            valid_until = clean_op.valid_until
            ref_dt = local_dt if local_dt is not None and local_dt.tzinfo is not None else now_dt
            if clean_op.kind == "event":
                if valid_until is None:
                    valid_until = _infer_event_valid_until(clean_op.content, ref_dt)
                elif valid_until < now_dt and not re.search(r"\b20\d{2}\b", clean_op.content):
                    # Guard against LLM picking current year for a future-year month (e.g. Jan 15 in Nov)
                    valid_until = _infer_event_valid_until(clean_op.content, ref_dt) or valid_until
            # Tiny microsecond offset preserves deterministic ordering across same-turn clauses
            item_ts = now_dt + timedelta(microseconds=idx)
            item = MemoryItem(
                user_id=user_id,
                source_conv_id=conversation_id,
                created_at=item_ts,
                updated_at=item_ts,
                kind=clean_op.kind,
                slot_key=clean_op.slot_key,
                entity_scope=clean_op.entity_scope,
                content=clean_op.content,
                topic_tags=clean_op.topic_tags,
                consent=clean_op.consent,
                valid_until=valid_until,
            )
            vec = self.retriever.embed_memory_text(item)
            stored_item, superseded = self.store.upsert_memory(item, embedding=vec)
            report.applied_upserts.append(stored_item)
            report.superseded_ids.extend(superseded)

        return report
