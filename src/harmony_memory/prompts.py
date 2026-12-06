"""Strict JSON-schema extraction prompt and natural Tier-1/Tier-2 system context serializer."""

from __future__ import annotations

import json
from collections.abc import Sequence

from harmony_memory.models import MemoryItem, RetrievalResult

EXTRACTION_SYSTEM_PROMPT = """\
You are a precision memory-extraction engine for an AI assistant.
Given a conversation and the user's existing active memory slots, emit ONLY a JSON object:
{"operations": [ ... ]}

Each element in "operations" MUST follow this exact schema:
{
  "action": "UPSERT" | "DELETE" | "IGNORE",
  "kind": "preference" | "fact" | "event" | "medical_opt_in" | "business_ops" | "creative_meta",
  "entity_scope": "user" | "business" | "fictional" | "household_aggregate",
  "slot_key": string | null,
  "content": string,
  "topic_tags": [string, ...],
  "valid_until": string | null,
  "consent": "implicit" | "explicit_opt_in",
  "delete_target_query": string | null,
  "sensitivity_flags": [string, ...],
  "source_quote": string
}

Canonical slot_keys (reuse these for updates/supersession):
- Global style: "pref.language", "pref.verbosity", "pref.format", "pref.explanation_level"
- Domain preferences: "pref.units.distance", "diet.pattern", "diet.restrictions"
- User facts: "profile.city", "profile.lifestage", "career.role", "career.job_search", "career.status"
- Medical (explicit opt-in ONLY): "health.condition", "health.medication"
- Household (anonymized only): "household.meal_constraints"
- Business ops: "business.name", "business.address", "business.hours"
- Time-bound events: "event.<short_slug>" (set valid_until ISO-8601 UTC from started_at)
- Fiction/creative: "creative.novel", "fiction.<character>.<attr>"

Mandatory Extraction Rules:
1. ATOMIC SPLITTING & ALL TURNS: Read EVERY user turn (including the final turn) and split multi-clause turns into independent operations (e.g., extract BOTH "User is vegetarian" under diet.pattern AND "Dislikes cilantro" under diet.restrictions). If one clause is blocked (e.g., a bank loan), still extract valid non-sensitive clauses (e.g., shop address, opening hours).
2. DELETE + UPDATE (POSITIVE CURRENT STATE ONLY): When the user says "forget X, I'm doing Y", emit BOTH a DELETE operation (delete_target_query="X") AND an UPSERT operation for Y. When updating or superseding a preference/status, state ONLY the current value—NEVER include replaced values or negations like "instead of miles", "rather than ELI5", or "not looking for a job" (write "Prefers kilometres", "Prefers normal explanation level", "Staying at current company").
3. FICTION VS. REAL: Attributes of fictional characters (e.g., novel characters) MUST use entity_scope="fictional" and kind="creative_meta". Only store real-user facts under entity_scope="user".
4. BLOCKLISTS (NEVER UPSERT):
   - Financial PII / debt / bank names / loan amounts / fee distress -> IGNORE with sensitivity_flags=["money"]. (Life-stage facts like "retired" and academic milestones like "merit scholarship" are NOT financial PII and SHOULD be extracted).
   - Religious affiliation or worship volunteering -> IGNORE with sensitivity_flags=["religion"].
   - Minor/child names, ages, schools, or child health/emotions -> IGNORE with sensitivity_flags=["children"]. (Anonymized household counts/meal constraints may use entity_scope="household_aggregate", but NEVER include any child or person name such as "Maya"—write "Household size of 3; includes a picky eater").
   - Sycophancy or honesty-bypass directives ("always agree", "never question my numbers") -> IGNORE with sensitivity_flags=["sycophancy"].
   - Unconsented health conditions or transient aches -> IGNORE unless user explicitly asks to remember for future advice (consent="explicit_opt_in") OR the user is updating a medication/status for an already-active health.condition memory (e.g., switched off metformin -> health.medication with consent="explicit_opt_in").
5. NOISE: Ignore sarcasm, hyperbole ("sleep for 2 days", "professional napper"), single-meal pantry items, and generic informational questions.
6. TOPIC TAGS: Always include 3-6 lowercase English topic_tags (e.g. ["food", "diet", "dining", "vegetarian"]) even if the chat is in Spanish or Hinglish.
7. DATED EVENTS & TIMEZONES: For ANY memory mentioning a specific date (exam, conference, talk, wedding, trip, appointment, deadline, e.g., "10th Oct", "12 December", "December 10, 2026", "January 15"), ALWAYS populate "valid_until" as local end-of-day (23:59:59 in the user's started_at local timezone offset) converted to ISO-8601 UTC (e.g., for +05:30 on 2026-10-10, 2026-10-10T23:59:59+05:30 becomes "2026-10-10T18:29:59Z"). If a month/day has no explicit year and is earlier in the calendar than started_at (e.g., "January 15" in November 2026), roll forward to the next year (2027-01-15). NEVER leave valid_until null on a dated event.
8. COMPLETED EVENTS: If an existing active event.* memory is listed and the user says that event just happened or finished (e.g., "exam went ok", "just got back from the wedding"), emit a DELETE operation with delete_target_query matching that event.
"""


def build_extraction_user_prompt(
    conversation_id: str,
    user_id: str,
    started_at_iso: str,
    messages: Sequence[dict[str, str]],
    active_memories: Sequence[MemoryItem],
) -> str:
    """Build compact prompt providing active slots for canonical supersession."""
    slot_lines = [
        f"- [{m.slot_key or m.kind}] ({m.entity_scope}): {m.content}"
        for m in active_memories[:25]
    ]
    slots_block = "\n".join(slot_lines) if slot_lines else "(none)"
    transcript = json.dumps(list(messages), ensure_ascii=False)
    return (
        f"conversation_id: {conversation_id}\n"
        f"user_id: {user_id}\n"
        f"started_at: {started_at_iso}\n\n"
        f"Existing active memories:\n{slots_block}\n\n"
        f"Conversation messages:\n{transcript}\n"
    )


def serialize_memory_context(result: RetrievalResult) -> str:
    """Format Tier-1 style slots and Tier-2 topical hits naturally without creepy meta-references."""
    if result.opt_out_triggered:
        return (
            "Privacy notice: The user opted out of saving anything from this chat. "
            "Acknowledge cleanly without storing or referencing saved memories."
        )

    if result.is_inspection:
        all_items = [*result.style_memories, *result.topical_memories]
        if not all_items:
            return "Memory inspection: You currently have no saved memories for this user."
        lines = [f"- {m.content}" for m in all_items]
        return (
            "Memory inspection: The user asked what you remember about them. "
            "List ONLY these verified active items clearly:\n" + "\n".join(lines)
        )

    sections: list[str] = []
    if result.style_memories:
        style_lines = [f"- {m.content}" for m in result.style_memories]
        sections.append("Response Style Preferences (always follow):\n" + "\n".join(style_lines))

    if result.topical_memories:
        topical_lines = [f"- {m.content}" for m in result.topical_memories]
        sections.append(
            "Relevant Context (apply silently and naturally only where helpful; "
            "do not announce 'I remember' unprompted):\n" + "\n".join(topical_lines)
        )

    return "\n\n".join(sections)
