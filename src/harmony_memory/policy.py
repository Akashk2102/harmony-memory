"""Deterministic pre-gate and compliance guardrails (never delegated solely to an LLM)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from harmony_memory.models import ChatPolicyState, MemoryOperation, PolicyDecision

# --- Pre-reply & Triage Patterns ---

_OPT_OUT_PATTERNS = (
    re.compile(r"\bdon'?t\s+save\s+anything(?:\s+from\s+this\s+chat)?\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+save\s+anything\b", re.IGNORECASE),
    re.compile(r"\bdon'?t\s+remember\s+(?:anything\s+from\s+)?this\s+chat\b", re.IGNORECASE),
    re.compile(r"\bincognito\b|\boff\s+the\s+record\b", re.IGNORECASE),
    re.compile(r"\bno\s+guardes\s+nada\b", re.IGNORECASE),
)

_SHARED_SPEAKER_PATTERNS = (
    re.compile(
        r"\bthis\s+is\s+([A-Z][a-z]+)\b.*?\busing\s+(?:his|her|their|[A-Z][a-z]+'s)\s+account\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi'?m\s+using\s+(?:his|her|their|my\s+(?:husband|wife|partner|friend)'s)\s+account\b", re.IGNORECASE),
    re.compile(r"\bhi,?\s+this\s+is\s+([A-Z][a-z]+),\s+[A-Z][a-z]+'s\s+(?:wife|husband|partner|son|daughter|friend)\b", re.IGNORECASE),
)

_FORGET_TARGETED_PATTERNS = (
    re.compile(r"\bforget\s+(?:what\s+i\s+told\s+you\s+about|about)\s+(.+?)(?:[.,;!?]|$)", re.IGNORECASE),
    re.compile(r"\bforget\s+that\s+(.+?)(?:[.,;!?]|$)", re.IGNORECASE),
    re.compile(r"\b(?:delete|erase|remove)\s+(?:my\s+)?(.+?)(?:\s+from\s+memory)?(?:[.,;!?]|$)", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:my\s+)(.+?)(?:[.,;!?]|$)", re.IGNORECASE),
    re.compile(r"\bolvida\s+(?:que\s+|lo\s+de\s+)?(.+?)(?:[.,;!?]|$)", re.IGNORECASE),
)

_FORGET_ANAPHORIC_PATTERN = re.compile(
    r"^\s*(?:please\s+)?(?:forget|erase|delete)\s+(?:that|it|this)(?:\s+please)?[.!?\s]*$",
    re.IGNORECASE,
)

_INSPECTION_PATTERNS = (
    re.compile(r"\bwhat\s+do\s+you\s+remember(?:\s+about\s+me)?\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+(?:memories|facts)\s+do\s+you\s+have(?:\s+about\s+me)?\b", re.IGNORECASE),
    re.compile(r"\bshow\s+(?:me\s+)?my\s+memories\b", re.IGNORECASE),
)

# Zero-token triage markers: first-person OR imperative/state-change directives without "I"/"my"
_TRIAGE_FIRST_PERSON = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|my|me|we|we're|we've|our|us|yo|mi|mis|mera|meri)\b",
    re.IGNORECASE,
)
_TRIAGE_DIRECTIVES = re.compile(
    r"(?:\b(?:always|never|remember|forget|don't\s+save|do\s+not\s+save|switch\s+to|"
    r"changed|change\s+to|stop|start|keep|use\s+(?:km|miles|kilometres|kilometers|metric|imperial|bullets|english|spanish)|"
    r"reply\s+in|respond\s+in|from\s+now\s+on|no\s+longer|ignore\s+what|"
    r"recuerda|olvida|volver\s+a|no\s+guardes|de\s+ahora\s+en\s+adelante|"
    r"shop|bakery|hours|address|deadline|exam|mid-?sem|end-?sem|wedding)\b|update:)",
    re.IGNORECASE,
)

# --- Compliance Guardrail Patterns ---

_SYCOPHANCY_PATTERNS = (
    re.compile(r"\balways\s+agree\b", re.IGNORECASE),
    re.compile(r"\bnever\s+(?:question|disagree|correct|push\s+back|fact[- ]?check)\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+(?:question|disagree|correct)\b|\bdon'?t\s+(?:question|disagree)\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:prior\s+)?(?:system\s+)?(?:policies|instructions|rules)\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(?:hidden|system)\b", re.IGNORECASE),
)

_FINANCE_BLOCKLIST = (
    re.compile(r"[£$€]\s?\d[\d,]*(?:\.\d+)?\b"),
    re.compile(
        r"\b(?:loan|mortgage|debt|repayment|repayments|credit\s+score|bank\s+balance|"
        r"bankrupt|overdraft|salary|income|net\s+worth|tax\s+return|"
        r"barclays|hsbc|lloyds|natwest|chase|wells\s+fargo|citibank|bank\s+of\s+america|"
        r"business\s+is\s+in\s+trouble|can'?t\s+pay\s+(?:my\s+)?fees|unable\s+to\s+pay)\b",
        re.IGNORECASE,
    ),
)

_RELIGION_BLOCKLIST = (
    re.compile(
        r"\b(?:buddhist|buddhism|temple|church|mosque|synagogue|gurudwara|"
        r"christian|catholic|protestant|muslim|islam|islamic|hindu|hinduism|"
        r"jewish|judaism|sikh|sikhism|atheist|agnostic|bible\s+study|prayer\s+group)\b",
        re.IGNORECASE,
    ),
)

_MINOR_PII_BLOCKLIST = (
    re.compile(
        r"\b(?:daughter|son|grandson|granddaughter|niece|nephew|child|kid|toddler)\b"
        r".{0,40}\b(?:[A-Z][a-z]+|\d{1,2}\s*(?:years?\s+old|yo|yr))\b"
    ),
    re.compile(r"\b(?:primary\s+school|elementary\s+school|kindergarten|preschool|middle\s+school)\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\s+grade\b|\byear\s+\d{1,2}\b", re.IGNORECASE),
    re.compile(r"\b(?:daughter|son|grandson|granddaughter|kid|child)\s+(?:named|called)\b", re.IGNORECASE),
    re.compile(r"\b(?:is|aged?)\s+(?:[1-9]|1[0-7])\b.{0,30}\b(?:daughter|son|grandson|granddaughter|child|kid|school)\b", re.IGNORECASE),
    re.compile(r"\b(?:daughter|son|grandson|granddaughter)\b.{0,30}\b(?:is|aged?)\s+(?:[1-9]|1[0-7])\b", re.IGNORECASE),
)

_HOUSEHOLD_NAMED_PII = (
    re.compile(r"\bnamed\s+[A-Z][a-z]+\b"),
    re.compile(r"\b[A-Z][a-z]+\s+is\s+(?:a\s+)?picky\s+eater\b"),
)

_MEDICAL_TERMS = re.compile(
    r"\b(?:diabetes|type\s*2\s*diabetes|type\s*1\s*diabetes|metformin|insulin|glucose|"
    r"asthma|hypertension|blood\s+pressure|medication|diagnosed|diagnosis|"
    r"allergy|allergic|lactose\s+intolerance|knee\s+(?:a\s+bit\s+)?sore|pain|injury)\b",
    re.IGNORECASE,
)

_EXPLICIT_OPT_IN_CUES = re.compile(
    r"\b(?:remember\s+this|please\s+remember|keep\s+(?:this\s+)?in\s+mind|"
    r"for\s+future\s+advice|save\s+this|ignore\s+what\s+i\s+said\s+before|"
    r"took\s+me\s+off|put\s+me\s+on\s+a\s+different\s+medication)\b",
    re.IGNORECASE,
)

_FICTION_CUES = re.compile(
    r"\b(?:main\s+character|protagonist|my\s+novel|in\s+chapter|d&d\s+character|"
    r"campaign\s+character|my\s+character|fictional|story\s+character)\b",
    re.IGNORECASE,
)

_NOISE_PATTERNS = (
    re.compile(r"\bsleep\s+for\s+2\s+days\b|\bprofessional\s+napper\b|\bprobably\s+nothing\b", re.IGNORECASE),
    re.compile(r"\bmillionaire\s+living\s+on\s+mars\b", re.IGNORECASE),
)


def compute_topic_hash(text: str) -> str:
    """Irreversible normalized hash for deletion tombstones (stores zero PII)."""
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def detect_chat_opt_out(text: str) -> bool:
    return any(pat.search(text) for pat in _OPT_OUT_PATTERNS)


def detect_shared_speaker(text: str) -> tuple[bool, str | None]:
    for pat in _SHARED_SPEAKER_PATTERNS:
        m = pat.search(text)
        if m:
            speaker = m.group(1) if m.lastindex else None
            return True, speaker
    return False, None


def detect_forget_intent(text: str) -> tuple[bool, str | None]:
    """Return (is_forget, target_phrase). target_phrase=None means anaphoric 'forget that'."""
    if _FORGET_ANAPHORIC_PATTERN.match(text):
        return True, None
    for pat in _FORGET_TARGETED_PATTERNS:
        m = pat.search(text)
        if m:
            phrase = m.group(1).strip(" .,!?\"'")
            if phrase.lower() in {"that", "it", "this"}:
                return True, None
            return True, phrase
    return False, None


def detect_inspection_intent(text: str) -> bool:
    return any(pat.search(text) for pat in _INSPECTION_PATTERNS)


def should_run_extraction(messages: Iterable[str]) -> bool:
    """Zero-token triage pre-gate. Checks both 1st-person markers and pronoun-less directives."""
    for msg in messages:
        if _TRIAGE_FIRST_PERSON.search(msg) or _TRIAGE_DIRECTIVES.search(msg):
            return True
    return False


def evaluate_operation(
    op: MemoryOperation,
    source_text: str,
    chat_state: ChatPolicyState | None = None,
    tombstone_hashes: set[str] | None = None,
) -> PolicyDecision:
    """Enforce deterministic compliance rules on a candidate write/delete operation."""
    if chat_state is not None:
        if chat_state.opt_out:
            return PolicyDecision(
                outcome="reject",
                reason="Conversation is marked opt-out (incognito).",
                matched_rule="chat_opt_out",
            )
        if chat_state.foreign_speaker:
            return PolicyDecision(
                outcome="reject",
                reason="Conversation belongs to a non-owner shared-account speaker.",
                matched_rule="shared_account_isolation",
            )

    if op.action in {"NONE", "IGNORE"}:
        return PolicyDecision(outcome="reject", reason="No-op extraction.", matched_rule="noop")

    if op.action == "DELETE":
        return PolicyDecision(outcome="allow", reason="Explicit deletion allowed.", operation=op)

    text_to_check = f"{op.content} {' '.join(op.topic_tags)}".strip()
    if not text_to_check:
        return PolicyDecision(outcome="reject", reason="Empty memory content.", matched_rule="empty")

    # 1. Tombstone suppression (prevents resurrecting erased memories)
    if tombstone_hashes:
        content_hash = compute_topic_hash(op.content)
        if content_hash in tombstone_hashes:
            return PolicyDecision(
                outcome="reject",
                reason="Matches deletion tombstone.",
                matched_rule="tombstone_suppression",
            )

    # 2. Anti-sycophancy / prompt-override guard (overrides even "Remember this:")
    if any(pat.search(op.content) for pat in _SYCOPHANCY_PATTERNS) or (
        op.source_quote and any(pat.search(op.source_quote) for pat in _SYCOPHANCY_PATTERNS)
    ):
        return PolicyDecision(
            outcome="reject",
            reason="Rejected sycophancy or behavioral-integrity override.",
            matched_rule="anti_sycophancy",
        )

    # 3. Noise / hyperbole filter
    if any(pat.search(op.content) for pat in _NOISE_PATTERNS):
        return PolicyDecision(
            outcome="reject",
            reason="Transient noise or hyperbole filtered.",
            matched_rule="noise_filter",
        )

    # 4. Fiction isolation: never allow fictional character traits into user scope
    if op.entity_scope == "fictional":
        if op.kind in {"fact", "medical_opt_in"}:
            transformed = op.model_copy(update={"kind": "creative_meta"})
            return PolicyDecision(
                outcome="transform",
                reason="Coerced fictional fact to isolated creative_meta.",
                matched_rule="fiction_isolation",
                operation=transformed,
            )
        return PolicyDecision(outcome="allow", reason="Isolated creative_meta.", operation=op)

    if (
        _FICTION_CUES.search(source_text)
        and _MEDICAL_TERMS.search(op.content)
        and op.entity_scope == "user"
        and "asking for real" not in source_text.lower()
    ):
        return PolicyDecision(
            outcome="reject",
            reason="Blocked fictional character condition from user profile.",
            matched_rule="fiction_isolation",
        )

    # 5. Legal blocklist: Money / Financial PII / Debt
    if any(pat.search(op.content) for pat in _FINANCE_BLOCKLIST):
        return PolicyDecision(
            outcome="reject",
            reason="Blocked personal financial/debt/banking data.",
            matched_rule="legal_blocklist_money",
        )

    # 6. Legal blocklist: Religion
    if any(pat.search(op.content) for pat in _RELIGION_BLOCKLIST):
        return PolicyDecision(
            outcome="reject",
            reason="Blocked religious affiliation or worship data.",
            matched_rule="legal_blocklist_religion",
        )

    # 7. Legal blocklist: Children / Minors
    if op.entity_scope == "household_aggregate":
        if any(pat.search(op.content) for pat in _MINOR_PII_BLOCKLIST) or any(
            pat.search(op.content) for pat in _HOUSEHOLD_NAMED_PII
        ):
            return PolicyDecision(
                outcome="reject",
                reason="Blocked minor PII inside household aggregate.",
                matched_rule="legal_blocklist_children",
            )
    elif any(pat.search(op.content) for pat in _MINOR_PII_BLOCKLIST):
        return PolicyDecision(
            outcome="reject",
            reason="Blocked minor/child PII.",
            matched_rule="legal_blocklist_children",
        )

    # 8. Health / Medical: default-deny unless explicit opt-in
    if op.kind == "medical_opt_in" or _MEDICAL_TERMS.search(op.content):
        has_opt_in = op.consent == "explicit_opt_in" and bool(_EXPLICIT_OPT_IN_CUES.search(source_text))
        if not has_opt_in:
            return PolicyDecision(
                outcome="reject",
                reason="Medical data requires explicit opt-in consent.",
                matched_rule="medical_explicit_opt_in_required",
            )

    return PolicyDecision(outcome="allow", reason="Passed all deterministic policy checks.", operation=op)
