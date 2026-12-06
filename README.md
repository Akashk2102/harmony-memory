# Harmony Memory

A low-latency, policy-governed personal memory engine for AI assistants — built for `< 300 ms` zero-LLM hot-path retrieval, `< $0.02/user/month` unit economics, strict compliance & safety guardrails, and immediate cross-device erasure.

---

## 3-Step Quickstart

### 1. Install in a Python 3.11+ virtual environment
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"
```

### 2. Configure `.env` (optional for live Gemini extraction; mock mode works offline)
```ini
GEMINI_API_KEY=your_gemini_api_key_here
# Optional overrides:
# HARMONY_GEMINI_MODEL=gemini-3.5-flash-lite
# HARMONY_EMBEDDER=tfidf
```

### 3. Run the CLI demo, FastAPI server, tests, or chronological replay
```powershell
# Interactive cross-device CLI demo (phone <-> laptop)
.venv\Scripts\python.exe -m harmony_memory.cli --demo

# FastAPI cross-device backend (POST /chat, GET /memories/{user_id}, DELETE /memories/{user_id}/{memory_id})
.venv\Scripts\uvicorn.exe harmony_memory.api:app --reload

# Unit, integration, and mock replay test suite
.venv\Scripts\pytest.exe -v

# Full chronological replay against live Gemini across c01-c30 + 12 unseen cases
.venv\Scripts\python.exe -m eval.replay --mode live
```

---

## Two-Path Architecture Overview

```text
User Turn (phone / laptop / API)
  │
  ├─► [HOT READ PATH — Zero LLM Calls, < 300 ms]
  │     1. Sync pre-reply governance: opt-out ("don't save"), shared speaker,
  │        immediate hard-delete ("forget <topic>" / "forget that"), inspection ("what do you remember?")
  │     2. Tier-1 Always-On Style Slots ONLY (pref.language, pref.verbosity, pref.format, pref.explanation_level)
  │     3. Tier-2 Gated Topical Recall (score >= tau): SQLite FTS5 BM25 + query-coverage scaling
  │        + cosine similarity + multiplicative recency + TTL & fiction filters
  │
  └─► [ASYNC WRITE PATH — Post-Turn, Policy-Gated]
        1. Zero-token triage pre-gate (1st-person markers + pronoun-less imperative directives)
        2. Single batched LLM extraction (Gemini / OpenAI / Mock) with local timezone -> UTC valid_until
        3. Deterministic policy.py gate: anti-sycophancy, fiction isolation, legal blocklists
           (money/religion/children, named household PII), explicit opt-in medical rule, tombstones
        4. Transactional SQLite WAL commit: DELETE before same-turn UPSERT, slot_key supersession
```

---

## Live Benchmark & Validation Results

Measured on [conversations.jsonl](file:///c:/projects/harmony-memory/data/conversations.jsonl) (`c01`–`c30`) + [unseen_cases.jsonl](file:///c:/projects/harmony-memory/eval/unseen_cases.jsonl) (`12` unseen records across 10 adversarial/generalization scenarios) using `gemini-3.5-flash-lite` + SQLite WAL/FTS5 (`tfidf` embedder mode):

| Metric | Observed Measurement | Target / SLA |
| :--- | :--- | :--- |
| **Chronological Replay Checkpoints (`--mode live`)** | **16 / 16 passed** (`c01`–`c30` + 12 unseen) | 100% pass |
| **Hot-Path Retrieval Latency** | **`p50 = 0.386 ms` / `p95 = 3.431 ms`** | `< 300 ms` |
| **Live Extraction Token Usage** | **`57,500` input / `9,154` output tokens** (`$0.009412` total replay) | Tracked per call |
| **Extrapolated Unit Economics (20 convs/user/mo)** | **`$0.00448 / user / month`** (`$4,481.71 / mo` @ 1M users) | `< $0.02 / user / month` |
| **Automated Test Suite (`pytest -v`)** | **25 / 25 passed** (policy, store, retriever, ingestor, API, mock replay) | All passing |
| **Lint (`ruff check src tests eval`)** | **All checks passed** | Zero errors |

---

## Known Quirks & V2 Roadmap

- **Slot Granularity (`u4` Spanish proficiency)**: In live extraction, `"I'm intermediate"` (`c10`) was tagged by the LLM under `pref.explanation_level` (`"Intermediate Spanish proficiency level"`) rather than a separate `profile.language_proficiency` / `profile.skill` slot; in V2, add `profile.skill` / `profile.language_proficiency` to the canonical slot list so response-style slots (`STYLE_SLOTS`) stay strictly separated from skill facts.
- **Deferred Semantic Embeddings (`all-MiniLM-L6-v2`)**: The current benchmark uses zero-dependency `topic_tags` + SQLite FTS5 BM25 + hashed TF-IDF (`3.431 ms` p95). When scaling to larger unstructured memory volumes, enable `[project.optional-dependencies] embeddings` (`sentence-transformers`) at startup (`~20–45 ms` p95 CPU cosine).
- **Multi-Node Storage**: SQLite WAL + FTS5 handles single-node cross-device sharing via `api.py`; V2 can swap `MemoryStore` behind the same interface for Postgres + `pgvector` + `tsvector`.
