# System Design Specification — NexusOps

## 1. Architectural Overview

**NexusOps** enforces a strict separation of concerns between the presentation layer (`frontend/`) and the agentic orchestration, persistence, and background dispatch layers (`backend/`). All client interactions occur over REST JSON and NDJSON streams.

    +-------------------------------------------------------------------+
    |             React + Vite + Nginx UI Layer (frontend/)             |
    |   ChatTab | TicketsTab | PolisherTab | LogsTab | Observability    |
    +---------------------------------+---------------------------------+
                                      | REST JSON & NDJSON Streams
                                      v
    +-------------------------------------------------------------------+
    |               FastAPI Gateway (backend/api/main.py)               |
    |   /api/v1/chat   |   /api/v1/tickets   |   /api/v1/documents/*    |
    +--------+------------------------+------------------------+--------+
             |                        |                        |
             v                        v                        v
    +------------------+   +--------------------+   +-------------------+
    | Main LangGraph   |   | HITL Doc Refiner   |   | Batch Dispatch    |
    | Assistant Graph  |   | Subgraph           |   | Background Worker |
    | (SqliteSaver)    |   | (interrupt/resume) |   | (120s Interval)   |
    +--------+---------+   +---------+----------+   +---------+---------+
             |                       |                        |
             +-----------+-----------+------------------------+
                         |
                         v
    +-------------------------------------------------------------------+
    |               Persistence & External Integrations                 |
    |  SQLite (data/sqlite-db/) | ChromaDB + BM25 | JIRA Cloud API      |
    +-------------------------------------------------------------------+

### Layer Responsibilities

| Layer | Directory / Entry Point | Primary Responsibility |
| :--- | :--- | :--- |
| **Presentation** | `frontend/src/App.tsx`, `frontend/src/components/{ChatTab,TicketsTab,PolisherTab,LogsTab,KbDocDrawer,ObservabilityDashboard}.tsx`, `frontend/src/lib/api.ts` | Renders modular tab dashboards, slide-over KB policy viewer, Recharts observability analytics, and streams live workflow events over HTTP. |
| **API Gateway** | `backend/api/main.py`, `backend/api/schemas.py` | Validates request/response contracts, manages app lifespan startup, and streams NDJSON updates. |
| **Orchestration** | `backend/src/agents/`, `backend/src/tools/`, `backend/src/workflows/` | Executes stateful LangGraph workflows with checkpointing, memory compression, modular tool packages, and HITL interrupts. |
| **Background Jobs** | `backend/src/batch/batch_assigner.py`, `backend/src/batch/worker.py` | Periodically routes unassigned `Open` tickets to working specialists with the lowest workload. |
| **Knowledge & DB** | `backend/src/knowledge/`, `backend/src/database/db.py` | Manages relational persistence in SQLite and hybrid vector + lexical search over Markdown policies. |
| **Security & Resilience** | `backend/src/security/`, `backend/src/model/` | Applies reversible PII redaction, multi-provider LLM fallbacks, and circuit breakers. |

---

## 2. Core Workflows & State Machines

### 2.1 Main Conversational & Triage Graph (`backend/src/agents/`)

The main assistant is organized into a modular package with a backward-compatible re-export shim at `backend/src/graph.py`:
* `main_graph.py` — Wires the `StateGraph` and SQLite checkpointer (`build_assistant_graph`, `create_sqlite_checkpointer`).
* `nodes.py` — Implements `context_and_intent_node`, `agent_decision_node`, and `record_tool_events_node`.
* `helpers.py` — Intent classifiers, ID extractors, KB response formatting, step tracing, and history summarization.
* `prompts/system_prompts.py` — Versioned `SYSTEM_PROMPT` and `SUMMARY_SYSTEM_PROMPT`.

**Key Mechanics:**
* **State (`AssistantState`):** Tracks `messages`, `employee_id`, `employee_profile`, `pending_escalation`, `pending_completion`, `pending_assigned_lookup`, `conversation_summary`, `tool_events`, `token_usage_log`, and `flow_steps`.
* **Checkpointing:** Backed by `SqliteSaver` (`data/sqlite-db/checkpoints.db`) keyed by `thread_id`, enabling multi-turn deterministic workflows without losing state across HTTP requests.
* **Memory Compression:** Once conversation history exceeds `SUMMARIZE_THRESHOLD = 20` messages, older turns are incrementally compressed into `conversation_summary` while keeping the most recent `KEEP_RECENT_MESSAGES = 5` verbatim.
* **Deterministic Guardrails:**
  * **Employee Profile Isolation:** Queries for staff details route strictly to SQLite (`employee_lookup`) and bypass ChromaDB vector search.
  * **Assignee Privacy & Filtering:** "Tickets assigned to me" requires an explicit Employee ID and filters strictly by `assigned_to = <EMP_ID>`.
  * **Completion Precondition:** Moving a ticket to `Done` verifies Employee ID association, requires current status `== "In Progress"`, and executes the JIRA transition before updating SQLite.

### 2.2 Modular Tools Package (`backend/src/tools/`)

* `triage_helpers.py` — Keyword-based IT/HR & priority triage, vague-request detection, and LLM-powered subject/description synthesis.
* `kb_tools.py` — `knowledge_search_tool` (`hybrid_kb_search`).
* `employee_tools.py` — `employee_lookup_tool` (SQLite directory lookup).
* `ticket_tools.py` — `ticket_lookup_tool`, `create_ticket_tool`, and `complete_ticket_tool` with Jira enrichment.
* `doc_tools.py` — `polish_document_tool` wrapper for the document refiner workflow.

### 2.3 Hybrid Knowledge Retrieval (`backend/src/knowledge/kb_ingestion.py`)

* **Hybrid Scoring:** Combines dense vector similarity (**ChromaDB** cosine space, `alpha = 0.6`) with sparse lexical matching (**BM25**, `1 - alpha = 0.4`) so exact error codes (`ERR_TUNNEL_TIMEOUT`, `CORPIT-*`) and semantic policy questions both achieve high recall.
* **Automatic Startup Sync:** Computes a SHA-256 manifest hash (`.kb_manifest.json`) over all `*.md` files in `data/kb_docs/`. Any added, removed, or edited policy file automatically triggers clean ChromaDB re-indexing on startup.
* **Local Grounded Citations:** Citations resolve directly to local Markdown file paths and section anchors rendered in `frontend/src/components/KbDocDrawer.tsx` (no external hallucinated URLs).

### 2.4 Human-in-the-Loop Document Polisher (`backend/src/workflows/`)

The Document Polisher is split into two focused modules:
* **`doc_io.py`:** Handles parsing and exporting `.md`, `.txt`, and `.docx` files while preserving structure and formatting.
* **`doc_refiner.py`:** Executes a 6-node stateful LangGraph pipeline with real-time NDJSON streaming:

    START --> plan --> human_confirm_plan (LangGraph interrupt)
                              |
               +--------------+--------------+
               |                             |
         [approved=False]              [approved=True]
               |                             |
               v                             v
        END (cancelled)         execute --> review --> judge
                                   ^                     |
                                   +--- (score < 8.5) ---+
                                                         |
                                                   (score >= 8.5)
                                                         v
                                                     grounding --> END

| Step | Node | Description |
| :--- | :--- | :--- |
| **1** | `plan` | Analyzes spelling, grammar, tense consistency, pronoun agreement, and structure to generate a JSON edit plan. |
| **2** | `human_confirm_plan` | Calls `langgraph.types.interrupt()`, persists state to `data/sqlite-db/doc_refiner_checkpoints.db`, and pauses until resumed via `Command(resume={approved, edit_plan, notes})`. |
| **3** | `execute` | Rewrites the document strictly following the confirmed plan while preserving `.docx` styles, Markdown structure, and protected tokens. |
| **4** | `review` | Audits the rewritten draft against the original text for residual defects or semantic drift. |
| **5** | `judge` | Scores editorial quality (`0.0-10.0`). If `score < 8.5` (up to `max_revisions = 2`), routes back to `execute` with targeted fixes. |
| **6** | `grounding` | Extracts protected identifiers (`EMP*`, `CORPIT-*`, `CORPHR-*`, numbers, filenames) via regex and runs an LLM entailment check to guarantee zero hallucinations before export. |

> **Error Handling:** Parse failures, unsupported extensions, or LLM timeouts are caught in `backend/api/main.py` and returned using structured error schemas defined in `backend/api/schemas.py`.

---

## 3. Data Model (`backend/src/database/db.py`)

All relational state is persisted in SQLite (`data/sqlite-db/it_ops.db`) with foreign key enforcement (`PRAGMA foreign_keys = ON`) and transactional context management.

| Table | Primary Key | Key Columns | Purpose |
| :--- | :--- | :--- | :--- |
| **`employees`** | `employee_id` | `full_name`, `email`, `phone_number`, `address`, `department`, `role_title`, `location`, `is_support_agent`, `is_working_today`, `jira_account_id` | Employee directory, shift availability, and JIRA account mapping. |
| **`tickets`** | `ticket_id` | `employee_id (FK)`, `support_team`, `category`, `priority`, `subject`, `description`, `status` (`Open` -> `In Progress` -> `Done`), `assigned_to (FK)`, `assignment_reason`, `created_at`, `jira_issue_key` | Local mirror of IT (`CORPIT-*`) and HR (`CORPHR-*`) support tickets. |
| **`document_jobs`** | `job_id` | `employee_id`, `original_filename`, `input_path`, `output_path`, `tone_target`, `status`, `judge_score`, `grounding_verified`, `revision_count`, `result_json`, `error_message`, `created_at` | Audit log, quality metrics, and file paths for Document Polisher runs. |

---

## 4. Security & Resilience

### 4.1 PII Guardrail (`backend/src/security/pii_guard.py`)
All user prompts, uploaded documents, and batch-triage inputs pass through `pii_redactor.redact(...)` before reaching any external LLM. Detected emails, phone numbers, SSN/PAN IDs, card numbers, IPv4 addresses, and API tokens are replaced with reversible placeholders (`<EMAIL_1>`, `<PHONE_1>`, etc.) and restored only after the model responds.

### 4.2 Multi-Provider LLM Fallback (`backend/src/model/llm_factory.py`)
`get_resilient_llm()` builds a LangChain `.with_fallbacks()` chain ordered across configured providers:
1. **Primary:** OpenAI (`max_retries=1`, short timeout)
2. **Secondary:** Google Gemini
3. **Local Safety Net:** Ollama (`llama3.2`)

### 4.3 Circuit Breakers (`backend/src/model/llm_factory.py`)
External network calls use `pybreaker` circuit breakers (`fail_max=3`, `reset_timeout=60`):
* **`jira_api_breaker`:** Protects `backend/api/main.py` and `backend/src/batch/batch_assigner.py` from cascading hangs on `429`/`5xx` JIRA Cloud responses.
* **`primary_llm_breaker`:** Fails fast when the primary LLM provider is degraded, immediately triggering the fallback chain.
* **Local Storage Exclusion:** SQLite and ChromaDB intentionally bypass circuit breakers because local disk calls fail fast with standard exception handling.

---

## 5. Consistency & Observability

* **Two-Phase JIRA Synchronization:** Both `batch_assigner.py` and ticket completion workflows apply JIRA Cloud assignee/status transitions *before* committing state changes to SQLite. If JIRA rejects a transition, SQLite rolls back/skips so local and remote states never diverge.
* **Structured Telemetry & Dashboards:** Every node, tool call, latency measurement, and token count is logged as structured JSONL in `logs/`, visualized in `frontend/src/components/ObservabilityDashboard.tsx` (Recharts KPIs, token/cost/latency charts), and optionally traced in **LangSmith**.
* **Automated Startup Lifespan:** `backend/api/main.py` initializes SQLite (`init_db()`), syncs ChromaDB policy vectors (`ingest_knowledge_base()`), starts the background batch scheduler, and compiles the LangGraph checkpointer automatically on boot.