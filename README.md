<div align="center">

# ⚡ NexusOps — AI IT & HR Operations

**Automate ticket triage, Jira Cloud dispatch, enterprise policy Q&A, SOP document polishing, and real-time observability — all from one decoupled AI command center.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React%20%2B%20Vite-UI-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Recharts](https://img.shields.io/badge/Recharts-Observability-22B5BF?style=for-the-badge)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-7C3AED?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Hybrid%20RAG-F97316?style=for-the-badge)

</div>

---

## ✨ Why NexusOps?

Modern IT & HR teams juggle repetitive tickets, scattered runbooks, and messy incident drafts. **NexusOps** brings them together behind a clean **FastAPI + React (Vite)** monorepo architecture powered by stateful **LangGraph** agents, **hybrid RAG**, **Recharts** telemetry dashboards, and production-grade guardrails.

| Capability | What It Does |
| :--- | :--- |
| 🎫 **Smart Ticket Triage & Jira Sync** | Classifies IT (`CORPIT-*`) & HR (`CORPHR-*`) requests, creates Jira Cloud issues, and keeps SQLite in two-phase sync. |
| 🤖 **Automated Batch Dispatch** | Background worker assigns unassigned `Open` tickets to working specialists with the lowest active workload. |
| 📚 **Hybrid Policy & Runbook Q&A** | Fuses **ChromaDB** cosine similarity with **BM25** lexical search, citing exact local Markdown policy anchors in a slide-over viewer. |
| 📝 **HITL Document Polisher** | Streams a 6-node **Plan → Approve → Execute → Review → Judge → Grounding** pipeline for `.md`, `.txt`, and `.docx` files. |
| 📊 **Observability & Analytics** | Visualizes tool usage, avg latency, prompt/completion tokens, estimated USD cost, and process/node breakdown with **Recharts**. |
| 🛡️ **Enterprise Guardrails** | Reversible PII redaction, multi-provider LLM fallbacks (OpenAI → Gemini → Ollama), and `pybreaker` circuit breakers. |

---

## 🧭 Quick Navigation

- [Project Architecture Flow](#-project-architecture-flow)
- [Main Agentic Workflow](#-main-agentic-workflow)
- [Document Polisher Workflow](#-document-polisher-workflow)
- [Project Structure](#-project-structure)
- [Try It With Sample Docs](#-try-it-with-sample-docs)
- [Quick Start](#-quick-start)
- [Testing & Evaluation](#-testing--evaluation)
- [Documentation Map](#-documentation-map)

---

## 🏗️ Project Architecture Flow

```mermaid
flowchart LR
    subgraph UI["Frontend (frontend/)"]
        A[React + Vite App
frontend/src/App.tsx] --> B[Tab Components
ChatTab · TicketsTab · PolisherTab · LogsTab]
        B --> B2[Observability Charts
ObservabilityDashboard.tsx]
        A --> C[API Client
frontend/src/lib/api.ts]
    end

    subgraph API["Backend API (backend/api/)"]
        C -->|HTTP / JSON & NDJSON| D[FastAPI Server
backend/api/main.py + schemas.py]
    end

    subgraph Core["Orchestration (backend/src/)"]
        D --> E[Main Agent Graph
backend/src/agents/main_graph.py]
        D --> F[Doc Polisher Workflow
backend/src/workflows/doc_refiner.py]
        D --> G[Batch Assigner
backend/src/batch/batch_assigner.py]
        E --> H[Tools Package
backend/src/tools/]
        F --> I[Doc I/O
backend/src/workflows/doc_io.py]
    end

    subgraph Data["Storage & External Services"]
        H --> J[(ChromaDB
data/chroma_db)]
        H --> K[Jira Cloud API
backend/src/config/jira_client.py]
        E --> L[(SQLite Checkpoints & App DB
data/sqlite-db/)]
        G --> K
        M[KB Ingestion
backend/src/knowledge/kb_ingestion.py] --> J
    end
```

---

## 🔄 Main Agentic Workflow

```mermaid
stateDiagram-v2
    [*] --> LoadState : Thread ID / Checkpointer (checkpoints.db)
    LoadState --> InputGuardrail : PII Scrubbing (backend/src/security/pii_guard.py)
    InputGuardrail --> IntentRouter : Classify (Chat / KB / Jira / Batch)
    IntentRouter --> KBSearch : ChromaDB + BM25 Retrieval
    IntentRouter --> JiraTool : backend/src/tools/ -> jira_client.py
    IntentRouter --> DirectReply : General IT Ops Q&A
    KBSearch --> SynthesizeResponse
    JiraTool --> SynthesizeResponse
    DirectReply --> SynthesizeResponse
    SynthesizeResponse --> RestorePII : Restore Placeholders
    RestorePII --> [*] : Persist Checkpoint & Return
```

---

## 📝 Document Polisher Workflow

```mermaid
flowchart TD
    A[Upload Draft
.md / .txt / .docx] --> B[Parse Document
backend/src/workflows/doc_io.py]
    B --> C[PII Scrub / Guardrail
backend/src/security/pii_guard.py]
    C --> D[Plan & Human Approval
langgraph interrupt/resume]
    D --> E[Execute & Review
Resilient LLM Chain]
    E --> F{Judge Score >= 8.5?}
    F -->|Needs Revision| E
    F -->|Pass| G[Grounding Check & Export
backend/src/workflows/doc_io.py]
    G --> H[UI Preview & Download
frontend/src/components/PolisherTab.tsx]
```

---

## 📂 Project Structure

```text
nexus-it-hr-ops-assistant/
├── backend/
│   ├── api/
│   │   ├── main.py                      # FastAPI gateway, lifespan bootstrap & NDJSON streaming
│   │   └── schemas.py                   # Pydantic request/response contracts
│   ├── src/
│   │   ├── agents/
│   │   │   ├── __init__.py              # Re-exports build_assistant_graph & checkpointer
│   │   │   ├── main_graph.py            # StateGraph wiring & SQLite checkpointer
│   │   │   ├── nodes.py                 # Context, decision routing & tool event nodes
│   │   │   ├── helpers.py               # Intent classifiers, KB formatting & summarizer
│   │   │   └── prompts/
│   │   │       ├── __init__.py
│   │   │       └── system_prompts.py    # Versioned system & summary prompts
│   │   ├── tools/
│   │   │   ├── __init__.py              # Re-exports TOOLS, schemas & helpers
│   │   │   ├── triage_helpers.py        # Keyword triage & LLM subject/desc synthesis
│   │   │   ├── kb_tools.py              # Hybrid KB search tool
│   │   │   ├── employee_tools.py        # Employee directory lookup tool
│   │   │   ├── ticket_tools.py          # Ticket lookup, create & Done transition tools
│   │   │   └── doc_tools.py             # Document polisher tool
│   │   ├── batch/
│   │   │   ├── __init__.py
│   │   │   ├── batch_assigner.py        # Background workload-aware ticket dispatch worker
│   │   │   └── worker.py                # Standalone single-instance worker CLI
│   │   ├── config/
│   │   │   ├── config.py                # Settings, paths & environment configuration
│   │   │   └── jira_client.py           # Jira Cloud REST API client & transitions
│   │   ├── database/
│   │   │   └── db.py                    # SQLite schema, CRUD & seed employees
│   │   ├── knowledge/
│   │   │   ├── kb_ingestion.py          # ChromaDB + BM25 hybrid RAG & SHA-256 manifest sync
│   │   │   └── kb_viewer.py             # Local Markdown policy reader
│   │   ├── logging/
│   │   │   └── logger.py                # Structured JSONL telemetry logger
│   │   ├── model/
│   │   │   ├── llm_factory.py           # Multi-provider fallback chain & circuit breakers
│   │   │   └── state.py                 # LangGraph state definition
│   │   ├── security/
│   │   │   └── pii_guard.py             # Reversible PII redaction guardrail
│   │   ├── workflows/
│   │   │   ├── doc_io.py                # .md / .txt / .docx parsing & export
│   │   │   └── doc_refiner.py           # HITL Plan→Execute→Review→Judge→Grounding subgraph
│   │   └── graph.py                     # Backward-compatible re-export shim
│   ├── tests/
│   │   ├── conftest.py                  # Shared offline pytest fixtures
│   │   ├── unit/                        # Fast unit tests
│   │   └── integration/                 # FastAPI, SQLite & hybrid RAG integration tests
│   ├── evals/                           # Golden dataset & Hybrid RAG retrieval eval
│   ├── Dockerfile                       # Backend container image
│   └── requirements.txt                 # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.tsx                      # Thin shell: sidebar, tab switcher & shared state
│   │   ├── components/
│   │   │   ├── ChatTab.tsx              # Ops Assistant chat & process trace viewer
│   │   │   ├── TicketsTab.tsx           # Tickets dashboard table
│   │   │   ├── PolisherTab.tsx          # HITL Document Polisher UI
│   │   │   ├── LogsTab.tsx              # Searchable JSONL log viewer + analytics
│   │   │   ├── KbDocDrawer.tsx          # Slide-over Markdown policy viewer
│   │   │   └── ObservabilityDashboard.tsx  # Recharts KPIs, Tool/Token/Cost & Process charts
│   │   ├── lib/
│   │   │   └── api.ts                   # Typed REST & NDJSON streaming API client
│   │   ├── index.css                    # Tailwind CSS entry
│   │   └── main.tsx                     # React root mount
│   ├── Dockerfile                       # Multi-stage Node 20 build -> Nginx Alpine image
│   ├── nginx.conf                       # SPA routing & /api/* reverse proxy config
│   ├── package.json                     # React, Vite, Tailwind, Lucide & Recharts deps
│   └── vite.config.ts                   # Vite dev proxy & vendor chunk splitting
├── data/
│   ├── kb_docs/                         # Versioned enterprise Markdown policies & runbooks
│   ├── chroma_db/                       # Runtime ChromaDB vector store (gitignored / EFS)
│   └── sqlite-db/                       # Runtime App DB & LangGraph checkpoints (gitignored / EFS)
├── docs/
│   ├── SYSTEM_DESIGN.md                 # Deep-dive architecture specification
│   └── AWS_DEPLOYMENT_PLAN.md           # Production deployment plan for AWS ECS Fargate
├── sample_docs/                         # Ready-to-test drafts for the Document Polisher
├── logs/                                # Runtime daily structured JSONL logs (gitignored / EFS)
├── .github/workflows/ci.yml             # CI: pytest, RAG eval & frontend build
├── .dockerignore                        # Docker build context exclusions
├── .env.example                         # Environment variable template
├── docker-compose.yml                   # One-command local parity stack
└── README.md
```

> **Committed vs. Runtime Data:** `data/kb_docs/` and `sample_docs/` are versioned source assets. `data/chroma_db/`, `data/sqlite-db/`, and `logs/` are generated at runtime (gitignored locally and mounted on **Amazon EFS** in AWS ECS Fargate).

---

## 🧪 Try It With Sample Docs

Test the **Document Polisher** right away using the bundled drafts:

- `sample_docs/sample_incident_postmortem_draft.md`
- `sample_docs/sample_hr_payroll_request.txt`
- `sample_docs/sample_onboarding_sop_draft.docx`

---

## 🚀 Quick Start

### 1. Clone & Configure Environment (`.env`)

Copy `.env.example` to `.env` in the project root and fill in your keys:

```bash
cp .env.example .env
```

```env
# --- LLM Providers (at least one recommended; falls back automatically) ---
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
ENABLE_OLLAMA_FALLBACK=true
OLLAMA_MODEL=llama3.2

# --- Jira Cloud Integration (optional; runs in local SQLite mode if unset) ---
JIRA_ENABLED=false
JIRA_BASE_URL=[https://your-domain.atlassian.net](https://your-domain.atlassian.net)
JIRA_EMAIL=you@company.com
JIRA_API_TOKEN=your_jira_api_token

# --- Background Worker ---
ENABLE_EMBEDDED_BATCH_WORKER=true
BATCH_INTERVAL_SECONDS=120

# --- Frontend (optional; Vite dev proxy & AWS ALB handle /api/* automatically) ---
# VITE_API_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)

# --- Observability (optional) ---
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=...
LANGCHAIN_PROJECT=nexus-ops
```

> **Note:** On first boot, the FastAPI backend automatically initializes SQLite (`data/sqlite-db/`), seeds sample employees, and indexes all Markdown policies in `data/kb_docs/` into ChromaDB.

### 2. Local Setup (FastAPI + React)

```bash
# Terminal 1: FastAPI backend ([http://127.0.0.1:8000](http://127.0.0.1:8000))
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
PYTHONPATH=backend uvicorn api.main:app --reload --port 8000

# Terminal 2: React + Vite frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

*(If running with `ENABLE_EMBEDDED_BATCH_WORKER=false`, start the standalone worker in a third terminal: `PYTHONPATH=backend python -m src.batch.worker`.)*

### 3. Docker Setup (Recommended: Docker Compose)

Run from the **repository root** so `data/kb_docs/` stays in the build context:

```bash
docker compose up --build
```

<details>
<summary><b>Manual Docker Build & Run (optional)</b></summary>

```bash
# Build images (run from the repo root so data/kb_docs/ is in context)
docker build -f backend/Dockerfile -t nexusops-api .
docker build -f frontend/Dockerfile -t nexusops-ui frontend/

# Run containers
docker run -d --name nexusops-api --env-file .env -p 8000:8000 nexusops-api
docker run -d --name nexusops-ui -p 80:80 nexusops-ui
```
</details>

---

## Testing & Evaluation

NexusOps includes an offline, zero-cost unit/integration test suite and a Hybrid RAG retrieval evaluation harness so regressions can be caught without calling live LLM or Jira APIs.

### Running Tests & Evals

```bash
# Run all unit & integration tests
PYTHONPATH=backend .venv/bin/python -m pytest backend/tests -v

# Run only fast unit tests
PYTHONPATH=backend .venv/bin/python -m pytest backend/tests/unit -v

# Run the offline Hybrid RAG retrieval eval
PYTHONPATH=backend .venv/bin/python backend/evals/run_evals.py
```

### Test Coverage (`backend/tests/`)

| File | Scope |
| :--- | :--- |
| `backend/tests/integration/test_assistant.py` | Department ticket prefixes (`CORPIT-`/`CORPHR-`), parametrized IT/HR & priority triage, hybrid KB local-path grounding, `employee_id` ownership guard + `In Progress → Done` transition, and FastAPI `/health`, `/employees`, `/chat` (mocked) smoke tests |
| `backend/tests/unit/test_pii_guard.py` | Reversible PII redaction/restoration (emails, phones, IPv4, SSN, PAN, API keys/bearer tokens) and placeholder reuse |
| `backend/tests/unit/test_batch_assigner.py` | Workload-aware agent selection tie-breaking, offline SQLite assignment sweeps, and idempotent second runs |
| `backend/tests/unit/test_doc_refiner.py` | `.md`/`.txt` I/O & diff summary, protected-token extraction, JSON fence parsing, Judge/HITL routing, and Gemini Judge fallback |
| `backend/tests/unit/test_jira_and_llm.py` | Offline Jira skip mode (`JIRA_ENABLED=false`), project key resolution, LLM factory error handling, and circuit breaker wrapper |

### Offline Hybrid RAG Retrieval Eval (`backend/evals/`)

Evaluated across **12 golden IT & HR policy queries** (`backend/evals/golden_kb_eval.json`) against the **84 chunked policy documents** in `data/kb_docs/` using offline `DeterministicHashEmbeddings`:

| Metric | Result |
| :--- | :--- |
| **Total Cases** | `12` |
| **Hits@3** | `12 / 12` (**100%**) |
| **MRR (Mean Reciprocal Rank)** | **`0.9028`** |
| **Rank Distribution** | 10 at Rank 1 · 1 at Rank 2 · 1 at Rank 3 |

---

## 📖 Documentation Map

| File | Purpose |
| :--- | :--- |
| `docs/SYSTEM_DESIGN.md` | Architecture, Document Polisher design, PII guardrails, LLM fallbacks, and circuit breakers |
| `docs/AWS_DEPLOYMENT_PLAN.md` | Deployment plan for AWS ECS Fargate (FastAPI + React/Nginx + EFS) |