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

Modern IT & HR teams juggle repetitive tickets, scattered runbooks, and messy incident drafts. **NexusOps** brings them together behind a clean **FastAPI + React (Vite)** architecture powered by stateful **LangGraph** agents, **hybrid RAG**, **Recharts** telemetry dashboards, and production-grade guardrails.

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
frontend/src/App.tsx] --> B[Observability Charts
ObservabilityDashboard.tsx]
        A --> C[API Client
frontend/src/lib/api.ts]
    end

    subgraph API["Backend (api/)"]
        C -->|HTTP / JSON & NDJSON| D[FastAPI Server
api/main.py + schemas.py]
    end

    subgraph Core["Orchestration (src/)"]
        D --> E[Main Agent Graph
src/graph.py]
        D --> F[Doc Polisher Workflow
src/workflows/doc_refiner.py]
        D --> G[Batch Assigner
src/batch/batch_assigner.py]
        E --> H[Tools
src/tools.py]
        F --> I[Doc I/O
src/workflows/doc_io.py]
    end

    subgraph Data["Storage & External Services"]
        H --> J[(ChromaDB
data/chroma_db)]
        H --> K[Jira Cloud API
src/config/jira_client.py]
        E --> L[(SQLite Checkpoints & App DB
data/sqlite-db/)]
        G --> K
        M[KB Ingestion
src/knowledge/kb_ingestion.py] --> J
    end
```

---

## 🔄 Main Agentic Workflow

```mermaid
stateDiagram-v2
    [*] --> LoadState : Thread ID / Checkpointer (checkpoints.db)
    LoadState --> InputGuardrail : PII Scrubbing (src/security/pii_guard.py)
    InputGuardrail --> IntentRouter : Classify (Chat / KB / Jira / Batch)
    IntentRouter --> KBSearch : ChromaDB + BM25 Retrieval
    IntentRouter --> JiraTool : src/tools.py -> jira_client.py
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
src/workflows/doc_io.py]
    B --> C[PII Scrub / Guardrail
src/security/pii_guard.py]
    C --> D[Plan & Human Approval
langgraph interrupt/resume]
    D --> E[Execute & Review
Resilient LLM Chain]
    E --> F{Judge Score >= 8.5?}
    F -->|Needs Revision| E
    F -->|Pass| G[Grounding Check & Export
src/workflows/doc_io.py]
    G --> H[UI Preview & Download
frontend/src/App.tsx]
```

---

## 📂 Project Structure

```text
nexus-it-hr-ops-assistant/
├── api/
│   ├── main.py                      # FastAPI gateway, lifespan bootstrap & NDJSON streaming
│   └── schemas.py                   # Pydantic request/response contracts
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  # Multi-tab React command center (Chat, Tickets, Polisher, Logs)
│   │   ├── components/
│   │   │   └── ObservabilityDashboard.tsx  # Recharts KPIs, Tool/Token/Cost & Process charts
│   │   ├── lib/
│   │   │   └── api.ts               # Typed REST & NDJSON streaming API client
│   │   ├── index.css                # Tailwind CSS entry
│   │   └── main.tsx                 # React root mount
│   ├── Dockerfile                   # Multi-stage Node 20 build -> Nginx Alpine image
│   ├── package.json                 # React, Vite, Tailwind, Lucide & Recharts deps
│   └── vite.config.ts               # Vite dev server & /api proxy to port 8000
├── src/
│   ├── graph.py                     # Main LangGraph conversational & triage workflow
│   ├── tools.py                     # Ticket, employee lookup & KB search tools
│   ├── batch/
│   │   ├── batch_assigner.py        # Background workload-aware ticket dispatch worker
│   │   └── worker.py                # Standalone single-instance worker CLI
│   ├── config/
│   │   ├── config.py                # Settings, paths & environment configuration
│   │   └── jira_client.py           # Jira Cloud REST API client & transitions
│   ├── database/
│   │   └── db.py                    # SQLite schema, CRUD & seed employees
│   ├── knowledge/
│   │   ├── kb_ingestion.py          # ChromaDB + BM25 hybrid RAG & SHA-256 manifest sync
│   │   └── kb_viewer.py             # Local Markdown policy reader
│   ├── logging/
│   │   └── logger.py                # Structured JSONL telemetry logger
│   ├── model/
│   │   └── llm_factory.py           # Multi-provider fallback chain & circuit breakers
│   ├── security/
│   │   └── pii_guard.py             # Reversible PII redaction guardrail
│   └── workflows/
│       ├── doc_io.py                # .md / .txt / .docx parsing & export
│       └── doc_refiner.py           # HITL Plan→Execute→Review→Judge→Grounding subgraph
├── data/
│   ├── kb_docs/                     # Enterprise Markdown policies & runbooks
│   ├── chroma_db/                   # Persistent ChromaDB vector store + manifest
│   └── sqlite-db/                   # App DB & LangGraph checkpoints
├── tests/                           # Offline unit & integration test suite
├── evals/                           # Golden dataset & Hybrid RAG retrieval eval
├── sample_docs/                     # Ready-to-test drafts for the Document Polisher
├── logs/                            # Daily structured JSONL observability logs
├── .env.example                     # Environment variable template
├── Dockerfile.api                   # Backend container image
├── requirements.txt                 # Python dependencies
├── SYSTEM_DESIGN.md                 # Deep-dive architecture specification
└── AWS_DEPLOYMENT_PLAN.md           # Production deployment plan for AWS ECS Fargate
```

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
JIRA_BASE_URL=https://your-domain.atlassian.net
JIRA_EMAIL=you@company.com
JIRA_API_TOKEN=your_jira_api_token

# --- Background Worker ---
ENABLE_EMBEDDED_BATCH_WORKER=true
BATCH_INTERVAL_SECONDS=120

# --- Frontend (optional; Vite dev proxy & AWS ALB handle /api/* automatically) ---
# VITE_API_URL=http://127.0.0.1:8000

# --- Observability (optional) ---
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=...
LANGCHAIN_PROJECT=nexus-ops
```

> **Note:** On first boot, the FastAPI backend automatically initializes SQLite (`data/sqlite-db/`), seeds sample employees, and indexes all Markdown policies in `data/kb_docs/` into ChromaDB.

### 2. Local Setup (FastAPI + React)

```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8000)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000

# Terminal 2: React + Vite frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

*(If running with `ENABLE_EMBEDDED_BATCH_WORKER=false`, start the standalone worker in a third terminal: `python -m src.batch.worker`.)*

<details>
<summary><b>3. Docker Setup (Build & Run)</b></summary>

```bash
# Build images
docker build -f Dockerfile.api -t nexusops-api .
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
.venv/bin/python -m pytest -v

# Run the offline Hybrid RAG retrieval eval
.venv/bin/python evals/run_evals.py
```

### Test Coverage (`tests/`)

| File | Scope |
| :--- | :--- |
| `tests/test_assistant.py` | Department ticket prefixes (`CORPIT-`/`CORPHR-`), parametrized IT/HR & priority triage, hybrid KB local-path grounding, `employee_id` ownership guard + `In Progress → Done` transition, and FastAPI `/health`, `/employees`, `/chat` (mocked) smoke tests |
| `tests/test_pii_guard.py` | Reversible PII redaction/restoration (emails, phones, IPv4, SSN, PAN, API keys/bearer tokens) and placeholder reuse |
| `tests/test_batch_assigner.py` | Workload-aware agent selection tie-breaking, offline SQLite assignment sweeps, and idempotent second runs |
| `tests/test_doc_refiner.py` | `.md`/`.txt` I/O & diff summary, protected-token extraction, JSON fence parsing, Judge/HITL routing, and Gemini Judge fallback |
| `tests/test_jira_and_llm.py` | Offline Jira skip mode (`JIRA_ENABLED=false`), project key resolution, LLM factory error handling, and circuit breaker wrapper |

### Offline Hybrid RAG Retrieval Eval (`evals/`)

Evaluated across **12 golden IT & HR policy queries** (`evals/golden_kb_eval.json`) against the **84 chunked policy documents** in `data/kb_docs/` using offline `DeterministicHashEmbeddings`:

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
| `SYSTEM_DESIGN.md` | Architecture, Document Polisher design, PII guardrails, LLM fallbacks, and circuit breakers |
| `AWS_DEPLOYMENT_PLAN.md` | Deployment plan for AWS ECS Fargate (FastAPI + React/Nginx + EFS) |
| `README_DECOUPLED.md` | Optional guide for running the FastAPI API, standalone batch worker, and React UI separately |
