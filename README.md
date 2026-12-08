<div align="center">

# Quantiva

### Local-First Agentic RAG & Document Intelligence Desktop Platform

**Tauri 2 · Next.js 16 · FastAPI · SQLite WAL/FTS5 · Embedded Qdrant · MCP**

[![CI](https://github.com/Istiyak-Ishan/Quantiva/actions/workflows/ci.yml/badge.svg)](https://github.com/Istiyak-Ishan/Quantiva/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![Tauri 2 / Rust](https://img.shields.io/badge/Tauri%202-Rust-FFC131?logo=tauri&logoColor=black)
[![RAGAS Composite 0.9339](https://img.shields.io/badge/RAGAS%20Composite-0.9339-10B981)](EVALUATION_REPORT_V2.md)
![Tests 770+ passing](https://img.shields.io/badge/Tests-770%2B%20passing-22C55E)

*Private, auditable document intelligence that replaces a 5-container cloud RAG stack with a single local-first workspace—delivering hybrid retrieval, page-level inline citations, a hardened Python Data Analyst sandbox, and native Model Context Protocol (MCP) support.*

</div>

![Quantiva AI Chat with inline citations and Evidence Drawer](docs/assets/chat-evidence.png)

---

## Visual Tour

| Command Dashboard | Agentic Data Analyst Sandbox |
| :---: | :---: |
| ![Quantiva Knowledge Base Dashboard and Hardware Tier Detection](docs/assets/dashboard.png)<br/>*Isolated Knowledge Bases, ingestion telemetry, and live hardware tier detection.* | ![Quantiva ReAct and Sandboxed Python Data Analyst Agent](docs/assets/agent-sandbox.png)<br/>*ReAct reasoning with AST-validated, OS-capped Python execution over tabular files.* |
| **Model Studio** | **Quantitative Evaluation** |
| ![Quantiva Model Studio with Independent LLM, Embedding, and Reranker Spaces](docs/assets/model-studio.png)<br/>*Independent local/cloud routing for LLM, Embedding, and Reranker spaces with dimension locks.* | ![Quantiva Quantitative RAG Evaluation Suite](docs/assets/evaluation.png)<br/>*Built-in RAGAS v2 faithfulness, relevancy, and context precision telemetry.* |

---

## Try Quantiva in 60 Seconds

### Path A — Zero-Install Web Demo (Docker Compose)

Spin up the complete web demo stack ([`docker-compose.yml`](docker-compose.yml)) with persistent named volumes:

```bash
git clone https://github.com/Istiyak-Ishan/Quantiva.git
cd Quantiva
docker compose up --build
```

1. Open **`http://localhost:3000`** in your browser.
2. Click **Load Sample Enterprise Docs** to ingest the multi-format demo corpus (`.pdf`, `.docx`, `.xlsx`, `.csv`) and start querying with inline citations.

> **Tip:** Pass `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` in your shell/`.env` for cloud LLMs, or connect to a host Ollama daemon automatically via `OLLAMA_BASE_URL=http://host.docker.internal:11434`. Set `QDRANT_MODE=embedded` to bypass the standalone Qdrant container entirely. *(Avoid `docker compose down -v` unless you intend to wipe local demo volumes.)*

---

### Path B — Local Developer Mode (Windows / macOS / Linux)

Run with **zero Docker containers** using embedded SQLite WAL/FTS5 and embedded Qdrant.

**Terminal 1 — FastAPI Backend**

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
..\.venv\Scripts\python.exe run_desktop_backend.py --port 8765 --token devtoken
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend
python run_desktop_backend.py --port 8765 --token devtoken
```

**Terminal 2 — Next.js 16 Frontend**

```bash
cd frontend
npm ci
npm run dev
```

Open **`http://localhost:3000`** to access the workspace.

---

### Path C — Native Desktop Installer (Tauri 2)

Build and launch the standalone native desktop application (zero external servers; all state stored under `QUANTIVA_DATA_DIR`, defaulting to `%LOCALAPPDATA%/Quantiva` on Windows):

```powershell
# Launch native desktop shell in dev mode (ephemeral loopback port + 32-byte IPC token)
npx @tauri-apps/cli dev

# Package standalone Python sidecar + Tauri 2 desktop bundle
.\scripts\build_backend.ps1
npx @tauri-apps/cli build
```

Prebuilt desktop releases and release notes are published on [GitHub Releases](https://github.com/Istiyak-Ishan/Quantiva/releases).

---

## System Architecture

Quantiva replaces distributed cloud infrastructure (PostgreSQL, Redis, Celery, MinIO, external vector clusters) with a hardened local-first sidecar architecture while preserving full enterprise RAG fidelity:

```mermaid
flowchart TD
    subgraph Client["Desktop Shell / Browser Client"]
        Tauri["Tauri 2 Rust Shell\n(Single-Instance Guard, Ephemeral Port, Watchdog)"]
        UI["Next.js 16 Frontend\n(App Router, Streaming SSE, Evidence Drawer)"]
        MCPClient["External MCP Clients\n(Claude Desktop, Local Agents)"]
    end

    subgraph Backend["FastAPI Local Backend (127.0.0.1 + X-Quantiva-Token)"]
        API["REST & SSE API Layer"]
        Ingest["Multi-Format Ingestion & OCR\n(PDF, DOCX, XLSX, CSV + Table-Aware Chunker)"]
        Retrieval["Hybrid Retrieval Engine\n(Dense Cosine + SQLite FTS5 BM25 + RRF k=60 + Cross-Encoder)"]
        Agents["ReAct & Data Analyst Agents\n(2-Pass AST Validator + 512 MiB Isolated Python Sandbox)"]
        MCP["Hardened MCP Server\n(python -m app.mcp --transport stdio / sse)"]
        Providers["Provider Interface Layer\n(LLMProvider / EmbeddingProvider / RerankerProvider)"]
    end

    subgraph Storage["Unified Local State (QUANTIVA_DATA_DIR)"]
        SQLite["SQLite 3 (WAL + FTS5)\n(Metadata, Jobs, IndexMetadata, Sparse BM25)"]
        Qdrant["Embedded Singleton Qdrant\n(Locked-Dimension Dense Vector Store)"]
        Keychain["OS Keychain (keyring)\n(Encrypted Cloud API Keys)"]
        Files["Local FileStore & Atomic Backups"]
    end

    subgraph Inference["Independent Model Spaces"]
        Local["Local Runtimes\n(Ollama, Sentence-Transformers, ms-marco Cross-Encoder)"]
        Cloud["Optional Cloud APIs\n(Gemini, OpenAI, Anthropic)"]
    end

    Tauri --> UI
    Tauri -.->|Spawns & Injects Token| API
    UI -->|HTTP / SSE + IPC Token| API
    MCPClient -->|stdio / Loopback SSE| MCP
    MCP --> Agents

    API --> Ingest
    API --> Retrieval
    API --> Agents

    Ingest --> SQLite
    Ingest --> Qdrant
    Ingest --> Files
    Retrieval --> SQLite
    Retrieval --> Qdrant
    API --> Keychain

    Ingest --> Providers
    Retrieval --> Providers
    Agents --> Providers
    Providers --> Local
    Providers --> Cloud
```

### Engineering Trade-offs & Architectural Decisions

| Decision | Chosen Design | Alternative Rejected | Why This Trade-off Wins |
|---|---|---|---|
| **Embedded Persistence** | **SQLite (`WAL` + `FTS5` + `busy_timeout=10000`) + Embedded Singleton Qdrant** via [`application_context.py`](backend/app/core/application_context.py) | 5-container cloud stack (PostgreSQL + Redis + Celery + MinIO + Qdrant server) | Eliminates external daemon ops and network hops; singleton lifecycle prevents Windows file-locking crashes; supports hot atomic snapshots via `sqlite3.backup()` in a single `QUANTIVA_DATA_DIR`. |
| **Structure-Preserving Chunking** | **Markdown/table-aware chunker** ([`chunker.py`](backend/app/ingestion/chunker.py)) that repeats table headers across split chunks | Naive fixed-character sliding-window splitting | Fixed splitting severs financial tables mid-row and orphans numeric values from column headers. Header repetition raised measured grounding from `50.0%` (v1) to `100.0%` RAGAS Faithfulness (v2). |
| **Hybrid Retrieval + Local Rerank** | **Dense vector + SQLite FTS5 BM25 fused via RRF ($k=60$)** + local `ms-marco` Cross-Encoder | Dense-only vector similarity search | Dense embeddings frequently miss exact identifiers (e.g., invoice IDs like `TX-901`, tickers, legal clause numbers). RRF combines lexical precision with semantic recall, and local cross-attention reranking adds precision with zero per-query API cost. |
| **Strict Provider Decoupling & Dimension Guards** | Abstract [`LLMProvider` / `EmbeddingProvider` / `RerankerProvider`](backend/app/providers/interfaces) + locked `IndexMetadata` per Knowledge Base | Direct vendor SDK imports + implicit global vector dimensions | Zero vendor SDK imports exist in ingestion, retrieval, agents, or API routes—enabling arbitrary local/cloud mixing. Locking `embedding_provider`, `embedding_model_name`, and `embedding_dimensions` raises a typed `EmbeddingDimensionMismatchError` before touching Qdrant, preventing silent index corruption. |

---

## Security & Model Context Protocol (MCP) Server

### Defense-in-Depth Sandbox & Local Isolation

Quantiva's Data Analyst agent executes generated Python over spreadsheets and CSVs using a multi-layer hardened sandbox ([`backend/app/security/sandbox.py`](backend/app/security/sandbox.py)):

1. **2-Pass AST Validator:** Parses and statically validates generated Python before execution—blocking unsafe imports, dunder-escape attribute traversal, and dangerous builtins (`open`, `eval`, `exec`, `__import__`).
2. **Scrubbed Isolated Subprocess (`python -I`):** Executes code in Python isolated mode with a scrubbed environment (zero host secrets or API keys inherited), an isolated `sandbox_scratch` working directory, bounded wall-clock timeout (default `15s`, ceiling `30s`), and bounded worker concurrency (default `4`).
3. **OS-Enforced 512 MiB Memory Cap:** Enforces hard memory limits at the kernel level using **Win32 Job Objects** on Windows and **POSIX `rlimit`** on Linux/macOS (configurable via `--max-memory-mb`).
4. **Loopback Constant-Time IPC Auth:** Desktop backend binds strictly to `127.0.0.1` on an OS-assigned ephemeral port with a 32-byte cryptographic `X-Quantiva-Token` verified in constant time (all routes except `/api/v1/system/health`).
5. **OS Keychain Secret Storage:** Cloud API keys live exclusively in the host OS keychain (Windows Credential Manager via `keyring` with encrypted fallback in [`backend/app/security/credentials.py`](backend/app/security/credentials.py))—never in plaintext SQLite columns, `.env` exports, or logs.

### Connect Claude Desktop via MCP (`stdio` or Loopback `sse`)

Quantiva exposes its hardened Python AST sandbox directly as an MCP server ([`backend/app/mcp/__main__.py`](backend/app/mcp/__main__.py)). Add this block to your `claude_desktop_config.json` to give Claude Desktop local, OS-sandboxed Python execution over `stdio`:

```json
{
  "mcpServers": {
    "quantiva-sandbox": {
      "command": "python",
      "args": [
        "-m",
        "app.mcp",
        "--transport",
        "stdio",
        "--timeout",
        "15",
        "--max-memory-mb",
        "512"
      ],
      "env": {
        "PYTHONPATH": "/absolute/path/to/Quantiva/backend"
      }
    }
  }
}
```

> **Windows Tip:** Point `"command"` to `C:\\path\\to\\Quantiva\\.venv\\Scripts\\python.exe` and `"PYTHONPATH"` to `C:\\path\\to\\Quantiva\\backend`.  
> **Loopback SSE Mode:** To run over HTTP/SSE instead of `stdio`, set `QUANTIVA_MCP_TOKEN` (or `QUANTIVA_IPC_TOKEN`) in the environment—tokens are intentionally rejected as CLI flags to prevent process-table exposure—and launch:
> ```bash
> python -m app.mcp --transport sse --host 127.0.0.1 --port 8766
> ```
> Non-loopback bind addresses (such as `0.0.0.0`) are rejected at startup.

---

## Quantitative RAGAS v2 Benchmark Scorecard

Measured across Quantiva's multi-format enterprise benchmark (`PDF`, `DOCX`, `XLSX`, `CSV`) using `RAGAS v0.4.4`, `sentence_transformers / intfloat/multilingual-e5-small`, and `gemini-3.5-flash-lite` as judge LLM. Full per-sample audit and methodology live in [`EVALUATION_REPORT_V2.md`](EVALUATION_REPORT_V2.md).

| RAGAS Metric | Mean Score | Std Dev | Target | Gate |
|---|---:|---:|---:|---|
| **Faithfulness** *(LLM NLI claim grounding)* | **`1.0000`** (`100.0%`) | `0.0000` | `>= 0.85` | **PASS** |
| **Answer Relevancy** *(reverse-question semantic match)* | **`0.8850`** (`88.5%`) | `0.0742` | `>= 0.70` | **PASS** |
| **Context Precision** *(ground-truth rank precision)* | **`0.9167`** (`91.7%`) | `0.1863` | `>= 0.80` | **PASS** |
| **Overall Composite** *(equal-weighted mean)* | **`0.9339`** (`93.4%`) | — | `>= 0.75` | **PASS** |

- **Sample Pass Rate (`composite >= 0.75`):** **`100.0%` (`6/6`)** across `acme_q3_report.pdf`, `corporate_charter.docx`, `financial_workbook.xlsx`, and `transactions.csv`.
- **v1 → v2 Grounding Gain:** **`+50.0 pp`** (replacing fixed-width splitting and regex overlap heuristics with structure-preserving table chunking + standardized RAGAS NLI evaluation).
- **Latency Profile:** Mean retrieval `469.92 ms` · Mean generation `909.71 ms`.

### Reproduce the Benchmark

```bash
# Run the RAGAS v2 evaluation suite (works with an LLM judge or configured offline/local provider)
python scripts/run_ragas_evaluation.py

# Run the offline retrieval ablation (Dense vs. BM25 vs. Hybrid RRF vs. Cross-Encoder)
python scripts/run_evaluation_benchmark.py
```

---

## Configuration & Repository Map

<details>
<summary><strong>Environment Variables & Local Data Topology</strong></summary>

| Variable | Default | Purpose |
|---|---|---|
| `QUANTIVA_DATA_DIR` | `%LOCALAPPDATA%\Quantiva` | Root directory for SQLite DB, embedded Qdrant, originals, backups, and logs |
| `QUANTIVA_IPC_TOKEN` | *(Auto-generated by Tauri)* | 32-byte shared secret required in `X-Quantiva-Token` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama daemon endpoint |
| `LOCAL_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Default local `sentence-transformers` embedding model |
| `LOCAL_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Default local cross-encoder reranker |
| `OCR_ENABLED` | `True` | Enable Tesseract OCR fallback for scanned image-only PDFs |
| `MAX_UPLOAD_BYTES` | `26214400` (`25 MB`) | Per-file upload ceiling |

</details>

<details>
<summary><strong>Key Codebase Entrypoints</strong></summary>

- [`AGENTS.md`](AGENTS.md) — Non-negotiable architectural invariants and local-first engineering rules
- [`backend/app/providers/interfaces`](backend/app/providers/interfaces) — Decoupled `LLMProvider`, `EmbeddingProvider`, and `RerankerProvider` contracts
- [`backend/app/ingestion/chunker.py`](backend/app/ingestion/chunker.py) — Structure-preserving Markdown & table-header-repeating chunker
- [`backend/app/retrieval`](backend/app/retrieval) — Hybrid dense + SQLite FTS5 BM25 retrieval, RRF ($k=60$), and cross-encoder reranking
- [`backend/app/agents`](backend/app/agents) — ReAct reasoning loop, citation verification, and Data Analyst agent
- [`backend/app/security/sandbox.py`](backend/app/security/sandbox.py) & [`backend/app/mcp/__main__.py`](backend/app/mcp/__main__.py) — 2-pass AST sandbox, OS memory caps, and MCP server CLI
- [`backend/app/storage`](backend/app/storage) — SQLite WAL/FTS5 engine, `IndexMetadata` guards, and embedded Qdrant store
- [`src-tauri/src/backend_manager.rs`](src-tauri/src/backend_manager.rs) — Ephemeral loopback port allocation, token handshake, and parent-PID watchdog
- [`EVALUATION_REPORT_V2.md`](EVALUATION_REPORT_V2.md) — Full RAGAS v2 scorecard and per-sample audit

</details>

---

**Author:** Ishan ([@Istiyak-Ishan](https://github.com/Istiyak-Ishan)) · See [`AGENTS.md`](AGENTS.md) for engineering invariants and contribution standards.
