# QUANTIVA DESKTOP MIGRATION — MANDATORY ENGINEERING RULES

You are working on **Quantiva**, a production RAG and Agentic Document Intelligence application being migrated from a cloud-dependent stack to a local-first Windows 10/11 desktop application (Tauri 2 + Next.js Frontend + Packaged FastAPI Backend + SQLite/FTS5 + Local Vector DB).

## Non-Negotiable Architectural Invariants
1. **Do Not Rewrite From Scratch**: Preserve existing working RAG intelligence, document parsing, hybrid search, RRF fusion, ReAct agent, Data Analyst agent, and citation logic. Refactor incrementally behind clean interfaces.
2. **Strict Provider Decoupling**: No file in `app/ingestion/`, `app/retrieval/`, `app/agents/`, or `app/api/` may directly import `google.generativeai`, `google.genai`, `openai`, `anthropic`, or `ollama`. All model calls MUST go through `app/providers/interfaces/` (`LLMProvider`, `EmbeddingProvider`, `RerankerProvider`).
3. **Independent Model Spaces**: LLM, Embedding, and Reranker configurations are strictly independent. Every `KnowledgeBase` locks its `embedding_provider`, `embedding_model_name`, and `embedding_dimensions` in `IndexMetadata`. Querying a knowledge base with a mismatched embedding dimension must raise a typed `EmbeddingDimensionMismatchError` before hitting the vector store.
4. **Zero Mandatory Cloud Infrastructure**: The application must run with zero external servers (no PostgreSQL, no Redis, no Celery, no S3/MinIO, no external Qdrant Docker container). All state lives under the configurable `QUANTIVA_DATA_DIR` (`%LOCALAPPDATA%/Quantiva` by default).
5. **Windows Path & File Locking Safety**:
   - Always use `pathlib.Path` for filesystem paths; never hardcode forward slashes `/` in string concatenation.
   - Never instantiate embedded `QdrantClient` or `LanceDB` connections per-request; always use the singleton lifecycle instance from `app/core/application_context.py`.
   - Always configure SQLite with `WAL` mode, `busy_timeout=10000`, and `foreign_keys=ON`.
6. **Security & Local Isolation**:
   - Backend binds strictly to `127.0.0.1` (never `0.0.0.0`).
   - All API endpoints (except `/api/v1/system/health`) require the `X-Quantiva-Token` header injected by the Tauri shell.
   - Cloud API keys must be stored via `app/security/credentials.py` (Windows Credential Manager via `keyring` with encrypted fallback), never in plaintext SQLite columns or log files.
7. **Verification Before Completion**: Never claim a task is complete without running the relevant `pytest` suite or build verification command and fixing all import, type, and runtime errors.

## Active Workspace Skills (`.agent/skills/`)
This workspace uses a curated 18-skill stack installed in `.agent/skills/<skill-name>/` (`SKILL.md` + `references/patterns.md`, `references/sharp_edges.md`, `references/validations.md`).

### Skill Usage Protocol & Precedence
- **When to Consult**: Before implementing, diagnosing, or reviewing changes in any subsystem below, read the matching skill's `.agent/skills/<skill-name>/SKILL.md` and consult its `references/` (`patterns.md` for creation, `sharp_edges.md` for diagnosis, `validations.md` for review).
- **Precedence Rule**: Quantiva's 7 Non-Negotiable Architectural Invariants above (local-first desktop architecture, SQLite WAL/FTS5, embedded singleton Qdrant, strict provider decoupling, loopback `127.0.0.1` + `X-Quantiva-Token`, Windows path/file-locking safety) **ALWAYS** override any generic cloud/SaaS examples (such as PostgreSQL, Pinecone, Redis, Celery, Docker, or Vercel) that appear in upstream skill reference files.

### Curated Skill-to-Subsystem Map
- `document-ai` -> `backend/app/ingestion/` (PDF/DOCX/Excel/CSV parsers, Tesseract OCR, table extraction)
- `rag-implementation` -> `backend/app/retrieval/`, `backend/app/core/orchestrator.py` (chunking, hybrid RRF fusion, RAG QA)
- `vector-specialist` -> `backend/app/storage/vector_store.py`, `backend/app/providers/embeddings/`, `backend/app/providers/rerankers/` (embedded Qdrant, embedding dimensions, cross-encoder reranking)
- `autonomous-agents` -> `backend/app/agents/reasoning.py`, `backend/app/agents/data_analyst.py` (ReAct loops, iteration bounds, reliable agent behavior)
- `agent-tool-builder` -> `backend/app/agents/tools.py`, `backend/app/providers/llm/` (tool JSON schemas, cross-provider function calling)
- `structured-output` -> `backend/app/agents/citations.py`, `backend/app/schemas/` (typed JSON/Pydantic parsing, citation validation)
- `agent-evaluation` -> `backend/app/evaluation/`, `frontend/src/app/(dashboard)/eval/` (retrieval & LLM-judge benchmarks, eval suite)
- `context-window-management` -> `backend/app/core/orchestrator.py`, `backend/app/services/memory/` (token budgets, summarization, memory paging)
- `python-backend` -> `backend/app/api/`, `backend/app/jobs/`, `backend/app/main.py` (FastAPI, async Python, Pydantic v2, uvicorn, SSE)
- `database-schema-design` -> `backend/app/storage/database.py`, `backend/app/storage/models.py`, `backend/app/storage/sparse_store.py` (SQLite WAL/FTS5, foreign keys, indexing, migrations)
- `rust-craftsman` -> `src-tauri/src/` (Tauri 2 Rust desktop shell, Tokio async, sidecar lifecycle, IPC token)
- `nextjs-app-router` -> `frontend/src/app/`, `frontend/scripts/sync-static-rsc.mjs`, `frontend/next.config.ts` (Next.js 16 App Router, static export, RSC/client boundaries)
- `react-patterns` -> `frontend/src/components/` (React 19 hooks, component composition, rendering performance)
- `state-management` -> `frontend/src/store/` (Zustand 5 stores, server vs client state separation)
- `prompt-injection-defense` -> `backend/app/agents/`, `backend/app/ingestion/`, `backend/app/services/guardrails/` (defending against direct & indirect prompt injection from untrusted documents)
- `security-hardening` -> `backend/app/security/`, `backend/app/storage/zip_security.py` (loopback IPC auth, `keyring` credentials, Win32 Job Object + AST `LocalPythonSandbox`, SSRF/path/zip validation)
- `testing-automation` -> `backend/tests/`, `frontend/tests/` (`pytest` suites, Playwright E2E, deterministic fixtures)
- `ci-cd-pipeline` -> `.github/workflows/ci.yml`, `scripts/build_backend.ps1` (GitHub Actions quality gates, PyInstaller/Tauri packaging, secret scanning)

