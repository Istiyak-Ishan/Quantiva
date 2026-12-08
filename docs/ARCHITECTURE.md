# Quantiva System Architecture

Quantiva is a local-first enterprise Retrieval-Augmented Generation (RAG) and Agentic Document Intelligence platform engineered to run as a zero-infrastructure Windows 10/11 desktop application (**Tauri 2 + Next.js 16 + packaged FastAPI + SQLite WAL/FTS5 + Embedded Qdrant**) while retaining full compatibility with a containerized web stack (**Docker Compose + Next.js standalone + FastAPI + standalone Qdrant**).

This document is the canonical engineering reference for Quantiva's core subsystems, data flows, security boundaries, engineering trade-offs, and scale-out evolution path.

---

## 1. Architectural Invariants & System Topology

Every subsystem in Quantiva is governed by six non-negotiable architectural invariants:

1. **Strict Provider Decoupling**: Modules under `backend/app/ingestion/`, `backend/app/retrieval/`, `backend/app/agents/`, `backend/app/evaluation/`, and `backend/app/api/` never import concrete AI vendor SDKs (`google.genai`, `openai`, `anthropic`, `ollama`). All inference routes exclusively through `backend/app/providers/interfaces/` (`LLMProvider`, `EmbeddingProvider`, `RerankerProvider`).
2. **Independent Model Spaces & Locked Index Metadata**: Chat LLM, Embedding, and Reranker configurations are strictly decoupled. Every `KnowledgeBase` locks its `embedding_provider`, `embedding_model_name`, `embedding_dimensions`, and `vector_collection_name` in `IndexMetadata`; mismatched query dimensions raise `EmbeddingDimensionMismatchError` before touching the vector engine.
3. **Zero Mandatory External Infrastructure**: Desktop mode runs completely locally with no PostgreSQL, Redis, Celery, S3/MinIO, or external Qdrant daemon. All persistent state resides under `QUANTIVA_DATA_DIR` (`%LOCALAPPDATA%/Quantiva` by default on Windows).
4. **Windows Path & File-Locking Safety**: Filesystem operations use `pathlib.Path`. Embedded Qdrant (`VectorStoreManager`) is owned as a single process-wide lifecycle instance via `backend/app/core/application_context.py` and FastAPI `lifespan`—never instantiated per request. SQLite connections enforce `WAL`, `busy_timeout=10000`, `foreign_keys=ON`, and `BEGIN IMMEDIATE` write transactions.
5. **Loopback Isolation & Secret Protection**: Desktop APIs and MCP SSE listeners bind exclusively to `127.0.0.1`, reject non-loopback client IPs and DNS-rebinding `Host` headers, authenticate every non-health endpoint with constant-time `X-Quantiva-Token` verification, and store cloud API keys in Windows Credential Manager (`keyring`) or a DPAPI-protected Fernet vault—never in plaintext SQLite or logs.
6. **Defense-in-Depth Execution Isolation**: Agentic numerical calculations never execute in-process. Untrusted Python code passes dual AST validation and runs inside an isolated child worker constrained by Win32 Job Objects (Windows) or `resource.setrlimit` (POSIX).

```mermaid
flowchart TB
    subgraph Client["Client & Shell Layer"]
        Tauri["Tauri 2 Rust Shell<br/>src-tauri/src/lib.rs & backend_manager.rs"]
        WebBrowser["Web Browser<br/>Docker Compose Mode"]
        NextUI["Next.js 16 + React 19 + Zustand 5<br/>frontend/src/lib/platform.ts & api-client.ts"]
    end

    subgraph ExternalMCP["External MCP Clients"]
        ClaudeDesktop["Claude Desktop / Local Agents<br/>stdio or Loopback SSE"]
    end

    subgraph Backend["FastAPI Local Runtime (127.0.0.1:ephemeral or :8000)"]
        SecMW["Security Middleware<br/>LoopbackGuard + IPCTokenAuth + CORS"]
        Routes["API v1 Routers<br/>knowledge_bases, documents, chat, models, settings, evaluation, system"]
        Orch["RAGOrchestrator<br/>backend/app/core/orchestrator.py"]
        Jobs["LocalJobManager (2 async workers)<br/>Ingestion & Shadow Reindex Handlers"]
        Ingest["Subsystem 1: Ingestion Pipeline<br/>parser, extractor, ocr, cleaner, chunker"]
        Retr["Subsystem 2: Retrieval Pipeline<br/>Dense + FTS5 Sparse + RRF + Reranker"]
        Agents["Subsystem 4: ReAct & DataAnalyst Agents<br/>reasoning, tools, citations"]
        Sandbox["LocalPythonSandbox<br/>AST + python -I + Win32 Job Object / rlimit"]
        Eval["Subsystem 6: RAGAS v2 Pipeline<br/>Faithfulness, AnswerRelevancy, ContextPrecision"]
        Reg["Subsystem 3: ProviderRegistry<br/>LLM / Embedding / Reranker Interfaces"]
    end

    subgraph MCPServer["Standalone Sandbox MCP Server"]
        MCP["backend/app/mcp/sandbox_server.py"]
    end

    subgraph Storage["Local Persistence (QUANTIVA_DATA_DIR)"]
        SQLite["SQLite WAL + FTS5<br/>database/quantiva.db"]
        Qdrant["Embedded Qdrant (or Remote Qdrant)<br/>vector_store/kb_{id}"]
        Files["LocalFileStore + Credentials Vault<br/>documents/, security/, models/, sandbox_scratch/"]
    end

    subgraph Providers["Pluggable AI Providers"]
        LocalAI["Local: SentenceTransformers, CrossEncoder, Ollama, LM Studio, llama.cpp"]
        CloudAI["Cloud: Gemini, OpenAI, Anthropic, Cohere, Jina"]
    end

    Tauri -->|"Ephemeral port + 32B hex IPC token"| SecMW
    Tauri -->|"WebView static export"| NextUI
    WebBrowser -->|"Same-origin /api/v1 proxy"| NextUI
    NextUI -->|"HTTP + fetchEventSource SSE + X-Quantiva-Token"| SecMW
    SecMW --> Routes
    Routes --> Orch
    Routes --> Jobs
    Routes --> Eval
    Jobs --> Ingest
    Orch --> Retr
    Orch --> Agents
    Agents --> Retr
    Agents --> Sandbox
    ClaudeDesktop --> MCP
    MCP --> Sandbox
    Ingest --> Reg
    Ingest --> SQLite
    Ingest --> Qdrant
    Ingest --> Files
    Retr --> Reg
    Retr --> SQLite
    Retr --> Qdrant
    Agents --> Reg
    Eval --> Reg
    Reg --> LocalAI
    Reg --> CloudAI
```

---

## 2. Persistence & Lifecycle Layer

All desktop state is rooted at `QUANTIVA_DATA_DIR` (`backend/app/config.py`):

| Path under `QUANTIVA_DATA_DIR` | Owner Module | Purpose |
|---|---|---|
| `database/quantiva.db` | `backend/app/storage/database.py` | Primary SQLite WAL relational store + FTS5 virtual table (`document_chunks_fts`) |
| `database/cache.db` | `backend/app/storage/local_cache.py` | Local SQLite-backed application cache |
| `vector_store/` | `backend/app/storage/vector_store.py` | Embedded Qdrant on-disk collections (`kb_{kb_id}`) |
| `documents/` | `backend/app/storage/file_store.py` | Per-KB uploaded source files and processed artifacts |
| `models/embeddings`, `models/rerankers` | `backend/app/providers/local_models.py` | Cached Hugging Face / SentenceTransformers / CrossEncoder weights |
| `sandbox_scratch/` | `backend/app/security/sandbox.py` | Isolated working directory for sandboxed Python workers |
| `security/` | `backend/app/security/credentials.py` | DPAPI-protected `.creds_key.bin`, Fernet `.creds_store.enc`, `.creds_index.json` |
| `logs/`, `backups/` | `backend/run_desktop_backend.py`, `backend/app/storage/backup.py` | Rotating logs (`backend.log`, `sidecar.log`) and `.qbak` archives |

### SQLite Hardening (`backend/app/storage/database.py`)
Every SQLite connection triggers a SQLAlchemy `connect` event listener applying:
- `PRAGMA journal_mode=WAL;` — concurrent readers alongside single writer.
- `PRAGMA synchronous=NORMAL;` — durable with WAL without per-commit full fsync stalls.
- `PRAGMA busy_timeout=10000;` — 10-second kernel wait on writer contention.
- `PRAGMA foreign_keys=ON;` — strict cascading deletes across `knowledge_bases -> documents -> document_chunks`.
- `PRAGMA temp_store=MEMORY;`, `PRAGMA cache_size=-64000;` (64 MiB page cache), `PRAGMA wal_autocheckpoint=1000;`.

Engines use `NullPool` with `check_same_thread=False` so short-lived sessions do not hold stale file locks across threads or during `rebind_database()` storage migrations. All write paths use `write_session_scope()`, which explicitly issues `BEGIN IMMEDIATE` (with bounded exponential retry up to 5 attempts) to acquire the `RESERVED` lock upfront and eliminate SQLite's `SHARED -> RESERVED` upgrade deadlock where `busy_timeout` is otherwise bypassed.

### Singleton Vector Store Lifecycle (`backend/app/storage/vector_store.py`, `backend/app/core/application_context.py`)
Embedded `QdrantClient(path=...)` acquires an exclusive OS directory lock. `VectorStoreManager` enforces a strict process-wide singleton guarded by `threading.RLock`:
- Started once during FastAPI `lifespan` (`backend/app/main.py`) and registered in `ApplicationContext`.
- Attempting to point an active singleton at a different storage path raises `RuntimeError` instead of corrupting the lock.
- `LocalVectorStore` serializes async access through an `asyncio.Lock` + `asyncio.to_thread(self.manager.run_locked, ...)` so the Uvicorn event loop is never blocked and concurrent operations cannot collide on the local Qdrant engine.
- Setting `QDRANT_MODE=remote` + `QDRANT_URL=http://qdrant:6333` transparently switches `VectorStoreManager` to a networked Qdrant client for Docker deployments without changing repository callers.

---

## 3. Subsystem 1: Multi-Format Ingestion & Table-Header-Preserving Chunker

**Core modules**: `backend/app/ingestion/pipeline.py`, `extractor.py`, `parser.py`, `ocr.py`, `cleaner.py`, `chunker.py`, `types.py`.

### Observable 8-Stage Pipeline (`IngestionPipeline`)
`IngestionPipeline.run()` executes a deterministic, provider-agnostic sequence with `(stage, percent, message)` progress callbacks feeding `LocalJobManager` SSE updates:

```mermaid
flowchart LR
    V["1. validate<br/>SHA-256 + magic bytes<br/>ZIP bomb checks"] --> E["2. extract<br/>PDF / DOCX / XLSX<br/>CSV / MD / TXT"]
    E --> O["3. ocr_if_needed<br/>pypdfium2 + Tesseract<br/>scanned PDF pages"]
    O --> C["4. clean<br/>NFKC + dedupe flattened<br/>PDF table text"]
    C --> K["5. chunk<br/>Table-header-preserving<br/>& section-aware"]
    K --> M["6. embed<br/>Batched EmbeddingProvider<br/>(batch_size=32)"]
    M --> D["7. index_dense<br/>LocalVectorStore upsert<br/>kb_{id}"]
    D --> S["8. index_sparse<br/>SQLite FTS5 sync"]
```

CPU-bound stages (`extract`, `ocr_if_needed`, `clean`, `chunk`) run inside `asyncio.to_thread(...)` to preserve API responsiveness. File-level SHA-256 hashing (`compute_file_hash`) checks `existing_document_lookup` before parsing and raises `DuplicateDocumentError` unless overwrite is requested.

### Format Validation & Structural Parsing
- **Pre-parse structural validation (`extractor.py`)**:
  - Enforces `MAX_UPLOAD_BYTES` (default 25 MiB in Docker, configurable).
  - PDFs require `%PDF-` within the first 1024 bytes; encrypted PDFs raise `DocumentValidationError`.
  - Office archives (`.docx`, `.xlsx`) undergo `validate_office_zip_archive()`: verifies `[Content_Types].xml` and `word/document.xml` or `xl/workbook.xml`, caps entry count (`MAX_OFFICE_ZIP_ENTRIES = 10_000`), rejects encrypted members, caps cumulative uncompressed bytes at `8x` upload limit, and enforces a `100:1` compression ratio cap for members `>= 1 MiB`.
  - Plain-text formats reject NUL bytes unless prefixed by a valid UTF-16 BOM.
- **Parsers (`parser.py`)**: Every parser converts raw `bytes` into `ExtractedBlock` dataclasses carrying `block_type` (`"text" | "table" | "code"`), `page_number`, `section_path`, `section_title`, `sheet_name`, `row_range`, and `table_headers`.
  - **PDF (`parse_pdf`)**: Uses PyMuPDF (`fitz`) `page.find_tables()` to extract structured GFM Markdown tables first, then skips overlapping plain-text blocks (`_block_overlaps_table` when intersection area `>= 50%`) to avoid indexing both a structured table and its flattened text copy. Pages with embedded images and `< 30` non-whitespace characters are queued in `ocr_candidates`.
  - **DOCX (`parse_docx`)**: Iterates `document.element.body.iterchildren()` in document order, tracking numbered heading hierarchies (`_HeadingTracker`, e.g., `1. Overview > 1.2 Revenue`), approximate pagination (`_PageEstimator`, 450 words/page), and Markdown tables. Falls back to `defusedxml` XML extraction (50 MiB limit) if `python-docx` is absent.
  - **XLSX & CSV (`parse_xlsx`, `parse_csv`)**: Converts each non-empty worksheet or CSV into a GFM table with deduplicated headers (`_unique_headers`), dtype summaries, numeric column lists, and row ranges. CSV parsing sniffs delimiters (`,`, `;`, `\t`, `|`) across `utf-8-sig`, `utf-16`, `cp1252`, and `latin-1`.
  - **Markdown & TXT (`parse_markdown`, `parse_text`)**: Preserves fenced code blocks, headings, and GFM tables.
- **Zero-Poppler OCR (`ocr.py`)**: Rasterizes candidate PDF pages via `pypdfium2` (200–250 DPI), applies Pillow grayscale + autocontrast + `1.8x` contrast boost, and invokes Tesseract (`--psm 6`) using a strict discovery chain (`sys._MEIPASS/tesseract` -> `_internal/tesseract` -> `vendor/tesseract` -> `QUANTIVA_TESSERACT_CMD` -> `PATH`). On Windows, `pytesseract` subprocess invocations are wrapped with `CREATE_NO_WINDOW` (`0x08000000`). Missing binaries degrade cleanly to structured warnings without aborting ingestion.
- **Conservative Cleaning (`cleaner.py`)**: Applies Unicode NFKC normalization, strips control/zero-width characters while keeping Markdown pipes and code indentation, and suppresses residual plain-text duplicates of same-page tables (`deduplicate_blocks`).

### Table-Header-Preserving & Structure-Aware Chunker (`chunker.py`)
Fixed-character splitting previously fragmented financial Markdown tables mid-row and severed column headers from numerical rows (the root cause of Quantiva's legacy v1 50% groundedness defect). `chunk_blocks()` enforces five structural invariants:
1. **Block Coalescing (`_coalesce_blocks`)**: Binds standalone headings forward to following same-page/same-section prose or document tables (while keeping pure Excel/CSV sheet tables header-first) and merges adjacent tiny prose blocks within `chunk_size` so headings are never stranded as contextless orphan chunks.
2. **Protected Segments & Caption Binding (`_protected_segments`, `_extract_table_caption`)**: Detects fenced code blocks and embedded Markdown tables inside prose, attaching short lead-in captions (`<= 240` chars, `<= 3` lines) directly as table preambles.
3. **Row-Atomic Table Splitting (`_split_markdown_table`)**: Splits oversized tables strictly on complete row boundaries. Every resulting table chunk repeats `[preamble +] header + divider`. If a single wide row plus header exceeds `chunk_size`, it is still emitted atomically with its header rather than sliced mid-cell. Overflow trailing footnotes are emitted as clean `"text"` fragments rather than headerless table rows.
4. **Balanced Code & Sentence-Aware Prose Splitting (`_split_code_block`, `_split_text`)**: Fenced code splits on line boundaries with balanced opening/closing fences. Prose splits hierarchically (`paragraph -> list/heading -> sentence -> clause -> word`) using an abbreviation- and decimal-safe regex (`_SENTENCE_SPLIT_RE`), carries whole-sentence overlap capped at `chunk_size // 3`, prevents trailing headings at chunk ends, and prepends `[Section: <title>]` to multi-chunk prose continuations (`_apply_section_context`).
5. **Deduplication & Deterministic IDs**: Deduplicates chunks by normalized SHA-256 `content_hash` before assigning contiguous `chunk_index` values and deterministic UUIDv5 `chunk_id`s over `document_id:knowledge_base_id:chunk_index:content_hash`.

---

## 4. Subsystem 2: Hybrid Dense + SQLite FTS5 BM25 Retrieval, RRF, & Reranking

**Core modules**: `backend/app/retrieval/pipeline.py`, `dense.py`, `sparse.py`, `fusion.py`, `reranking.py`, `types.py`, `backend/app/storage/sparse_store.py`, `backend/app/providers/rerankers/cross_encoder.py`.

`RetrievalPipeline` supports three modes (`hybrid`, `dense_only`, `sparse_only`). In `hybrid` mode, dense and sparse retrievers execute concurrently via `asyncio.gather()`:

```mermaid
flowchart LR
    Q["User Query"] --> D["DenseRetriever<br/>embed_query + dim guard<br/>Qdrant cosine top_k=20"]
    Q --> S["SparseRetriever<br/>NFKC + sanitize_fts5_query<br/>SQLite FTS5 BM25 top_k=20"]
    D --> RRF["Reciprocal Rank Fusion<br/>k=60, w_d=1.0, w_s=1.0<br/>initial_top_k=25"]
    S --> RRF
    RRF --> RR["RerankingStage<br/>CrossEncoder MiniLM-L-6-v2<br/>or API / NoOp<br/>final_top_k=8"]
    RR --> CB["build_context_blocks<br/>[Doc: file, Page: p, Chunk: i]"]
```

### Dense Retrieval (`dense.py`)
Before touching Qdrant, `DenseRetriever.retrieve()` checks `embedding_provider.get_dimensions() == index_metadata.embedding_dimensions`, embeds the query with task-appropriate formatting (e.g., `"query: "` prefix for E5 models, `RETRIEVAL_QUERY` for Gemini), and validates `len(query_vector) == expected` before calling `vector_store.search_dense()`. Hits preserve 1-based `dense_rank` and cosine `dense_score`.

### Sparse SQLite FTS5 / BM25 Retrieval (`sparse.py`, `storage/sparse_store.py`)
- **Virtual Table & Tokenizer**: `document_chunks_fts` uses `fts5` with `tokenize='porter unicode61 remove_diacritics 2'` over `source_file`, `section_title`, and `content` (with `chunk_id`, `document_id`, `knowledge_base_id` marked `UNINDEXED`).
- **Trigger-Maintained Consistency**: Six SQLite triggers (`AFTER INSERT/UPDATE/DELETE` on `document_chunks`, cascade cleanup on `documents`/`knowledge_bases` deletion, and `filename` rename propagation) keep `document_chunks_fts` transactionally synchronized with relational chunk state; startup runs an idempotent orphan sweep and backfill.
- **Query Sanitization (`sanitize_fts5_query`)**: Extracts Unicode alphanumeric tokens, strips FTS5 operators (`AND`, `OR`, `NOT`, `NEAR`) and question stop words (falling back to non-operator terms if all tokens are stop words), deduplicates up to 64 tokens, quotes every token, and joins with `OR` so arbitrary user punctuation never causes FTS5 syntax errors or operator injection.
- **Column-Weighted BM25**: Ranks via `bm25(document_chunks_fts, 0.0, 0.0, 0.0, 1.5, 2.0, 1.0)`—giving `section_title` a `2.0x` boost and `source_file` a `1.5x` boost over `content` (`1.0x`)—and negates SQLite's lower-is-better BM25 score (`max(0.0, -raw_rank)`) for consistent descending relevance.

### Reciprocal Rank Fusion (`fusion.py`)
Dense and sparse lists have incompatible score distributions (cosine similarity in `[0, 1]` vs unbounded BM25 log-IDF scores). `reciprocal_rank_fusion()` merges deduplicated chunks keyed by `chunk_id` using rank position alone:

$$\text{RRF\_Score}(d) = \frac{w_{\text{dense}}}{k + \text{rank}_{\text{dense}}(d)} + \frac{w_{\text{sparse}}}{k + \text{rank}_{\text{sparse}}(d)}$$

Defaults are `k = 60`, `dense_weight = 1.0`, `sparse_weight = 1.0`, and `initial_top_k = 25`. Tie-breaking is deterministic on `(-rrf_score, chunk_id)`, and metadata/content are merged without losing provenance (`dense_rank`, `sparse_rank`, `dense_score`, `sparse_score`).

### Cross-Encoder Reranking (`reranking.py`, `providers/rerankers/cross_encoder.py`)
`RerankingStage.apply()` passes the top fused candidates (default 25) to the configured `RerankerProvider` and returns `final_top_k` (default 8) chunks rendered as `ContextBlock`s with explicit `CitationAnchor` headers (`[Doc: <file>, Page: <page>, Chunk: <index>]`).
- **`LocalCrossEncoderReranker`**: Defaults to `cross-encoder/ms-marco-MiniLM-L-6-v2`. Imports `sentence_transformers` lazily (never at startup), caches weights under `<QUANTIVA_DATA_DIR>/models/rerankers`, uses separate `_load_lock` and `_predict_lock` threading locks to avoid nested deadlocks while serializing shared CPU/GPU inference, and executes `predict()` inside `asyncio.to_thread`.
- **`APIRerankerProvider` / `NoOpReranker`**: Supports Cohere, Jina, and OpenAI-compatible rerank endpoints, or zero-branching passthrough when reranking is disabled.

---

## 5. Subsystem 3: Provider Decoupling & Locked `IndexMetadata` Dimension Safety

**Core modules**: `backend/app/providers/registry.py`, `interfaces/{llm,embedding,reranker,types,exceptions}.py`, `embeddings/*`, `llm/*`, `rerankers/*`, `backend/app/core/knowledge_bases.py`, `backend/app/jobs/indexing.py`.

### Interface Boundary & Supported Providers
All domain modules program exclusively against three abstract base classes and SDK-free dataclasses (`ChatMessage`, `ToolDefinition`, `ToolCallRequest`, `LLMResponse`, `LLMStreamChunk`, `ProviderCapabilities`, `RerankDocument`, `ConnectionTestResult`) plus a typed `ProviderError` hierarchy (`ProviderAuthenticationError`, `ProviderConnectionError`, `ModelNotFoundError`, `ContextWindowExceededError`, `ProviderRateLimitError`, `CapabilityNotSupportedError`, `EmbeddingDimensionMismatchError`) where every exception carries a `retriable` flag and a credential-safe `user_message`.

| Model Space | Abstract Contract | Supported Implementations |
|---|---|---|
| **LLM** | `LLMProvider` (`generate`, `stream`, `get_capabilities`, `test_connection`) | Gemini (`google.genai`), Ollama, OpenAI, OpenAI-Compatible, LM Studio, llama.cpp, Anthropic |
| **Embedding** | `EmbeddingProvider` (`embed_documents`, `embed_query`, `get_dimensions`, `validate_dimensions`, `test_embedding`) | SentenceTransformers (local, auto E5 `passage:`/`query:` prefixes), Gemini (`RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` + `output_dimensionality`), Ollama, OpenAI / OpenAI-Compatible |
| **Reranker** | `RerankerProvider` (`rerank`, `test_reranker`) | Local CrossEncoder, Cohere API, Jina API, OpenAI-Compatible API, `NoOpReranker` |

### Independent Model Spaces (`ProviderRegistry`)
`ProviderRegistry` maintains three completely independent active slots (`_llm_config`, `_embedding_config`, `_reranker_config`) guarded by an `RLock`. Swapping the active chat LLM invalidates only `_active_llm`—never active embeddings or rerankers. For multi-KB workloads, `get_knowledge_base_embedding_provider()` caches KB-bound embedders keyed by `(normalized_provider, model, dimensions, base_url, sha256(api_key))`, allowing two Knowledge Bases with different embedding models (e.g., 384d local E5 vs 768d Gemini) to be queried side by side in the same process.

### Three-Layer Dimension Lock & Shadow-Collection Reindexing
Vector dimension mismatches are blocked across three independent checkpoints:
1. **Creation Lock (`KnowledgeBaseService.create_knowledge_base`)**: Writes a `KnowledgeBase` and a 1:1 `IndexMetadata` row locking `vector_collection_name = kb_{kb_id}`, `embedding_provider`, `embedding_model_name`, and `embedding_dimensions`, then creates the matching Qdrant cosine collection.
2. **Pre-Flight Query Guard (`DenseRetriever.retrieve`)**: Validates both `embedding_provider.get_dimensions()` and `len(query_vector)` against `index_metadata.embedding_dimensions` before calling Qdrant, raising `EmbeddingDimensionMismatchError`.
3. **Storage Write/Read Lock (`LocalVectorStore`)**: Rejects non-finite vectors, all-zero vectors, wrong collection names, and dimension mismatches inside `_validate_vector()` and `_validate_index_metadata()` under the serialized operation lock immediately prior to Qdrant `upsert` or `query_points`.

When a user switches a Knowledge Base's embedding model, `IndexMetadata.needs_reindex` is flagged and `KnowledgeBaseReindexJobHandler` (`backend/app/jobs/indexing.py`) executes a zero-downtime **shadow-collection migration**:
1. Allocates a timestamped shadow collection `kb_{kb_id}_reindex_{YYYYMMDDHHMMSSffffff}` with the new dimensions.
2. Re-embeds all persisted `DocumentChunk` rows from SQLite in batches with cancellation checkpoints, upserting into the shadow collection while live reads continue serving the old collection untouched.
3. Atomically updates `IndexMetadata` (`vector_collection_name`, provider, model, dimensions, `needs_reindex=False`), `KnowledgeBase.embedding_config_id`, and `ProcessingJob.payload_json["shadow_promoted"] = True` inside a single SQLite transaction.
4. Deletes the obsolete collection post-promotion (if aborted before promotion, the cleanup hook deletes only the partial shadow collection).

---

## 6. Subsystem 4: ReAct Agent, Citation Grounding, Python Sandbox, & MCP Server

**Core modules**: `backend/app/agents/{reasoning,data_analyst,tools,citations}.py`, `backend/app/core/orchestrator.py`, `backend/app/security/{sandbox,_sandbox_worker}.py`, `backend/app/mcp/{sandbox_server,__main__}.py`.

### Unified Orchestrator & Dual-Mode ReAct Agent
`RAGOrchestrator` (`backend/app/core/orchestrator.py`) exposes both **Direct RAG** (`retrieve -> rerank -> stream -> validate citations`) and **Agentic RAG** (`OrchestratedDataAnalystAgent(DataAnalystAgent(ReActAgent))`) over a normalized SSE stream (`status`, `sources`, `reasoning_delta`, `token_delta`, `citations`, `done`, `error`). `StreamingThinkParser` splits inline `<think>...</think>` reasoning blocks from answer tokens across arbitrary chunk boundaries.

`ReActAgent` (`backend/app/agents/reasoning.py`) supports two execution paths transparently:
- **Native Function Calling (`_run_native`)**: Used when `llm_provider.get_capabilities().supports_function_calling` is `True`. Tokens within each iteration are buffered in `iteration_tokens` until the model finishes the turn—if `response.tool_calls` is non-empty, intermediate planning preamble is withheld from the user stream and tools execute sequentially; only the final tool-free answer is flushed. If a provider advertises tool support inaccurately and raises `CapabilityNotSupportedError` at runtime, `run()` automatically falls back to text ReAct.
- **Text ReAct Fallback (`_run_text_react`)**: Injects JSON tool schemas into the system prompt and parses `Thought:` / `Action: {...}` / `Final Answer:` via `parse_react_response()`, stripping `<think>` blocks, decoding the first balanced JSON object (`json.JSONDecoder.raw_decode`), and nudging malformed replies via `MALFORMED_REACT_RECOVERY`.
- **Bounded Execution**: Capped at `max_iterations` (default `5`), with optional `synthesize_on_limit` triggering one tool-free synthesis turn before raising `AgentIterationLimitError`. Tool exceptions are caught by `AgentToolRegistry.execute()` and returned as structured JSON observations so transient errors allow self-correction instead of crashing the loop.

Controlled tools exposed by `ControlledAgentTools` (`tools.py`): `search_knowledge_base`, `compare_documents`, `extract_document_tables` (KB-scoped SQLite `is_table=True` query), and `run_python_analysis` (delegated strictly to `LocalPythonSandbox`).

### Lexical & Verbatim Citation Grounding Validator (`citations.py`)
`CitationValidator.validate_citations()` audits every numeric `[n]` marker in generated answers against the ordered `retrieved_chunks` context window:
1. **Phantom Detection**: Markers where `n <= 0` or `n > len(chunks)` are recorded in `phantom_citations`.
2. **Evidence Verification**: For in-range markers, `_claim_before_marker()` extracts the sentence immediately preceding `[n]`, strips stop words, and computes token overlap against the cited chunk plus case-insensitive substring verification of any quoted phrases (`"..."`). A citation is valid iff `quote_verified` or `lexical_overlap >= minimum_overlap` (default `0.1`).
3. **Repeated-Marker Aggregation**: Repeated references to the same `[n]` are combined conjunctively (`existing.valid and current.valid`) so a later unsupported claim invalidates the marker while a stronger valid citation refreshes the extracted verbatim `quote_snippet` (up to 300 chars).
4. **Sanitization**: When `strip_invalid=True`, invalid citation spans are excised from `sanitized_answer`.

### Hardened AST + OS-Isolated Python Sandbox (`security/sandbox.py`, `security/_sandbox_worker.py`)
`LocalPythonSandbox` enforces **four concentric isolation rings**:

1. **Dual Static AST Policy (`validate_python_code`)**: Executed both on the host before process spawn and re-executed inside the child worker before `exec()`.
   - **Strict Allowlists**: Only 11 top-level computation modules (`math`, `statistics`, `decimal`, `fractions`, `datetime`, `json`, `re`, `collections`, `itertools`, `pandas`, `numpy`) and 4 numeric/typing submodules (`collections.abc`, `numpy.fft`, `numpy.linalg`, `numpy.polynomial`) are permitted. Internal I/O, FFI, and eval submodules (`pandas.io`, `numpy.ctypeslib`, `numpy.f2py`, etc.) and wildcard/relative imports are rejected.
   - **Blocked Constructs**: Rejects `ClassDef`, `AsyncFunctionDef`, `Await`, `AsyncFor`, `AsyncWith`, `Yield`, `YieldFrom`, `Global`, `Nonlocal`, `Delete`, function decorators, any `__dunder__` identifier or attribute, `BLOCKED_CALLS` (`eval`, `exec`, `compile`, `__import__`, `getattr`/`setattr`/`delattr`/`hasattr`, `globals`, `locals`, `vars`, `dir`, `type`, `object`, `super`, `memoryview`, `format`, etc.), and `BLOCKED_ATTRIBUTES` (frame/generator/traceback/code introspection like `gi_frame`, `f_back`, `f_globals`, `tb_frame`, `co_code`; C-level format bypasses `format`/`format_map`; pandas/numpy sinks `eval`, `query`, `pipe`, `read_*`, `to_csv`, `to_markdown`, `to_pickle`, `load`, `save`, `memmap`, `ctypeslib`).
   - **Complexity & DoS Ceilings**: Max code size `32,000` bytes, max AST nodes `2,000`, max nesting depth `40`, max exponent `1,000`, max bit shift `1,024`, max sequence repetition `100,000`, runtime recursion limit `300`, `sys.set_int_max_str_digits(4300)`, and `_BoundedStringIO` stdout cap (`65,536` bytes).
   - **Scratch-Confined Read-Only `open()`**: Restricted to modes `('r', 'rt', 'rb')`, forbids `opener=` and `**kwargs`, blocks Windows Alternate Data Streams (`:`), refuses symlinks (`is_symlink()`), and verifies `resolved.relative_to(scratch_dir)`.
2. **Isolated Interpreter & Scrubbed Environment**: Spawns `sys.executable -I _sandbox_worker.py` (or `quantiva-backend.exe --sandbox-worker` in PyInstaller frozen builds, dispatched before heavy app imports in `run_desktop_backend.py`) with `cwd=scratch_dir` and a stripped environment (`PYTHONIOENCODING=utf-8`, `PYTHONHASHSEED=0`, plus `SYSTEMROOT` only on Windows—zero API keys, `PATH`, `HOME`, or proxy variables).
3. **OS Kernel Resource Containment**:
   - **Windows (`_WindowsJobObject`)**: Creates the child with `CREATE_NO_WINDOW | CREATE_SUSPENDED`, creates a Win32 Job Object configured via `SetInformationJobObject(JobObjectExtendedLimitInformation)` with `KILL_ON_JOB_CLOSE | ACTIVE_PROCESS | PROCESS_MEMORY` (`512 MiB` default, `ActiveProcessLimit = 1` or `2` under Windows `venvlauncher.exe` leaving zero spare spawn slots), binds the PID via `AssignProcessToJobObject`, and resumes threads via `CreateToolhelp32Snapshot` + `ResumeThread`. Closing the Job Object in `finally:` guarantees atomic process-tree termination.
   - **POSIX (`_apply_posix_limits`)**: Applies `RLIMIT_AS` (memory cap) and `RLIMIT_CPU` (`timeout + 1s`) inside the worker before executing user code.
4. **Wall-Clock Watchdog**: `asyncio.wait_for(process.communicate(payload), timeout=15.0)` kills hung processes and closes the Job Object immediately on timeout.

### Standalone Sandbox MCP Server (`backend/app/mcp/sandbox_server.py`, `__main__.py`)
Exposes `LocalPythonSandbox` over the Model Context Protocol (`python -m app.mcp`):
- **Tools**: `execute_python_analysis(code, timeout_seconds)` (bounded by `asyncio.Semaphore(max_concurrent_executions)` and `max_timeout_seconds`) and `validate_python_analysis(code)` (zero-spawn static AST check).
- **Resource**: `quantiva://sandbox/policy` returning the machine-readable JSON policy manifest (`build_sandbox_policy_manifest()`).
- **Transports**:
  - `stdio`: Routes all logging strictly to `sys.stderr` (`configure_stderr_logging`) so JSON-RPC frames on `sys.stdout` stay pure.
  - `sse`: Refuses non-loopback bind hosts (`validate_loopback_host` rejects `0.0.0.0`), applies MCP `TransportSecuritySettings` DNS-rebinding protection, and wraps the SSE app in a raw ASGI middleware (`_MCPTransportAuthASGIMiddleware`—avoiding Starlette `BaseHTTPMiddleware` stream buffering) enforcing loopback client IP, Host header checks, and constant-time `X-Quantiva-Token` / `Authorization: Bearer` auth.

```mermaid
sequenceDiagram
    participant User as Frontend / SSE Client
    participant Orch as RAGOrchestrator
    participant Agent as OrchestratedDataAnalystAgent
    participant LLM as LLMProvider
    participant Tools as ControlledAgentTools
    participant SB as LocalPythonSandbox
    participant Worker as python -I Worker (Job Object / rlimit)
    participant Cit as CitationValidator

    User->>Orch: POST /api/v1/chat/stream (mode=agentic)
    Orch->>Agent: run(query, history)
    loop Up to max_iterations (default 5)
        Agent->>LLM: generate/stream (native tools or text ReAct)
        LLM-->>Agent: ToolCallRequest(run_python_analysis, code)
        Agent->>Tools: execute("run_python_analysis", args)
        Tools->>SB: execute(code)
        SB->>SB: Host AST validation (validate_python_code)
        SB->>Worker: Spawn CREATE_SUSPENDED -> Assign Job Object -> Resume
        Worker->>Worker: Child AST re-check + safe builtins + rlimit + exec()
        Worker-->>SB: JSON {success, output, error}
        SB->>Worker: Close Job Object (kill process tree)
        SB-->>Tools: SandboxResult
        Tools-->>Agent: JSON observation
    end
    Agent->>LLM: Final turn (no tool calls)
    LLM-->>Agent: Answer with [1], [2] markers
    Agent-->>Orch: AgentRunResult
    Orch->>Cit: validate_citations(answer, retrieved_chunks)
    Cit-->>Orch: CitationValidationResult (verified quotes, phantom/unsupported flags)
    Orch-->>User: SSE events: sources -> token_delta -> citations -> done
```

---

## 7. Subsystem 5: Tauri 2 Sidecar IPC Lifecycle & Dual Desktop/Web Runtime

**Core modules**: `src-tauri/src/lib.rs`, `src-tauri/src/backend_manager.rs`, `backend/run_desktop_backend.py`, `backend/app/security/local_api.py`, `frontend/src/lib/platform.ts`, `frontend/src/lib/api-client.ts`, `frontend/next.config.mjs`, `docker-compose.yml`.

### Tauri 2 Sidecar Lifecycle & Handshake (`backend_manager.rs`, `run_desktop_backend.py`)
1. **Single-Instance & Startup**: `src-tauri/src/lib.rs` initializes `tauri_plugin_single_instance` (focusing the existing window on duplicate launches) and spawns `BackendManager::start()` asynchronously in `.setup()`.
2. **Ephemeral Port & CSPRNG IPC Secret**: For each attempt (up to `MAX_START_ATTEMPTS = 5`), Rust binds `TcpListener::bind("127.0.0.1:0")` to allocate a free port, generates a 32-byte cryptographically random hex secret (`generate_ipc_token()` via `rand::thread_rng()`), and spawns `quantiva-backend.exe` (or dev venv `python run_desktop_backend.py`) with `--port`, `--token`, `--parent-pid`, `QUANTIVA_IPC_TOKEN`, and Windows `CREATE_NO_WINDOW`. Stderr is piped to a background thread that appends to `<QUANTIVA_DATA_DIR>/logs/sidecar.log` and keeps a 64-line ring buffer for error diagnostics.
3. **Health Polling & Anti-Hijack Ownership Verification**: Rust polls `GET /api/v1/system/health` with exponential backoff (`250ms -> 500ms -> 1000ms`, 90s overall ceiling), emitting staged `backend-startup-progress` events (`init`, `database`, `storage`, `providers`, `ready`). Once `status == "ok"` and `startup_status == "ready"`, Rust calls `GET /api/v1/system/info` with `X-Quantiva-Token`:
   - `200 OK` confirms this listener owns the freshly minted token and emits `backend-ready`.
   - `401 Unauthorized` flags a TOCTOU port hijack by another local process, shuts down the attempt, and retries on a new ephemeral port.
   - Premature child exit with `EADDRINUSE` / WinError `10048` triggers an automatic port-collision retry.
4. **Dual-Sided Clean Shutdown & Orphan Prevention**: On `RunEvent::ExitRequested`, `shutdown_sync()` sends a raw HTTP `POST /api/v1/system/shutdown` with `X-Quantiva-Token`, waits up to 1.5s for FastAPI `lifespan` to stop `LocalJobManager`, close `VectorStoreManager`, and dispose SQLite, and escalates to `taskkill /F /T /PID` on Windows if stuck. Symmetrically, `run_desktop_backend.py` runs `_parent_pid_watchdog` (3s polling via `psutil.pid_exists`) so an abrupt Tauri crash (`SIGKILL`/Task Manager kill) triggers graceful backend self-termination rather than leaving an orphaned sidecar holding Qdrant locks.
5. **Safe Native Shell Commands**: `open_data_folder` allows only `None` (root), `Some("logs")`, or `Some("backups")`, canonicalizes both root and target via `std::fs::canonicalize`, verifies `canonical_target.starts_with(&canonical_data_dir)`, and strips Win32 `\\?\` extended-length prefixes before invoking `explorer.exe`.

```mermaid
sequenceDiagram
    participant Tauri as Tauri 2 Rust Shell
    participant Sidecar as FastAPI Sidecar (quantiva-backend)
    participant WebView as Next.js WebView (api-client.ts)

    Tauri->>Tauri: Bind 127.0.0.1:0 -> ephemeral port P
    Tauri->>Tauri: Mint 32-byte CSPRNG hex token T
    Tauri->>Sidecar: Spawn (--port P --token T --parent-pid PID, CREATE_NO_WINDOW)
    Sidecar->>Sidecar: Start parent-PID watchdog (3s poll)
    Sidecar->>Sidecar: Lifespan: SQLite WAL+FTS5 -> VectorStoreManager -> LocalJobManager
    loop Exponential backoff (250ms..1000ms, max 90s)
        Tauri->>Sidecar: GET /api/v1/system/health
        Sidecar-->>Tauri: {status: "ok", startup_status: "ready"}
    end
    Tauri->>Sidecar: GET /api/v1/system/info (X-Quantiva-Token: T)
    Sidecar-->>Tauri: 200 OK (proves token ownership, blocks port hijack)
    Tauri-->>WebView: Emit "backend-ready" {baseUrl, ipcToken}
    WebView->>Tauri: invoke("get_backend_connection_info")
    Tauri-->>WebView: {baseUrl: "http://127.0.0.1:P", ipcToken: T}
    WebView->>Sidecar: HTTP / fetchEventSource SSE (X-Quantiva-Token: T)
    Note over Tauri,Sidecar: On App Exit:
    Tauri->>Sidecar: POST /api/v1/system/shutdown (X-Quantiva-Token: T)
    Sidecar->>Sidecar: Drain jobs -> Close Qdrant -> Dispose SQLite -> Exit
```

### Dual Desktop vs. Docker Web Runtime (`platform.ts`, `next.config.mjs`, `docker-compose.yml`)
`frontend/src/lib/platform.ts` isolates all `window.__TAURI_INTERNALS__` / `window.__TAURI__` detection behind `isTauriDesktop()` and `resolveWebBackendDefaults()`:

| Dimension | Desktop Mode (`npm run build:desktop`) | Docker Web Mode (`npm run build:web` / `docker-compose.yml`) |
|---|---|---|
| **Next.js Output** | `output: 'export'` + `sync-static-rsc.mjs` (static assets embedded in Tauri WebView) | `output: 'standalone'`, `compress: false` (prevents SSE buffering), `proxyTimeout: 300_000` |
| **API Routing** | Direct loopback `http://127.0.0.1:<ephemeral>/api/v1/...` resolved via Tauri IPC | Same-origin `/api/v1/...` on `:3000` rewritten to `http://backend:8000/api/v1/...` |
| **SSE Streaming** | `fetchEventSource()` (`ReadableStream`) injecting `X-Quantiva-Token` | Identical `fetchEventSource()` over same-origin proxy (standard `EventSource` cannot send custom headers) |
| **Backend Auth & Network** | `QUANTIVA_SERVER_MODE=desktop`: `LoopbackGuardMiddleware` + `IPCTokenAuthMiddleware`, `127.0.0.1` bind | `QUANTIVA_SERVER_MODE=web`: `IPCTokenAuthMiddleware` (no loopback rejection for Docker bridge), `0.0.0.0:8000` |
| **Vector Store** | Embedded Qdrant on `QUANTIVA_DATA_DIR/vector_store` | Standalone `qdrant/qdrant:v1.20.0` container (`QDRANT_MODE=remote`, `QDRANT_URL=http://qdrant:6333`) |

---

## 8. Subsystem 6: Standardized RAGAS v2 LLM-as-a-Judge Evaluation Pipeline

**Core modules**: `backend/app/evaluation/ragas_pipeline.py`, `backend/app/evaluation/retrieval.py`, `backend/app/evaluation/answer_quality.py`, `backend/app/api/routes/evaluation.py`, `scripts/run_ragas_evaluation.py`.

Quantiva replaced its legacy v1 regex word-overlap groundedness heuristic (which misreported 50.0% groundedness due to table fragmentation and lexical brittleness) with official **RAGAS v0.4** (`ragas.metrics.collections`) while honoring Rule 2 (strict provider decoupling):

- **Provider-Decoupled RAGAS Adapters**:
  - `QuantivaRagasLLM(InstructorBaseRagasLLM)`: Wraps any Quantiva `LLMProvider` (Gemini, OpenAI, Anthropic, Ollama, or local judge). Injects the target Pydantic model's JSON Schema via `GenerationConfig.response_json_schema`, retries HTTP 429 / `RESOURCE_EXHAUSTED` with parsed `retryDelay` backoff (up to 4 attempts, capped at 35s), strips fences via `_extract_json_payload`, validates via `response_model.model_validate_json()`, and executes a schema-repair follow-up turn on validation failure.
  - `QuantivaRagasEmbedding(BaseRagasEmbedding)`: Wraps any Quantiva `EmbeddingProvider` for `AnswerRelevancy` semantic cosine scoring.
  - `_run_coro_sync`: Safely bridges synchronous RAGAS hooks when called inside or outside an active asyncio event loop.
- **Metrics Computed (`RagasEvaluationPipeline.score_sample`)**:
  1. **Faithfulness**: Atomic statement decomposition + context NLI verification (`Faithfulness`).
  2. **Answer Relevancy**: Reverse-question generation + cosine similarity against the original user query (`AnswerRelevancy`).
  3. **Context Precision**: Ground-truth ranked usefulness (`ContextPrecisionWithReference` when a reference answer exists; `ContextPrecisionWithoutReference` for ad-hoc UI runs).
- **Offline CI Judge (`DeterministicRagasJudgeLLM`)**: Implements `LLMProvider` and returns schema-valid JSON for all 4 internal RAGAS judge prompts (statement splitting, NLI verdicting, reverse-question synthesis, and context usefulness) using factual numeric/entity verification so CI (`scripts/run_ragas_evaluation.py --judge deterministic --embeddings deterministic`) verifies the full RAGAS execution path with zero network dependency.
- **Verified v2 Benchmark (`EVALUATION_REPORT_V2.md`)**: Across the 6-sample multi-format corpus (PDF tables/notes, DOCX charter tables, multi-sheet XLSX income/balance sheets, CSV ledger) using `gemini / gemini-3.5-flash-lite` + `intfloat/multilingual-e5-small`: **Faithfulness `1.0000`**, **Answer Relevancy `0.8850`**, **Context Precision `0.9167`**, **Composite `0.9339`** (`6/6` pass rate at `>= 0.75` threshold).

---

## 9. Security Threat Model & Defensive Controls

| Threat Vector | Attack Surface | Mitigation & Enforcing Module |
|---|---|---|
| **Localhost Cross-Origin / DNS Rebinding** | Malicious browser tab targeting `127.0.0.1:<port>` | `LoopbackGuardMiddleware` (`security/local_api.py`) enforces loopback client IP + strict `Host` header validation (`is_valid_loopback_host_header`), strict `DESKTOP_CORS_ORIGINS`, and fail-closed `IPCTokenAuthMiddleware` (`hmac.compare_digest` on `X-Quantiva-Token`). |
| **Ephemeral Port Hijack (TOCTOU)** | Local process grabbing port between Tauri allocation and Uvicorn bind | `BackendManager::start()` (`backend_manager.rs`) verifies token ownership via authenticated `GET /api/v1/system/info`; `401` aborts and retries on a new port. |
| **Untrusted Agent Python RCE / Escape** | Prompt-injected or LLM-generated code calling `os`, `ctypes`, `gi_frame`, `str.format`, `df.to_csv`, fork bombs, OOM | Dual AST policy (`_sandbox_worker.py`), `python -I` scrubbed env, read-only scratch `open()`, Win32 Job Objects (`KILL_ON_JOB_CLOSE`, `ACTIVE_PROCESS`, `PROCESS_MEMORY=512MiB`) / POSIX `RLIMIT_AS` + `RLIMIT_CPU`, 15s wall-clock kill (`sandbox.py`). |
| **Archive Zip-Slip, Symlinks & Zip Bombs** | Malicious `.docx`/`.xlsx`, portable `.qkb.zip` KB imports, workspace backup restores | `validate_office_zip_archive()` (`extractor.py`) and `safe_extract_zip()` (`storage/zip_security.py`): blocks `..`, drive letters, NUL bytes, symlinks (`S_ISLNK`), case-folded duplicate smuggling, encrypted members; enforces 64 KiB streaming reads, per-entry (256 MiB) / total (1 GiB) caps, and `100:1` live compression ratio cap. |
| **API Key Exfiltration** | Plaintext DB leaks, log scraping, backup sharing | `CredentialManager` (`security/credentials.py`) stores keys in OS `keyring` (Windows Credential Manager) or DPAPI-wrapped Fernet `.creds_store.enc` (`0600`). Refuses to overwrite existing `.creds_key.bin` on transient DPAPI errors (`CredentialStorageError`). Only `has_api_key` boolean + `credential_key_id` live in SQLite. |
| **Outbound SSRF via Custom Provider URLs** | User/config pointing OpenAI-compatible or reranker `base_url` to cloud metadata (`169.254.169.254`, `metadata.google.internal`) | `validate_provider_base_url()` (`security/url_validation.py`) blocks non-HTTP(S) schemes, embedded credentials, link-local/metadata hosts, decimal/hex/IPv6-mapped obfuscated IPs, multicast/unspecified IPs, and loopback unless explicitly opted in for local runtimes. |
| **Citation Hallucination & Indirect Prompt Injection** | Fabricated `[n]` markers or unsupported claims | `CitationValidator` (`agents/citations.py`) detects phantom indices and unsupported claims via lexical + verbatim quote verification; `RAGAS Faithfulness` audits end-to-end NLI grounding. |

---

## 10. Engineering Trade-Offs & Scaling Evolution (10M+ Chunks)

### Key Local-First Trade-Offs

| Architectural Choice | Benefit in Desktop Context | Known Limitation |
|---|---|---|
| **SQLite WAL + FTS5** over PostgreSQL + Elasticsearch | Zero-install single file, atomic backup/restore, trigger-synced BM25, sub-10ms queries up to ~500K chunks | Single-writer serialization; FTS5 inverted index bloat and `LEFT JOIN` cost degrade beyond ~1–2M chunks |
| **Embedded Qdrant (`LocalVectorStore`)** over remote cluster | Zero containers/ports, instant local persistence, identical API to server Qdrant | In-process brute-force/Python storage overhead (`qdrant-client` local mode lacks Rust SIMD/HNSW multi-threaded engine), serialized by `_async_lock`, RAM-bound |
| **Weighted RRF (`k=60`)** over learned neural fusion | Zero training data required, score-scale invariant across cosine & BM25, predictable tuning | Cannot learn query-type adaptive weighting (e.g., exact SKU lookup vs broad conceptual query) without a query router |
| **AST + Win32 Job Object / `rlimit`** over Docker/Firecracker sandbox | Zero virtualization/hypervisor requirement on consumer Windows laptops, ~150ms cold spawn | Shares host kernel; depends on defense-in-depth AST/builtin hardening plus OS memory/process/timeout bounds rather than full kernel/network namespace virtualization |
| **Lazy ML Model Loading** (`SentenceTransformers`, `CrossEncoder`) | Backend boots and passes health checks in ~1–3s without blocking on PyTorch import | Cold-start latency spike (~2–4s) on the very first embedding or reranking query after launch |

### Embedded Bottlenecks & Migration Path to 10M+ Chunks

Quantiva's interface boundaries (`VectorStoreRepository`, `SparseIndexRepository`, `EmbeddingProvider`, `RerankerProvider`, `LocalJobManager`) were deliberately designed so scaling from a single-user desktop workspace (`<100K` chunks) to a multi-tenant 10M+ chunk enterprise deployment requires swapping infrastructure adapters rather than rewriting ingestion, retrieval, or agent orchestration:

1. **Vector Tier (`LocalVectorStore` -> Distributed Qdrant Cluster)**:
   - *Bottleneck*: Embedded `qdrant-client(path=...)` stores vectors in local SQLite/numpy structures and serializes calls through `LocalVectorStore._async_lock`. At 10M × 384d float32 vectors (~15.4 GB raw vectors, ~25–30 GB with HNSW graph), single-process embedded mode exhausts desktop RAM and latency climbs into seconds.
   - *Evolution*: Flip `QDRANT_MODE=remote` against a sharded Rust Qdrant cluster using **gRPC**, **on-disk HNSW (`mmap`)**, **scalar (`int8`, 4x RAM reduction) or binary quantization with oversampling + rescore**, and tenant-keyed **payload indexes** (`knowledge_base_id`, `document_id`, `tenant_id`) to avoid per-KB collection sprawl (moving from `kb_{id}` collections to shared multi-tenant collections partitioned by `embedding_model_id + dimensions` with payload filtering and Qdrant tenant sharding).
2. **Sparse & Relational Tier (`SQLite WAL + FTS5` -> PostgreSQL + OpenSearch / Qdrant Sparse)**:
   - *Bottleneck*: SQLite serializes writes globally via `BEGIN IMMEDIATE`; concurrent multi-tenant ingestion workers stall on WAL checkpoints, and FTS5 `MATCH ... LEFT JOIN document_chunks` degrades at 10M+ rows.
   - *Evolution*: Move relational metadata to partitioned **PostgreSQL** (`asyncpg` + connection pooling via PgBouncer). Replace `SQLiteSparseIndex` with either **OpenSearch/Elasticsearch** (sharded BM25 with custom analyzers and ACL filters) or **Qdrant native sparse vectors (BM25 / SPLADE)** so hybrid dense+sparse retrieval executes in a single distributed RPC.
3. **Ingestion & Inference Compute (`LocalJobManager` + In-Process Torch -> Distributed Workers & Model Serving)**:
   - *Bottleneck*: Two in-process asyncio workers sharing the FastAPI process CPU/RAM cannot absorb bulk ingestion spikes, and `LocalCrossEncoderReranker._predict_lock` serializes reranking on one host.
   - *Evolution*: Offload `IngestionPipeline` and `KnowledgeBaseReindexJobHandler` to durable worker queues (Temporal or Redis/NATS + Celery workers) reading/writing documents from object storage (S3/GCS), and point `EmbeddingProvider` and `RerankerProvider` at horizontally scaled GPU inference endpoints (**Hugging Face TEI / vLLM / Triton**) behind batching gateways.
4. **Sandbox Tier (`LocalPythonSandbox` -> MicroVM / gVisor Pool)**:
   - *Bottleneck*: Host-kernel subprocesses are safe for single-user local analytics but insufficient for hostile multi-tenant SaaS workloads.
   - *Evolution*: Retain `LocalPythonSandbox`'s AST pre-filter as a fast fail layer, while routing execution (and the MCP server) into pre-warmed **Firecracker microVMs** or **gVisor/Kata containers** with network namespaces disabled (`--network=none`), read-only rootfs, and strict cgroups v2 CPU/RAM/PID quotas.
5. **Caching, Streaming & Observability**:
   - Replace `LocalCache` (`cache.db`) with Redis for distributed semantic/embedding caching keyed by `(tenant_id, kb_id, index_version, query_hash)`, keep `scroll_vectors`-based full exports streamed directly to object storage (never buffered in memory), and export existing Prometheus (`PrometheusMiddleware`) and OpenTelemetry traces across gateway, retrieval, reranker, and LLM stages.
