"""
backend/app/main.py
────────────────────────────────────────────────────────────────────────────────
FastAPI application entry point for Quantiva.

Wires together:
  • CORS middleware
  • Prometheus instrumentation middleware  (records every HTTP request)
  • All API v1 routers
  • /metrics endpoint (Prometheus scrape)
  • /health endpoint (deep service health check)
  • Lifespan hooks for clean startup/shutdown
"""

from contextlib import asynccontextmanager
import asyncio
import logging
import sys
from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import settings
from app.api.v1.metrics_endpoint import router as metrics_router
from app.api.routes.models import router as models_router
from app.api.routes.settings import router as settings_router
from app.api.routes.system import router as system_router
from app.api.routes.knowledge_bases import router as desktop_kb_router
from app.api.routes.documents import router as desktop_documents_router
from app.api.routes.chat import router as desktop_chat_router
from app.api.routes.evaluation import router as desktop_evaluation_router
from app.core.middleware import PrometheusMiddleware, SecurityHeadersMiddleware
from app.core.application_context import get_application_context
from app.core.model_studio import get_model_studio_service
from app.jobs.indexing import KnowledgeBaseReindexJobHandler
from app.jobs.ingestion import DocumentIngestionJobHandler
from app.jobs.manager import (
    LocalJobManager,
    configure_default_job_manager,
    get_local_job_manager,
)
from app.providers.registry import EmbeddingConfiguration as ProviderEmbeddingConfiguration
from app.security.credentials import get_credential_manager
from app.security.local_api import (
    DESKTOP_CORS_ORIGINS,
    configure_desktop_security,
    configure_web_security,
    require_ipc_token_at_startup,
    resolve_ipc_token,
)
from app.storage.database import (
    SessionLocal as LocalSessionLocal,
    engine as local_database_engine,
    initialize_database as initialize_local_database,
)
from app.storage.models import (
    EmbeddingConfiguration as StoredEmbeddingConfiguration,
    KnowledgeBase as StoredKnowledgeBase,
)
from app.storage.sparse_store import SQLiteSparseIndex
from app.storage.vector_store import LocalVectorStore, VectorStoreManager

logger = logging.getLogger(__name__)


# ── API router ────────────────────────────────────────────────────────────────

api_v1_router = APIRouter(prefix="/api/v1")

# Desktop routers MUST be registered before legacy SaaS v1 routers so desktop
# routes (e.g., GET /api/v1/documents/{doc_id}) always take precedence.
api_v1_router.include_router(desktop_documents_router)
api_v1_router.include_router(desktop_kb_router)
api_v1_router.include_router(desktop_chat_router)
api_v1_router.include_router(desktop_evaluation_router)
api_v1_router.include_router(models_router, prefix="/models", tags=["Models"])
api_v1_router.include_router(settings_router, prefix="/settings", tags=["Settings"])
api_v1_router.include_router(system_router, prefix="/system", tags=["System"])

def build_legacy_cloud_router() -> APIRouter:
    """Construct the legacy SaaS v1 APIRouter (prefix=/api/v1) for explicit cloud mode."""
    from app.api.v1.auth import router as auth_router
    from app.api.v1.documents import router as documents_router
    from app.api.v1.chat import router as chat_router
    from app.api.v1.eval import router as eval_router
    from app.api.v1.retrieval import router as retrieval_router
    from app.api.v1.charts import router as charts_router

    cloud_router = APIRouter(prefix="/api/v1")
    cloud_router.include_router(auth_router, tags=["auth"])
    cloud_router.include_router(documents_router, tags=["documents"])
    cloud_router.include_router(chat_router, tags=["chat"])
    cloud_router.include_router(eval_router, tags=["eval"])
    cloud_router.include_router(retrieval_router)
    cloud_router.include_router(charts_router)
    return cloud_router


# Mount legacy SaaS v1 routes ONLY when QUANTIVA_SERVER_MODE=cloud is
# explicitly configured (disabled by default in desktop runtime).
_server_mode = str(getattr(settings, "QUANTIVA_SERVER_MODE", "desktop") or "desktop").strip().lower()
if _server_mode == "cloud" and not getattr(sys, "frozen", False):
    try:
        api_v1_router.include_router(
            build_legacy_cloud_router(),
            prefix="",
        )
    except ImportError as exc:  # pragma: no cover - optional legacy SaaS packages omitted
        logger.info("Skipping legacy SaaS v1 routers: %s", exc)

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.
    Startup: fail closed without QUANTIVA_IPC_TOKEN (unless insecure dev override),
             then initialize SQLite, embedded Qdrant, and LocalJobManager.
    Shutdown: cleanly stop LocalJobManager, ApplicationContext, VectorStoreManager, and SQLite.
    """
    require_ipc_token_at_startup()

    application_context = get_application_context()
    vector_manager = VectorStoreManager(data_dir=settings.QUANTIVA_DATA_DIR)
    local_job_manager = None
    application_context.startup()
    try:
        initialize_local_database(local_database_engine)
        get_model_studio_service().hydrate_registry()
        vector_manager.start()
        application_context.set_vector_client(vector_manager)
        local_vector_store = LocalVectorStore(vector_manager)
        local_sparse_store = SQLiteSparseIndex(local_database_engine)
        application_context.set_sparse_index(local_sparse_store)

        def provider_from_config(config: StoredEmbeddingConfiguration):
            api_key = None
            if config.has_api_key and config.credential_key_id:
                api_key = get_credential_manager().get_api_key(config.credential_key_id)
            return application_context.provider_registry.get_knowledge_base_embedding_provider(
                ProviderEmbeddingConfiguration(
                    provider=config.provider_type,
                    model=config.model_name,
                    dimensions=config.dimensions,
                    base_url=config.base_url,
                    api_key=api_key,
                    batch_size=config.batch_size,
                )
            )

        def provider_for_knowledge_base(knowledge_base_id: str):
            with LocalSessionLocal() as session:
                knowledge_base = session.get(StoredKnowledgeBase, knowledge_base_id)
                if knowledge_base is None or not knowledge_base.embedding_config_id:
                    raise KeyError(
                        f"Knowledge base has no embedding configuration: {knowledge_base_id}"
                    )
                config = session.get(
                    StoredEmbeddingConfiguration,
                    knowledge_base.embedding_config_id,
                )
                if config is None:
                    raise KeyError(knowledge_base.embedding_config_id)
                session.expunge(config)
            return provider_from_config(config)

        local_job_manager = LocalJobManager(
            LocalSessionLocal,
            worker_count=2,
            vector_store=local_vector_store,
            sparse_store=local_sparse_store,
        )
        ingestion_handler = DocumentIngestionJobHandler(
            LocalSessionLocal,
            embedding_provider_resolver=provider_for_knowledge_base,
            vector_store=local_vector_store,
            sparse_store=local_sparse_store,
            data_dir=settings.QUANTIVA_DATA_DIR,
        )
        reindex_handler = KnowledgeBaseReindexJobHandler(
            LocalSessionLocal,
            embedding_provider_resolver=provider_from_config,
            vector_store=local_vector_store,
        )
        local_job_manager.register_handler(ingestion_handler.JOB_TYPE, ingestion_handler)
        local_job_manager.register_handler(reindex_handler.JOB_TYPE, reindex_handler)
        configure_default_job_manager(local_job_manager)
        await local_job_manager.start()

        app.state.vector_store_manager = vector_manager
        app.state.local_vector_store = local_vector_store
        app.state.local_sparse_store = local_sparse_store
        app.state.local_job_manager = local_job_manager
        yield
    finally:
        if local_job_manager is not None:
            try:
                await local_job_manager.stop(timeout_seconds=5.0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error stopping LocalJobManager during shutdown: %s", exc)
        # ApplicationContext owns the vector manager and invokes its idempotent close.
        try:
            application_context.shutdown()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error shutting down ApplicationContext: %s", exc)
        try:
            vector_manager.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error closing VectorStoreManager during shutdown: %s", exc)
        try:
            local_database_engine.dispose()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error disposing local SQLite engine: %s", exc)
        app.state.local_job_manager = None
        app.state.vector_store_manager = None

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Quantiva AI API",
    description=(
        "Enterprise AI document agent platform.\n\n"
        "Upload PDFs, CSVs, Excel sheets, and Word docs, then ask questions "
        "and get cited, streaming answers powered by a configurable Gemini model with "
        "hybrid RAG (vector + BM25 + reranking)."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────────

# 1. Prometheus — MUST be added before CORS so it sees all requests
app.add_middleware(PrometheusMiddleware)

# 2. CORS — allow desktop Tauri origins in desktop mode, or configured CORS_ORIGINS in web mode
_is_web_mode = _server_mode == "web"
_desktop_mode = (not _is_web_mode) and (resolve_ipc_token() is not None)
_cors_origins = DESKTOP_CORS_ORIGINS if _desktop_mode else settings.CORS_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Runtime auth security — added AFTER CORSMiddleware:
#    Desktop: LoopbackGuard → IPCTokenAuth → CORS → route handler
#    Web demo: IPCTokenAuth → CORS → route handler (Docker bridge & proxy friendly)
if _desktop_mode:
    configure_desktop_security(app)
elif _is_web_mode:
    configure_web_security(app)

# 4. Security headers — outermost so responses from every route are hardened.
app.add_middleware(SecurityHeadersMiddleware)

# ── Routes ────────────────────────────────────────────────────────────────────

app.include_router(api_v1_router)
app.include_router(metrics_router)   # GET /metrics — Prometheus scrape endpoint

# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"], summary="Process liveness")
async def health_check():
    return {"status": "ok", "version": settings.APP_VERSION}


@app.get("/ready", tags=["Health"], summary="Dependency readiness")
async def readiness_check():
    def _check_sqlite_sync() -> None:
        with local_database_engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def _check_vector_store_sync() -> None:
        app_ctx = get_application_context()
        vector_client = app_ctx.get_vector_client() or getattr(
            app.state, "vector_store_manager", None
        )
        if vector_client is None or not getattr(vector_client, "is_started", False):
            raise RuntimeError("VectorStoreManager is not started")
        run_locked = getattr(vector_client, "run_locked", None)
        if callable(run_locked):
            run_locked(lambda client: client.get_collections())

    async def check_sqlite() -> None:
        await asyncio.to_thread(_check_sqlite_sync)

    async def check_vector_store() -> None:
        await asyncio.to_thread(_check_vector_store_sync)

    async def check_job_manager() -> None:
        job_manager = getattr(app.state, "local_job_manager", None)
        if job_manager is None:
            job_manager = get_local_job_manager()
        if not getattr(job_manager, "is_started", False):
            raise RuntimeError("LocalJobManager is not started")

    async def check(operation):
        try:
            await asyncio.wait_for(operation(), timeout=4)
            return "up"
        except Exception:
            return "down"  # Never disclose driver exceptions, paths, or credentials.

    operations = {
        "sqlite": check_sqlite,
        "vector_store": check_vector_store,
        "job_manager": check_job_manager,
    }
    results = await asyncio.gather(*(check(op) for op in operations.values()))
    services = dict(zip(operations, results))
    ready = all(value == "up" for value in results)
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ok" if ready else "degraded", "services": services},
    )
