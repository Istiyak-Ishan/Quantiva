"""Hardened local SQLite engine and session lifecycle for Quantiva."""
from __future__ import annotations

import sqlite3
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Engine, URL, create_engine, event, func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.config import ensure_data_directories, settings
from app.storage.models import Base, Document, DocumentChunk, IndexMetadata, KnowledgeBase

ACTIVE_DOCUMENT_STATUSES: tuple[str, ...] = ("QUEUED", "PROCESSING", "READY")


SQLITE_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL;",
    "PRAGMA synchronous=NORMAL;",
    "PRAGMA busy_timeout=10000;",
    "PRAGMA foreign_keys=ON;",
    "PRAGMA temp_store=MEMORY;",
    "PRAGMA cache_size=-64000;",
    "PRAGMA wal_autocheckpoint=1000;",
)


@event.listens_for(Engine, "connect")
def configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
    """Apply concurrency and integrity PRAGMAs to every SQLite connection."""
    if not isinstance(dbapi_connection, sqlite3.Connection):
        return
    cursor = dbapi_connection.cursor()
    try:
        for statement in SQLITE_PRAGMAS:
            cursor.execute(statement)
    finally:
        cursor.close()


def sqlite_database_path(data_dir: Path | str | None = None) -> Path:
    root = Path(data_dir or settings.QUANTIVA_DATA_DIR)
    return ensure_data_directories(root).database_file


def create_sqlite_engine(
    data_dir: Path | str | None = None,
    *,
    echo: bool = False,
) -> Engine:
    """Create a file-backed SQLite engine rooted in *data_dir*."""
    database_path = sqlite_database_path(data_dir)
    url = URL.create(drivername="sqlite", database=str(database_path))
    return create_engine(
        url,
        echo=echo,
        future=True,
        poolclass=NullPool,
        connect_args={
            "check_same_thread": False,
            "timeout": 10.0,
        },
    )


def create_session_factory(bind: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=bind,
        class_=Session,
        expire_on_commit=False,
        autoflush=False,
        future=True,
    )


def initialize_database(bind: Engine | None = None) -> None:
    """Create all local tables plus the FTS5 sparse index idempotently."""
    target = bind or engine
    Base.metadata.create_all(target)
    # ``create_all`` does not add columns to an existing desktop database.
    # Keep this additive bootstrap migration idempotent for P3.5 upgrades.
    with target.begin() as connection:
        processing_job_columns = {
            row[1]
            for row in connection.exec_driver_sql(
                "PRAGMA table_info(processing_jobs)"
            ).fetchall()
        }
        if "payload_json" not in processing_job_columns:
            connection.exec_driver_sql(
                "ALTER TABLE processing_jobs "
                "ADD COLUMN payload_json JSON NOT NULL DEFAULT '{}'"
            )
        retrieval_columns = {
            row[1]
            for row in connection.exec_driver_sql(
                "PRAGMA table_info(retrieval_configurations)"
            ).fetchall()
        }
        if "reranker_base_url" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN reranker_base_url VARCHAR(512)"
            )
        if "reranker_credential_key_id" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN reranker_credential_key_id VARCHAR(128)"
            )
        if "reranker_has_api_key" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN reranker_has_api_key BOOLEAN NOT NULL DEFAULT 0"
            )
        if "enable_python_sandbox" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN enable_python_sandbox BOOLEAN NOT NULL DEFAULT 1"
            )
        if "enable_data_analyst" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN enable_data_analyst BOOLEAN NOT NULL DEFAULT 1"
            )
        if "citation_strictness" not in retrieval_columns:
            connection.exec_driver_sql(
                "ALTER TABLE retrieval_configurations "
                "ADD COLUMN citation_strictness VARCHAR(32) NOT NULL DEFAULT 'strict'"
            )
    # Local import avoids coupling the ORM model module to the FTS repository
    # while guaranteeing that every initialized database has its virtual table
    # and synchronization triggers before ingestion begins.
    from app.storage.sparse_store import initialize_fts5_schema

    initialize_fts5_schema(target)


# Concise compatibility alias for startup hooks and migration utilities.
init_database = initialize_database


@contextmanager
def session_scope(
    factory: sessionmaker[Session] | None = None,
) -> Generator[Session, None, None]:
    """Transactional session context that rolls back on failure."""
    session = (factory or SessionLocal)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "database is locked" in message or "database table is locked" in message


@contextmanager
def write_session_scope(
    factory: sessionmaker[Session] | None = None,
    *,
    max_retries: int = 5,
    base_delay_seconds: float = 0.05,
) -> Generator[Session, None, None]:
    """Open a write session using BEGIN IMMEDIATE on SQLite to avoid lock-upgrade deadlocks.

    SQLite's default DEFERRED transactions acquire a SHARED lock on the first
    SELECT and fail *immediately* (ignoring busy_timeout) if another writer
    concurrently tries to upgrade SHARED -> RESERVED.  Issuing BEGIN IMMEDIATE
    acquires the RESERVED write lock up front so SQLite honours busy_timeout.
    """
    session = (factory or SessionLocal)()
    try:
        bind = session.get_bind()
        is_sqlite = bind is not None and bind.dialect.name == "sqlite"
        if is_sqlite:
            # Close any implicit transaction and start an IMMEDIATE write transaction
            # with bounded retry for extreme burst contention.
            for attempt in range(max(1, max_retries)):
                try:
                    session.connection().exec_driver_sql("BEGIN IMMEDIATE")
                    break
                except OperationalError as exc:
                    session.rollback()
                    if not _is_sqlite_lock_error(exc) or attempt + 1 >= max_retries:
                        raise
                    time.sleep(base_delay_seconds * (2**attempt))
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a short-lived SQLite session with guaranteed cleanup."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reconcile_knowledge_base_counters(
    session: Session,
    knowledge_base_id: str,
    *,
    update_last_indexed: bool = False,
) -> None:
    """Recompute KB and IndexMetadata counts atomically inside the active session."""
    kb = session.get(KnowledgeBase, knowledge_base_id)
    chunk_count = int(
        session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.knowledge_base_id == knowledge_base_id)
        )
        or 0
    )
    if kb is not None:
        kb.document_count = int(
            session.scalar(
                select(func.count())
                .select_from(Document)
                .where(
                    Document.knowledge_base_id == knowledge_base_id,
                    Document.status.in_(ACTIVE_DOCUMENT_STATUSES),
                )
            )
            or 0
        )
        kb.chunk_count = chunk_count

    index_meta = session.scalar(
        select(IndexMetadata).where(
            IndexMetadata.knowledge_base_id == knowledge_base_id
        )
    )
    if index_meta is not None:
        try:
            sparse_count = int(
                session.execute(
                    text(
                        "SELECT count(*) FROM document_chunks_fts "
                        "WHERE knowledge_base_id = :kb_id"
                    ),
                    {"kb_id": knowledge_base_id},
                ).scalar()
                or 0
            )
        except Exception:  # noqa: BLE001 - FTS table may not exist in bare test fixtures
            sparse_count = chunk_count
        index_meta.vector_count = chunk_count
        index_meta.sparse_count = sparse_count
        if update_last_indexed:
            index_meta.last_indexed_at = datetime.now(timezone.utc)


engine = create_sqlite_engine()
SessionLocal = create_session_factory(engine)


def _resolve_sqlite_file_path(target_path: Path | str | None = None) -> Path:
    """Resolve either a data directory or an explicit SQLite file path."""
    if target_path is None:
        return sqlite_database_path(None)
    resolved = Path(target_path).expanduser().resolve()
    if resolved.suffix.lower() in {".db", ".sqlite", ".sqlite3"} or resolved.is_file():
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved
    return sqlite_database_path(resolved)


def rebind_database(
    new_db_path: Path | str | None = None,
    *,
    echo: bool = False,
) -> Engine:
    """Dispose the active SQLite engine and rebind module engine/SessionLocal."""
    global engine
    database_path = _resolve_sqlite_file_path(new_db_path)
    url = URL.create(drivername="sqlite", database=str(database_path))
    new_engine = create_engine(
        url,
        echo=echo,
        future=True,
        poolclass=NullPool,
        connect_args={
            "check_same_thread": False,
            "timeout": 10.0,
        },
    )
    old_engine = engine
    if old_engine is not None and old_engine is not new_engine:
        old_engine.dispose()
    engine = new_engine
    SessionLocal.configure(bind=new_engine)

    main_module = sys.modules.get("app.main")
    if main_module is not None and isinstance(
        getattr(main_module, "local_database_engine", None),
        Engine,
    ):
        setattr(main_module, "local_database_engine", new_engine)

    return new_engine


__all__ = [
    "ACTIVE_DOCUMENT_STATUSES",
    "Base",
    "SQLITE_PRAGMAS",
    "SessionLocal",
    "configure_sqlite_connection",
    "create_session_factory",
    "create_sqlite_engine",
    "engine",
    "get_db",
    "init_database",
    "initialize_database",
    "rebind_database",
    "reconcile_knowledge_base_counters",
    "session_scope",
    "sqlite_database_path",
    "write_session_scope",
]
