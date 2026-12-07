"""Workspace backup, restore, and storage location migration for Quantiva.

Provides:
1. Hot consistent SQLite WAL backups using Python's native sqlite3.backup() API.
2. Compressed timestamped archives packaging database, documents, vectors, and manifest.
3. Safe restore with tamper detection, checksum validation, and safety snapshots.
4. Storage location migration with disk space verification and bootstrap.json updates.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any
import uuid
import zipfile

from app.config import (
    LocalDataPaths,
    bootstrap_config_path,
    ensure_data_directories,
    settings,
)
from app.storage.zip_security import (
    MAX_ARCHIVE_ENTRY_BYTES,
    MAX_ARCHIVE_TOTAL_BYTES,
    MAX_COMPRESSION_RATIO,
    MAX_METADATA_ENTRY_BYTES,
    RATIO_CHECK_MIN_BYTES,
    atomic_replace_directory,
    read_zip_member_bounded,
    safe_extract_zip,
    safe_resolve_relative,
    stream_hash_zip_member,
    validate_zip_members,
)

logger = logging.getLogger(__name__)

SUPPORTED_SCHEMA_VERSIONS: frozenset[int] = frozenset({1})
CURRENT_SCHEMA_VERSION: int = 1


def _backup_sqlite_database(src_path: Path, dst_path: Path) -> None:
    """Create an atomic, consistent online snapshot of a live SQLite database.

    Uses Python's native sqlite3.Connection.backup() API, ensuring that even if
    WAL mode is active and concurrent readers/writers are executing, a clean and
    consistent standalone database file is produced without file locking corruption.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        try:
            dst_path.unlink()
        except OSError:
            pass

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _restore_sqlite_database(staging_path: Path, live_path: Path) -> None:
    """Restore a database snapshot into live_path using SQLite backup API.

    Overwrites live_path transactionally through SQLite's own engine, safely
    checkpointing and invalidating stale WAL logs without file locking collisions.
    """
    live_path.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(staging_path))
    dst_conn = sqlite3.connect(str(live_path), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _get_database_schema_version(db_path: Path) -> int:
    """Read the highest schema version from schema_versions in quantiva.db."""
    if not db_path.is_file():
        return CURRENT_SCHEMA_VERSION
    try:
        with sqlite3.connect(str(db_path), timeout=5.0) as conn:
            cursor = conn.execute("SELECT MAX(version) FROM schema_versions")
            row = cursor.fetchone()
            if row and row[0] is not None:
                return int(row[0])
    except Exception:
        pass
    return CURRENT_SCHEMA_VERSION


def _compute_sha256(data_or_path: bytes | Path) -> str:
    """Compute SHA-256 hex digest of file or bytes."""
    if isinstance(data_or_path, (bytes, bytearray)):
        return hashlib.sha256(data_or_path).hexdigest()

    hasher = hashlib.sha256()
    with open(data_or_path, "rb") as f:
        while chunk := f.read(64 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class _RuntimeLifecycleState:
    """Captures active runtime services prior to maintenance teardown."""

    job_manager: Any | None = None
    restart_job_manager: bool = False
    restart_vector_store: bool = False
    ctx_was_started: bool = False
    worker_loop: asyncio.AbstractEventLoop | None = None


def _get_job_manager_safe() -> Any | None:
    try:
        from app.jobs.manager import get_local_job_manager

        return get_local_job_manager()
    except Exception:
        return None


def _pause_local_job_manager() -> tuple[Any | None, bool, asyncio.AbstractEventLoop | None]:
    """Gracefully stop active LocalJobManager workers and wait for completion."""
    mgr = _get_job_manager_safe()
    if mgr is None or getattr(mgr, "is_started", False) is not True:
        return mgr, False, None

    raw_loop = getattr(mgr, "loop", None)
    worker_loop: asyncio.AbstractEventLoop | None = (
        raw_loop if isinstance(raw_loop, asyncio.AbstractEventLoop) else None
    )
    if worker_loop is not None and worker_loop.is_running():
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is worker_loop:
            raise RuntimeError(
                "Synchronous workspace maintenance cannot run inside the active event loop "
                "while LocalJobManager is running; await restore_backup_async or "
                "migrate_data_directory_async instead."
            )
        maybe_coro = mgr.stop(timeout_seconds=5.0)
        if inspect.iscoroutine(maybe_coro):
            future = asyncio.run_coroutine_threadsafe(maybe_coro, worker_loop)
            future.result(timeout=10.0)
    else:
        maybe_coro = mgr.stop(timeout_seconds=5.0)
        if inspect.iscoroutine(maybe_coro):
            asyncio.run(maybe_coro)

    logger.info("Stopped active LocalJobManager for maintenance operation.")
    return mgr, True, worker_loop


async def _pause_local_job_manager_async() -> tuple[Any | None, bool, asyncio.AbstractEventLoop | None]:
    """Async teardown: await LocalJobManager.stop cleanly on its owning event loop."""
    mgr = _get_job_manager_safe()
    if mgr is None or getattr(mgr, "is_started", False) is not True:
        return mgr, False, None

    raw_loop = getattr(mgr, "loop", None)
    worker_loop: asyncio.AbstractEventLoop | None = (
        raw_loop if isinstance(raw_loop, asyncio.AbstractEventLoop) else None
    )
    running_loop = asyncio.get_running_loop()
    maybe_coro = mgr.stop(timeout_seconds=5.0)
    if (
        worker_loop is not None
        and worker_loop is not running_loop
        and worker_loop.is_running()
        and inspect.iscoroutine(maybe_coro)
    ):
        future = asyncio.run_coroutine_threadsafe(maybe_coro, worker_loop)
        await asyncio.wrap_future(future)
    else:
        if inspect.isawaitable(maybe_coro):
            await maybe_coro
        worker_loop = running_loop

    logger.info("Stopped active LocalJobManager for async maintenance operation.")
    return mgr, True, worker_loop


def _release_shared_handles_after_job_stop() -> tuple[bool, bool]:
    """Close vector client singleton, dispose SQLite engine, and detach LocalCache."""
    restart_vector = False
    ctx_was_started = False

    try:
        from app.core.application_context import get_application_context

        ctx = get_application_context()
        ctx_was_started = getattr(ctx, "_is_started", False) is True
        if ctx.get_vector_client() is not None:
            restart_vector = True
        ctx.close_vector_client()
    except Exception as exc:
        logger.debug("Error releasing ApplicationContext vector store client: %s", exc)

    try:
        from app.storage.vector_store import VectorStoreManager

        singleton = getattr(VectorStoreManager, "_instance", None)
        if singleton is not None and getattr(singleton, "is_started", False) is True:
            restart_vector = True
            singleton.close()
    except Exception as exc:
        logger.debug("Error closing singleton VectorStoreManager: %s", exc)

    try:
        from app.storage.database import engine

        engine.dispose()
    except Exception as exc:
        logger.debug("Error disposing database engine: %s", exc)

    try:
        from app.storage.local_cache import release_local_cache

        release_local_cache()
    except Exception as exc:
        logger.debug("Error releasing local cache: %s", exc)

    return restart_vector, ctx_was_started


def _close_active_handles() -> _RuntimeLifecycleState:
    """Release active job workers, vector client, SQLite engine, and in-memory cache."""
    mgr, restart_job_manager, worker_loop = _pause_local_job_manager()
    restart_vector, ctx_was_started = _release_shared_handles_after_job_stop()
    return _RuntimeLifecycleState(
        job_manager=mgr,
        restart_job_manager=restart_job_manager,
        restart_vector_store=restart_vector,
        ctx_was_started=ctx_was_started,
        worker_loop=worker_loop,
    )


async def _close_active_handles_async() -> _RuntimeLifecycleState:
    """Async counterpart to :func:`_close_active_handles`."""
    mgr, restart_job_manager, worker_loop = await _pause_local_job_manager_async()
    restart_vector, ctx_was_started = await asyncio.to_thread(
        _release_shared_handles_after_job_stop
    )
    return _RuntimeLifecycleState(
        job_manager=mgr,
        restart_job_manager=restart_job_manager,
        restart_vector_store=restart_vector,
        ctx_was_started=ctx_was_started,
        worker_loop=worker_loop,
    )


def _rebind_and_prepare_runtime(
    target_data_dir: Path | str | None = None,
    state: _RuntimeLifecycleState | None = None,
    *,
    restart_vector_store: bool | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Rebind database engine, initialize schema, refresh ApplicationContext and stores."""
    resolved_dir = Path(target_data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()

    from app.storage.database import initialize_database, rebind_database
    from app.storage.local_cache import release_local_cache
    from app.storage.sparse_store import SQLiteSparseIndex

    new_engine = rebind_database(resolved_dir)
    initialize_database(new_engine)
    release_local_cache()

    try:
        from app.core.knowledge_bases import reset_knowledge_base_service
        from app.core.model_studio import reset_model_studio_service

        reset_knowledge_base_service()
        reset_model_studio_service()
    except Exception as exc:
        logger.debug("Error resetting core service singletons: %s", exc)

    from app.core.application_context import get_application_context, reset_application_context

    reset_application_context()
    ctx = get_application_context()
    ctx.startup()

    fresh_sparse = SQLiteSparseIndex(new_engine)
    ctx.set_sparse_index(fresh_sparse)

    should_start_vector = (
        restart_vector_store
        if restart_vector_store is not None
        else (True if state is None else (state.restart_vector_store or state.ctx_was_started))
    )
    vec_mgr = None
    if should_start_vector:
        from app.storage.vector_store import VectorStoreManager

        vec_mgr = VectorStoreManager(data_dir=resolved_dir)
        vec_mgr.start()
        ctx.set_vector_client(vec_mgr)

    mgr = state.job_manager if state is not None else _get_job_manager_safe()
    if mgr is not None:
        mgr.sparse_store = fresh_sparse
        if vec_mgr is not None and getattr(mgr, "vector_store", None) is not None:
            mgr.vector_store.manager = vec_mgr
        for handler in getattr(mgr, "_handlers", {}).values():
            if hasattr(handler, "data_dir"):
                handler.data_dir = resolved_dir
            if hasattr(handler, "sparse_store"):
                handler.sparse_store = fresh_sparse
            if vec_mgr is not None and getattr(handler, "vector_store", None) is not None:
                handler.vector_store.manager = vec_mgr

    return ctx, new_engine, vec_mgr, mgr


def _reinitialize_system(
    target_data_dir: Path | str | None = None,
    state: _RuntimeLifecycleState | None = None,
    *,
    restart_vector_store: bool | None = None,
) -> None:
    """Rebind database, initialize schema, and restart vector store / job workers."""
    try:
        _, _, _, mgr = _rebind_and_prepare_runtime(
            target_data_dir,
            state,
            restart_vector_store=restart_vector_store,
        )
    except Exception as exc:
        logger.warning("Error reinitializing runtime services: %s", exc)
        return

    if state is not None and state.restart_job_manager and mgr is not None:
        worker_loop = state.worker_loop
        maybe_coro = mgr.start()
        if inspect.iscoroutine(maybe_coro):
            if (
                isinstance(worker_loop, asyncio.AbstractEventLoop)
                and worker_loop.is_running()
            ):
                asyncio.run_coroutine_threadsafe(maybe_coro, worker_loop).result(
                    timeout=10.0
                )
            else:
                asyncio.run(maybe_coro)


async def _reinitialize_system_async(
    target_data_dir: Path | str | None = None,
    state: _RuntimeLifecycleState | None = None,
    *,
    restart_vector_store: bool | None = None,
) -> None:
    """Async counterpart to :func:`_reinitialize_system`."""
    try:
        _, _, _, mgr = await asyncio.to_thread(
            _rebind_and_prepare_runtime,
            target_data_dir,
            state,
            restart_vector_store=restart_vector_store,
        )
    except Exception as exc:
        logger.warning("Error reinitializing runtime services: %s", exc)
        return

    if state is not None and state.restart_job_manager and mgr is not None:
        maybe_coro = mgr.start()
        if inspect.isawaitable(maybe_coro):
            await maybe_coro


# ── 1. Hot Backup ─────────────────────────────────────────────────────────────

def _suspend_vector_store_for_snapshot(root: Path) -> bool:
    """Temporarily close an active VectorStoreManager targeting *root* during backup packing."""
    try:
        from app.storage.vector_store import VectorStoreManager

        singleton = getattr(VectorStoreManager, "_instance", None)
        if singleton is not None and getattr(singleton, "is_started", False) is True:
            expected_dir = LocalDataPaths(root).vector_store.resolve()
            if Path(singleton.store_dir).resolve() == expected_dir:
                try:
                    from app.core.application_context import get_application_context

                    get_application_context().close_vector_client()
                except Exception:
                    pass
                singleton.close()
                return True
    except Exception as exc:
        logger.debug("Could not suspend VectorStoreManager for snapshot: %s", exc)
    return False


def _resume_vector_store_after_snapshot(root: Path) -> None:
    """Reopen VectorStoreManager after snapshot packing completes."""
    try:
        from app.core.application_context import get_application_context
        from app.storage.vector_store import VectorStoreManager

        vec_mgr = VectorStoreManager(data_dir=root)
        vec_mgr.start()
        ctx = get_application_context()
        if getattr(ctx, "_is_started", False) is True:
            ctx.set_vector_client(vec_mgr)
    except Exception as exc:
        logger.warning("Failed resuming VectorStoreManager after snapshot: %s", exc)


def create_backup(
    include_models: bool = False,
    data_dir: Path | str | None = None,
    destination_dir: Path | str | None = None,
    prefix: str = "quantiva_backup_",
) -> Path:
    """Create a hot, atomic backup archive of the Quantiva workspace.

    1. Uses sqlite3.Connection.backup() to produce a transactionally consistent
       snapshot of quantiva.db without file locking hazards.
    2. Packages database snapshot, documents/, vector_store/, and manifest.json.
    3. Excludes models/ by default so backups are compact and rapid.
    4. Computes SHA-256 checksums for every member to guarantee tamper resistance.

    Returns the absolute path to the generated .zip archive.
    """
    root = Path(data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()
    paths = LocalDataPaths(root)

    dest = Path(destination_dir or paths.backups).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_name = f"{prefix}{timestamp}.zip"
    final_archive_path = dest / archive_name

    temp_dir = Path(tempfile.mkdtemp(prefix="quantiva_backup_temp_"))
    vector_was_suspended = _suspend_vector_store_for_snapshot(root)
    try:
        files_to_pack: list[tuple[Path, str]] = []

        # 1. Hot snapshot quantiva.db
        if paths.database_file.is_file():
            snapshot_db = temp_dir / "quantiva.db"
            _backup_sqlite_database(paths.database_file, snapshot_db)
            files_to_pack.append((snapshot_db, "database/quantiva.db"))
            schema_version = _get_database_schema_version(snapshot_db)
        else:
            schema_version = CURRENT_SCHEMA_VERSION

        # Snapshot cache.db if present
        cache_db = paths.database_dir / "cache.db"
        if cache_db.is_file():
            snapshot_cache = temp_dir / "cache.db"
            _backup_sqlite_database(cache_db, snapshot_cache)
            files_to_pack.append((snapshot_cache, "database/cache.db"))

        # 2. Package documents/ (original, processed, attachments)
        docs_dir = root / "documents"
        if docs_dir.is_dir():
            for p in sorted(docs_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(root).as_posix()
                    files_to_pack.append((p, rel))

        # 3. Package vector_store/ (skip advisory lock files held by embedded Qdrant)
        if paths.vector_store.is_dir():
            for p in sorted(paths.vector_store.rglob("*")):
                if p.is_file() and p.name != ".lock":
                    rel = p.relative_to(root).as_posix()
                    files_to_pack.append((p, rel))

        # 4. Optional models/
        if include_models:
            models_dir = root / "models"
            if models_dir.is_dir():
                for p in sorted(models_dir.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(root).as_posix()
                        files_to_pack.append((p, rel))

        # 5. Compute SHA-256 for all members
        checksums: dict[str, str] = {}
        total_size = 0
        for src_path, arcname in files_to_pack:
            digest = _compute_sha256(src_path)
            checksums[arcname] = digest
            total_size += src_path.stat().st_size

        # 6. Build manifest.json
        manifest = {
            "app_version": settings.APP_VERSION,
            "schema_version": schema_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files_count": len(files_to_pack),
            "total_size_bytes": total_size,
            "include_models": include_models,
            "sha256_checksums": checksums,
        }

        # 7. Write zip archive atomically
        temp_zip = dest / f".tmp_{uuid.uuid4().hex}.zip"
        with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # Write manifest first
            zf.writestr(
                "manifest.json",
                json.dumps(manifest, indent=2, ensure_ascii=False),
            )
            # Write all payload files
            for src_path, arcname in files_to_pack:
                zf.write(src_path, arcname=arcname)

        os.replace(temp_zip, final_archive_path)
        logger.info(
            "Created workspace backup at '%s' (files: %d, size: %d bytes)",
            final_archive_path,
            len(files_to_pack),
            total_size,
        )
        return final_archive_path
    finally:
        if vector_was_suspended:
            _resume_vector_store_after_snapshot(root)
        shutil.rmtree(temp_dir, ignore_errors=True)


# ── 2. Safe Restore ───────────────────────────────────────────────────────────

def verify_backup_archive(
    archive_path: Path | str,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
) -> dict[str, Any]:
    """Validate archive integrity, manifest, schema version, and SHA-256 checksums.

    Raises:
        FileNotFoundError: If the archive path does not exist.
        ValueError: If archive is corrupted, tampered with, or incompatible.
    """
    archive = Path(archive_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Backup archive not found at: {archive}")

    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Invalid backup archive: '{archive}' is not a valid zip file")

    with zipfile.ZipFile(archive, "r") as zf:
        members = validate_zip_members(
            zf,
            max_entry_bytes=max_entry_bytes,
            max_total_bytes=max_total_bytes,
            max_compression_ratio=max_compression_ratio,
            ratio_check_min_bytes=ratio_check_min_bytes,
        )
        file_members = {
            member.filename: member
            for member in members
            if not member.is_dir()
        }
        if "manifest.json" not in file_members:
            raise ValueError(
                f"Invalid backup archive '{archive.name}': manifest.json is missing"
            )

        try:
            raw_manifest = read_zip_member_bounded(
                zf,
                file_members["manifest.json"],
                max_bytes=min(max_entry_bytes, MAX_METADATA_ENTRY_BYTES),
                max_compression_ratio=max_compression_ratio,
                ratio_check_min_bytes=ratio_check_min_bytes,
            ).decode("utf-8")
            manifest: dict[str, Any] = json.loads(raw_manifest)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Corrupted backup archive '{archive.name}': failed parsing manifest.json"
            ) from exc

        # Check required fields
        if (
            not isinstance(manifest, dict)
            or "schema_version" not in manifest
            or "sha256_checksums" not in manifest
        ):
            raise ValueError(
                f"Corrupted backup manifest in '{archive.name}': missing required fields"
            )

        schema_ver = int(manifest["schema_version"])
        if schema_ver not in SUPPORTED_SCHEMA_VERSIONS and schema_ver > max(SUPPORTED_SCHEMA_VERSIONS):
            raise ValueError(
                f"Incompatible backup schema version: {schema_ver} "
                f"(supported versions: {sorted(SUPPORTED_SCHEMA_VERSIONS)})"
            )

        checksums = manifest["sha256_checksums"]
        if not isinstance(checksums, dict):
            raise ValueError(
                f"Corrupted backup manifest in '{archive.name}': sha256_checksums must be an object"
            )

        # Every non-manifest file in the archive must be authenticated by sha256_checksums
        for arcname in file_members:
            if arcname != "manifest.json" and arcname not in checksums:
                raise ValueError(
                    f"Backup integrity verification failed: unverified extra entry '{arcname}' "
                    f"in '{archive.name}'"
                )

        # Verify all expected checksum entries via streaming 64 KiB hashing
        total_bytes_counter = [0]
        staging_probe = archive.parent
        for arcname, expected_hash in checksums.items():
            safe_resolve_relative(staging_probe, arcname)

            if arcname not in file_members:
                raise ValueError(
                    f"Corrupted backup archive '{archive.name}': expected file '{arcname}' missing"
                )

            actual_hash = stream_hash_zip_member(
                zf,
                file_members[arcname],
                total_bytes_counter=total_bytes_counter,
                max_entry_bytes=max_entry_bytes,
                max_total_bytes=max_total_bytes,
                max_compression_ratio=max_compression_ratio,
                ratio_check_min_bytes=ratio_check_min_bytes,
            )
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Backup integrity verification failed: checksum mismatch for '{arcname}' in '{archive.name}' "
                    f"(expected {expected_hash}, got {actual_hash})"
                )

    return manifest


def _apply_restore_from_archive(
    archive: Path,
    target_data_dir: Path,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
) -> None:
    """Validate, stage, and atomically swap restored workspace files into *target_data_dir*."""
    paths = LocalDataPaths(target_data_dir)
    staging_dir = target_data_dir / f".restore_staging_{uuid.uuid4().hex}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(archive, "r") as zf:
            safe_extract_zip(
                zf,
                staging_dir,
                exclude={"manifest.json"},
                max_entry_bytes=max_entry_bytes,
                max_total_bytes=max_total_bytes,
                max_compression_ratio=max_compression_ratio,
                ratio_check_min_bytes=ratio_check_min_bytes,
            )

        staging_db = staging_dir / "database" / "quantiva.db"
        if staging_db.is_file():
            with sqlite3.connect(str(staging_db), timeout=5.0) as conn:
                conn.execute("SELECT 1;").fetchone()
            paths.database_dir.mkdir(parents=True, exist_ok=True)
            _restore_sqlite_database(staging_db, paths.database_file)

        staging_cache = staging_dir / "database" / "cache.db"
        if staging_cache.is_file():
            with sqlite3.connect(str(staging_cache), timeout=5.0) as conn:
                conn.execute("SELECT 1;").fetchone()
            paths.database_dir.mkdir(parents=True, exist_ok=True)
            _restore_sqlite_database(staging_cache, paths.database_dir / "cache.db")

        staging_docs = staging_dir / "documents"
        if staging_docs.is_dir():
            atomic_replace_directory(staging_docs, target_data_dir / "documents")

        staging_vectors = staging_dir / "vector_store"
        if staging_vectors.is_dir():
            atomic_replace_directory(staging_vectors, paths.vector_store)

        staging_models = staging_dir / "models"
        if staging_models.is_dir():
            atomic_replace_directory(staging_models, target_data_dir / "models")
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _create_safety_snapshot_if_requested(
    target_data_dir: Path,
    create_safety_snapshot: bool,
) -> None:
    paths = LocalDataPaths(target_data_dir)
    if create_safety_snapshot and paths.database_file.is_file():
        try:
            safety_dir = paths.backups / "safety_snapshots"
            safety_dir.mkdir(parents=True, exist_ok=True)
            safety_backup = create_backup(
                include_models=False,
                data_dir=target_data_dir,
                destination_dir=safety_dir,
                prefix="pre_restore_safety_",
            )
            logger.info("Created pre-restore safety snapshot: %s", safety_backup)
        except Exception as exc:
            logger.warning("Could not create pre-restore safety snapshot: %s", exc)


async def create_backup_async(
    include_models: bool = False,
    data_dir: Path | str | None = None,
    destination_dir: Path | str | None = None,
    prefix: str = "quantiva_backup_",
) -> Path:
    """Async wrapper cleanly pausing job workers while taking a consistent backup snapshot."""
    mgr, was_started, _worker_loop = await _pause_local_job_manager_async()
    try:
        return await asyncio.to_thread(
            create_backup,
            include_models=include_models,
            data_dir=data_dir,
            destination_dir=destination_dir,
            prefix=prefix,
        )
    finally:
        if was_started and mgr is not None:
            await mgr.start()


def restore_backup(
    archive_path: Path | str,
    data_dir: Path | str | None = None,
    create_safety_snapshot: bool = True,
    engine_to_dispose: Any | None = None,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
) -> Path:
    """Restore workspace from a verified backup archive."""
    archive = Path(archive_path).expanduser().resolve()
    target_data_dir = Path(data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()

    manifest = verify_backup_archive(
        archive,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    )
    logger.info(
        "Verified backup archive '%s' (created: %s, schema: %s)",
        archive.name,
        manifest.get("created_at"),
        manifest.get("schema_version"),
    )

    state = _close_active_handles()
    if engine_to_dispose is not None:
        try:
            engine_to_dispose.dispose()
        except Exception:
            pass

    _create_safety_snapshot_if_requested(target_data_dir, create_safety_snapshot)
    _apply_restore_from_archive(
        archive,
        target_data_dir,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    )
    _reinitialize_system(target_data_dir, state)

    logger.info("Successfully restored workspace from '%s'", archive.name)
    return archive


async def restore_backup_async(
    archive_path: Path | str,
    data_dir: Path | str | None = None,
    create_safety_snapshot: bool = True,
    engine_to_dispose: Any | None = None,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
) -> Path:
    """Async workspace restoration ensuring job workers await shutdown before file swaps."""
    archive = Path(archive_path).expanduser().resolve()
    target_data_dir = Path(data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()

    manifest = await asyncio.to_thread(
        verify_backup_archive,
        archive,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    )
    logger.info(
        "Verified backup archive '%s' (created: %s, schema: %s)",
        archive.name,
        manifest.get("created_at"),
        manifest.get("schema_version"),
    )

    state = await _close_active_handles_async()
    if engine_to_dispose is not None:
        try:
            engine_to_dispose.dispose()
        except Exception:
            pass

    await asyncio.to_thread(
        _create_safety_snapshot_if_requested,
        target_data_dir,
        create_safety_snapshot,
    )
    await asyncio.to_thread(
        _apply_restore_from_archive,
        archive,
        target_data_dir,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    )
    await _reinitialize_system_async(target_data_dir, state)

    logger.info("Successfully restored workspace from '%s'", archive.name)
    return archive


# ── 3. Storage Location Migration ─────────────────────────────────────────────

def _validate_migration_disk_space(
    current_dir: Path,
    new_dir: Path,
    verify_space: bool,
) -> None:
    total_bytes = 0
    if current_dir.is_dir():
        for p in current_dir.rglob("*"):
            if p.is_file():
                try:
                    total_bytes += p.stat().st_size
                except OSError:
                    pass

    if not verify_space:
        return

    probe = new_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_space = shutil.disk_usage(str(probe)).free
        required_space = int(total_bytes * 1.1)
        if free_space < required_space:
            raise OSError(
                f"Insufficient free disk space on '{new_dir}': "
                f"required {required_space} bytes, available {free_space} bytes"
            )
    except (AttributeError, OSError) as exc:
        if isinstance(exc, OSError) and "Insufficient" in str(exc):
            raise
        logger.debug("Disk usage check skipped: %s", exc)


def _execute_directory_migration_copy(
    current_dir: Path,
    new_dir: Path,
    bootstrap_path: Path | str | None,
) -> None:
    current_paths = LocalDataPaths(current_dir)
    new_paths = ensure_data_directories(new_dir)

    if current_paths.database_file.is_file():
        _backup_sqlite_database(current_paths.database_file, new_paths.database_file)

    current_cache = current_paths.database_dir / "cache.db"
    if current_cache.is_file():
        _backup_sqlite_database(current_cache, new_paths.database_dir / "cache.db")

    for sub in ("documents", "vector_store", "models", "backups"):
        src_sub = current_dir / sub
        dst_sub = new_dir / sub
        if src_sub.is_dir():
            atomic_replace_directory(src_sub, dst_sub)

    probe_file = new_dir / f".quantiva_probe_{uuid.uuid4().hex}"
    try:
        probe_file.write_text("ok", encoding="utf-8")
        assert probe_file.read_text(encoding="utf-8") == "ok"
        probe_file.unlink()
    except Exception as exc:
        raise OSError(f"Read/write verification failed on target directory '{new_dir}'") from exc

    if new_paths.database_file.is_file():
        with sqlite3.connect(str(new_paths.database_file), timeout=5.0) as conn:
            conn.execute("SELECT 1;").fetchone()

    boot_file = Path(bootstrap_path or bootstrap_config_path()).expanduser().resolve()
    boot_file.parent.mkdir(parents=True, exist_ok=True)
    temp_boot = boot_file.parent / f".tmp_{uuid.uuid4().hex}.json"
    temp_boot.write_text(
        json.dumps({"data_dir": str(new_dir)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temp_boot, boot_file)

    try:
        object.__setattr__(settings, "QUANTIVA_DATA_DIR", new_dir)
    except Exception:
        pass


def migrate_data_directory(
    new_path: Path | str,
    current_data_dir: Path | str | None = None,
    bootstrap_path: Path | str | None = None,
    verify_space: bool = True,
) -> Path:
    """Migrate Quantiva workspace to a new storage location."""
    new_dir = Path(new_path).expanduser().resolve()
    current_dir = Path(current_data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()

    if new_dir == current_dir:
        return current_dir

    _validate_migration_disk_space(current_dir, new_dir, verify_space)
    state = _close_active_handles()
    _execute_directory_migration_copy(current_dir, new_dir, bootstrap_path)
    _reinitialize_system(new_dir, state)

    logger.info("Successfully migrated data directory from '%s' to '%s'", current_dir, new_dir)
    return new_dir


async def migrate_data_directory_async(
    new_path: Path | str,
    current_data_dir: Path | str | None = None,
    bootstrap_path: Path | str | None = None,
    verify_space: bool = True,
) -> Path:
    """Async workspace migration awaiting LocalJobManager shutdown before copying files."""
    new_dir = Path(new_path).expanduser().resolve()
    current_dir = Path(current_data_dir or settings.QUANTIVA_DATA_DIR).expanduser().resolve()

    if new_dir == current_dir:
        return current_dir

    await asyncio.to_thread(_validate_migration_disk_space, current_dir, new_dir, verify_space)
    state = await _close_active_handles_async()
    await asyncio.to_thread(_execute_directory_migration_copy, current_dir, new_dir, bootstrap_path)
    await _reinitialize_system_async(new_dir, state)

    logger.info("Successfully migrated data directory from '%s' to '%s'", current_dir, new_dir)
    return new_dir


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "create_backup",
    "create_backup_async",
    "migrate_data_directory",
    "migrate_data_directory_async",
    "restore_backup",
    "restore_backup_async",
    "verify_backup_archive",
]
