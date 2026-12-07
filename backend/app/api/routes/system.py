"""
backend/app/api/routes/system.py
────────────────────────────────────────────────────────────────────────────────
FastAPI routes for System Health and Hardware Inspection (Prompt P4.3).
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import closing
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.routes.dependencies import require_desktop_token, verify_desktop_token
from app.config import settings
from app.core.application_context import get_application_context
from app.core.hardware import HardwareInspector
import app.storage.database as db_mod
from app.storage.database import sqlite_database_path
from app.storage.models import ApplicationProfile

logger = logging.getLogger(__name__)

router = APIRouter()

_shutdown_lock = threading.Lock()
_server_ref: Any | None = None
_shutdown_callback: Callable[[], None] | None = None


def register_server(server: Any) -> None:
    """Register the active Uvicorn server instance for graceful shutdown."""
    global _server_ref
    with _shutdown_lock:
        _server_ref = server


def register_shutdown_callback(callback: Callable[[], None] | None) -> None:
    """Register an optional shutdown callback invoked on graceful exit."""
    global _shutdown_callback
    with _shutdown_lock:
        _shutdown_callback = callback


def request_graceful_shutdown() -> bool:
    """Signal the registered Uvicorn server or callback to exit cleanly."""
    with _shutdown_lock:
        server = _server_ref
        callback = _shutdown_callback

    signalled = False
    if server is not None:
        server.should_exit = True
        signalled = True
    if callback is not None:
        callback()
        signalled = True
    return signalled


# ── Pydantic Request & Response Schemas ────────────────────────────────────────

class SystemHealthResponse(BaseModel):
    status: str
    app_version: str
    startup_status: str
    sqlite_status: str
    vector_store_status: str


class SystemInfoResponse(SystemHealthResponse):
    data_directory: str
    database_path: str


class GPUInfoResponse(BaseModel):
    name: str
    vram_total_mb: int
    vram_total_gb: float
    vram_free_mb: int | None = None


class HardwareProfileResponse(BaseModel):
    cpu_model: str
    physical_cores: int
    logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpus: list[GPUInfoResponse] = Field(default_factory=list)
    detection_errors: list[str] = Field(default_factory=list)


class ModelTierRecommendationResponse(BaseModel):
    tier: str
    description: str
    llm_models: list[str] = Field(default_factory=list)
    embedding_models: list[str] = Field(default_factory=list)
    reranker_models: list[str] = Field(default_factory=list)
    rationale: str


class SystemHardwareResponse(BaseModel):
    hardware: HardwareProfileResponse
    recommendation: ModelTierRecommendationResponse


_VALID_MODES: frozenset[str] = frozenset({"fully_local", "hybrid", "cloud"})


class SystemModeResponse(BaseModel):
    operating_mode: Literal["fully_local", "hybrid", "cloud"] = "fully_local"
    onboarding_completed: bool = False


class SystemModeUpdate(BaseModel):
    operating_mode: Literal["fully_local", "hybrid", "cloud"]
    onboarding_completed: bool | None = None


# ── System Helpers ────────────────────────────────────────────────────────────

def _collect_subsystem_status() -> tuple[str, str, str, str, Path]:
    """Probe local SQLite and vector store status without exposing paths on errors."""
    db_path = sqlite_database_path()
    sqlite_status = "unknown"
    try:
        if db_path.is_file():
            with closing(sqlite3.connect(str(db_path), timeout=3.0)) as conn:
                conn.execute("PRAGMA busy_timeout=3000;")
                conn.execute("SELECT 1;").fetchone()
            sqlite_status = "connected"
        else:
            sqlite_status = "not_initialized"
    except Exception as exc:  # noqa: BLE001
        logger.warning("SQLite health check failed: %s", exc)
        sqlite_status = "error"

    app_ctx = get_application_context()
    vector_client = app_ctx.get_vector_client()
    vector_status = "connected" if vector_client is not None else "ready"

    overall_status = (
        "ok" if sqlite_status in ("connected", "not_initialized") else "degraded"
    )
    startup_status = "ready" if overall_status == "ok" else "degraded"
    return overall_status, startup_status, sqlite_status, vector_status, db_path


# ── System Endpoints ──────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=SystemHealthResponse,
    summary="Desktop Backend Process & Subsystem Health Check",
)
def get_system_health() -> SystemHealthResponse:
    """Check desktop subsystem health without disclosing filesystem paths.

    EXEMPT from X-Quantiva-Token header per AGENTS.md Rule 6.
    """
    overall_status, startup_status, sqlite_status, vector_status, _ = (
        _collect_subsystem_status()
    )
    return SystemHealthResponse(
        status=overall_status,
        app_version=settings.APP_VERSION,
        startup_status=startup_status,
        sqlite_status=sqlite_status,
        vector_store_status=vector_status,
    )


@router.get(
    "/info",
    response_model=SystemInfoResponse,
    dependencies=[Depends(require_desktop_token)],
    summary="Authenticated Desktop Runtime & Storage Path Info",
)
def get_system_info() -> SystemInfoResponse:
    """Return subsystem health along with sensitive local filesystem paths."""
    overall_status, startup_status, sqlite_status, vector_status, db_path = (
        _collect_subsystem_status()
    )
    return SystemInfoResponse(
        status=overall_status,
        app_version=settings.APP_VERSION,
        startup_status=startup_status,
        sqlite_status=sqlite_status,
        vector_store_status=vector_status,
        data_directory=str(settings.QUANTIVA_DATA_DIR),
        database_path=str(db_path),
    )


@router.get(
    "/hardware",
    response_model=SystemHardwareResponse,
    dependencies=[Depends(verify_desktop_token)],
    summary="Local Hardware Profile & Recommended Model Tier",
)
def get_system_hardware() -> SystemHardwareResponse:
    """Inspect local CPU, RAM, disk, GPU/VRAM, and recommend model tiers."""
    inspector = HardwareInspector(data_dir=settings.QUANTIVA_DATA_DIR)
    report = inspector.full_report()

    hw = report["hardware"]
    rec = report["recommendation"]

    gpu_list = [
        GPUInfoResponse(
            name=g["name"],
            vram_total_mb=g["vram_total_mb"],
            vram_total_gb=g["vram_total_gb"],
            vram_free_mb=g.get("vram_free_mb"),
        )
        for g in hw.get("gpus", [])
    ]

    hw_resp = HardwareProfileResponse(
        cpu_model=hw["cpu_model"],
        physical_cores=hw["physical_cores"],
        logical_cores=hw["logical_cores"],
        ram_total_gb=hw["ram_total_gb"],
        ram_available_gb=hw["ram_available_gb"],
        disk_free_gb=hw["disk_free_gb"],
        gpus=gpu_list,
        detection_errors=hw.get("detection_errors", []),
    )

    rec_resp = ModelTierRecommendationResponse(
        tier=rec["tier"],
        description=rec["description"],
        llm_models=rec.get("llm_models", []),
        embedding_models=rec.get("embedding_models", []),
        reranker_models=rec.get("reranker_models", []),
        rationale=rec["rationale"],
    )

    return SystemHardwareResponse(
        hardware=hw_resp,
        recommendation=rec_resp,
    )


@router.get(
    "/mode",
    response_model=SystemModeResponse,
    dependencies=[Depends(verify_desktop_token)],
    summary="Get Persisted Desktop Operating Mode",
)
def get_system_mode() -> SystemModeResponse:
    """Return the persisted operating mode and onboarding completion state."""
    with db_mod.SessionLocal() as session:
        profile = session.scalar(
            select(ApplicationProfile).order_by(ApplicationProfile.created_at.asc())
        )
        prefs = dict(profile.workspace_preferences_json or {}) if profile is not None else {}

    raw_mode = str(prefs.get("operating_mode") or "fully_local")
    operating_mode: Literal["fully_local", "hybrid", "cloud"] = (
        raw_mode if raw_mode in _VALID_MODES else "fully_local"  # type: ignore[assignment]
    )
    return SystemModeResponse(
        operating_mode=operating_mode,
        onboarding_completed=bool(prefs.get("onboarding_completed", False)),
    )


@router.put(
    "/mode",
    response_model=SystemModeResponse,
    dependencies=[Depends(verify_desktop_token)],
    summary="Persist Desktop Operating Mode",
)
def update_system_mode(payload: SystemModeUpdate) -> SystemModeResponse:
    """Persist the operating mode and optional onboarding flag in ApplicationProfile."""
    with db_mod.write_session_scope(db_mod.SessionLocal) as session:
        profile = session.scalar(
            select(ApplicationProfile).order_by(ApplicationProfile.created_at.asc())
        )
        if profile is None:
            profile = ApplicationProfile(workspace_preferences_json={})
            session.add(profile)
            session.flush()

        prefs = dict(profile.workspace_preferences_json or {})
        prefs["operating_mode"] = payload.operating_mode
        if payload.onboarding_completed is not None:
            prefs["onboarding_completed"] = bool(payload.onboarding_completed)
        profile.workspace_preferences_json = prefs
        session.flush()
        saved_prefs = dict(profile.workspace_preferences_json or {})

    return SystemModeResponse(
        operating_mode=payload.operating_mode,
        onboarding_completed=bool(saved_prefs.get("onboarding_completed", False)),
    )


@router.post(
    "/shutdown",
    dependencies=[Depends(verify_desktop_token)],
    summary="Desktop Backend Graceful Shutdown",
)
async def shutdown_system() -> dict[str, str]:
    """Gracefully stop the backend process, flushing SQLite and vector stores."""
    loop = asyncio.get_running_loop()

    def _trigger_shutdown() -> None:
        if not request_graceful_shutdown():
            logger.warning(
                "Graceful shutdown requested, but no active server reference is registered."
            )

    loop.call_later(0.15, _trigger_shutdown)
    return {"status": "shutting_down"}


__all__ = [
    "register_server",
    "register_shutdown_callback",
    "request_graceful_shutdown",
    "router",
]
