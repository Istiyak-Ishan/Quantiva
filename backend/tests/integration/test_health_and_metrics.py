from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import settings
from app.main import app


async def test_public_liveness_does_not_expose_connection_details(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "services" not in response.json()


async def test_readiness_returns_503_and_redacts_errors(client):
    fake_sqlite_engine = MagicMock()
    fake_sqlite_engine.connect.side_effect = RuntimeError("secret_sqlite_path@C:/private/quantiva.db")
    fake_ctx = MagicMock()
    fake_ctx.get_vector_client.return_value = None
    fake_job_mgr = MagicMock(is_started=False)

    prev_vec = getattr(app.state, "vector_store_manager", None)
    prev_jm = getattr(app.state, "local_job_manager", None)
    app.state.vector_store_manager = None
    app.state.local_job_manager = fake_job_mgr
    try:
        with (
            patch("app.main.local_database_engine", fake_sqlite_engine),
            patch("app.main.get_application_context", return_value=fake_ctx),
        ):
            response = await client.get("/ready")
    finally:
        app.state.vector_store_manager = prev_vec
        app.state.local_job_manager = prev_jm

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "services": {"sqlite": "down", "vector_store": "down", "job_manager": "down"},
    }
    assert "secret" not in response.text
    assert "private" not in response.text


async def test_readiness_up_checks_all_dependencies(client):
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_sqlite_engine = MagicMock()
    fake_sqlite_engine.connect.return_value = fake_conn

    fake_vector_client = MagicMock(is_started=True)
    fake_vector_client.run_locked.return_value = []
    fake_ctx = MagicMock()
    fake_ctx.get_vector_client.return_value = fake_vector_client
    fake_job_mgr = MagicMock(is_started=True)

    prev_vec = getattr(app.state, "vector_store_manager", None)
    prev_jm = getattr(app.state, "local_job_manager", None)
    app.state.vector_store_manager = fake_vector_client
    app.state.local_job_manager = fake_job_mgr
    try:
        with (
            patch("app.main.local_database_engine", fake_sqlite_engine),
            patch("app.main.get_application_context", return_value=fake_ctx),
        ):
            response = await client.get("/ready")
    finally:
        app.state.vector_store_manager = prev_vec
        app.state.local_job_manager = prev_jm

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "services": {"sqlite": "up", "vector_store": "up", "job_manager": "up"},
    }


async def test_lifespan_fails_closed_without_ipc_token(monkeypatch):
    from app.main import lifespan

    monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    with pytest.raises(RuntimeError, match="QUANTIVA_IPC_TOKEN"):
        async with lifespan(app):
            pass


async def test_lifespan_cleanly_starts_and_shuts_down_desktop_components(monkeypatch, tmp_path):
    from app.core.application_context import reset_application_context
    from app.main import lifespan

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "lifespan-test-token")
    monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", tmp_path)
    reset_application_context()

    fake_vec_mgr = MagicMock()
    fake_vec_mgr.start.return_value = MagicMock()
    fake_job_mgr = MagicMock()
    fake_job_mgr.start = AsyncMock()
    fake_job_mgr.stop = AsyncMock()

    with (
        patch("app.main.initialize_local_database") as init_db,
        patch("app.main.VectorStoreManager", return_value=fake_vec_mgr),
        patch("app.main.LocalJobManager", return_value=fake_job_mgr),
        patch("app.main.local_database_engine") as mock_sqlite_engine,
    ):
        async with lifespan(app):
            init_db.assert_called_once_with(mock_sqlite_engine)
            fake_vec_mgr.start.assert_called_once()
            fake_job_mgr.start.assert_awaited_once()

        fake_job_mgr.stop.assert_awaited_once_with(timeout_seconds=5.0)
        fake_vec_mgr.close.assert_called()
        mock_sqlite_engine.dispose.assert_called_once()
    reset_application_context()


async def test_security_headers_are_applied_but_not_to_openapi_assets(client):
    response = await client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert "strict-transport-security" not in response.headers  # development HTTP
    openapi = await client.get("/openapi.json")
    assert "content-security-policy" not in openapi.headers


async def test_metrics_disabled_without_operator_secret(client, monkeypatch):
    monkeypatch.setattr(settings, "METRICS_TOKEN", None)
    assert (await client.get("/metrics")).status_code == 404


async def test_metrics_requires_correct_secret(client, monkeypatch):
    monkeypatch.setattr(settings, "METRICS_TOKEN", "metrics-test-only")
    assert (await client.get("/metrics")).status_code == 401
    assert (await client.get("/metrics", headers={"Authorization": "Bearer wrong"})).status_code == 401
    await client.get("/api/v1/chat/sessions")
    response = await client.get("/metrics", headers={"Authorization": "Bearer metrics-test-only"})
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "http_requests_total" in response.text
    assert "llm_tokens_total" in response.text
