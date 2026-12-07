"""
backend/tests/api/test_models_and_system_routes.py
────────────────────────────────────────────────────────────────────────────────
Integration tests for Model Studio, System Health/Hardware, and Settings Routes.
Prompt P4.3 verification suite.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.api.routes.dependencies import verify_desktop_token
from app.config import settings
from app.core.application_context import get_application_context
from app.core.model_studio import (
    OllamaDetectionResult,
    get_model_studio_service,
    reset_model_studio_service,
)
from app.main import app
from app.providers.interfaces.types import (
    ConnectionTestResult,
    ProviderCapabilities,
)
from app.storage.database import (
    engine as local_db_engine,
    initialize_database as init_local_db,
)

AUTH_HEADER = {"X-Quantiva-Token": "quantiva-test-token"}


@pytest_asyncio.fixture
async def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """AsyncClient wired to the FastAPI application with initialized local database."""
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])
    init_local_db(local_db_engine)
    reset_model_studio_service()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ── System Health & Hardware Tests ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_system_health_no_token_required(api_client: AsyncClient):
    """GET /api/v1/system/health is exempt from X-Quantiva-Token and omits paths."""
    resp = await api_client.get("/api/v1/system/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("ok", "degraded")
    assert "app_version" in data
    assert data["startup_status"] in ("ready", "degraded")
    assert "sqlite_status" in data
    assert "data_directory" not in data
    assert "database_path" not in data


@pytest.mark.asyncio
async def test_system_health_redacts_sqlite_errors(api_client: AsyncClient):
    """GET /api/v1/system/health must not disclose filesystem paths on sqlite errors."""
    with patch("app.api.routes.system.sqlite3.connect", side_effect=RuntimeError("C:\\secret\\quantiva.db locked")):
        resp = await api_client.get("/api/v1/system/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["sqlite_status"] == "error"
    assert "secret" not in resp.text
    assert "quantiva.db" not in resp.text


@pytest.mark.asyncio
async def test_system_info_requires_token_and_exposes_paths(api_client: AsyncClient):
    """GET /api/v1/system/info fails closed without token and exposes paths when authenticated."""
    unauth = await api_client.get("/api/v1/system/info")
    assert unauth.status_code == 401

    wrong = await api_client.get("/api/v1/system/info", headers={"X-Quantiva-Token": "wrong"})
    assert wrong.status_code == 401

    resp = await api_client.get("/api/v1/system/info", headers=AUTH_HEADER)
    assert resp.status_code == 200
    data = resp.json()
    assert "data_directory" in data
    assert "database_path" in data


@pytest.mark.asyncio
async def test_system_shutdown_signals_registered_server(api_client: AsyncClient):
    """POST /api/v1/system/shutdown sets server.should_exit without sending CTRL_C_EVENT."""
    import asyncio
    from types import SimpleNamespace
    from app.api.routes.system import register_server, register_shutdown_callback

    fake_server = SimpleNamespace(should_exit=False)
    register_server(fake_server)
    register_shutdown_callback(None)
    try:
        unauth = await api_client.post("/api/v1/system/shutdown")
        assert unauth.status_code == 401

        resp = await api_client.post("/api/v1/system/shutdown", headers=AUTH_HEADER)
        assert resp.status_code == 200
        assert resp.json()["status"] == "shutting_down"
        await asyncio.sleep(0.25)
        assert fake_server.should_exit is True
    finally:
        register_server(None)


@pytest.mark.asyncio
async def test_system_hardware_requires_token(api_client: AsyncClient):
    """GET /api/v1/system/hardware fails with 401 when missing X-Quantiva-Token."""
    resp = await api_client.get("/api/v1/system/hardware")
    assert resp.status_code == 401
    assert "X-Quantiva-Token" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_system_hardware_with_token(api_client: AsyncClient):
    """GET /api/v1/system/hardware returns hardware profile and tier recommendation."""
    resp = await api_client.get("/api/v1/system/hardware", headers=AUTH_HEADER)
    assert resp.status_code == 200
    data = resp.json()

    assert "hardware" in data
    hw = data["hardware"]
    assert "cpu_model" in hw
    assert "physical_cores" in hw
    assert "logical_cores" in hw
    assert "ram_total_gb" in hw
    assert "disk_free_gb" in hw
    assert isinstance(hw["gpus"], list)

    assert "recommendation" in data
    rec = data["recommendation"]
    assert "tier" in rec
    assert rec["tier"] in ("cloud_api", "ultra_light", "balanced", "powerful")
    assert "rationale" in rec
    assert "description" in rec
    assert isinstance(rec["llm_models"], list)


# ── LLM Configuration Routes Tests ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_llm_routes_require_token(api_client: AsyncClient):
    """LLM endpoints reject requests without X-Quantiva-Token."""
    resp = await api_client.get("/api/v1/models/llm")
    assert resp.status_code == 401

    resp = await api_client.post("/api/v1/models/llm", json={"name": "test"})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_get_llm_configs_seeds_presets(api_client: AsyncClient):
    """GET /api/v1/models/llm returns the seeded out-of-the-box presets."""
    resp = await api_client.get("/api/v1/models/llm", headers=AUTH_HEADER)
    assert resp.status_code == 200
    configs = resp.json()
    assert isinstance(configs, list)
    assert len(configs) >= 2

    names = [c["name"] for c in configs]
    assert "Default Local LLM" in names
    assert "Default Cloud LLM" in names

    local_preset = next(c for c in configs if c["name"] == "Default Local LLM")
    assert local_preset["provider_type"] == "ollama"
    assert local_preset["model_name"] == "qwen2.5:7b"
    assert local_preset["temperature"] == 0.2
    assert local_preset["max_tokens"] == 4096


@pytest.mark.asyncio
async def test_llm_crud_lifecycle(api_client: AsyncClient):
    """POST / PUT / DELETE lifecycle for LLM configurations."""
    # 1. Create
    payload = {
        "name": f"API Test OpenAI {Path.cwd().name}",
        "provider_type": "openai",
        "model_name": "gpt-4o",
        "api_key": "sk-secret-test-key",
        "temperature": 0.3,
        "max_tokens": 2048,
        "is_default": False,
    }
    resp = await api_client.post("/api/v1/models/llm", json=payload, headers=AUTH_HEADER)
    assert resp.status_code == 201
    created = resp.json()
    config_id = created["id"]
    assert created["name"] == payload["name"]
    assert created["has_api_key"] is True
    assert "api_key" not in created  # Never leak plaintext

    # 2. Update
    update_payload = {
        "temperature": 0.8,
        "max_tokens": 8192,
    }
    resp = await api_client.put(f"/api/v1/models/llm/{config_id}", json=update_payload, headers=AUTH_HEADER)
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["temperature"] == 0.8
    assert updated["max_tokens"] == 8192

    # 3. Delete
    resp = await api_client.delete(f"/api/v1/models/llm/{config_id}", headers=AUTH_HEADER)
    assert resp.status_code == 200
    assert resp.json()["status"] == "deleted"

    # 4. Confirm deleted
    resp = await api_client.put(f"/api/v1/models/llm/{config_id}", json=update_payload, headers=AUTH_HEADER)
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_llm_test_connection_endpoint(api_client: AsyncClient):
    """POST /api/v1/models/llm/test executes connection probe."""
    fake_result = ConnectionTestResult(
        success=True,
        latency_ms=42.0,
        provider="ollama",
        model="qwen2.5:7b",
        capabilities=ProviderCapabilities(
            supports_streaming=True,
            supports_function_calling=True,
            supports_structured_output=True,
            supports_vision=False,
            supports_system_prompt=True,
            max_context_window=32768,
            is_local=True,
        ),
    )

    with patch.object(
        get_model_studio_service(),
        "test_llm_config",
        new_callable=AsyncMock,
        return_value=fake_result,
    ):
        resp = await api_client.post(
            "/api/v1/models/llm/test",
            json={"provider_type": "ollama", "model_name": "qwen2.5:7b"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["latency_ms"] == 42.0
        assert data["capabilities"]["supports_function_calling"] is True
        assert data["capabilities"]["max_context_window"] == 32768


# ── Embedding Configuration Routes Tests ──────────────────────────────────────

@pytest.mark.asyncio
async def test_embedding_crud_lifecycle(api_client: AsyncClient):
    """CRUD lifecycle for Embedding configurations."""
    # 1. List presets
    resp = await api_client.get("/api/v1/models/embeddings", headers=AUTH_HEADER)
    assert resp.status_code == 200
    configs = resp.json()
    assert len(configs) >= 1
    assert any(c["name"] == "Default Local Embedding" for c in configs)

    # 2. Create
    payload = {
        "name": "Custom MiniLM Embedding",
        "provider_type": "sentence_transformers",
        "model_name": "all-MiniLM-L6-v2",
        "dimensions": 384,
        "batch_size": 64,
        "is_default": False,
    }
    resp = await api_client.post("/api/v1/models/embeddings", json=payload, headers=AUTH_HEADER)
    assert resp.status_code == 201
    created = resp.json()
    config_id = created["id"]
    assert created["dimensions"] == 384

    # 3. Update
    resp = await api_client.put(
        f"/api/v1/models/embeddings/{config_id}",
        json={"batch_size": 128},
        headers=AUTH_HEADER,
    )
    assert resp.status_code == 200
    assert resp.json()["batch_size"] == 128

    # 4. Delete
    resp = await api_client.delete(f"/api/v1/models/embeddings/{config_id}", headers=AUTH_HEADER)
    assert resp.status_code == 200
    assert resp.json()["status"] == "deleted"


@pytest.mark.asyncio
async def test_embedding_test_connection_endpoint(api_client: AsyncClient):
    """POST /api/v1/models/embeddings/test returns auto-detected dimensions."""
    fake_result = ConnectionTestResult(
        success=True,
        latency_ms=18.5,
        provider="sentence_transformers",
        model="intfloat/multilingual-e5-base",
        detected_dimensions=768,
    )

    with patch.object(
        get_model_studio_service(),
        "test_embedding_config",
        new_callable=AsyncMock,
        return_value=fake_result,
    ):
        resp = await api_client.post(
            "/api/v1/models/embeddings/test",
            json={
                "provider_type": "sentence_transformers",
                "model_name": "intfloat/multilingual-e5-base",
            },
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["detected_dimensions"] == 768


# ── Reranker Test Route Tests ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reranker_test_connection_endpoint(api_client: AsyncClient):
    """POST /api/v1/models/rerankers/test executes relevance ordering test."""
    fake_result = ConnectionTestResult(
        success=True,
        latency_ms=14.2,
        provider="cross_encoder",
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )

    with patch.object(
        get_model_studio_service(),
        "test_reranker_config",
        new_callable=AsyncMock,
        return_value=fake_result,
    ):
        resp = await api_client.post(
            "/api/v1/models/rerankers/test",
            json={
                "provider_type": "cross_encoder",
                "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            },
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["latency_ms"] == 14.2


# ── Ollama & Local Weights Routes Tests ────────────────────────────────────────

@pytest.mark.asyncio
async def test_ollama_status_endpoint(api_client: AsyncClient):
    """GET /api/v1/models/ollama/status returns daemon state and model list."""
    fake_detection = OllamaDetectionResult(
        is_installed=True,
        is_running=True,
        binary_path=r"C:\Users\User\AppData\Local\Programs\Ollama\ollama.exe",
        base_url="http://127.0.0.1:11434",
        version="0.5.4",
    )
    fake_models = [
        {"name": "qwen2.5:7b", "size_bytes": 4700000000, "family": "qwen2", "parameter_size": "7B", "quantization_level": "Q4_K_M"}
    ]

    service = get_model_studio_service()
    with (
        patch.object(service, "detect_ollama", new_callable=AsyncMock, return_value=fake_detection),
        patch.object(service, "list_ollama_models", new_callable=AsyncMock, return_value=fake_models),
    ):
        resp = await api_client.get("/api/v1/models/ollama/status", headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_installed"] is True
        assert data["is_running"] is True
        assert data["version"] == "0.5.4"
        assert len(data["models"]) == 1
        assert data["models"][0]["name"] == "qwen2.5:7b"


@pytest.mark.asyncio
async def test_ollama_pull_stream_endpoint(api_client: AsyncClient):
    """POST /api/v1/models/ollama/pull returns SSE stream with real-time progress."""
    async def fake_stream(model_name, base_url=None):
        yield {"status": "downloading", "completed": 25, "total": 100, "percent": 25.0}
        yield {"status": "success", "completed": 100, "total": 100, "percent": 100.0}

    service = get_model_studio_service()
    with patch.object(service, "pull_ollama_model", side_effect=fake_stream):
        resp = await api_client.post(
            "/api/v1/models/ollama/pull",
            json={"model_name": "llama3.2:1b"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = resp.text
        assert "data: " in body
        assert "25.0" in body
        assert "100.0" in body


@pytest.mark.asyncio
async def test_local_weights_download_stream_endpoint(api_client: AsyncClient):
    """POST /api/v1/models/local-weights/download streams weight download progress."""
    async def fake_stream(model_name, kind):
        yield {"status": "starting", "model": model_name, "percent": 0.0}
        yield {"status": "completed", "model": model_name, "percent": 100.0}

    service = get_model_studio_service()
    with patch.object(service, "download_huggingface_model", side_effect=fake_stream):
        resp = await api_client.post(
            "/api/v1/models/local-weights/download",
            json={"model_name": "intfloat/multilingual-e5-base", "kind": "embeddings"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert "completed" in resp.text


# ── Settings & Storage Routes Tests ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_and_update_retrieval_settings(api_client: AsyncClient):
    """GET / PUT /api/v1/settings/retrieval reads and modifies active retrieval parameters."""
    # 1. Get default
    resp = await api_client.get("/api/v1/settings/retrieval", headers=AUTH_HEADER)
    assert resp.status_code == 200
    data = resp.json()
    assert data["enable_reranking"] is True
    assert data.get("reranker_provider") in ("cross_encoder", None)

    # 2. Update
    update_payload = {
        "dense_weight": 0.8,
        "sparse_weight": 0.2,
        "final_top_k": 12,
    }
    resp = await api_client.put(
        "/api/v1/settings/retrieval",
        json=update_payload,
        headers=AUTH_HEADER,
    )
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["dense_weight"] == 0.8
    assert updated["sparse_weight"] == 0.2
    assert updated["final_top_k"] == 12


@pytest.mark.asyncio
async def test_get_storage_settings(api_client: AsyncClient):
    """GET /api/v1/settings/storage reports directory paths and disk stats."""
    resp = await api_client.get("/api/v1/settings/storage", headers=AUTH_HEADER)
    assert resp.status_code == 200
    data = resp.json()
    assert "current_data_dir" in data
    assert "database_path" in data
    assert "disk_total_bytes" in data
    assert "disk_free_bytes" in data
    assert "database_size_bytes" in data


@pytest.mark.asyncio
async def test_storage_migrate_endpoint(api_client: AsyncClient, tmp_path: Path):
    """POST /api/v1/settings/storage/migrate migrates data directory."""
    new_dir = tmp_path / "migrated_quantiva_data"

    with patch("app.api.routes.settings.migrate_data_directory", return_value=new_dir):
        resp = await api_client.post(
            "/api/v1/settings/storage/migrate",
            json={"new_path": str(new_dir), "verify_space": False},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "migrated"
        assert str(new_dir) in data["new_data_dir"]


# ── Backup & Restore Routes Tests ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_backup_create_list_restore_lifecycle(api_client: AsyncClient, tmp_path: Path):
    """Full lifecycle for backup creation, listing, and restore."""
    fake_archive = tmp_path / "quantiva_backup_test.zip"
    fake_archive.write_bytes(b"PK\x05\x06" + b"\x00" * 18)  # minimal empty zip

    # 1. Create backup
    with patch("app.api.routes.settings.create_backup", return_value=fake_archive):
        resp = await api_client.post(
            "/api/v1/settings/backups/create",
            json={"include_models": False},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "created"
        assert data["filename"] == "quantiva_backup_test.zip"

    # 2. List backups
    with patch("app.api.routes.settings.LocalDataPaths.backups", new_callable=lambda: tmp_path):
        resp = await api_client.get("/api/v1/settings/backups", headers=AUTH_HEADER)
        assert resp.status_code == 200
        backups = resp.json()
        assert isinstance(backups, list)

    # 3. Restore backup
    with patch("app.api.routes.settings.restore_backup", return_value=fake_archive):
        resp = await api_client.post(
            "/api/v1/settings/backups/restore",
            json={"archive_path": str(fake_archive), "create_safety_snapshot": False},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "restored"


@pytest.mark.asyncio
async def test_retrieval_settings_preserves_reranker_base_url_and_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """PUT /api/v1/settings/retrieval persists reranker_base_url and encrypted reranker_api_key."""
    import app.core.model_studio as ms_mod
    from app.security.credentials import CredentialManager
    from app.storage.database import (
        create_session_factory,
        create_sqlite_engine,
        initialize_database,
    )

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])
    data_dir = tmp_path / "retrieval-settings-test"
    data_dir.mkdir(parents=True, exist_ok=True)
    test_engine = create_sqlite_engine(data_dir)
    initialize_database(test_engine)
    test_factory = create_session_factory(test_engine)
    iso_creds = CredentialManager(
        service_name="QuantivaRouteRerankTest",
        fallback_dir=data_dir / "creds",
    )

    monkeypatch.setattr(ms_mod, "SessionLocal", test_factory)
    monkeypatch.setattr(ms_mod, "get_credential_manager", lambda: iso_creds)
    reset_model_studio_service()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.put(
            "/api/v1/settings/retrieval",
            json={
                "enable_reranking": True,
                "reranker_provider": "cohere",
                "reranker_model": "rerank-v3.5",
                "reranker_base_url": "https://api.cohere.com/v1",
                "reranker_api_key": "secret-cohere-token",
                "final_top_k": 10,
            },
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["reranker_provider"] == "cohere"
        assert data["reranker_base_url"] == "https://api.cohere.com/v1"
        assert data["reranker_has_api_key"] is True
        assert "secret-cohere-token" not in resp.text

        # Updating an unrelated knob without sending reranker_api_key keeps the secret
        follow_up = await ac.put(
            "/api/v1/settings/retrieval",
            json={"final_top_k": 7},
            headers=AUTH_HEADER,
        )
        assert follow_up.status_code == 200
        follow_data = follow_up.json()
        assert follow_data["reranker_base_url"] == "https://api.cohere.com/v1"
        assert follow_data["reranker_has_api_key"] is True
        assert get_application_context().provider_registry.get_reranker_config().api_key == "secret-cohere-token"

    reset_model_studio_service()
    test_engine.dispose()


@pytest.mark.asyncio
async def test_lifespan_startup_hydrates_presets_configs_and_decrypted_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """FastAPI lifespan ensures presets and hydrates saved configs + decrypted API keys into ProviderRegistry."""
    from app.core.application_context import reset_application_context
    from app.core.model_studio import ModelStudioService, PRESET_LOCAL_LLM_NAME
    from app.main import lifespan
    from app.security.credentials import CredentialManager
    from app.storage.database import (
        create_session_factory,
        create_sqlite_engine,
        initialize_database,
    )
    from app.storage.models import EmbeddingConfiguration as StoredEmbeddingConfiguration

    data_dir = tmp_path / "lifespan-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "lifespan-ipc-token")
    monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", data_dir)

    test_engine = create_sqlite_engine(data_dir)
    initialize_database(test_engine)
    test_factory = create_session_factory(test_engine)
    creds = CredentialManager(
        service_name="QuantivaLifespanHydrationTest",
        fallback_dir=data_dir / "creds",
    )

    reset_application_context()
    reset_model_studio_service()

    # Pre-populate DB with saved default LLM, Embedding, and Retrieval configs + encrypted API keys
    seed_service = ModelStudioService(
        session_factory=test_factory,
        provider_registry=get_application_context().provider_registry,
        credential_manager=creds,
    )
    seed_service.create_llm_config({
        "name": "Saved Startup LLM",
        "provider_type": "openai",
        "model_name": "gpt-4o",
        "api_key": "sk-startup-llm-key",
        "temperature": 0.35,
        "max_tokens": 3000,
        "is_default": True,
    })
    emb_row = seed_service.create_embedding_config({
        "name": "Saved Startup Embedding",
        "provider_type": "gemini",
        "model_name": "gemini-embedding-001",
        "dimensions": 768,
        "api_key": "AIza-startup-emb-key",
        "is_default": True,
    })
    seed_service.create_retrieval_config({
        "name": "Saved Startup Reranker",
        "enable_reranking": True,
        "reranker_provider": "cohere",
        "reranker_model": "rerank-v3.5",
        "reranker_base_url": "https://api.cohere.com/v1",
        "reranker_api_key": "cohere-startup-rerank-key",
        "final_top_k": 9,
        "is_default": True,
    })

    # Clear singletons to simulate cold app launch against existing SQLite + credentials
    reset_application_context()
    reset_model_studio_service()

    import app.main as main_mod
    import app.core.model_studio as ms_mod

    monkeypatch.setattr(main_mod, "local_database_engine", test_engine)
    monkeypatch.setattr(main_mod, "LocalSessionLocal", test_factory)
    monkeypatch.setattr(main_mod, "get_credential_manager", lambda: creds)
    monkeypatch.setattr(ms_mod, "SessionLocal", test_factory)
    monkeypatch.setattr(ms_mod, "get_credential_manager", lambda: creds)

    from unittest.mock import MagicMock

    mock_vector_mgr = MagicMock()
    with (
        patch("app.main.VectorStoreManager", return_value=mock_vector_mgr),
        patch("app.main.configure_default_job_manager"),
        patch("app.main.LocalJobManager.start", new_callable=AsyncMock),
        patch("app.main.LocalJobManager.stop", new_callable=AsyncMock),
    ):
        async with lifespan(app):
            ctx = get_application_context()
            registry = ctx.provider_registry

            # 1. Presets were seeded via ensure_presets()
            assert any(c.name == PRESET_LOCAL_LLM_NAME for c in get_model_studio_service().list_llm_configs())

            # 2. LLM / Embedding / Reranker defaults & decrypted keys hydrated into registry
            assert registry.get_llm_config().provider == "openai"
            assert registry.get_llm_config().model == "gpt-4o"
            assert registry.get_llm_config().api_key == "sk-startup-llm-key"
            assert registry.get_llm_config().temperature == 0.35
            assert registry.get_llm_config().max_tokens == 3000

            assert registry.get_embedding_config().provider == "gemini"
            assert registry.get_embedding_config().model == "gemini-embedding-001"
            assert registry.get_embedding_config().api_key == "AIza-startup-emb-key"

            assert registry.get_reranker_config().provider == "cohere"
            assert registry.get_reranker_config().model == "rerank-v3.5"
            assert registry.get_reranker_config().base_url == "https://api.cohere.com/v1"
            assert registry.get_reranker_config().api_key == "cohere-startup-rerank-key"
            assert registry.get_reranker_config().top_k == 9

            # 3. KB embedding resolver (provider_from_config) passes decrypted api_key
            from app.jobs.indexing import KnowledgeBaseReindexJobHandler

            captured_cfg = {}
            reindex_handler = app.state.local_job_manager._handlers[
                KnowledgeBaseReindexJobHandler.JOB_TYPE
            ]
            with patch.object(
                registry,
                "get_knowledge_base_embedding_provider",
                side_effect=lambda cfg: captured_cfg.setdefault("cfg", cfg),
            ):
                with test_factory() as s:
                    stored_emb = s.get(StoredEmbeddingConfiguration, emb_row.id)
                    assert stored_emb is not None
                    reindex_handler.embedding_provider_resolver(stored_emb)

            assert captured_cfg["cfg"].api_key == "AIza-startup-emb-key"

    reset_application_context()
    reset_model_studio_service()
    test_engine.dispose()


@pytest.mark.asyncio
async def test_agent_settings_fields_persist_across_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """BUG-11: Agent guardrail/tool switches persist via /api/v1/settings/retrieval."""
    import app.core.model_studio as ms_mod
    from app.agents.tools import ControlledAgentTools
    from app.core.orchestrator import RAGOrchestrator
    from app.storage.database import (
        create_session_factory,
        create_sqlite_engine,
        initialize_database,
    )

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])
    data_dir = tmp_path / "agent-settings-persist"
    data_dir.mkdir(parents=True, exist_ok=True)
    test_engine = create_sqlite_engine(data_dir)
    initialize_database(test_engine)
    test_factory = create_session_factory(test_engine)

    monkeypatch.setattr(ms_mod, "SessionLocal", test_factory)
    reset_model_studio_service()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        initial = (await ac.get("/api/v1/settings/retrieval", headers=AUTH_HEADER)).json()
        assert initial["enable_python_sandbox"] is True
        assert initial["enable_data_analyst"] is True
        assert initial["citation_strictness"] == "strict"

        update_resp = await ac.put(
            "/api/v1/settings/retrieval",
            json={
                "enable_agentic_mode": False,
                "max_agent_iterations": 8,
                "enable_python_sandbox": False,
                "enable_data_analyst": False,
                "citation_strictness": "lenient",
            },
            headers=AUTH_HEADER,
        )
        assert update_resp.status_code == 200
        updated = update_resp.json()
        assert updated["enable_agentic_mode"] is False
        assert updated["max_agent_iterations"] == 8
        assert updated["enable_python_sandbox"] is False
        assert updated["enable_data_analyst"] is False
        assert updated["citation_strictness"] == "lenient"

        # Reset in-memory singleton cache to simulate backend restart reading SQLite
        reset_model_studio_service()
        reloaded = (await ac.get("/api/v1/settings/retrieval", headers=AUTH_HEADER)).json()
        assert reloaded["enable_python_sandbox"] is False
        assert reloaded["enable_data_analyst"] is False
        assert reloaded["citation_strictness"] == "lenient"
        assert reloaded["max_agent_iterations"] == 8

    # Verify runtime enforcement in ControlledAgentTools & RAGOrchestrator
    disabled_tools = ControlledAgentTools(
        enable_python_sandbox=False,
        enable_data_analyst=False,
    ).registry()
    tool_names = {d.name for d in disabled_tools.definitions}
    assert "run_python_analysis" not in tool_names
    assert "extract_document_tables" not in tool_names
    assert "search_knowledge_base" in tool_names

    orch = RAGOrchestrator(retrieval_config={"citation_strictness": "lenient"})
    assert orch._effective_citation_validator().minimum_overlap == 0.0

    reset_model_studio_service()
    test_engine.dispose()


@pytest.mark.asyncio
async def test_system_mode_persists_in_backend_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """SEC-14: /api/v1/system/mode stores and retrieves operating mode in SQLite."""
    import app.storage.database as db_mod
    from app.storage.database import (
        create_session_factory,
        create_sqlite_engine,
        initialize_database,
    )

    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])
    data_dir = tmp_path / "system-mode-test"
    data_dir.mkdir(parents=True, exist_ok=True)
    test_engine = create_sqlite_engine(data_dir)
    initialize_database(test_engine)
    test_factory = create_session_factory(test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", test_factory)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        assert (await ac.get("/api/v1/system/mode")).status_code == 401

        initial = await ac.get("/api/v1/system/mode", headers=AUTH_HEADER)
        assert initial.status_code == 200
        assert initial.json() == {
            "operating_mode": "fully_local",
            "onboarding_completed": False,
        }

        invalid = await ac.put(
            "/api/v1/system/mode",
            json={"operating_mode": "invalid_mode"},
            headers=AUTH_HEADER,
        )
        assert invalid.status_code == 422

        updated = await ac.put(
            "/api/v1/system/mode",
            json={"operating_mode": "hybrid", "onboarding_completed": True},
            headers=AUTH_HEADER,
        )
        assert updated.status_code == 200
        assert updated.json() == {
            "operating_mode": "hybrid",
            "onboarding_completed": True,
        }

        persisted = await ac.get("/api/v1/system/mode", headers=AUTH_HEADER)
        assert persisted.status_code == 200
        assert persisted.json() == {
            "operating_mode": "hybrid",
            "onboarding_completed": True,
        }

    test_engine.dispose()
