"""Verification tests for Quantiva's containerized web demo deployment mode."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select

from app.config import Settings, ensure_data_directories
from app.core.model_studio import (
    PRESET_CLOUD_LLM_NAME,
    PRESET_LOCAL_LLM_NAME,
    ModelStudioService,
)
from app.providers.registry import ProviderRegistry
from app.security.credentials import CredentialManager
from app.security.local_api import configure_web_security
from app.storage.database import (
    create_session_factory,
    create_sqlite_engine,
    initialize_database,
)
from app.storage.models import ModelConfiguration
from app.storage.vector_store import VectorStoreManager


@pytest.mark.asyncio
async def test_web_security_allows_docker_bridge_clients_with_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_web_security allows non-loopback Docker container peers with valid X-Quantiva-Token."""
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", "web-demo-secret-token")
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    web_app = FastAPI()
    configure_web_security(web_app)

    @web_app.get("/health")
    async def health():
        return {"status": "ok"}

    @web_app.get("/ready")
    async def ready():
        return {"status": "ok"}

    @web_app.get("/api/v1/system/health")
    async def system_health():
        return {"status": "ok"}

    @web_app.get("/api/v1/knowledge-bases")
    async def list_kbs():
        return [{"id": "kb-1"}]

    transport = ASGITransport(app=web_app, client=("172.18.0.5", 45123))
    async with AsyncClient(transport=transport, base_url="http://backend:8000") as ac:
        # Health & readiness probes are exempt from token checks
        assert (await ac.get("/health")).status_code == 200
        assert (await ac.get("/ready")).status_code == 200
        assert (await ac.get("/api/v1/system/health")).status_code == 200

        # Protected routes still require X-Quantiva-Token
        assert (await ac.get("/api/v1/knowledge-bases")).status_code == 401
        assert (
            await ac.get(
                "/api/v1/knowledge-bases",
                headers={"X-Quantiva-Token": "wrong-token"},
            )
        ).status_code == 401

        ok_resp = await ac.get(
            "/api/v1/knowledge-bases",
            headers={"X-Quantiva-Token": "web-demo-secret-token"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json() == [{"id": "kb-1"}]


def test_vector_store_manager_supports_embedded_and_remote_qdrant(
    tmp_path: Path,
) -> None:
    """VectorStoreManager supports standalone remote Qdrant URLs and embedded disk paths."""
    VectorStoreManager().close()
    fake_client = MagicMock()
    try:
        with patch("app.storage.vector_store.QdrantClient", return_value=fake_client) as mock_cls:
            manager = VectorStoreManager(
                data_dir=tmp_path,
                qdrant_url="http://qdrant:6333",
                qdrant_api_key="test-qdrant-key",
            )
            assert manager.is_remote is True
            manager.start()
            mock_cls.assert_called_once_with(
                url="http://qdrant:6333",
                api_key="test-qdrant-key",
                timeout=10,
            )
            manager.close()

        embedded_dir = tmp_path / "embedded_store"
        with patch("app.storage.vector_store.QdrantClient", return_value=fake_client) as mock_cls:
            manager = VectorStoreManager(vector_store_dir=embedded_dir)
            assert manager.is_remote is False
            manager.start()
            mock_cls.assert_called_once_with(path=str(embedded_dir.resolve()))
            manager.close()
    finally:
        VectorStoreManager().close()


def test_web_mode_auto_seeds_cloud_gemini_key_into_credential_vault(
    tmp_path: Path,
) -> None:
    """In QUANTIVA_SERVER_MODE=web, non-placeholder GOOGLE_API_KEY seeds encrypted Cloud LLM preset."""
    data_dir = tmp_path / "web_seed_workspace"
    ensure_data_directories(data_dir)
    engine = create_sqlite_engine(data_dir)
    initialize_database(engine)
    factory = create_session_factory(engine)
    creds = CredentialManager(
        service_name="QuantivaWebModeTest",
        fallback_dir=data_dir / "security",
    )

    try:
        web_settings = Settings(
            QUANTIVA_DATA_DIR=data_dir,
            QUANTIVA_SERVER_MODE="web",
            GOOGLE_API_KEY="AIzaSyRealWebDemoSeedKey12345",
        )
        service = ModelStudioService(
            session_factory=factory,
            provider_registry=ProviderRegistry(web_settings),
            credential_manager=creds,
            settings_obj=web_settings,
        )
        service.seed_presets()

        with factory() as session:
            cloud_cfg = session.scalar(
                select(ModelConfiguration).where(
                    ModelConfiguration.name == PRESET_CLOUD_LLM_NAME
                )
            )
            local_cfg = session.scalar(
                select(ModelConfiguration).where(
                    ModelConfiguration.name == PRESET_LOCAL_LLM_NAME
                )
            )
            assert cloud_cfg is not None
            assert local_cfg is not None
            assert cloud_cfg.has_api_key is True
            assert cloud_cfg.credential_key_id == cloud_cfg.id
            assert cloud_cfg.is_default is True
            assert local_cfg.is_default is False
            assert creds.get_api_key(cloud_cfg.id) == "AIzaSyRealWebDemoSeedKey12345"
    finally:
        engine.dispose()
