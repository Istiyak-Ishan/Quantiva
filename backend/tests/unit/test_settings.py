import sys

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_production_rejects_default_secret():
    with pytest.raises(ValidationError, match="SECRET_KEY"):
        Settings(_env_file=None, APP_ENV="production", SECRET_KEY="dev-secret-key-quantiva-change-in-prod", CORS_ORIGINS=["https://quantiva.example"])


def test_production_accepts_strong_secret_and_explicit_https_origin():
    config = Settings(_env_file=None, APP_ENV="production", SECRET_KEY="a1b2c3d4" * 8, CORS_ORIGINS=["https://quantiva.example"])
    assert config.APP_ENV == "production"


def test_wildcard_cors_rejected():
    with pytest.raises(ValidationError, match="exact"):
        Settings(_env_file=None, CORS_ORIGINS=["https://*.railway.app"])


def test_railway_postgres_url_uses_asyncpg():
    config = Settings(_env_file=None, DATABASE_URL="postgresql://user:pass@host/db")
    assert config.DATABASE_URL == "postgresql+asyncpg://user:pass@host/db"


def test_no_static_placeholder_secrets_in_defaults(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    s1 = Settings(_env_file=None)
    s2 = Settings(_env_file=None)
    assert s1.GOOGLE_API_KEY is None
    assert len(s1.SECRET_KEY) >= 32
    assert "dev-secret-key" not in s1.SECRET_KEY
    assert s1.SECRET_KEY != s2.SECRET_KEY


def test_frozen_mode_ignores_dotenv_files(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_API_KEY=leaked-from-dotenv\nSECRET_KEY=dotenv-secret-should-be-ignored-123456\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    cfg = Settings()
    assert cfg.GOOGLE_API_KEY is None
    assert cfg.SECRET_KEY != "dotenv-secret-should-be-ignored-123456"
