"""Automated desktop release-gate verification suite (Audit Section 6).

Covers deterministic, isolated checks without touching %LOCALAPPDATA%\\Quantiva:
1. IPC token auth fail-closed, Tauri WebView2 CORS preflight, and health redaction.
2. Default offline 384d embedding config and KnowledgeBase dimension validation.
3. Hardened KB import & backup restore rejecting zip-slip, drive prefixes,
   POSIX symlinks, and zip bombs.
4. Data Analyst sandbox AST blocking for pandas eval/query/to_pickle/read_csv
   while permitting safe pandas aggregations.
5. ReAct retrieval tool knowledge_base_id pinning (anti-override).
6. SSRF provider URL validator blocking 169.254.169.254 & non-HTTP schemes
   while permitting Ollama loopback http://127.0.0.1:11434.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import stat
from unittest.mock import AsyncMock, MagicMock
import zipfile

from httpx import ASGITransport, AsyncClient
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pytest

from app.agents.tools import ControlledAgentTools
from app.config import Settings, ensure_data_directories, settings
from app.core.kb_archive import (
    KBArchiveValidationError,
    export_knowledge_base,
    import_knowledge_base_async,
)
from app.core.knowledge_bases import (
    KnowledgeBaseService,
    reset_knowledge_base_service,
)
from app.core.model_studio import reset_model_studio_service
from app.main import app
from app.providers.interfaces.exceptions import EmbeddingDimensionMismatchError
from app.providers.interfaces.types import ProviderType
from app.providers.registry import ProviderRegistry
from app.retrieval.types import RetrievalResult, RetrievedChunk
from app.security.credentials import CredentialManager
from app.security.local_api import DESKTOP_CORS_ORIGINS, configure_desktop_security
from app.security.sandbox import LocalPythonSandbox
from app.security.url_validation import SSRFValidationError, validate_provider_base_url
from app.storage.backup import create_backup, restore_backup, verify_backup_archive
from app.storage.database import (
    create_session_factory,
    create_sqlite_engine,
    initialize_database,
    rebind_database,
)
from app.storage.file_store import LocalFileStore
from app.storage.local_cache import reset_local_cache
from app.storage.models import EmbeddingConfiguration, IndexMetadata
from app.storage.vector_store import LocalVectorStore, VectorStoreManager

IPC_TOKEN = "release-gate-secret-token"
AUTH_HEADER = {"X-Quantiva-Token": IPC_TOKEN}


def _seed_archive_zip_from_baseline(
    baseline_bytes: bytes,
    extra_entries: dict[str, bytes] | None = None,
    *,
    custom_info: tuple[zipfile.ZipInfo, bytes] | None = None,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(baseline_bytes), "r") as src:
        entries = {name: src.read(name) for name in src.namelist()}
    if extra_entries:
        entries.update(extra_entries)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as dst:
        for name, data in entries.items():
            dst.writestr(name, data)
        if custom_info is not None:
            info, data = custom_info
            dst.writestr(info, data)
    return buf.getvalue()


@pytest.fixture
def isolated_workspace(tmp_path: Path):
    """Provide a self-contained SQLite + VectorStore + FileStore workspace."""
    data_dir = tmp_path / "release_gate_workspace"
    ensure_data_directories(data_dir)
    engine = create_sqlite_engine(data_dir)
    initialize_database(engine)
    factory = create_session_factory(engine)

    VectorStoreManager().close()
    vec_manager = VectorStoreManager(
        data_dir=data_dir,
        vector_store_dir=data_dir / "vector_store",
    )
    vec_manager.start()
    vector_store = LocalVectorStore(vec_manager)
    file_store = LocalFileStore(data_dir=data_dir)
    creds = CredentialManager(
        service_name="QuantivaReleaseGateTest",
        fallback_dir=data_dir / "security",
    )

    try:
        yield {
            "root": data_dir,
            "engine": engine,
            "factory": factory,
            "vec_manager": vec_manager,
            "vector_store": vector_store,
            "file_store": file_store,
            "credentials": creds,
        }
    finally:
        vec_manager.close()
        engine.dispose()


@pytest.mark.asyncio
async def test_release_gate_ipc_auth_cors_and_redacted_health(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """IPC auth fails closed, WebView2 CORS origins succeed, health omits local paths."""
    prev_dir = settings.QUANTIVA_DATA_DIR
    ensure_data_directories(tmp_path)
    object.__setattr__(settings, "QUANTIVA_DATA_DIR", tmp_path)
    rebound = rebind_database(tmp_path)
    initialize_database(rebound)
    reset_knowledge_base_service()
    reset_model_studio_service()
    reset_local_cache(clear_persistent=False)

    monkeypatch.setenv("QUANTIVA_ALLOW_TESTCLIENT", "0")
    monkeypatch.delenv("QUANTIVA_ALLOW_INSECURE_DEV", raising=False)

    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
            # 1. Health endpoint is exempt from token auth and never exposes local paths
            health = await ac.get("/api/v1/system/health")
            assert health.status_code == 200
            health_json = health.json()
            assert health_json["status"] in ("ok", "degraded")
            assert "data_directory" not in health_json
            assert "database_path" not in health_json

            # 2. Unconfigured QUANTIVA_IPC_TOKEN fails closed even with non-empty header
            monkeypatch.delenv("QUANTIVA_IPC_TOKEN", raising=False)
            assert (await ac.get("/api/v1/knowledge-bases")).status_code == 401
            assert (
                await ac.get(
                    "/api/v1/knowledge-bases",
                    headers={"X-Quantiva-Token": "arbitrary"},
                )
            ).status_code == 401

            # 3. Missing, empty, or mismatched X-Quantiva-Token fails closed
            monkeypatch.setenv("QUANTIVA_IPC_TOKEN", IPC_TOKEN)
            assert (await ac.get("/api/v1/knowledge-bases")).status_code == 401
            assert (
                await ac.get("/api/v1/knowledge-bases", headers={"X-Quantiva-Token": ""})
            ).status_code == 401
            assert (
                await ac.get(
                    "/api/v1/knowledge-bases",
                    headers={"X-Quantiva-Token": "wrong-token"},
                )
            ).status_code == 401
            assert (
                await ac.get("/api/v1/knowledge-bases", headers=AUTH_HEADER)
            ).status_code == 200

            # 4. Windows WebView2 CORS preflight origins succeed without IPC token
            cors_app = FastAPI()

            @cors_app.get("/api/v1/knowledge-bases")
            async def _kb_probe():
                return []

            cors_app.add_middleware(
                CORSMiddleware,
                allow_origins=DESKTOP_CORS_ORIGINS,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
            configure_desktop_security(cors_app)
            cors_transport = ASGITransport(app=cors_app)
            async with AsyncClient(
                transport=cors_transport, base_url="http://127.0.0.1:8765"
            ) as cors_client:
                for origin in ("http://tauri.localhost", "https://tauri.localhost"):
                    preflight = await cors_client.options(
                        "/api/v1/knowledge-bases",
                        headers={
                            "Origin": origin,
                            "Access-Control-Request-Method": "GET",
                            "Access-Control-Request-Headers": "X-Quantiva-Token",
                        },
                    )
                    assert preflight.status_code == 200
                    assert preflight.headers.get("access-control-allow-origin") == origin

                blocked_preflight = await cors_client.options(
                    "/api/v1/knowledge-bases",
                    headers={
                        "Origin": "https://evil.example",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert blocked_preflight.headers.get("access-control-allow-origin") is None
    finally:
        reset_knowledge_base_service()
        reset_model_studio_service()
        reset_local_cache(clear_persistent=False)
        object.__setattr__(settings, "QUANTIVA_DATA_DIR", prev_dir)
        rebind_database(prev_dir)


@pytest.mark.asyncio
async def test_release_gate_default_offline_embedding_384d_and_dimension_guard(
    isolated_workspace,
):
    """Default offline embedding uses 384d intfloat/multilingual-e5-small without mismatch."""
    fresh_settings = Settings(QUANTIVA_DATA_DIR=isolated_workspace["root"])
    registry = ProviderRegistry(fresh_settings)
    default_emb = registry.get_embedding_config()

    assert default_emb.normalized_provider() == ProviderType.SENTENCE_TRANSFORMERS.value
    assert default_emb.model == "intfloat/multilingual-e5-small"
    assert default_emb.dimensions == 384

    factory = isolated_workspace["factory"]
    with factory() as session:
        emb_row = EmbeddingConfiguration(
            id="emb-offline-384",
            name="Default Offline 384d",
            provider_type=default_emb.normalized_provider(),
            model_name=default_emb.model,
            dimensions=default_emb.dimensions,
            is_default=True,
        )
        session.add(emb_row)
        session.commit()

    kb_service = KnowledgeBaseService(
        session_factory=factory,
        vector_store=isolated_workspace["vector_store"],
        file_store=isolated_workspace["file_store"],
    )
    kb = await kb_service.create_knowledge_base(
        name="Offline 384d KB",
        embedding_config_id="emb-offline-384",
    )

    with factory() as session:
        from sqlalchemy import select

        meta = session.scalar(
            select(IndexMetadata).where(IndexMetadata.knowledge_base_id == kb.id)
        )
        assert meta is not None
        assert meta.embedding_model_name == "intfloat/multilingual-e5-small"
        assert meta.embedding_dimensions == 384

    # Matching 384d query dimension passes cleanly; mismatched 768d raises typed error
    kb_service.validate_query_dimensions(kb.id, default_emb.dimensions)
    with pytest.raises(EmbeddingDimensionMismatchError):
        kb_service.validate_query_dimensions(kb.id, 768)


@pytest.mark.asyncio
async def test_release_gate_kb_import_and_backup_restore_reject_malicious_archives(
    isolated_workspace,
    tmp_path: Path,
):
    """KB import and workspace backup restore reject zip-slip, drive prefixes, symlinks, and zip bombs."""
    factory = isolated_workspace["factory"]
    data_dir = isolated_workspace["root"]

    with factory() as session:
        session.add(
            EmbeddingConfiguration(
                id="emb-archive-384",
                name="Archive Embedding",
                provider_type="sentence_transformers",
                model_name="intfloat/multilingual-e5-small",
                dimensions=384,
                is_default=True,
            )
        )
        session.commit()

    kb_service = KnowledgeBaseService(
        session_factory=factory,
        vector_store=isolated_workspace["vector_store"],
        file_store=isolated_workspace["file_store"],
    )
    kb = await kb_service.create_knowledge_base(
        name="Archive Gate KB",
        embedding_config_id="emb-archive-384",
    )

    # ── 1. Malicious .qkb import archives ─────────────────────────────────────
    kb_archive_path = export_knowledge_base(kb.id, service=kb_service)
    kb_baseline = kb_archive_path.read_bytes()

    kb_zip_slip = tmp_path / "kb_zip_slip.qkb.zip"
    kb_zip_slip.write_bytes(
        _seed_archive_zip_from_baseline(kb_baseline, {"../escape.txt": b"pwned"})
    )
    with pytest.raises(KBArchiveValidationError, match="Unsafe archive member"):
        await import_knowledge_base_async(kb_zip_slip, service=kb_service)

    kb_drive = tmp_path / "kb_drive.qkb.zip"
    kb_drive.write_bytes(
        _seed_archive_zip_from_baseline(kb_baseline, {"C:\\escape.txt": b"drive"})
    )
    with pytest.raises(KBArchiveValidationError, match="Unsafe archive member"):
        await import_knowledge_base_async(kb_drive, service=kb_service)

    kb_sym_info = zipfile.ZipInfo("original_files/sym.txt")
    kb_sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    kb_symlink = tmp_path / "kb_symlink.qkb.zip"
    kb_symlink.write_bytes(
        _seed_archive_zip_from_baseline(kb_baseline, custom_info=(kb_sym_info, b"/etc/passwd"))
    )
    with pytest.raises(KBArchiveValidationError, match="Unsafe archive member"):
        await import_knowledge_base_async(kb_symlink, service=kb_service)

    with zipfile.ZipFile(io.BytesIO(kb_baseline), "r") as zf:
        kb_meta = json.loads(zf.read("kb_metadata.json").decode("utf-8"))
    bomb_bytes = b"B" * (128 * 1024)
    kb_meta["checksums"]["original_files/bomb.bin"] = hashlib.sha256(bomb_bytes).hexdigest()
    kb_bomb = tmp_path / "kb_bomb.qkb.zip"
    kb_bomb.write_bytes(
        _seed_archive_zip_from_baseline(
            kb_baseline,
            {
                "original_files/bomb.bin": bomb_bytes,
                "kb_metadata.json": json.dumps(kb_meta).encode("utf-8"),
            },
        )
    )
    with pytest.raises(KBArchiveValidationError, match="Unsafe archive member"):
        await import_knowledge_base_async(
            kb_bomb,
            service=kb_service,
            max_entry_bytes=32 * 1024,
        )
    assert len(kb_service.list_knowledge_bases()) == 1

    # ── 2. Malicious workspace backup archives ────────────────────────────────
    docs_dir = data_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    sentinel = docs_dir / "sentinel.txt"
    sentinel.write_bytes(b"intact")

    backup_zip = create_backup(include_models=False, data_dir=data_dir)
    backup_baseline = backup_zip.read_bytes()

    backup_slip = tmp_path / "backup_slip.zip"
    backup_slip.write_bytes(
        _seed_archive_zip_from_baseline(backup_baseline, {"../../evil.txt": b"slip"})
    )
    with pytest.raises(ValueError, match="Path traversal detected"):
        verify_backup_archive(backup_slip)
    with pytest.raises(ValueError, match="Path traversal detected"):
        restore_backup(backup_slip, data_dir=data_dir, create_safety_snapshot=False)

    backup_drive = tmp_path / "backup_drive.zip"
    backup_drive.write_bytes(
        _seed_archive_zip_from_baseline(backup_baseline, {"C:\\evil.txt": b"drive"})
    )
    with pytest.raises(ValueError, match="Path traversal detected"):
        verify_backup_archive(backup_drive)

    bk_sym_info = zipfile.ZipInfo("documents/sym_escape")
    bk_sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    backup_symlink = tmp_path / "backup_symlink.zip"
    backup_symlink.write_bytes(
        _seed_archive_zip_from_baseline(backup_baseline, custom_info=(bk_sym_info, b"/etc/passwd"))
    )
    with pytest.raises(ValueError, match="Unsafe symlink"):
        verify_backup_archive(backup_symlink)

    with zipfile.ZipFile(io.BytesIO(backup_baseline), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    manifest["sha256_checksums"]["documents/bomb.bin"] = hashlib.sha256(bomb_bytes).hexdigest()
    backup_bomb = tmp_path / "backup_bomb.zip"
    backup_bomb.write_bytes(
        _seed_archive_zip_from_baseline(
            backup_baseline,
            {
                "documents/bomb.bin": bomb_bytes,
                "manifest.json": json.dumps(manifest).encode("utf-8"),
            },
        )
    )
    with pytest.raises(ValueError, match="compression ratio"):
        restore_backup(
            backup_bomb,
            data_dir=data_dir,
            create_safety_snapshot=False,
            max_compression_ratio=5.0,
            ratio_check_min_bytes=16 * 1024,
        )
    assert sentinel.read_bytes() == b"intact"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_code",
    [
        'df.eval("1+1")',
        'df.query("a > 1")',
        'df.to_pickle("out.pkl")',
        'pd.read_csv("secret.csv")',
    ],
)
async def test_release_gate_sandbox_blocks_dangerous_pandas_methods(
    tmp_path: Path,
    blocked_code: str,
):
    """Data Analyst sandbox rejects df.eval, df.query, df.to_pickle, and pd.read_csv."""
    sandbox = LocalPythonSandbox(data_dir=tmp_path, timeout_seconds=10)
    result = await sandbox.execute(blocked_code)
    assert result.success is False
    assert "SandboxValidationError" in (result.error or "")


@pytest.mark.asyncio
async def test_release_gate_sandbox_executes_safe_pandas_math(tmp_path: Path):
    """Data Analyst sandbox executes safe pandas arithmetic and emits stdout JSON."""
    sandbox = LocalPythonSandbox(data_dir=tmp_path, timeout_seconds=15)
    code = """
import json
import pandas as pd

df = pd.DataFrame({"dept": ["R&D", "Sales", "R&D"], "spend": [125.0, 75.0, 200.0]})
by_dept = df.groupby("dept")["spend"].sum().to_dict()
print(json.dumps({"total": float(df["spend"].sum()), "by_dept": by_dept}, sort_keys=True))
"""
    result = await sandbox.execute(code)
    assert result.success is True, result.error
    assert json.loads(result.output) == {
        "by_dept": {"R&D": 325.0, "Sales": 75.0},
        "total": 400.0,
    }


@pytest.mark.asyncio
async def test_release_gate_react_search_tool_cannot_override_knowledge_base_id():
    """ReAct search tool rejects cross-KB knowledge_base_id overrides and stays pinned."""
    pipeline = MagicMock()
    pipeline.retrieve = AsyncMock(
        return_value=RetrievalResult(
            query="revenue",
            mode="hybrid",
            chunks=[
                RetrievedChunk(
                    chunk_id="chunk-1",
                    content="Q4 revenue reached $12M",
                    rerank_score=0.9,
                    metadata={"knowledge_base_id": "kb-active-only"},
                )
            ],
        )
    )
    tools = ControlledAgentTools(
        retrieval_pipeline=pipeline,
        knowledge_base_id="kb-active-only",
    )
    registry = tools.registry()

    search_def = next(d for d in registry.definitions if d.name == "search_knowledge_base")
    assert "knowledge_base_id" not in search_def.parameters_json_schema["properties"]

    attack_result = json.loads(
        await registry.execute(
            "search_knowledge_base",
            {"query": "secrets", "knowledge_base_id": "kb-victim"},
        )
    )
    assert attack_result["success"] is False
    pipeline.retrieve.assert_not_called()

    ok_result = json.loads(
        await registry.execute("search_knowledge_base", {"query": "revenue"})
    )
    assert ok_result["success"] is True
    pipeline.retrieve.assert_awaited_once_with(
        "revenue",
        knowledge_base_id="kb-active-only",
        filters=None,
    )


def test_release_gate_provider_url_validator_blocks_metadata_and_schemes():
    """Provider URL validator rejects 169.254.169.254 and non-HTTP schemes, allows Ollama."""
    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254",
        "file:///C:/Windows/win.ini",
        "ftp://example.com/model",
        "javascript:alert(1)",
        "gopher://127.0.0.1:70",
    ):
        for allow_loopback in (False, True):
            with pytest.raises(SSRFValidationError):
                validate_provider_base_url(bad_url, allow_loopback=allow_loopback)

    assert (
        validate_provider_base_url("http://127.0.0.1:11434/", allow_loopback=True)
        == "http://127.0.0.1:11434"
    )
