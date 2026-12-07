"""Regression tests for SEC-07, SEC-09, SEC-10, SEC-11, and SEC-12."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import zipfile

from defusedxml.common import DefusedXmlException
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio

from app.agents.tools import ControlledAgentTools
from app.config import ensure_data_directories, settings
from app.core.knowledge_bases import reset_knowledge_base_service
from app.ingestion.extractor import validate_document
from app.ingestion.parser import _parse_docx_xml_fallback
from app.ingestion.types import DocumentValidationError
from app.main import app
from app.providers.embeddings.api import (
    OpenAIEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from app.providers.embeddings.ollama import OllamaEmbeddingProvider
from app.providers.llm.anthropic import AnthropicLLMProvider
from app.providers.llm.ollama import OllamaLLMProvider, OllamaRuntimeManager
from app.providers.llm.openai_compatible import (
    LlamaCppLLMProvider,
    LMStudioLLMProvider,
    OpenAICompatibleLLMProvider,
    OpenAILLMProvider,
)
from app.providers.rerankers.api import APIRerankerProvider
from app.retrieval.types import RetrievalResult, RetrievedChunk
from app.security.credentials import CredentialManager, CredentialStorageError
from app.security.url_validation import SSRFValidationError, validate_provider_base_url
from app.services.ingestion.parsers.docx_parser import parse_docx as legacy_parse_docx
from app.services.ingestion.upload_validation import read_validated_upload
from app.storage.database import (
    SessionLocal,
    initialize_database,
    rebind_database,
)
from app.storage.file_store import LocalFileStore
from app.storage.local_cache import reset_local_cache
from app.storage.models import Document, EmbeddingConfiguration, KnowledgeBase, ModelConfiguration

AUTH_HEADER = {"X-Quantiva-Token": "quantiva-sec-test-token"}


@pytest_asyncio.fixture
async def isolated_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """AsyncClient wired to an isolated tmp_path SQLite + FileStore."""
    prev_dir = settings.QUANTIVA_DATA_DIR
    ensure_data_directories(tmp_path)
    object.__setattr__(settings, "QUANTIVA_DATA_DIR", tmp_path)
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])

    rebound = rebind_database(tmp_path)
    initialize_database(rebound)
    reset_knowledge_base_service()
    reset_local_cache(clear_persistent=False)

    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, tmp_path
    finally:
        reset_knowledge_base_service()
        reset_local_cache(clear_persistent=False)
        object.__setattr__(settings, "QUANTIVA_DATA_DIR", prev_dir)
        rebind_database(prev_dir)


# ── SEC-07: Bounded Upload Streaming, ZIP Bomb Caps & defusedxml ──────────────

@pytest.mark.asyncio
async def test_document_upload_rejects_oversized_stream_with_413(
    isolated_api_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client, tmp_path = isolated_api_client
    with SessionLocal() as session:
        emb = EmbeddingConfiguration(
            id="sec07-emb",
            name="SEC07 Embedding",
            provider_type="sentence_transformers",
            model_name="all-MiniLM-L6-v2",
            dimensions=384,
            is_default=True,
        )
        kb = KnowledgeBase(
            id="sec07-kb",
            name="Upload Limit KB",
            embedding_config_id="sec07-emb",
        )
        session.add_all([emb, kb])
        session.commit()

    # Limit upload size to 1024 bytes; streaming chunk read must abort immediately with 413.
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1024)
    oversized = b"A" * 4096
    resp = await client.post(
        f"/api/v1/knowledge-bases/{kb.id}/documents/upload",
        files={"files": ("big.txt", oversized, "text/plain")},
        headers=AUTH_HEADER,
    )
    assert resp.status_code == 413


@pytest.mark.asyncio
async def test_office_zip_bomb_rejected_by_extractor_and_upload_validator(
    monkeypatch: pytest.MonkeyPatch,
):
    # Create a tiny DOCX ZIP (~2 KiB compressed) containing a 2 MiB repetitive XML member (> 100:1 ratio)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", b"<w:document>" + b"A" * (2 * 1024 * 1024) + b"</w:document>")
    bomb_bytes = buf.getvalue()

    with pytest.raises(DocumentValidationError, match="compression ratio|expanded size"):
        validate_document(bomb_bytes, file_name="bomb.docx")

    # Also test expanded total cap (MAX_UPLOAD_BYTES * 8) with non-tiny normal files
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 8192)
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", os.urandom(2000))
        zf.writestr("word/media_pad.bin", b"B" * 80_000)
    with pytest.raises(DocumentValidationError, match="exceeds limit|compression ratio"):
        validate_document(buf2.getvalue(), file_name="expanded.docx", max_bytes=8192)

    # Also test upload_validation.read_validated_upload rejects the Office ZIP bomb
    class _FakeUpload:
        filename = "bomb.docx"
        content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

        def __init__(self, data: bytes) -> None:
            self._stream = io.BytesIO(data)

        async def read(self, size: int = -1) -> bytes:
            return self._stream.read(size)

    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 50 * 1024 * 1024)
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await read_validated_upload(_FakeUpload(bomb_bytes))  # type: ignore[arg-type]
    assert exc_info.value.status_code == 400


def test_docx_parsers_reject_xxe_via_defusedxml():
    xxe_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///C:/Windows/win.ini">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body>"
        b"</w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        # Omit [Content_Types].xml / rels so python-docx fails over to the XML fallback
        zf.writestr("word/document.xml", xxe_xml)
    xxe_docx = buf.getvalue()

    with pytest.raises(DocumentValidationError, match="Unsafe XML"):
        _parse_docx_xml_fallback(xxe_docx)

    with pytest.raises(DefusedXmlException):
        legacy_parse_docx(xxe_docx)


# ── SEC-09: Content-Disposition Sanitization & Safe Inline Policy ─────────────

@pytest.mark.asyncio
async def test_document_download_sanitizes_content_disposition_and_blocks_inline_active_types(
    isolated_api_client,
):
    client, tmp_path = isolated_api_client
    file_store = LocalFileStore(data_dir=tmp_path)

    with SessionLocal() as session:
        kb = KnowledgeBase(id="sec09-kb", name="Download Security KB")
        session.add(kb)
        session.flush()

        # Case 1: Header injection + HTML file must force attachment + nosniff + strip CRLF/quotes
        html_stored = file_store.save_original("sec09-kb", "doc-html", "page.html", b"<h1>xss</h1>")
        doc_html = Document(
            id="doc-html",
            knowledge_base_id="sec09-kb",
            filename='../../evil\r\nSet-Cookie: pwn=1;"report.html',
            original_rel_path=html_stored.relative_path,
            file_type="html",
            file_size_bytes=html_stored.file_size_bytes,
            sha256_hash=html_stored.sha256_hash,
            status="READY",
        )

        # Case 2: SVG file must force attachment (never inline active SVG scripts)
        svg_stored = file_store.save_original("sec09-kb", "doc-svg", "diagram.svg", b"<svg/>")
        doc_svg = Document(
            id="doc-svg",
            knowledge_base_id="sec09-kb",
            filename="diagram.svg",
            original_rel_path=svg_stored.relative_path,
            file_type="svg",
            file_size_bytes=svg_stored.file_size_bytes,
            sha256_hash=svg_stored.sha256_hash,
            status="READY",
        )

        # Case 3: Safe PDF preview renders inline cleanly with RFC 6266 UTF-8 filename* + nosniff
        pdf_stored = file_store.save_original("sec09-kb", "doc-pdf", "report.pdf", b"%PDF-1.4\n")
        doc_pdf = Document(
            id="doc-pdf",
            knowledge_base_id="sec09-kb",
            filename="résumé report.pdf",
            original_rel_path=pdf_stored.relative_path,
            file_type="pdf",
            file_size_bytes=pdf_stored.file_size_bytes,
            sha256_hash=pdf_stored.sha256_hash,
            status="READY",
        )

        session.add_all([doc_html, doc_svg, doc_pdf])
        session.commit()

    resp_html = await client.get("/api/v1/documents/doc-html/file", headers=AUTH_HEADER)
    assert resp_html.status_code == 200
    assert resp_html.headers.get("x-content-type-options") == "nosniff"
    cd_html = resp_html.headers["content-disposition"]
    assert cd_html.startswith("attachment; ")
    assert "\r" not in cd_html and "\n" not in cd_html
    assert "Set-Cookie" not in resp_html.headers
    assert "filename*=UTF-8''" in cd_html

    resp_svg = await client.get("/api/v1/documents/doc-svg/file", headers=AUTH_HEADER)
    assert resp_svg.status_code == 200
    assert resp_svg.headers.get("x-content-type-options") == "nosniff"
    assert resp_svg.headers["content-disposition"].startswith("attachment; ")

    resp_pdf = await client.get("/api/v1/documents/doc-pdf/file", headers=AUTH_HEADER)
    assert resp_pdf.status_code == 200
    assert resp_pdf.headers.get("x-content-type-options") == "nosniff"
    cd_pdf = resp_pdf.headers["content-disposition"]
    assert cd_pdf.startswith("inline; ")
    assert "filename*=UTF-8''" in cd_pdf


# ── SEC-10: ReAct Agent Retrieval Tools Pinned to Active KB ───────────────────

@pytest.mark.asyncio
async def test_agent_retrieval_tools_hide_and_reject_arbitrary_kb_id():
    pipeline = MagicMock()
    pipeline.retrieve = AsyncMock(
        return_value=RetrievalResult(
            query="revenue",
            mode="hybrid",
            chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    content="Revenue was $42M",
                    rerank_score=0.95,
                    metadata={"knowledge_base_id": "kb-active-session"},
                )
            ],
        )
    )

    tools = ControlledAgentTools(
        retrieval_pipeline=pipeline,
        knowledge_base_id="kb-active-session",
    )
    registry = tools.registry()

    for name in ("search_knowledge_base", "compare_documents"):
        defn = next(d for d in registry.definitions if d.name == name)
        assert "knowledge_base_id" not in defn.parameters_json_schema["properties"]

    # Attempted override via LLM JSON payload must fail closed and never hit victim KB
    attack_obs = json.loads(
        await registry.execute(
            "search_knowledge_base",
            {"query": "secrets", "knowledge_base_id": "kb-other-victim"},
        )
    )
    assert attack_obs["success"] is False
    pipeline.retrieve.assert_not_called()

    # Normal call always uses the server-pinned knowledge_base_id
    ok_obs = json.loads(await registry.execute("search_knowledge_base", {"query": "revenue"}))
    assert ok_obs["success"] is True
    pipeline.retrieve.assert_awaited_once_with(
        "revenue",
        knowledge_base_id="kb-active-session",
        filters=None,
    )


# ── SEC-11: SSRF Validation on Outbound Provider & Reranker Clients ───────────

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.0.1/v1",
        "http://[fe80::1]/v1",
        "http://[fd00:ec2::254]/v1",
        "http://metadata.google.internal/computeMetadata/v1",
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        "http://2852039166/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://example.com/v1",
        "https://user:secret@api.openai.com/v1",
        "",
        "   ",
    ],
)
def test_ssrf_validator_blocks_metadata_schemes_wildcards_and_creds(bad_url: str):
    for allow_loopback in (False, True):
        with pytest.raises(SSRFValidationError):
            validate_provider_base_url(bad_url, allow_loopback=allow_loopback)


def test_ssrf_validator_and_providers_enforce_loopback_policy_and_no_redirects():
    # Cloud providers reject loopback addresses
    for loopback_url in (
        "http://127.0.0.1:8080/v1",
        "http://localhost:11434",
        "http://[::1]:8080/v1",
        "http://[::ffff:127.0.0.1]:8080/v1",
    ):
        with pytest.raises(SSRFValidationError):
            validate_provider_base_url(loopback_url, allow_loopback=False)
        with pytest.raises(SSRFValidationError):
            OpenAILLMProvider(base_url=loopback_url, api_key="k")
        with pytest.raises(SSRFValidationError):
            OpenAIEmbeddingProvider(base_url=loopback_url, api_key="k")
        with pytest.raises(SSRFValidationError):
            AnthropicLLMProvider(base_url=loopback_url, api_key="k")
        with pytest.raises(SSRFValidationError):
            APIRerankerProvider(base_url=loopback_url, style="cohere", api_key="k")

    # Local Ollama & OpenAI-compatible servers permit loopback & disable redirects
    ollama = OllamaLLMProvider(base_url="http://127.0.0.1:11434")
    ollama_emb = OllamaEmbeddingProvider(base_url="http://localhost:11434")
    ollama_mgr = OllamaRuntimeManager(base_url="http://[::1]:11434")
    lm_studio = LMStudioLLMProvider(base_url="http://127.0.0.1:1234/v1")
    llama_cpp = LlamaCppLLMProvider(base_url="http://127.0.0.1:8080/v1")
    oai_compat = OpenAICompatibleLLMProvider(base_url="http://127.0.0.1:8000/v1", is_local=True)
    oai_compat_emb = OpenAICompatibleEmbeddingProvider(base_url="http://127.0.0.1:8000/v1")
    reranker_local = APIRerankerProvider.for_openai_compatible("http://127.0.0.1:8080/v1")
    reranker_cohere = APIRerankerProvider.for_cohere(api_key="c-key")
    reranker_jina = APIRerankerProvider.for_jina(api_key="j-key")
    anthropic = AnthropicLLMProvider(api_key="a-key")

    for provider in (
        ollama,
        ollama_emb,
        ollama_mgr,
        lm_studio,
        llama_cpp,
        oai_compat,
        oai_compat_emb,
        reranker_local,
        reranker_cohere,
        reranker_jina,
        anthropic,
    ):
        client = provider._get_client()
        assert client.follow_redirects is False


# ── SEC-12: Windows DPAPI Error Preservation & Keyring ID Enumeration ─────────

def test_credentials_refuses_to_overwrite_key_file_on_dpapi_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    key_file = tmp_path / ".creds_key.bin"
    sentinel_bytes = b"dpapi-protected-master-seed-do-not-clobber"
    key_file.write_bytes(sentinel_bytes)

    cm = CredentialManager(service_name="QuantivaSec12", fallback_dir=tmp_path)
    cm._keyring_ok = False

    monkeypatch.setattr("app.security.credentials.os.name", "nt")
    with patch(
        "app.security.credentials._dpapi_unprotect",
        side_effect=OSError("CryptUnprotectData transient failure"),
    ):
        with pytest.raises(CredentialStorageError, match="refusing to overwrite"):
            cm.set_api_key("cfg_test", "sk-secret-123456")

    # Existing .creds_key.bin must remain untouched byte-for-byte
    assert key_file.read_bytes() == sentinel_bytes


def test_credentials_list_config_ids_supports_keyring_and_sqlite_metadata(
    tmp_path: Path,
):
    # 1. Non-secret tracked index lists keys stored when OS keyring is active
    sec_dir = tmp_path / "security"
    cm = CredentialManager(service_name="QuantivaSec12Keyring", fallback_dir=sec_dir)
    cm._keyring_ok = True

    _store: dict[tuple[str, str], str] = {}
    with (
        patch("keyring.set_password", side_effect=lambda s, u, p: _store.__setitem__((s, u), p)),
        patch("keyring.get_password", side_effect=lambda s, u: _store.get((s, u))),
        patch("keyring.delete_password", side_effect=lambda s, u: _store.pop((s, u), None)),
    ):
        cm.set_api_key("kr_cfg_1", "secret_1")
        cm.set_api_key("kr_cfg_2", "secret_2")
        assert cm.list_config_ids() == ["kr_cfg_1", "kr_cfg_2"]

        cm.delete_api_key("kr_cfg_1")
        assert cm.list_config_ids() == ["kr_cfg_2"]

    # 2. Workspace SQLite metadata (ModelConfiguration) is also surfaced when DB exists
    prev_dir = settings.QUANTIVA_DATA_DIR
    ensure_data_directories(tmp_path)
    object.__setattr__(settings, "QUANTIVA_DATA_DIR", tmp_path)
    rebound = rebind_database(tmp_path)
    initialize_database(rebound)
    try:
        with SessionLocal() as session:
            session.add(
                ModelConfiguration(
                    id="mc-meta-1",
                    name="Cloud Model",
                    provider_type="openai",
                    model_name="gpt-4o-mini",
                    credential_key_id="sqlite_tracked_key_id",
                    has_api_key=True,
                )
            )
            session.commit()

        cm_workspace = CredentialManager(service_name="QuantivaSec12Workspace", fallback_dir=sec_dir)
        cm_workspace._keyring_ok = True
        listed = cm_workspace.list_config_ids()
        assert "sqlite_tracked_key_id" in listed
        assert "kr_cfg_2" in listed
    finally:
        object.__setattr__(settings, "QUANTIVA_DATA_DIR", prev_dir)
        rebind_database(prev_dir)
