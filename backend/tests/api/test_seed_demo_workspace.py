"""
backend/tests/api/test_seed_demo_workspace.py
────────────────────────────────────────────────────────────────────────────────
Integration tests for POST /api/v1/knowledge-bases/seed-demo.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text

from app.config import settings
from app.core.application_context import get_application_context, reset_application_context
from app.core.demo_seeder import DEMO_KB_NAME, DEMO_STARTER_PROMPTS
from app.core.knowledge_bases import reset_knowledge_base_service
from app.main import app
from app.providers.interfaces.embedding import EmbeddingProvider
from app.providers.interfaces.types import ConnectionTestResult
from app.storage.database import (
    SessionLocal as LocalSessionLocal,
    initialize_database as init_local_db,
    rebind_database,
)
from app.storage.models import EmbeddingConfiguration, RetrievalConfiguration
from app.storage.sparse_store import SQLiteSparseIndex
from app.storage.vector_store import LocalVectorStore, VectorStoreManager

AUTH_HEADER = {"X-Quantiva-Token": "quantiva-demo-seed-test-token"}


class DeterministicOfflineEmbedding(EmbeddingProvider):
    """Deterministic 384-dimensional offline EmbeddingProvider test double."""

    def provider_name(self) -> str:
        return "sentence_transformers"

    def model_name(self) -> str:
        return "all-MiniLM-L6-v2"

    def get_dimensions(self) -> int:
        return 384

    @staticmethod
    def _encode(text_value: str) -> list[float]:
        digest = hashlib.sha256(text_value.encode("utf-8")).digest()
        raw = [((digest[i % len(digest)] / 255.0) - 0.5) for i in range(384)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    async def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    async def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def validate_dimensions(self, embedding: list[float]) -> None:
        if len(embedding) != 384:
            raise ValueError(f"Expected 384 dimensions, got {len(embedding)}")

    async def test_embedding(self) -> ConnectionTestResult:
        return ConnectionTestResult(
            success=True,
            latency_ms=1.0,
            provider=self.provider_name(),
            model=self.model_name(),
        )


@pytest_asyncio.fixture
async def desktop_seed_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """AsyncClient isolated to tmp_path with SQLite+FTS5, embedded Qdrant, and 384d fake embeddings."""
    prev_data_dir = settings.QUANTIVA_DATA_DIR
    monkeypatch.setenv("QUANTIVA_IPC_TOKEN", AUTH_HEADER["X-Quantiva-Token"])
    monkeypatch.setenv("QUANTIVA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "QUANTIVA_DATA_DIR", tmp_path)

    reset_knowledge_base_service()
    reset_application_context()
    VectorStoreManager().close()

    engine = rebind_database(tmp_path)
    init_local_db(engine)

    vec_manager = VectorStoreManager(data_dir=tmp_path)
    vec_manager.start()

    app_ctx = get_application_context()
    app_ctx.set_vector_client(vec_manager)
    app_ctx.set_sparse_index(SQLiteSparseIndex(engine))

    with LocalSessionLocal() as session:
        emb = session.get(EmbeddingConfiguration, "seed-test-emb-384")
        if emb is None:
            session.add(
                EmbeddingConfiguration(
                    id="seed-test-emb-384",
                    name="Seed Test Embedding 384",
                    provider_type="sentence_transformers",
                    model_name="all-MiniLM-L6-v2",
                    dimensions=384,
                    is_default=True,
                )
            )
        ret = session.scalar(
            select(RetrievalConfiguration).where(RetrievalConfiguration.is_default == True)  # noqa: E712
        )
        if ret is None:
            session.add(
                RetrievalConfiguration(
                    id="seed-test-ret",
                    name="Seed Test Retrieval",
                    search_mode="hybrid",
                    dense_top_k=10,
                    sparse_top_k=10,
                    is_default=True,
                )
            )
        session.commit()

    offline_embedding = DeterministicOfflineEmbedding()

    try:
        with patch.object(
            app_ctx.provider_registry,
            "get_knowledge_base_embedding_provider",
            return_value=offline_embedding,
        ):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                yield ac
    finally:
        reset_knowledge_base_service()
        reset_application_context()
        vec_manager.close()
        rebind_database(prev_data_dir)


@pytest.mark.asyncio
async def test_seed_demo_requires_valid_ipc_token(desktop_seed_client: AsyncClient):
    missing_resp = await desktop_seed_client.post("/api/v1/knowledge-bases/seed-demo")
    assert missing_resp.status_code == 401

    wrong_resp = await desktop_seed_client.post(
        "/api/v1/knowledge-bases/seed-demo",
        headers={"X-Quantiva-Token": "wrong-token"},
    )
    assert wrong_resp.status_code == 401


@pytest.mark.asyncio
async def test_seed_demo_creates_kb_ingests_three_files_and_returns_prompts(
    desktop_seed_client: AsyncClient,
):
    resp = await desktop_seed_client.post(
        "/api/v1/knowledge-bases/seed-demo",
        headers=AUTH_HEADER,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["name"] == DEMO_KB_NAME
    assert data["already_existed"] is False
    assert data["document_count"] == 3
    assert data["chunk_count"] >= 3
    assert data["vector_count"] >= 3
    assert data["sparse_count"] >= 3
    assert data["is_healthy"] is True

    kb_summary = data["knowledge_base"]
    assert kb_summary["id"] == data["id"]
    assert kb_summary["name"] == DEMO_KB_NAME
    assert kb_summary["is_healthy"] is True
    assert kb_summary["document_count"] == 3
    assert kb_summary["chunk_count"] == data["chunk_count"]

    starter_prompts = data["starter_prompts"]
    assert len(starter_prompts) == 3
    assert starter_prompts == DEMO_STARTER_PROMPTS

    kb_id = data["id"]
    docs_resp = await desktop_seed_client.get(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=AUTH_HEADER,
    )
    assert docs_resp.status_code == 200, docs_resp.text
    docs = docs_resp.json()
    assert len(docs) == 3
    assert {doc["filename"] for doc in docs} == {
        "Q4_2026_Executive_Brief.pdf",
        "Regional_Revenue_Breakdown.csv",
        "AI_Security_Governance_Charter.md",
    }
    for doc in docs:
        assert doc["status"] == "READY"
        assert doc["chunk_count"] > 0

    # Verify embedded Qdrant vector search returns grounded chunks
    vector_store = LocalVectorStore()
    query_vec = await DeterministicOfflineEmbedding().embed_query("Q4 2026 ARR and SOC 2")
    dense_hits = await vector_store.search_dense(
        data["vector_collection_name"],
        query_vec,
        top_k=5,
        filters={"knowledge_base_id": kb_id},
    )
    assert len(dense_hits) >= 3

    # Verify SQLite FTS5 table is populated and searchable
    with LocalSessionLocal() as session:
        fts_count = session.execute(
            text("SELECT count(*) FROM document_chunks_fts WHERE knowledge_base_id = :kb_id"),
            {"kb_id": kb_id},
        ).scalar()
        assert int(fts_count or 0) == data["chunk_count"]

    sparse_hits = await get_application_context().get_sparse_index().search_sparse(
        kb_id,
        "SOC 2 Type II",
        top_k=5,
    )
    assert len(sparse_hits) >= 1

    sla_hits = await get_application_context().get_sparse_index().search_sparse(
        kb_id,
        "CISO Remediation Window",
        top_k=5,
    )
    assert len(sla_hits) >= 1

    csv_hits = await get_application_context().get_sparse_index().search_sparse(
        kb_id,
        "North America",
        top_k=5,
    )
    assert len(csv_hits) >= 1


@pytest.mark.asyncio
async def test_seed_demo_is_idempotent_without_duplicating(
    desktop_seed_client: AsyncClient,
):
    first = await desktop_seed_client.post(
        "/api/v1/knowledge-bases/seed-demo",
        headers=AUTH_HEADER,
    )
    assert first.status_code == 200, first.text
    first_data = first.json()
    assert first_data["already_existed"] is False
    assert first_data["document_count"] == 3

    second = await desktop_seed_client.post(
        "/api/v1/knowledge-bases/seed-demo",
        headers=AUTH_HEADER,
    )
    assert second.status_code == 200, second.text
    second_data = second.json()
    assert second_data["already_existed"] is True
    assert second_data["id"] == first_data["id"]
    assert second_data["document_count"] == 3
    assert second_data["chunk_count"] == first_data["chunk_count"]
    assert second_data["vector_count"] == first_data["vector_count"]
    assert second_data["is_healthy"] is True
    assert len(second_data["starter_prompts"]) == 3

    list_resp = await desktop_seed_client.get(
        "/api/v1/knowledge-bases",
        headers=AUTH_HEADER,
    )
    assert list_resp.status_code == 200, list_resp.text
    matching = [kb for kb in list_resp.json() if kb["name"] == DEMO_KB_NAME]
    assert len(matching) == 1
