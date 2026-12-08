"""
backend/app/core/demo_seeder.py
────────────────────────────────────────────────────────────────────────────────
Idempotent one-click enterprise demo workspace seeder for Quantiva Desktop.

Generates three self-contained enterprise reference documents in memory
(PDF, CSV, Markdown), creates the curated "Quantiva Enterprise Demo"
knowledge base, runs the standard local IngestionPipeline using the active
EmbeddingProvider interface, persists chunks/vectors/FTS5 rows, and returns
curated starter prompts.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any
import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.application_context import get_application_context
from app.core.model_studio import get_model_studio_service
from app.ingestion.pipeline import IngestionPipeline
from app.providers.interfaces.embedding import EmbeddingProvider
from app.providers.registry import EmbeddingConfiguration as ProviderEmbeddingConfiguration
from app.security.credentials import get_credential_manager
from app.storage.database import (
    reconcile_knowledge_base_counters,
    write_session_scope,
)
from app.storage.models import (
    Document,
    DocumentChunk,
    EmbeddingConfiguration,
    IndexMetadata,
    KnowledgeBase,
)

if TYPE_CHECKING:
    from app.core.knowledge_bases import KnowledgeBaseDetails, KnowledgeBaseService

logger = logging.getLogger(__name__)

DEMO_KB_NAME = "Quantiva Enterprise Demo"
DEMO_KB_DESCRIPTION = (
    "Curated enterprise reference workspace featuring executive financial & compliance "
    "metrics (PDF), regional operational telemetry (CSV), and AI security governance "
    "SLAs (Markdown)."
)

DEMO_STARTER_PROMPTS: list[dict[str, str]] = [
    {
        "id": "demo-citation-exec-brief",
        "label": "Executive Metrics & Citations",
        "category": "citation",
        "mode": "direct",
        "prompt": (
            "According to Q4_2026_Executive_Brief.pdf, what were Q4 2026 ARR, "
            "Net Dollar Retention, and the SOC 2 Type II compliance audit findings? "
            "Cite exact pages."
        ),
    },
    {
        "id": "demo-table-governance-sla",
        "label": "Governance SLA Table",
        "category": "table",
        "mode": "direct",
        "prompt": (
            "From AI_Security_Governance_Charter.md, summarize the Incident Response "
            "SLA table including severity levels, initial response targets, "
            "escalation owners, and remediation windows."
        ),
    },
    {
        "id": "demo-agentic-regional-csv",
        "label": "Regional Revenue Python Analysis",
        "category": "analytics",
        "mode": "agentic",
        "prompt": (
            "Using Regional_Revenue_Breakdown.csv, run a Python analysis to compute "
            "total revenue by region, revenue per headcount, and average P95 latency "
            "across quarters."
        ),
    },
]

_seed_demo_lock = asyncio.Lock()


@dataclass(frozen=True, slots=True)
class _DemoDocumentSpec:
    filename: str
    file_type: str
    mime_type: str


_DEMO_DOCUMENT_SPECS: tuple[_DemoDocumentSpec, ...] = (
    _DemoDocumentSpec(
        filename="Q4_2026_Executive_Brief.pdf",
        file_type="pdf",
        mime_type="application/pdf",
    ),
    _DemoDocumentSpec(
        filename="Regional_Revenue_Breakdown.csv",
        file_type="csv",
        mime_type="text/csv",
    ),
    _DemoDocumentSpec(
        filename="AI_Security_Governance_Charter.md",
        file_type="md",
        mime_type="text/markdown",
    ),
)


def _generate_executive_brief_pdf() -> bytes:
    """Build the two-page Q4 2026 Executive Financial & Compliance Brief PDF in memory."""
    import fitz  # PyMuPDF

    page_1_text = (
        "Q4 2026 Executive Financial & Operational Brief\n"
        "Quantiva Enterprise Intelligence Platform | Period Ended December 31, 2026\n\n"
        "Executive Performance Summary\n"
        "Quantiva delivered record enterprise adoption in Q4 2026 while transitioning "
        "regulated deployments to a zero-cloud local-first desktop architecture.\n\n"
        "Key Financial & Operational Metrics:\n"
        "- Annual Recurring Revenue (ARR): $48.6M (+34.2% YoY)\n"
        "- Net Dollar Retention (NDR): 124.0%\n"
        "- Non-GAAP Gross Margin: 81.5%\n"
        "- Active Enterprise Workspaces: 312\n"
        "- Median Hybrid RRF Query Latency: 184 ms\n\n"
        "Operational Commentary\n"
        "Expansion across North America and EMEA regulated financial, legal, and "
        "healthcare accounts drove net new ARR acceleration. Embedded hybrid dense-plus-"
        "BM25 retrieval with local cross-encoder reranking maintained sub-200 ms median "
        "response latency across 312 active enterprise workspaces without external "
        "database dependencies."
    )

    page_2_text = (
        "Enterprise Compliance, Audit & Risk Posture\n"
        "Security Assurance & Regulatory Attestations\n\n"
        "Independent Audit & Certification Findings:\n"
        "- SOC 2 Type II Audit: Completed November 18, 2026 by independent auditors "
        "with zero critical or high exceptions across Security, Availability, and "
        "Confidentiality trust services criteria.\n"
        "- ISO/IEC 42001 Certification: Achieved ISO/IEC 42001 AI Management System "
        "certification covering model provenance, citation grounding, and human "
        "oversight controls.\n\n"
        "Local-First Architecture & Secret Custody Controls:\n"
        "- Network Isolation: Backend API runtime binds strictly to 127.0.0.1 loopback "
        "with per-session X-Quantiva-Token IPC authentication.\n"
        "- Secret Custody: Cloud provider API credentials are stored exclusively via "
        "Windows Credential Manager secret custody with encrypted fallback, never in "
        "plaintext database columns or diagnostic logs.\n"
        "- Forward Governance Milestone: Q1 2027 recertification milestone scheduled for "
        "March 15, 2027, including annual penetration testing and sandbox policy review."
    )

    doc = fitz.open()
    try:
        for body in (page_1_text, page_2_text):
            page = doc.new_page(width=612, height=792)
            rect = fitz.Rect(54, 54, 558, 738)
            page.insert_textbox(
                rect,
                body,
                fontsize=11,
                fontname="helv",
                align=fitz.TEXT_ALIGN_LEFT,
            )
        return doc.tobytes()
    finally:
        doc.close()


def _generate_regional_revenue_csv() -> bytes:
    """Build the 12-row regional operational & revenue telemetry CSV in memory."""
    rows = [
        "region,quarter,revenue_usd,enterprise_accounts,headcount,p95_latency_ms,gross_margin_pct",
        "North America,Q2_2026,4820000,118,86,192,80.4",
        "North America,Q3_2026,5340000,131,91,186,81.1",
        "North America,Q4_2026,5980000,146,96,179,82.3",
        "EMEA,Q2_2026,2710000,68,52,208,79.6",
        "EMEA,Q3_2026,3020000,76,55,199,80.5",
        "EMEA,Q4_2026,3410000,84,58,191,81.4",
        "APAC,Q2_2026,1490000,39,31,218,78.9",
        "APAC,Q3_2026,1680000,45,34,209,79.8",
        "APAC,Q4_2026,1920000,52,37,201,80.9",
        "LATAM,Q2_2026,610000,19,16,229,77.8",
        "LATAM,Q3_2026,720000,24,18,221,78.5",
        "LATAM,Q4_2026,840000,30,20,214,79.4",
    ]
    return ("\n".join(rows) + "\n").encode("utf-8")


def _generate_security_governance_charter_md() -> bytes:
    """Build the AI Security & Governance Charter Markdown document in memory."""
    charter = """# Quantiva Enterprise AI Security & Governance Charter

## 1. Zero-Trust Local Execution Policy

Quantiva enforces strict local-first execution across Windows 10/11 desktop workstations. The packaged FastAPI runtime binds exclusively to `127.0.0.1`, requires the ephemeral `X-Quantiva-Token` IPC header on every non-health API route, and isolates every knowledge base in dedicated vector collections and `knowledge_base_id`-scoped SQLite FTS5 tables.

## 2. Prompt Injection & Data Classification Controls

All ingested PDF, spreadsheet, and Markdown artifacts are treated as untrusted data. Retrieval chunks are wrapped in source-attributed citation envelopes, Python Data Analyst execution runs inside an AST-validated Win32 Job Object sandbox with restricted memory and runtime budgets, and credential retrieval routes exclusively through Windows Credential Manager.

## 3. Incident Response & Remediation SLA Matrix

| Severity | Incident Classification | Initial Response SLA | Escalation Owner | Remediation Window |
| --- | --- | --- | --- | --- |
| P1 - Critical | Credential exposure, sandbox escape, or cross-tenant index leakage | 15 minutes | CISO & Principal Security Architect | 4 hours |
| P2 - High | Prompt injection bypass, IPC token validation failure, or corrupted vector index | 1 hour | Security Operations Lead | 24 hours |
| P3 - Medium | Non-critical parser warning, stale reranker cache, or elevated query latency | 4 business hours | Platform Engineering Manager | 5 business days |
| P4 - Low | Documentation discrepancy, cosmetic UI defect, or minor telemetry lag | 1 business day | Product Reliability Owner | Next scheduled release |

## 4. Audit Logging & Change Governance

Every embedding model change triggers `IndexMetadata.needs_reindex` validation and blue-green shadow collection rebuilds prior to cutover. Audit trails preserve SHA-256 document hashes, chunk counts, and timestamped index reconciliation records to support SOC 2 Type II and ISO/IEC 42001 recertification reviews.
"""
    return charter.encode("utf-8")


def _generate_demo_bytes_by_filename() -> dict[str, bytes]:
    return {
        "Q4_2026_Executive_Brief.pdf": _generate_executive_brief_pdf(),
        "Regional_Revenue_Breakdown.csv": _generate_regional_revenue_csv(),
        "AI_Security_Governance_Charter.md": _generate_security_governance_charter_md(),
    }


def _resolve_kb_embedding_provider(
    session_factory: sessionmaker[Session],
    knowledge_base_id: str,
) -> EmbeddingProvider:
    """Load KB embedding config in a short SQLite session and return its EmbeddingProvider."""
    with session_factory() as session:
        knowledge_base = session.get(KnowledgeBase, knowledge_base_id)
        if knowledge_base is None or not knowledge_base.embedding_config_id:
            raise KeyError(
                f"Knowledge base has no embedding configuration: {knowledge_base_id}"
            )
        config = session.get(
            EmbeddingConfiguration,
            knowledge_base.embedding_config_id,
        )
        if config is None:
            raise KeyError(knowledge_base.embedding_config_id)
        session.expunge(config)

    api_key = None
    if config.has_api_key and config.credential_key_id:
        api_key = get_credential_manager().get_api_key(config.credential_key_id)

    return get_application_context().provider_registry.get_knowledge_base_embedding_provider(
        ProviderEmbeddingConfiguration(
            provider=config.provider_type,
            model=config.model_name,
            dimensions=config.dimensions,
            base_url=config.base_url,
            api_key=api_key,
            batch_size=config.batch_size,
        )
    )


def _build_kb_summary_dict(details: KnowledgeBaseDetails) -> dict[str, Any]:
    """Build a KnowledgeBaseSummary-compatible dictionary including is_healthy."""
    return {
        "id": details.id,
        "name": details.name,
        "description": details.description,
        "status": details.status,
        "document_count": details.document_count,
        "chunk_count": details.chunk_count,
        "embedding_config_id": details.embedding_config_id,
        "embedding_provider": details.embedding_provider,
        "embedding_model_name": details.embedding_model_name,
        "embedding_dimensions": details.embedding_dimensions,
        "retrieval_config_id": details.retrieval_config_id,
        "needs_reindex": details.needs_reindex,
        "is_healthy": details.is_healthy,
        "created_at": details.created_at,
        "updated_at": details.updated_at,
    }


def _build_seed_response(
    details: KnowledgeBaseDetails,
    *,
    already_existed: bool,
) -> dict[str, Any]:
    payload = details.to_dict()
    payload["already_existed"] = already_existed
    payload["knowledge_base"] = _build_kb_summary_dict(details)
    payload["starter_prompts"] = [dict(item) for item in DEMO_STARTER_PROMPTS]
    return payload


def _persist_demo_chunks(
    session_factory: sessionmaker[Session],
    *,
    knowledge_base_id: str,
    result: Any,
) -> None:
    """Persist DocumentChunk rows and reconcile KB/FTS5/IndexMetadata counters."""
    with write_session_scope(session_factory) as session:
        document = session.get(Document, result.document_id)
        if document is None:
            raise KeyError(result.document_id)
        session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == result.document_id
            )
        )
        for payload in result.chunks:
            session.add(
                DocumentChunk(
                    id=str(payload["chunk_id"]),
                    document_id=str(payload["document_id"]),
                    knowledge_base_id=str(payload["knowledge_base_id"]),
                    chunk_index=int(payload["chunk_index"]),
                    page_number=payload.get("page_number"),
                    section_title=payload.get("section_title"),
                    sheet_name=payload.get("sheet_name"),
                    is_table=bool(payload["is_table"]),
                    content=str(payload["content"]),
                    content_hash=str(payload["content_hash"]),
                    char_count=int(payload["char_count"]),
                    metadata_json={},
                )
            )
        merged_metadata = dict(result.metadata or {})
        merged_metadata["demo_workspace"] = True
        document.page_count = result.metadata.get("page_count")
        document.chunk_count = len(result.chunks)
        document.ocr_applied = bool(result.metadata.get("ocr"))
        document.metadata_json = merged_metadata
        document.status = "READY"
        document.error_message = None
        session.flush()
        reconcile_knowledge_base_counters(
            session,
            knowledge_base_id,
            update_last_indexed=True,
        )


def _mark_document_failed(
    session_factory: sessionmaker[Session],
    *,
    document_id: str,
    knowledge_base_id: str,
    error_message: str,
) -> None:
    with write_session_scope(session_factory) as session:
        document = session.get(Document, document_id)
        if document is not None:
            document.status = "FAILED"
            document.error_message = error_message
            session.flush()
        reconcile_knowledge_base_counters(
            session,
            knowledge_base_id,
            update_last_indexed=False,
        )


async def seed_demo_workspace(
    service: KnowledgeBaseService,
    *,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    """Idempotently create and ingest the curated Quantiva Enterprise Demo workspace."""
    async with _seed_demo_lock:
        def _find_existing_kb_id() -> str | None:
            with service.session_factory() as session:
                return session.scalar(
                    select(KnowledgeBase.id).where(KnowledgeBase.name == DEMO_KB_NAME)
                )

        existing_kb_id = await asyncio.to_thread(_find_existing_kb_id)
        ready_filenames: set[str] = set()

        if existing_kb_id is not None:
            docs = await asyncio.to_thread(service.list_documents, existing_kb_id, limit=100)
            ready_docs = [doc for doc in docs if doc.status == "READY"]
            non_ready_docs = [doc for doc in docs if doc.status != "READY"]
            if len(ready_docs) > 0 and len(non_ready_docs) == 0:
                details = await service.get_knowledge_base_details(existing_kb_id)
                return _build_seed_response(details, already_existed=True)

            for doc in non_ready_docs:
                await service.delete_document(existing_kb_id, doc.id)

            ready_filenames = {doc.filename for doc in ready_docs}

            def _load_index_snapshot() -> tuple[str, int, IndexMetadata | None]:
                with service.session_factory() as session:
                    index_meta = session.scalar(
                        select(IndexMetadata).where(
                            IndexMetadata.knowledge_base_id == existing_kb_id
                        )
                    )
                    if index_meta is not None:
                        coll_name = index_meta.vector_collection_name
                        dims = int(index_meta.embedding_dimensions)
                        session.expunge(index_meta)
                        return coll_name, dims, index_meta
                    emb_cfg = session.scalar(
                        select(EmbeddingConfiguration).where(
                            EmbeddingConfiguration.is_default == True  # noqa: E712
                        )
                    ) or session.scalar(select(EmbeddingConfiguration))
                    dims = int(emb_cfg.dimensions) if emb_cfg is not None else 384
                    return f"kb_{existing_kb_id}", dims, None

            collection_name, dimensions, index_meta = await asyncio.to_thread(_load_index_snapshot)
            await service.vector_store.ensure_collection(
                collection_name,
                embedding_dimensions=dimensions,
                index_metadata=index_meta,
            )
            kb_id = existing_kb_id
        else:
            def _has_embedding_config() -> bool:
                with service.session_factory() as session:
                    return session.scalar(select(EmbeddingConfiguration.id).limit(1)) is not None

            if not await asyncio.to_thread(_has_embedding_config):
                await asyncio.to_thread(get_model_studio_service().hydrate_registry)

            kb = await service.create_knowledge_base(
                name=DEMO_KB_NAME,
                description=DEMO_KB_DESCRIPTION,
            )
            kb_id = kb.id

        missing_specs = [
            spec for spec in _DEMO_DOCUMENT_SPECS if spec.filename not in ready_filenames
        ]

        async def _ingest_missing_documents() -> None:
            embedding_provider = await asyncio.to_thread(
                _resolve_kb_embedding_provider,
                service.session_factory,
                kb_id,
            )
            pipeline = IngestionPipeline(embedding_provider)
            generated_bytes = await asyncio.to_thread(_generate_demo_bytes_by_filename)

            for spec in missing_specs:
                file_bytes = generated_bytes[spec.filename]
                doc_id = str(uuid.uuid4())
                stored_file = await asyncio.to_thread(
                    service.file_store.save_original,
                    knowledge_base_id=kb_id,
                    document_id=doc_id,
                    filename=spec.filename,
                    content=file_bytes,
                )

                def _insert_processing_doc() -> None:
                    with write_session_scope(service.session_factory) as session:
                        doc = Document(
                            id=doc_id,
                            knowledge_base_id=kb_id,
                            filename=spec.filename,
                            original_rel_path=stored_file.relative_path,
                            file_type=spec.file_type,
                            file_size_bytes=stored_file.file_size_bytes,
                            sha256_hash=stored_file.sha256_hash,
                            status="PROCESSING",
                            chunk_count=0,
                            metadata_json={"demo_workspace": True},
                        )
                        session.add(doc)
                        session.flush()
                        reconcile_knowledge_base_counters(
                            session,
                            kb_id,
                            update_last_indexed=False,
                        )

                await asyncio.to_thread(_insert_processing_doc)

                try:
                    result = await pipeline.run(
                        file_bytes,
                        document_id=doc_id,
                        knowledge_base_id=kb_id,
                        file_name=spec.filename,
                        mime_type=spec.mime_type,
                        allow_duplicates=True,
                    )
                    await service.upsert_chunks(kb_id, result.chunks, result.embeddings)
                    await asyncio.to_thread(
                        _persist_demo_chunks,
                        service.session_factory,
                        knowledge_base_id=kb_id,
                        result=result,
                    )
                except Exception as exc:
                    await asyncio.to_thread(
                        _mark_document_failed,
                        service.session_factory,
                        document_id=doc_id,
                        knowledge_base_id=kb_id,
                        error_message=str(exc),
                    )
                    raise

        if missing_specs:
            await asyncio.wait_for(_ingest_missing_documents(), timeout=timeout_seconds)

        details = await service.get_knowledge_base_details(kb_id)
        return _build_seed_response(details, already_existed=False)


__all__ = [
    "DEMO_KB_DESCRIPTION",
    "DEMO_KB_NAME",
    "DEMO_STARTER_PROMPTS",
    "seed_demo_workspace",
]
