"""
backend/app/api/routes/documents.py
────────────────────────────────────────────────────────────────────────────────
FastAPI routes for Document & Job management (Prompt P5.3).
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import select

from app.api.routes.dependencies import verify_desktop_token
from app.core.knowledge_bases import (
    DuplicateDocumentError,
    KnowledgeBaseService,
    get_knowledge_base_service,
)
from app.jobs.manager import (
    get_local_job_manager,
)
from app.services.ingestion.upload_validation import read_bounded_upload_bytes
from app.storage.database import SessionLocal
from app.storage.models import Document, DocumentChunk, ProcessingJob

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Documents"])

MIME_MAP = {
    "pdf": "application/pdf",
    "txt": "text/plain",
    "md": "text/markdown",
    "json": "application/json",
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "html": "text/html",
    "htm": "text/html",
    "svg": "image/svg+xml",
}

SAFE_INLINE_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "text/plain",
        "image/png",
        "image/jpeg",
        "image/webp",
    }
)


def _sanitize_download_filename(raw_filename: str | None) -> str:
    base = os.path.basename((raw_filename or "document").replace("\\", "/"))
    cleaned = "".join(
        ch
        for ch in base
        if ch != '"' and ord(ch) >= 0x20 and ord(ch) != 0x7F and not (0x80 <= ord(ch) <= 0x9F)
    ).strip()
    return cleaned or "document"


def _build_content_disposition(raw_filename: str | None, media_type: str) -> str:
    safe_name = _sanitize_download_filename(raw_filename)
    ascii_fallback = safe_name.encode("ascii", "ignore").decode("ascii").strip() or "document"
    encoded_utf8 = quote(safe_name, safe="")
    disposition = "inline" if media_type.lower() in SAFE_INLINE_MIME_TYPES else "attachment"
    return f'{disposition}; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded_utf8}'


def _serialize_job(job: ProcessingJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "job_type": job.job_type,
        "knowledge_base_id": job.knowledge_base_id,
        "document_id": job.document_id,
        "status": job.status,
        "stage": job.stage,
        "progress_percent": job.progress_percent,
        "message": job.message,
        "error_details": job.error_details,
        "payload_json": dict(job.payload_json or {}),
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "created_at": job.created_at,
    }


def _serialize_chunk(chunk: DocumentChunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "document_id": chunk.document_id,
        "knowledge_base_id": chunk.knowledge_base_id,
        "chunk_index": chunk.chunk_index,
        "page_number": chunk.page_number,
        "section_title": chunk.section_title,
        "sheet_name": chunk.sheet_name,
        "is_table": chunk.is_table,
        "content": chunk.content,
        "char_count": chunk.char_count,
        "metadata_json": dict(chunk.metadata_json or {}),
        "created_at": chunk.created_at,
    }


# ── Knowledge Base Document Endpoints ──────────────────────────────────────────

@router.get("/knowledge-bases/{kb_id}/documents")
def list_knowledge_base_documents(
    kb_id: str,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    _token: str = Depends(verify_desktop_token),
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> list[dict[str, Any]]:
    """List documents belonging to a knowledge base."""
    docs = service.list_documents(
        knowledge_base_id=kb_id,
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    return [d.to_dict() for d in docs]


@router.post("/knowledge-bases/{kb_id}/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_documents(
    kb_id: str,
    files: list[UploadFile] = File(...),
    allow_overwrite: bool = Form(default=False),
    _token: str = Depends(verify_desktop_token),
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> dict[str, Any]:
    """Upload one or more documents into a knowledge base and enqueue ingestion."""
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files provided for upload.")

    uploaded: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for file in files:
        filename = file.filename or "uploaded_file.bin"
        try:
            content = await read_bounded_upload_bytes(file)
            doc = await service.upload_document(
                knowledge_base_id=kb_id,
                file_content=content,
                filename=filename,
                allow_overwrite=allow_overwrite,
            )
            doc_summary = await asyncio.to_thread(service.get_document, kb_id, doc.id)
            uploaded.append(doc_summary.to_dict() if doc_summary else {"id": doc.id, "filename": filename})
        except HTTPException:
            raise
        except DuplicateDocumentError as exc:
            failed.append({
                "filename": filename,
                "error": "DUPLICATE_DOCUMENT",
                "message": str(exc),
                "existing_document_id": exc.existing_document_id,
            })
        except KeyError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Knowledge base not found: {kb_id}")
        except Exception as exc:
            logger.exception("Error uploading file %s to KB %s: %s", filename, kb_id, exc)
            failed.append({
                "filename": filename,
                "error": type(exc).__name__,
                "message": str(exc),
            })

    return {
        "uploaded": uploaded,
        "failed": failed,
        "total_uploaded": len(uploaded),
        "total_failed": len(failed),
    }


# ── Document Inspection Endpoints ─────────────────────────────────────────────

@router.get("/documents/{doc_id}", operation_id="desktop_get_document")
def get_document(
    doc_id: str,
    _token: str = Depends(verify_desktop_token),
) -> Any:
    """Retrieve metadata for a specific document."""
    with SessionLocal() as session:
        doc = session.get(Document, doc_id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
        return {
            "id": doc.id,
            "knowledge_base_id": doc.knowledge_base_id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "file_size_bytes": doc.file_size_bytes,
            "sha256_hash": doc.sha256_hash,
            "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "status": doc.status,
            "error_message": doc.error_message,
            "ocr_applied": doc.ocr_applied,
            "metadata_json": dict(doc.metadata_json or {}),
            "created_at": doc.created_at,
            "updated_at": doc.updated_at,
        }


@router.get("/documents/{doc_id}/chunks", operation_id="desktop_get_document_chunks")
def get_document_chunks(
    doc_id: str,
    _token: str = Depends(verify_desktop_token),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """Inspect paginated chunks extracted from a document for citation preview."""
    with SessionLocal() as session:
        doc = session.get(Document, doc_id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")

        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc_id)
            .order_by(DocumentChunk.chunk_index)
            .offset(offset)
            .limit(limit)
        ).all()

        return {
            "document_id": doc_id,
            "knowledge_base_id": doc.knowledge_base_id,
            "total_chunks": doc.chunk_count or len(chunks),
            "offset": offset,
            "limit": limit,
            "chunks": [_serialize_chunk(c) for c in chunks],
        }


@router.get("/documents/{doc_id}/file", operation_id="desktop_get_document_file")
def get_document_file(
    doc_id: str,
    _token: str = Depends(verify_desktop_token),
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> Response:
    """Stream original document file for in-app citation preview."""
    with SessionLocal() as session:
        doc = session.get(Document, doc_id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
        rel_path = doc.original_rel_path
        filename = doc.filename
        file_type = doc.file_type

    try:
        content = service.file_store.read_by_relative_path(rel_path)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Original document file not found on disk.")

    clean_ext = file_type.lstrip(".").lower() if file_type else Path(filename).suffix.lstrip(".").lower()
    media_type = MIME_MAP.get(clean_ext, "application/octet-stream")

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": _build_content_disposition(filename, media_type),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/documents/{doc_id}", operation_id="desktop_delete_document")
async def delete_document(
    doc_id: str,
    _token: str = Depends(verify_desktop_token),
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> Any:
    """Delete a document across vector store, FTS5 sparse index, local files, and database."""
    def _lookup_kb_id() -> str | None:
        with SessionLocal() as session:
            doc = session.get(Document, doc_id)
            return doc.knowledge_base_id if doc is not None else None

    kb_id = await asyncio.to_thread(_lookup_kb_id)
    if kb_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")

    success = await service.delete_document(kb_id, doc_id)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")

    return {"success": True, "id": doc_id, "knowledge_base_id": kb_id, "message": "Document deleted cleanly."}


@router.post("/documents/{doc_id}/reindex", operation_id="desktop_reindex_document")
async def reindex_document(
    doc_id: str,
    _token: str = Depends(verify_desktop_token),
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> Any:
    """Re-enqueue single-document ingestion in its desktop Knowledge Base."""
    def _lookup_doc() -> tuple[str, str] | None:
        with SessionLocal() as session:
            doc = session.get(Document, doc_id)
            if doc is None:
                return None
            return doc.knowledge_base_id, doc.filename

    found = await asyncio.to_thread(_lookup_doc)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {doc_id}")
    kb_id, filename = found

    try:
        job_id = await service.reindex_document(kb_id, doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    return {
        "id": doc_id,
        "knowledge_base_id": kb_id,
        "filename": filename,
        "status": "QUEUED",
        "job_id": job_id,
    }


# ── Background Processing Jobs Endpoints ──────────────────────────────────────

@router.get("/jobs")
def list_jobs(
    knowledge_base_id: str | None = Query(default=None),
    document_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _token: str = Depends(verify_desktop_token),
) -> list[dict[str, Any]]:
    """List background processing jobs (ingestion, reindexing)."""
    with SessionLocal() as session:
        stmt = select(ProcessingJob)
        if knowledge_base_id:
            stmt = stmt.where(ProcessingJob.knowledge_base_id == knowledge_base_id)
        if document_id:
            stmt = stmt.where(ProcessingJob.document_id == document_id)
        if status_filter:
            stmt = stmt.where(ProcessingJob.status == status_filter.strip().upper())

        stmt = stmt.order_by(ProcessingJob.created_at.desc()).offset(offset).limit(limit)
        jobs = session.scalars(stmt).all()
        return [_serialize_job(j) for j in jobs]


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    _token: str = Depends(verify_desktop_token),
) -> dict[str, Any]:
    """Retrieve live execution status, stage, and progress of a background job."""
    with SessionLocal() as session:
        job = session.get(ProcessingJob, job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")
        return _serialize_job(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    _token: str = Depends(verify_desktop_token),
) -> dict[str, Any]:
    """Cooperatively cancel an active or queued background job."""
    try:
        manager = get_local_job_manager()
    except RuntimeError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Job manager is not running.")

    cancelled = await manager.cancel(job_id)
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job {job_id} could not be cancelled (it may have already finished).",
        )
    return {"success": True, "job_id": job_id, "status": "CANCELLED"}


@router.post("/jobs/{job_id}/retry")
async def retry_job(
    job_id: str,
    _token: str = Depends(verify_desktop_token),
) -> dict[str, Any]:
    """Retry a failed or cancelled processing job."""
    try:
        manager = get_local_job_manager()
    except RuntimeError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Job manager is not running.")

    try:
        new_job_id = await manager.retry_job(job_id)
        return {
            "success": True,
            "original_job_id": job_id,
            "new_job_id": new_job_id,
            "status": "PENDING",
            "message": "Job resubmitted successfully.",
        }
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
