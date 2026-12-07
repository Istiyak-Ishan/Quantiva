"""Bounded reads, structural checks, and optional ClamAV malware scanning."""
import asyncio
from io import BytesIO
from pathlib import PurePath
import socket
import struct
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException, UploadFile

from app.config import settings
from app.ingestion.extractor import validate_office_zip_archive
from app.ingestion.types import DocumentValidationError

UPLOAD_STREAM_CHUNK_BYTES = 64 * 1024

TYPES = {
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _clamav_scan(data: bytes) -> None:
    """Scan bytes with clamd's INSTREAM protocol and fail closed on errors."""
    if not settings.CLAMAV_HOST:
        return
    try:
        with socket.create_connection(
            (settings.CLAMAV_HOST, settings.CLAMAV_PORT),
            timeout=settings.CLAMAV_TIMEOUT_SECONDS,
        ) as connection:
            connection.sendall(b"zINSTREAM\0")
            for offset in range(0, len(data), 64 * 1024):
                chunk = data[offset:offset + 64 * 1024]
                connection.sendall(struct.pack("!I", len(chunk)) + chunk)
            connection.sendall(struct.pack("!I", 0))
            response = connection.recv(4096).decode("utf-8", errors="replace")
    except OSError:
        raise HTTPException(status_code=503, detail="Malware scanner unavailable")
    if "FOUND" in response:
        raise HTTPException(status_code=400, detail="Document failed malware scanning")
    if "OK" not in response:
        raise HTTPException(status_code=503, detail="Malware scanner returned an invalid response")


async def read_bounded_upload_bytes(
    file: UploadFile,
    *,
    max_bytes: int | None = None,
    chunk_bytes: int = UPLOAD_STREAM_CHUNK_BYTES,
    allow_empty: bool = False,
) -> bytes:
    """Read an UploadFile in bounded 64 KiB chunks, failing with HTTP 413 as soon as exceeded."""
    limit = int(settings.MAX_UPLOAD_BYTES if max_bytes is None else max_bytes)
    data = bytearray()
    while block := await file.read(chunk_bytes):
        if len(data) + len(block) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Document exceeds the server upload limit of {limit} bytes",
            )
        data.extend(block)
    if not data and not allow_empty:
        raise HTTPException(status_code=400, detail="Empty documents are not supported")
    return bytes(data)


async def read_validated_upload(file: UploadFile) -> tuple[bytes, str, str]:
    filename = (file.filename or "").replace("\\", "/").split("/")[-1]
    suffix = PurePath(filename).suffix.lower()
    mime = TYPES.get(suffix)
    if not mime or mime != file.content_type:
        raise HTTPException(status_code=400, detail="Filename and supported content type must match")
    data = await read_bounded_upload_bytes(file)
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF signature")
    if suffix in {".csv", ".txt", ".md", ".markdown"}:
        try:
            text = data.decode("utf-8-sig")
            if "\x00" in text:
                raise ValueError("Binary content")
        except (UnicodeDecodeError, ValueError):
            raise HTTPException(status_code=400, detail="Text documents must contain valid UTF-8 text")
    if suffix in {".xlsx", ".docx"}:
        try:
            with ZipFile(BytesIO(data)) as archive:
                expected = "word/document.xml" if suffix == ".docx" else "xl/workbook.xml"
                validate_office_zip_archive(
                    archive,
                    max_uncompressed_bytes=settings.MAX_UPLOAD_BYTES * 8,
                    expected_member=expected,
                )
        except (BadZipFile, DocumentValidationError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid or oversized Office document archive")
    await asyncio.to_thread(_clamav_scan, data)
    return data, filename, mime
