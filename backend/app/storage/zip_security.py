"""Hardened streaming ZIP validation and extraction primitives for Quantiva.

Shared by portable Knowledge Base archives (.qkb.zip), KB import routes, and
workspace backup/restore archives to enforce uniform defense against:
- Zip-slip path traversal (`..`, absolute paths, Windows drive letters, NUL bytes)
- Symlink / special POSIX file extraction (`stat.S_ISLNK`, FIFO/dev/socket)
- Duplicate-entry zip smuggling (including case-insensitive collisions on Windows)
- Zip bombs (per-entry cap, cumulative total cap, and live compression ratio cap)
- Unbounded memory exhaustion (64 KiB streaming hash & disk extraction)
"""
from __future__ import annotations

import hashlib
import shutil
import stat
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
import zipfile

ARCHIVE_READ_CHUNK_BYTES = 64 * 1024  # 64 KiB
MAX_ARCHIVE_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
MAX_ARCHIVE_ENTRY_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_ARCHIVE_TOTAL_BYTES = 1024 * 1024 * 1024  # 1 GiB
MAX_COMPRESSION_RATIO = 100.0
RATIO_CHECK_MIN_BYTES = 1024 * 1024  # 1 MiB threshold avoids tiny JSON false positives
MAX_METADATA_ENTRY_BYTES = 16 * 1024 * 1024  # 16 MiB cap for manifest JSON


class ZipSecurityError(ValueError):
    """Raised when an archive violates path, symlink, size, or ratio invariants."""


def validate_archive_member_info(member: zipfile.ZipInfo) -> str:
    """Validate one ZipInfo record and return its clean normalized POSIX relative path."""
    raw_name = member.filename
    if not isinstance(raw_name, str) or not raw_name:
        raise ZipSecurityError("Path traversal detected in empty archive entry name")

    if "\x00" in raw_name:
        raise ZipSecurityError(
            f"Path traversal detected in archive entry (NUL byte): '{raw_name}'"
        )

    if member.flag_bits & 0x1:
        raise ZipSecurityError(
            f"Encrypted archive member is not supported: '{raw_name}'"
        )

    mode = member.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ZipSecurityError(
            f"Unsafe symlink archive entry rejected: '{raw_name}'"
        )
    file_type = stat.S_IFMT(mode)
    if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ZipSecurityError(
            f"Unsafe special file archive entry rejected: '{raw_name}'"
        )

    if raw_name.startswith(("/", "\\")):
        raise ZipSecurityError(
            f"Path traversal detected in absolute archive entry: '{raw_name}'"
        )

    normalized = raw_name.replace("\\", "/")
    if ":" in normalized:
        raise ZipSecurityError(
            f"Path traversal detected in archive drive/colon entry: '{raw_name}'"
        )

    raw_segments = [seg for seg in normalized.split("/") if seg != ""]
    if not raw_segments:
        raise ZipSecurityError(
            f"Path traversal detected in archive entry: '{raw_name}'"
        )

    if any(seg in (".", "..") for seg in raw_segments):
        raise ZipSecurityError(
            f"Path traversal detected in archive entry: '{raw_name}'"
        )

    posix_parts = PurePosixPath(normalized).parts
    if ".." in posix_parts or "." in posix_parts:
        raise ZipSecurityError(
            f"Path traversal detected in archive entry: '{raw_name}'"
        )

    return "/".join(raw_segments)


def safe_resolve_relative(root: Path, relative: str | Path) -> Path:
    """Resolve *relative* inside *root*, rejecting traversal, drive prefixes, and escapes."""
    rel_text = str(relative)
    if "\x00" in rel_text or rel_text.startswith(("/", "\\")) or ":" in rel_text:
        raise ZipSecurityError(
            f"Path traversal detected in relative archive path: '{rel_text}'"
        )

    normalized = rel_text.replace("\\", "/")
    segments = [seg for seg in normalized.split("/") if seg != ""]
    if not segments or any(seg in (".", "..") for seg in segments):
        raise ZipSecurityError(
            f"Path traversal detected in relative archive path: '{rel_text}'"
        )

    base = Path(root).expanduser().resolve()
    candidate = (base / Path(*segments)).resolve()
    if not candidate.is_relative_to(base):
        raise ZipSecurityError(
            f"Path traversal detected: '{rel_text}' escapes extraction root"
        )
    return candidate


def _check_ratio_limit(
    raw_name: str,
    uncompressed_bytes: int,
    compressed_bytes: int,
    *,
    max_compression_ratio: float,
    ratio_check_min_bytes: int,
) -> None:
    if compressed_bytes <= 0 and uncompressed_bytes > 1024:
        raise ZipSecurityError(
            f"Suspicious zero compressed size in archive entry '{raw_name}'"
        )
    if uncompressed_bytes >= ratio_check_min_bytes:
        ratio = uncompressed_bytes / max(compressed_bytes, 1)
        if ratio > max_compression_ratio:
            raise ZipSecurityError(
                f"Archive entry '{raw_name}' exceeds maximum compression ratio "
                f"({ratio:.1f}:1 > {max_compression_ratio:.0f}:1)"
            )


def validate_zip_members(
    zf: zipfile.ZipFile,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
) -> list[zipfile.ZipInfo]:
    """Validate path safety, symlink bits, duplicates, and declared size/ratio bounds."""
    members = zf.infolist()
    seen_files: set[str] = set()
    total_declared = 0

    for member in members:
        clean_posix = validate_archive_member_info(member)
        if member.is_dir():
            continue

        fold_key = clean_posix.casefold()
        if fold_key in seen_files:
            raise ZipSecurityError(
                f"Duplicate archive entry rejected: '{member.filename}'"
            )
        seen_files.add(fold_key)

        if member.file_size < 0 or member.file_size > max_entry_bytes:
            raise ZipSecurityError(
                f"Archive entry '{member.filename}' exceeds maximum allowed size "
                f"({member.file_size} > {max_entry_bytes} bytes)"
            )

        total_declared += member.file_size
        if total_declared > max_total_bytes:
            raise ZipSecurityError(
                f"Archive total uncompressed size exceeds maximum allowed "
                f"({total_declared} > {max_total_bytes} bytes)"
            )

        _check_ratio_limit(
            member.filename,
            member.file_size,
            member.compress_size,
            max_compression_ratio=max_compression_ratio,
            ratio_check_min_bytes=ratio_check_min_bytes,
        )

    return members


def iter_zip_member_chunks(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    *,
    total_bytes_counter: list[int] | None = None,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
    chunk_bytes: int = ARCHIVE_READ_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Stream *member* in chunks while enforcing live byte and compression ratio caps."""
    validate_archive_member_info(member)
    entry_bytes = 0
    counter = total_bytes_counter if total_bytes_counter is not None else [0]

    with zf.open(member, "r") as source:
        while chunk := source.read(chunk_bytes):
            chunk_len = len(chunk)
            entry_bytes += chunk_len
            counter[0] += chunk_len

            if entry_bytes > max_entry_bytes:
                raise ZipSecurityError(
                    f"Archive entry '{member.filename}' exceeds maximum decompressed size "
                    f"({entry_bytes} > {max_entry_bytes} bytes)"
                )
            if counter[0] > max_total_bytes:
                raise ZipSecurityError(
                    f"Archive total decompressed size exceeds maximum allowed "
                    f"({counter[0]} > {max_total_bytes} bytes)"
                )
            _check_ratio_limit(
                member.filename,
                entry_bytes,
                member.compress_size,
                max_compression_ratio=max_compression_ratio,
                ratio_check_min_bytes=ratio_check_min_bytes,
            )
            yield chunk


def stream_hash_zip_member(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    *,
    total_bytes_counter: list[int] | None = None,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
    chunk_bytes: int = ARCHIVE_READ_CHUNK_BYTES,
) -> str:
    """Compute SHA-256 hex digest of *member* in 64 KiB streaming chunks."""
    hasher = hashlib.sha256()
    for chunk in iter_zip_member_chunks(
        zf,
        member,
        total_bytes_counter=total_bytes_counter,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
        chunk_bytes=chunk_bytes,
    ):
        hasher.update(chunk)
    return hasher.hexdigest()


def read_zip_member_bounded(
    zf: zipfile.ZipFile,
    member_or_name: zipfile.ZipInfo | str,
    *,
    max_bytes: int = MAX_METADATA_ENTRY_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
    chunk_bytes: int = ARCHIVE_READ_CHUNK_BYTES,
) -> bytes:
    """Read a JSON/text archive member into memory strictly bounded by *max_bytes*."""
    member = (
        member_or_name
        if isinstance(member_or_name, zipfile.ZipInfo)
        else zf.getinfo(member_or_name)
    )
    validate_archive_member_info(member)
    if member.file_size > max_bytes:
        raise ZipSecurityError(
            f"Archive entry '{member.filename}' exceeds bounded read limit "
            f"({member.file_size} > {max_bytes} bytes)"
        )
    buf = bytearray()
    for chunk in iter_zip_member_chunks(
        zf,
        member,
        max_entry_bytes=max_bytes,
        max_total_bytes=max_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
        chunk_bytes=chunk_bytes,
    ):
        buf.extend(chunk)
    return bytes(buf)


def _assert_no_symlink_parents(root: Path, directory: Path) -> None:
    """Verify no directory component between *root* and *directory* is a symlink."""
    current = directory
    while current != root:
        if current.is_symlink():
            raise ZipSecurityError(
                f"Path traversal detected through symlink directory: '{current}'"
            )
        parent = current.parent
        if parent == current:
            break
        current = parent


def safe_extract_zip(
    zf: zipfile.ZipFile,
    destination: Path,
    *,
    exclude: set[str] | frozenset[str] = frozenset(),
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
    ratio_check_min_bytes: int = RATIO_CHECK_MIN_BYTES,
    chunk_bytes: int = ARCHIVE_READ_CHUNK_BYTES,
) -> int:
    """Validate and extract *zf* into *destination* without calling ZipFile.extract()."""
    members = validate_zip_members(
        zf,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
        max_compression_ratio=max_compression_ratio,
        ratio_check_min_bytes=ratio_check_min_bytes,
    )
    dest_root = Path(destination).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    total_bytes_counter = [0]

    for member in members:
        if member.filename in exclude:
            continue

        target = safe_resolve_relative(dest_root, member.filename)
        if not target.is_relative_to(dest_root):
            raise ZipSecurityError(
                f"Path traversal detected: '{member.filename}' escapes '{dest_root}'"
            )

        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_parents(dest_root, target.parent)
        if target.exists() and target.is_symlink():
            raise ZipSecurityError(
                f"Refusing to overwrite symlink target: '{member.filename}'"
            )

        with open(target, "wb") as sink:
            for chunk in iter_zip_member_chunks(
                zf,
                member,
                total_bytes_counter=total_bytes_counter,
                max_entry_bytes=max_entry_bytes,
                max_total_bytes=max_total_bytes,
                max_compression_ratio=max_compression_ratio,
                ratio_check_min_bytes=ratio_check_min_bytes,
                chunk_bytes=chunk_bytes,
            ):
                sink.write(chunk)

    return total_bytes_counter[0]


def atomic_replace_directory(staging_source: Path, live_target: Path) -> None:
    """Swap *staging_source* into *live_target* only after staging succeeds, with rollback."""
    backup_dir: Path | None = None
    if live_target.exists():
        backup_dir = live_target.parent / f".{live_target.name}_old_{hash(staging_source) & 0xFFFFFFFF:08x}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(str(live_target), str(backup_dir))

    try:
        shutil.copytree(
            staging_source,
            live_target,
            ignore=shutil.ignore_patterns(".lock"),
        )
    except BaseException:
        if live_target.exists():
            shutil.rmtree(live_target, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists():
            shutil.move(str(backup_dir), str(live_target))
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


__all__ = [
    "ARCHIVE_READ_CHUNK_BYTES",
    "MAX_ARCHIVE_ENTRY_BYTES",
    "MAX_ARCHIVE_TOTAL_BYTES",
    "MAX_ARCHIVE_UPLOAD_BYTES",
    "MAX_COMPRESSION_RATIO",
    "MAX_METADATA_ENTRY_BYTES",
    "RATIO_CHECK_MIN_BYTES",
    "ZipSecurityError",
    "atomic_replace_directory",
    "iter_zip_member_chunks",
    "read_zip_member_bounded",
    "safe_extract_zip",
    "safe_resolve_relative",
    "stream_hash_zip_member",
    "validate_archive_member_info",
    "validate_zip_members",
]
