"""Structure-aware chunking with canonical metadata and stable hashes.

Chunk boundaries strictly preserve document structure to maximize citation
groundedness and prevent table/sentence fragmentation:

* Consecutive headings and prose blocks within the same page & section are
  coalesced so section headings are never stranded as contextless orphan chunks.
* Markdown tables are never split mid-row or mid-cell and never fall back to
  naive character slicing. Large tables split strictly on row boundaries with
  every resulting chunk repeating the table preamble, header row, and divider.
* Short lead-in captions preceding an embedded table stay bound to their table.
* Fenced code blocks are never split when small, and keep balanced fences on
  line boundaries when large.
* Prose splits strictly on paragraph -> heading -> list -> sentence boundaries
  (avoiding splits inside decimals/abbreviations) with whole-sentence overlap,
  and continuation chunks preserve their section heading prefix.
* Chunk-level SHA-256 deduplication runs before indices are assigned so
  ``chunk_index`` always matches list position.
"""
from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Sequence

from app.ingestion.cleaner import compute_content_hash
from app.ingestion.types import DocumentChunkPayload, ExtractedBlock

__all__ = ["chunk_blocks"]

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
# Supports both single-column (`| --- |`) and multi-column GFM table dividers.
_TABLE_DELIMITER_RE = re.compile(
    r"^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\|?\s*$"
    r"|^\s*\|\s*:?-{1,}:?\s*\|\s*$"
)
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
# Split on sentence-ending punctuation followed by whitespace, avoiding common
# abbreviations (Mr., Dr., Ltd., Inc., No., vs., e.g., i.e., Fig.) and decimals.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bVs)(?<!\bvs)(?<!\bNo)(?<!\bInc)"
    r"(?<!\bLtd)(?<!\bFig)(?<!\bSec)(?<!\bJan)(?<!\bFeb)(?<!\bMar)(?<!\bApr)"
    r"(?<!\bAug)(?<!\bSep)(?<!\bOct)(?<!\bNov)(?<!\bDec)"
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\d)(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9\u00C0-\u024F])"
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_MAX_CAPTION_CHARS = 240
_CHUNK_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://quantiva.local/chunk")


def _is_fence_start(line: str) -> bool:
    return bool(_FENCE_RE.match(line))


def _is_heading_line(line: str) -> bool:
    return bool(_HEADING_RE.match(line))


def _is_table_delimiter(line: str) -> bool:
    return bool(_TABLE_DELIMITER_RE.match(line))


def _has_unescaped_pipe(line: str) -> bool:
    return bool(_UNESCAPED_PIPE_RE.search(line))


def _is_table_start(lines: Sequence[str], index: int) -> bool:
    return (
        index + 1 < len(lines)
        and _has_unescaped_pipe(lines[index])
        and _is_table_delimiter(lines[index + 1])
    )


def _split_table_cells(row: str) -> list[str]:
    """Split a Markdown table row into cells without breaking escaped pipes."""
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    if not stripped:
        return []
    return [cell.strip() for cell in _UNESCAPED_PIPE_RE.split(stripped)]


# ── Sentence- and structure-aware prose splitting ─────────────────────────────

def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into complete sentences without breaking decimals/abbreviations."""
    normalized = paragraph.strip()
    if not normalized:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(normalized) if p.strip()]
    return parts or [normalized]


def _split_oversized_sentence(sentence: str, chunk_size: int) -> list[str]:
    """Split a single sentence exceeding chunk_size on clause then word boundaries."""
    if len(sentence) <= chunk_size:
        return [sentence]

    # Prefer clause boundaries (; or ,) before bare spaces.
    for delim in ("; ", ", ", " "):
        tokens = sentence.split(delim)
        if len(tokens) == 1:
            continue
        pieces: list[str] = []
        current = ""
        for idx, token in enumerate(tokens):
            piece = token if idx == len(tokens) - 1 else token + delim.rstrip()
            candidate = f"{current} {piece}".strip() if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                if len(piece) <= chunk_size:
                    current = piece
                else:
                    # Recurse to a finer delimiter or last-resort hard slice
                    sub = (
                        _split_oversized_sentence(piece, chunk_size)
                        if delim != " "
                        else [
                            piece[i : i + chunk_size]
                            for i in range(0, len(piece), chunk_size)
                        ]
                    )
                    pieces.extend(sub[:-1])
                    current = sub[-1] if sub else ""
        if current:
            pieces.append(current)
        if pieces:
            return pieces

    return [sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)]


def _prose_units(text: str, chunk_size: int) -> list[tuple[str, str]]:
    """Decompose prose into ordered ``(separator, unit_text)`` atomic units.

    Paragraphs stay intact when <= chunk_size.  Headings bind forward to the
    following paragraph/unit so a heading is never stranded at a chunk tail.
    """
    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    units: list[tuple[str, str]] = []

    for para in raw_paragraphs:
        if len(para) <= chunk_size:
            units.append(("\n\n", para))
            continue

        lines = [ln.rstrip() for ln in para.splitlines() if ln.strip()]
        if len(lines) > 1 and all(
            _LIST_ITEM_RE.match(ln) or _is_heading_line(ln) for ln in lines
        ):
            for idx, ln in enumerate(lines):
                sep = "\n\n" if idx == 0 else "\n"
                if len(ln) <= chunk_size:
                    units.append((sep, ln))
                else:
                    for s_idx, piece in enumerate(_split_oversized_sentence(ln, chunk_size)):
                        units.append((sep if s_idx == 0 else " ", piece))
            continue

        # Split oversized paragraph on complete sentences, preserving line breaks.
        for line_idx, line in enumerate(lines):
            sentences = _split_sentences(line)
            for s_idx, sent in enumerate(sentences):
                sep = "\n\n" if (line_idx == 0 and s_idx == 0) else ("\n" if s_idx == 0 else " ")
                if len(sent) <= chunk_size:
                    units.append((sep, sent))
                else:
                    for sub_idx, piece in enumerate(_split_oversized_sentence(sent, chunk_size)):
                        units.append((sep if sub_idx == 0 else " ", piece))

    return units


def _trailing_sentence_overlap(chunk_text: str, max_overlap: int) -> str:
    """Return whole trailing sentence(s) up to *max_overlap* chars (never mid-word)."""
    if max_overlap <= 0 or not chunk_text:
        return ""
    sentences = _split_sentences(chunk_text)
    if not sentences:
        return ""
    selected: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        # Never carry a bare Markdown heading backwards as overlap.
        if _is_heading_line(sentence):
            break
        added = len(sentence) + (1 if selected else 0)
        if total + added > max_overlap:
            break
        selected.append(sentence)
        total += added
    selected.reverse()
    return " ".join(selected).strip()


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split prose on paragraph/heading/sentence boundaries with whole-sentence overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    effective_overlap = max(0, min(chunk_overlap, max(0, chunk_size // 3)))
    units = _prose_units(stripped, chunk_size)
    if not units:
        return [stripped]

    chunks: list[str] = []
    current_parts: list[tuple[str, str]] = []
    current_len = 0

    def render(parts: Sequence[tuple[str, str]]) -> str:
        out: list[str] = []
        for idx, (sep, unit) in enumerate(parts):
            if idx == 0:
                out.append(unit)
            else:
                out.append(sep + unit)
        return "".join(out).strip()

    def flush(carry_heading: tuple[str, str] | None = None) -> None:
        nonlocal current_parts, current_len
        if not current_parts:
            return
        rendered = render(current_parts)
        if rendered:
            chunks.append(rendered)
        overlap_text = (
            _trailing_sentence_overlap(rendered, effective_overlap)
            if carry_heading is None
            else ""
        )
        current_parts = []
        current_len = 0
        if overlap_text:
            current_parts.append(("\n\n", overlap_text))
            current_len = len(overlap_text)
        if carry_heading is not None:
            sep = "\n\n" if current_parts else ""
            current_parts.append((sep or "\n\n", carry_heading[1]))
            current_len += len(sep) + len(carry_heading[1])

    for sep, unit in units:
        add_len = len(unit) if not current_parts else len(sep) + len(unit)
        if current_parts and current_len + add_len > chunk_size:
            # Never leave a Markdown heading stranded as the last unit of a chunk.
            trailing_heading: tuple[str, str] | None = None
            if len(current_parts) > 1 and _is_heading_line(current_parts[-1][1]):
                trailing_heading = current_parts.pop()
            flush(carry_heading=trailing_heading)
            add_len = len(unit) if not current_parts else len(sep) + len(unit)
            # If overlap + new unit still overflows chunk_size, drop overlap cleanly.
            if current_parts and current_len + add_len > chunk_size:
                current_parts = []
                current_len = 0
                add_len = len(unit)
        current_parts.append((sep, unit))
        current_len += add_len

    flush()
    return [piece for piece in chunks if piece.strip()]


# ── Markdown table splitting ──────────────────────────────────────────────────

def _table_parts(text: str) -> tuple[list[str], str, str, list[str], list[str]] | None:
    """Return ``(preamble, header, divider, rows, tail)`` for a table block."""
    lines = text.splitlines()
    start = next(
        (index for index in range(len(lines)) if _is_table_start(lines, index)),
        None,
    )

    if start is None:
        # Fallback for pipe-delimited rows lacking an explicit GFM divider.
        start = next(
            (index for index, line in enumerate(lines) if _has_unescaped_pipe(line)),
            None,
        )
        if start is None:
            return None
        header = lines[start].strip()
        if not header.startswith("|"):
            header = "| " + header.strip("|").strip() + " |"
        col_count = max(1, len(_split_table_cells(header)))
        divider = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        body_start = start + 1
    else:
        header = lines[start].strip()
        divider = lines[start + 1].strip()
        body_start = start + 2

    preamble = [line.rstrip() for line in lines[:start] if line.strip()]
    rows: list[str] = []
    index = body_start
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            break
        if not _has_unescaped_pipe(line):
            break
        rows.append(line.strip())
        index += 1
    tail = [line.rstrip() for line in lines[index:] if line.strip()]
    return preamble, header, divider, rows, tail


def _split_markdown_table(
    text: str,
    chunk_size: int,
    chunk_overlap: int = 0,
) -> list[tuple[str, str]]:
    """Split a Markdown table strictly on complete row boundaries.

    Every emitted table chunk repeats ``[preamble +] header + divider`` and
    NEVER slices a data row mid-cell or falls back to raw character splitting.
    Trailing footnotes that do not fit on the final table chunk are emitted as
    clean prose fragments (``"text"``) instead of headerless ``is_table`` rows.
    """
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [("table", stripped)]

    parts = _table_parts(stripped)
    if parts is None:
        return [("text", piece) for piece in _split_text(stripped, chunk_size, chunk_overlap)]
    preamble, header, divider, rows, tail = parts

    prefix = ("\n".join(preamble) + "\n\n") if preamble else ""
    header_block = f"{header}\n{divider}"
    base = f"{prefix}{header_block}"

    if not rows:
        return [("table", stripped)]

    chunks: list[tuple[str, str]] = []
    current: list[str] = []
    current_length = len(base)

    def flush() -> None:
        nonlocal current, current_length
        if current:
            chunks.append(("table", base + "\n" + "\n".join(current)))
            current = []
            current_length = len(base)

    for row in rows:
        row_length = len(row) + 1
        if current and current_length + row_length > chunk_size:
            flush()
        # Keep every individual row atomic with its header + divider even if a
        # single wide row + header exceeds chunk_size, so numbers/columns are
        # never torn apart across chunks.
        if not current and len(base) + row_length > chunk_size:
            chunks.append(("table", base + "\n" + row))
            continue
        current.append(row)
        current_length += row_length

    flush()

    if tail:
        tail_text = "\n".join(tail)
        if chunks and len(chunks[-1][1]) + len(tail_text) + 2 <= chunk_size:
            chunks[-1] = ("table", chunks[-1][1] + "\n\n" + tail_text)
        else:
            for piece in _split_text(tail_text, chunk_size, chunk_overlap):
                chunks.append(("text", piece))

    return chunks


# ── Code block splitting ──────────────────────────────────────────────────────

def _split_code_block(text: str, chunk_size: int) -> list[str]:
    """Split a large fenced code block on line boundaries with balanced fences."""
    stripped = text.strip("\n")
    if len(stripped) <= chunk_size:
        return [stripped]

    lines = stripped.splitlines()
    opening_match = _FENCE_RE.match(lines[0]) if lines else None
    if opening_match is None:
        return _split_text(stripped, chunk_size, 0)

    fence = opening_match.group(1)
    opening = lines[0].strip()
    has_closing = (
        len(lines) > 1
        and lines[-1].strip().startswith(fence[0] * len(fence))
    )
    closing = lines[-1].strip() if has_closing else fence
    body = lines[1:-1] if has_closing else lines[1:]
    budget = chunk_size - len(opening) - len(closing) - 2
    if budget < 1:
        return [stripped]

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    def flush() -> None:
        nonlocal current, current_length
        if not current:
            return
        chunks.append("\n".join([opening, *current, closing]))
        current = []
        current_length = 0

    for line in body:
        pieces = (
            [line]
            if len(line) <= budget
            else [line[offset : offset + budget] for offset in range(0, len(line), budget)]
        )
        for piece in pieces:
            piece_length = len(piece) + 1
            if current and current_length + piece_length > budget:
                flush()
            current.append(piece)
            current_length += piece_length

    flush()
    return chunks or [stripped]


# ── Protected-segment detection ───────────────────────────────────────────────

def _extract_table_caption(prose_lines: list[str]) -> tuple[list[str], list[str]]:
    """Detach a short immediately-preceding caption/lead-in line for a Markdown table."""
    trimmed = list(prose_lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    if not trimmed:
        return prose_lines, []

    # Find the last contiguous paragraph before the table.
    para_start = len(trimmed) - 1
    while para_start > 0 and trimmed[para_start - 1].strip():
        para_start -= 1

    candidate_lines = trimmed[para_start:]
    candidate_text = "\n".join(candidate_lines).strip()
    is_short_caption = (
        len(candidate_text) <= _MAX_CAPTION_CHARS
        and len(candidate_lines) <= 3
        and (
            candidate_text.endswith(":")
            or _is_heading_line(candidate_lines[0])
            or len(_split_sentences(candidate_text)) == 1
        )
    )
    if is_short_caption:
        return trimmed[:para_start], candidate_lines
    return prose_lines, []


def _protected_segments(text: str) -> list[tuple[str, str]]:
    """Identify fenced code and Markdown tables inside prose, keeping table captions attached."""
    lines = text.splitlines()
    segments: list[tuple[str, str]] = []
    prose: list[str] = []
    index = 0

    def flush_prose() -> None:
        nonlocal prose
        if prose:
            value = "\n".join(prose).strip()
            if value:
                segments.append(("text", value))
            prose = []

    while index < len(lines):
        line = lines[index]

        if _is_fence_start(line):
            flush_prose()
            fence_start = line
            fence_match = _FENCE_RE.match(line)
            fence_token = fence_match.group(1) if fence_match else "```"
            code_lines = [line]
            index += 1
            while index < len(lines):
                code_lines.append(lines[index])
                if lines[index].strip().startswith(fence_token[0] * len(fence_token)):
                    index += 1
                    break
                index += 1
            if not code_lines[-1].strip().startswith(fence_token[0] * len(fence_token)):
                code_lines.append(fence_token)
            segments.append(("code", "\n".join([fence_start, *code_lines[1:]]).strip("\n")))
            continue

        if _is_table_start(lines, index):
            remaining_prose, caption_lines = _extract_table_caption(prose)
            prose = remaining_prose
            flush_prose()
            table_lines = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines):
                candidate = lines[index]
                if not candidate.strip() or not _has_unescaped_pipe(candidate):
                    break
                table_lines.append(candidate)
                index += 1
            if caption_lines:
                table_text = "\n".join(caption_lines).strip() + "\n\n" + "\n".join(table_lines)
            else:
                table_text = "\n".join(table_lines)
            segments.append(("table", table_text))
            continue

        prose.append(line)
        index += 1

    flush_prose()
    return segments


# ── Same-page / same-section block coalescing ─────────────────────────────────

def _is_standalone_heading_block(block: ExtractedBlock) -> bool:
    if block.block_type != "text":
        return False
    if block.metadata and block.metadata.get("heading_level"):
        return True
    lines = [ln.strip() for ln in (block.text or "").splitlines() if ln.strip()]
    return len(lines) == 1 and _is_heading_line(lines[0])


def _block_section_key(block: ExtractedBlock) -> tuple[int | None, str | None, str | None, str | None]:
    return (
        block.page_number,
        block.section_path,
        block.section_title,
        block.sheet_name,
    )


def _coalesce_blocks(blocks: Sequence[ExtractedBlock], chunk_size: int) -> list[ExtractedBlock]:
    """Bind standalone headings to following prose/tables and merge small same-section prose."""
    coalesced: list[ExtractedBlock] = []
    pending_heading: ExtractedBlock | None = None
    seen_block_hashes: set[str] = set()

    for block in blocks:
        text = (block.text or "").strip()
        if not text:
            continue
        block_hash = compute_content_hash(text)
        if block_hash in seen_block_hashes:
            continue
        seen_block_hashes.add(block_hash)

        if _is_standalone_heading_block(block):
            if pending_heading is not None:
                # Two consecutive headings (e.g., H1 followed immediately by H2)
                if pending_heading.page_number == block.page_number:
                    pending_heading = ExtractedBlock(
                        text=f"{pending_heading.text.strip()}\n\n{text}",
                        block_type="text",
                        page_number=block.page_number,
                        section_path=block.section_path or pending_heading.section_path,
                        section_title=block.section_title or pending_heading.section_title,
                        sheet_name=block.sheet_name,
                        metadata=dict(block.metadata),
                    )
                    continue
                coalesced.append(pending_heading)
            pending_heading = block
            continue

        if pending_heading is not None:
            same_page = pending_heading.page_number == block.page_number
            same_section = (
                pending_heading.section_path == block.section_path
                or pending_heading.section_title == block.section_title
            )
            if same_page and same_section and block.block_type == "text":
                merged_text = f"{pending_heading.text.strip()}\n\n{text}"
                block = ExtractedBlock(
                    text=merged_text,
                    block_type=block.block_type,
                    page_number=block.page_number,
                    section_path=block.section_path or pending_heading.section_path,
                    section_title=block.section_title or pending_heading.section_title,
                    sheet_name=block.sheet_name,
                    row_range=block.row_range,
                    table_headers=block.table_headers,
                    metadata=dict(block.metadata),
                )
                pending_heading = None
            elif (
                same_page
                and same_section
                and block.block_type == "table"
                and block.sheet_name is None
            ):
                # Bind document heading (DOCX/MD/PDF) as table preamble while
                # keeping pure Excel/CSV sheet tables header-first.
                merged_text = f"{pending_heading.text.strip()}\n\n{text}"
                block = ExtractedBlock(
                    text=merged_text,
                    block_type="table",
                    page_number=block.page_number,
                    section_path=block.section_path or pending_heading.section_path,
                    section_title=block.section_title or pending_heading.section_title,
                    sheet_name=block.sheet_name,
                    row_range=block.row_range,
                    table_headers=block.table_headers,
                    metadata=dict(block.metadata),
                )
                pending_heading = None
            else:
                coalesced.append(pending_heading)
                pending_heading = None

        # Merge consecutive small prose blocks on the same page & section so
        # adjacent sentences/paragraphs aren't fragmented into tiny orphan chunks.
        if (
            coalesced
            and block.block_type == "text"
            and coalesced[-1].block_type == "text"
            and _block_section_key(coalesced[-1]) == _block_section_key(block)
            and len(coalesced[-1].text) + len(text) + 2 <= chunk_size
            and not _is_fence_start(text)
            and not _is_table_start(text.splitlines(), 0)
        ):
            prev = coalesced[-1]
            coalesced[-1] = ExtractedBlock(
                text=f"{prev.text.strip()}\n\n{text}",
                block_type="text",
                page_number=prev.page_number,
                section_path=prev.section_path,
                section_title=prev.section_title,
                sheet_name=prev.sheet_name,
                metadata=dict(prev.metadata),
            )
            continue

        coalesced.append(block)

    if pending_heading is not None:
        coalesced.append(pending_heading)

    return coalesced


# ── Public API ────────────────────────────────────────────────────────────────

def _make_chunk_id(
    document_id: str,
    knowledge_base_id: str,
    chunk_index: int,
    content_hash: str,
) -> str:
    return str(
        uuid.uuid5(
            _CHUNK_NAMESPACE,
            f"{document_id}:{knowledge_base_id}:{chunk_index}:{content_hash}",
        )
    )


def _apply_section_context(
    pieces: list[str],
    section_title: str | None,
    chunk_size: int,
) -> list[str]:
    """Prepend section heading to multi-chunk prose continuations for citation grounding."""
    if not section_title or len(pieces) <= 1:
        return pieces
    prefix = f"[Section: {section_title}]\n"
    if len(prefix) >= chunk_size // 3:
        return pieces
    enriched: list[str] = []
    lowered_title = section_title.lower()
    for piece in pieces:
        if lowered_title in piece[: max(120, len(section_title) + 20)].lower():
            enriched.append(piece)
        else:
            enriched.append(prefix + piece)
    return enriched


def _fragments_for_block(
    block: ExtractedBlock,
    chunk_size: int,
    chunk_overlap: int,
    section_title: str | None,
) -> list[tuple[str, str]]:
    """Return ``(fragment_kind, text)`` pairs for one extracted block."""
    if block.block_type == "table":
        return [
            (kind, fragment)
            for kind, fragment in _split_markdown_table(block.text, chunk_size, chunk_overlap)
            if fragment.strip()
        ]

    if block.block_type == "code":
        return [
            ("code", fragment)
            for fragment in _split_code_block(block.text, chunk_size)
            if fragment.strip()
        ]

    fragments: list[tuple[str, str]] = []
    for kind, segment in _protected_segments(block.text):
        if kind == "table":
            for t_kind, piece in _split_markdown_table(segment, chunk_size, chunk_overlap):
                if piece.strip():
                    fragments.append((t_kind, piece))
        elif kind == "code":
            for piece in _split_code_block(segment, chunk_size):
                if piece.strip():
                    fragments.append(("code", piece))
        else:
            pieces = _split_text(segment, chunk_size, chunk_overlap)
            pieces = _apply_section_context(pieces, section_title, chunk_size)
            fragments.extend(("text", piece) for piece in pieces if piece.strip())
    return fragments


def chunk_blocks(
    blocks: Iterable[ExtractedBlock],
    document_id: str,
    knowledge_base_id: str,
    source_file: str,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[DocumentChunkPayload]:
    """Turn extracted blocks into canonical, structure-preserving, deduplicated chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if not document_id:
        raise ValueError("document_id is required")
    if not knowledge_base_id:
        raise ValueError("knowledge_base_id is required")

    coalesced_blocks = _coalesce_blocks(list(blocks), chunk_size)
    candidates: list[dict[str, object]] = []
    seen_hashes: set[str] = set()

    for block in coalesced_blocks:
        text = block.text or ""
        if not text.strip():
            continue
        section_title = block.section_title
        if not section_title and block.section_path:
            section_title = block.section_path.split(">")[-1].strip()

        for kind, fragment in _fragments_for_block(
            block, chunk_size, chunk_overlap, section_title
        ):
            content = fragment.strip()
            if not content:
                continue
            content_hash = compute_content_hash(content)
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            candidates.append(
                {
                    "content": content,
                    "content_hash": content_hash,
                    "page_number": block.page_number,
                    "section_title": section_title,
                    "sheet_name": block.sheet_name,
                    "is_table": kind == "table",
                }
            )

    payloads: list[DocumentChunkPayload] = []
    for chunk_index, candidate in enumerate(candidates):
        content = str(candidate["content"])
        content_hash = str(candidate["content_hash"])
        payloads.append(
            {
                "chunk_id": _make_chunk_id(
                    document_id,
                    knowledge_base_id,
                    chunk_index,
                    content_hash,
                ),
                "document_id": document_id,
                "knowledge_base_id": knowledge_base_id,
                "page_number": candidate["page_number"],  # type: ignore[typeddict-item]
                "chunk_index": chunk_index,
                "content": content,
                "source_file": source_file,
                "section_title": candidate["section_title"],  # type: ignore[typeddict-item]
                "sheet_name": candidate["sheet_name"],  # type: ignore[typeddict-item]
                "is_table": bool(candidate["is_table"]),
                "content_hash": content_hash,
                "char_count": len(content),
            }
        )
    return payloads
