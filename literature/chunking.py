"""Deterministic, dependency-free text chunking.

Pages are separated by form-feed characters (``\\f``) so offsets stay
auditable per page, matching the page-relative spans QuantMind records.
"""

from __future__ import annotations

import hashlib

from literature.types import Chunk

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


def split_pages(text: str) -> list[str]:
    """Split raw text into pages on form feeds, keeping at least one page."""
    pages = text.split("\f")
    return pages or [""]


def _boundary(text: str, start: int, hard_end: int) -> int:
    """Find the latest natural break at or before ``hard_end``."""
    limit = min(hard_end, len(text))
    for marker in ("\n\n", "\n", ". ", " "):
        index = text.rfind(marker, start, limit)
        if index > start:
            return index + len(marker.rstrip()) if marker != "\n\n" else index
    return limit


def split_into_chunks(
    text: str,
    *,
    document_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split text into overlapping, page-anchored chunks."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    chunks: list[Chunk] = []
    for page_index, page_text in enumerate(split_pages(text), start=1):
        start = 0
        length = len(page_text)
        while start < length:
            hard_end = start + chunk_size
            end = length if hard_end >= length else _boundary(page_text, start, hard_end)
            if end <= start:
                end = min(hard_end, length)
            body = page_text[start:end].strip()
            if body:
                identity = hashlib.sha256(
                    f"{document_id}:{page_index}:{start}:{end}:{body}".encode("utf-8")
                ).hexdigest()
                chunks.append(
                    Chunk(
                        chunk_id=identity,
                        document_id=document_id,
                        text=body,
                        page_number=page_index,
                        start_char=start,
                        end_char=end,
                    )
                )
            if end >= length:
                break
            start = max(end - chunk_overlap, start + 1)
    return chunks
