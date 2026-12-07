"""Import a local document into a literature store."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from literature import backends, chunking
from literature.store import LiteratureStore
from literature.types import (
    SOURCE_KINDS,
    Chunk,
    DocumentReference,
    SourceKind,
    SourceRef,
    ensure_aware,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _document_id(source_kind: str, uri: str | None, content_hash: str) -> str:
    material = f"{source_kind}\n{uri or ''}\n{content_hash}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _chunk_text(
    text: str,
    *,
    document_id: str,
    content_hash: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    quantmind_chunks = backends.quantmind_chunk(
        text, document_id=document_id, content_hash=content_hash
    )
    if quantmind_chunks is not None:
        return quantmind_chunks
    return chunking.split_into_chunks(
        text,
        document_id=document_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def ingest_text(
    text: str,
    *,
    store: LiteratureStore,
    title: str,
    uri: str | None = None,
    source_kind: SourceKind = "local",
    as_of: datetime | None = None,
    available_at: datetime | None = None,
    published_at: datetime | None = None,
    tags: tuple[str, ...] = (),
    chunk_size: int = chunking.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = chunking.DEFAULT_CHUNK_OVERLAP,
) -> DocumentReference:
    """Import in-memory text, recording its reference and available dates."""
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unsupported source kind: {source_kind!r}")

    collected_at = _now()
    as_of = ensure_aware(as_of or collected_at, field="as_of")
    if available_at is not None:
        available_at = ensure_aware(available_at, field="available_at")
    if published_at is not None:
        published_at = ensure_aware(published_at, field="published_at")

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document_id = _document_id(source_kind, uri, content_hash)

    reference = DocumentReference(
        document_id=document_id,
        title=title,
        source=SourceRef(
            kind=source_kind,
            uri=uri,
            fetched_at=collected_at,
            content_hash=content_hash,
        ),
        as_of=as_of,
        published_at=published_at,
        collected_at=collected_at,
        available_at=available_at,
        tags=tags,
    )
    chunks = _chunk_text(
        text,
        document_id=document_id,
        content_hash=content_hash,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    store.add_document(reference, chunks)
    store.save()
    return reference


def ingest_local_document(
    path: str | Path,
    *,
    store: LiteratureStore,
    title: str | None = None,
    source_kind: SourceKind = "local",
    as_of: datetime | None = None,
    available_at: datetime | None = None,
    published_at: datetime | None = None,
    tags: tuple[str, ...] = (),
    chunk_size: int = chunking.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = chunking.DEFAULT_CHUNK_OVERLAP,
) -> DocumentReference:
    """Read a local file and import it into the store."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"local document not found: {resolved}")
    if resolved.is_dir():
        raise IsADirectoryError(f"path is a directory, not a file: {resolved}")

    text = resolved.read_text(encoding="utf-8", errors="replace")
    return ingest_text(
        text,
        store=store,
        title=title or resolved.name,
        uri=resolved.as_uri(),
        source_kind=source_kind,
        as_of=as_of,
        available_at=available_at,
        published_at=published_at,
        tags=tags,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
