"""Financial-time-aware search over imported documents."""

from __future__ import annotations

from datetime import datetime

from literature import backends
from literature.store import LiteratureStore
from literature.types import (
    Chunk,
    DocumentReference,
    SearchHit,
    ensure_aware,
)

QUOTE_MAX_LENGTH = 500


def _eligible(
    reference: DocumentReference,
    *,
    as_of_before: datetime | None,
    available_at_before: datetime | None,
    source_kinds: tuple[str, ...] | None,
    tags: tuple[str, ...] | None,
) -> bool:
    if source_kinds is not None and reference.source.kind not in source_kinds:
        return False
    if tags is not None and not set(tags).issubset(reference.tags):
        return False
    if as_of_before is not None and reference.as_of > as_of_before:
        return False
    if available_at_before is not None:
        if reference.available_at is None:
            return False
        if reference.available_at > available_at_before:
            return False
    return True


def search(
    store: LiteratureStore,
    query: str,
    *,
    top_k: int = 10,
    as_of_before: datetime | None = None,
    available_at_before: datetime | None = None,
    source_kinds: tuple[str, ...] | None = None,
    tags: tuple[str, ...] | None = None,
    require_backend: str = "auto",
) -> list[SearchHit]:
    """Return ranked passages with verifiable sources.

    Cutoffs allow reconstructing which documents were provably available at an
    historical instant, preventing look-ahead in research preparation.
    """
    hits, _ = search_with_backend(
        store,
        query,
        top_k=top_k,
        as_of_before=as_of_before,
        available_at_before=available_at_before,
        source_kinds=source_kinds,
        tags=tags,
        require_backend=require_backend,
    )
    return hits


def search_with_backend(
    store: LiteratureStore,
    query: str,
    *,
    top_k: int = 10,
    as_of_before: datetime | None = None,
    available_at_before: datetime | None = None,
    source_kinds: tuple[str, ...] | None = None,
    tags: tuple[str, ...] | None = None,
    require_backend: str = "auto",
) -> tuple[list[SearchHit], str]:
    """Search and report which retrieval backend actually executed.

    Returns ``(hits, backend)`` where ``backend`` names the code path that ran
    (``"quantmind"`` or ``"lexical"``). With ``require_backend="quantmind"`` a
    missing or broken QuantMind raises ``LiteratureBackendError`` instead of
    falling back silently.
    """
    if not query.strip():
        raise ValueError("query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if as_of_before is not None:
        as_of_before = ensure_aware(as_of_before, field="as_of_before")
    if available_at_before is not None:
        available_at_before = ensure_aware(
            available_at_before, field="available_at_before"
        )

    eligible_chunks: list[Chunk] = []
    references: dict[str, DocumentReference] = {}
    for reference in store.references:
        if _eligible(
            reference,
            as_of_before=as_of_before,
            available_at_before=available_at_before,
            source_kinds=source_kinds,
            tags=tags,
        ):
            references[reference.document_id] = reference
            eligible_chunks.extend(store.chunks_for(reference.document_id))

    if not eligible_chunks:
        declared = (
            require_backend if require_backend != "auto" else backends.backend_name()
        )
        return [], declared

    ranked, executed = backends.rank(
        eligible_chunks, query, top_k=top_k, require=require_backend
    )

    by_id = {chunk.chunk_id: chunk for chunk in eligible_chunks}
    hits: list[SearchHit] = []
    for chunk_id, score in ranked:
        chunk = by_id.get(chunk_id)
        if chunk is None:
            continue
        reference = references[chunk.document_id]
        hits.append(
            SearchHit(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                title=reference.title,
                score=score,
                text=chunk.text,
                quote=chunk.text[:QUOTE_MAX_LENGTH],
                page_number=chunk.page_number,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                as_of=reference.as_of,
                available_at=reference.available_at,
                source=reference.source,
            )
        )
    return hits, executed
